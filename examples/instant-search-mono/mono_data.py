# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Prepare the sibling Mono v7 recipe for Relax's NPU Ray job."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import import_module
from pathlib import Path

import yaml


EXAMPLE = Path(__file__).resolve().parent
RELAX = EXAMPLE.parents[1]
MONO = RELAX.parent / "instant-search-mono"
INTEGRATION = Path("integrations/relax-rl")
PACKAGE = Path("packages/reward/src/instant_search_reward")
CONFIG = MONO / INTEGRATION / "configs/train/qwen4-vl5654-v4-v7-genrm160-025"
JUDGE_TIMEOUT = 1800
CLAIM_TIMEOUT = 3480
CLAIM_COMPONENT = "summary_legacy/yewu_claim_hj_by_observation"


def _paths(root: Path) -> list[str]:
    return [str(root / INTEGRATION), *map(str, sorted((root / "packages").glob("*/src")))]


sys.path[:0] = _paths(MONO)


def _write_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def _prepare_inputs(run: Path) -> tuple[dict, dict]:
    import check_budget
    import checkpoint_binding
    import image_delivery_launch
    import prepare_harness_config
    import prompt_inputs
    import prompt_sources
    import task_inputs
    from genrm import binding
    from instant_search_reward import task_router

    cfg = yaml.safe_load((CONFIG / "run.yaml").read_text())
    cfg.pop("evaluation", None)
    cfg["relax"] = {"multimodal_keys": cfg["relax"]["multimodal_keys"]}
    data = Path(os.environ["DATA_DIR"]) / "rl"
    gate = os.environ["SEARCH_URL"]
    exp = cfg["experiment"]
    exp.update(
        name=run.name,
        hf_checkpoint=os.environ["MODEL_DIR"],
        ref_load=os.environ["MODEL_DIR"],
        load_dir=os.getenv("LOAD_DIR", ""),
        save_dir=str(run / "training"),
        model_config=str(RELAX / "scripts/models/qwen4-35B-A3B.sh"),
        harness_config=str(run / "harness.json"),
        local_genrm=binding.ALL_LOCAL,
        prompt_data=[str(data.joinpath(*Path(p).parts[-3:])) for p in exp["prompt_data"]],
    )
    check_budget.check_search_budget(cfg)
    harness = json.loads((CONFIG / "harness.json").read_text())
    harness["search"]["config"]["execute_urls"] = [gate]
    (run / "harness.json").write_text(json.dumps(harness, ensure_ascii=False))
    checkpoint_binding.prepare(cfg, CONFIG, run)

    recipe = exp["reward_recipe_file"]
    router = task_router.copy_config(CONFIG / recipe, run / recipe)
    task = router["tasks"]["search_qa"]["recipe"]
    for component in task["components"]:
        if component["timeout_s"] >= 90:
            timeout = CLAIM_TIMEOUT if component["name"] == CLAIM_COMPONENT else JUDGE_TIMEOUT
            component["timeout_s"] = timeout + 60
    _write_yaml(run / "rewards/search_qa.yaml", task)
    task_inputs.validate_sources(router, exp["prompt_data"])
    prompt_inputs.prepare_launch(cfg, run)
    prompt_sources.freeze(exp["prompt_data"], run / "prompt-data.manifest.json")
    image_delivery_launch.freeze_image_delivery(cfg, router, run)
    _write_yaml(run / "run.yaml", cfg)
    prepare_harness_config.prepare(run / "run.yaml", run / "training/harness.json", gate)
    return cfg, router


def _archive_mono(run: Path, cfg: dict, tmp: Path) -> dict:
    """Bind endpoints and timeouts before Mono hashes either configuration."""
    import ray_local_runtime
    from genrm import binding

    gateway = tmp / PACKAGE / "gateway_config.yaml"
    gateway.parent.mkdir(parents=True)
    shutil.copyfile(MONO / PACKAGE / gateway.name, gateway)
    binding.freeze(tmp, cfg)
    data = yaml.safe_load(gateway.read_text())
    # Leave room for Ray health checks while the four workers wait for cold GenRM engines.
    data["gateway"]["max_concurrency"] = 640
    for model in data["models"].values():
        model["transport"].update(
            per_attempt_timeout_s=JUDGE_TIMEOUT, component_timeout_s={CLAIM_COMPONENT: CLAIM_TIMEOUT}
        )
    _write_yaml(gateway, data)
    scorers = gateway.with_name("scorers.yaml")
    data = yaml.safe_load((MONO / PACKAGE / scorers.name).read_text())
    for name in ("rubric_core", "rubric_image_reward", "rubric_reward"):
        data["metric_overrides"][name]["timeout_s"] = JUDGE_TIMEOUT
    for name in ("summary_legacy/answer_quality", "summary_legacy/self_consistent"):
        data["metric_overrides"][name]["deadline_s"] = JUDGE_TIMEOUT + 30
    _write_yaml(scorers, data)
    files = {str(path.relative_to(tmp)): path for path in (gateway, scorers)}
    return ray_local_runtime.build_archive({"mono": MONO}, run / "code-bundle.tar", mono_files=files)


def _probe_images(run: Path, env: dict) -> None:
    from image_delivery_launch import probe_image_delivery

    # Mono caches empty image searches. Retry only the probe's own failed receipt.
    report = run / "image-search-probe.json"
    for attempt in range(1, 25):
        try:
            probe_image_delivery(run, env)
            return
        except RuntimeError:
            if attempt == 24 or not report.exists():
                raise
            result = json.loads(report.read_text())
            receipt = Path(result["delivery_receipt"])
            if result["status"] not in ("empty", "failed") or receipt.parent != run / "image-search/words":
                raise
            receipt.rename(run / f"image-search-attempt-{attempt}.json")
            report.rename(run / f"image-search-probe-{attempt}.json")
            time.sleep(min(30, 3**attempt))


def _runtime(run: Path, cfg: dict, mono: Path) -> dict:
    import check_budget
    import reward_records
    from genrm import binding

    artifact = run / "reward-artifact"
    package = artifact / PACKAGE
    binding.verify(package / "gateway_config.yaml", binding.ALL_LOCAL)
    runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
    env = runtime["env_vars"]
    paths = [*_paths(artifact), str(RELAX), str(EXAMPLE), *_paths(mono), env["PYTHONPATH"]]
    env.update(
        MASTER_ADDR=os.environ["MASTER_ADDR"],
        REWARD_RECIPE_ID=cfg["experiment"]["reward_recipe_id"],
        REWARD_RUN_ID=run.name,
        REWARD_ARTIFACT=str(artifact),
        REWARD_RECORD_DIR=str(run / "reward-records"),
        REWARD_JUDGE_IO_DIR=str(run / "judge-io"),
        REWARD_CONFIG=str(package / "reward_config.yaml"),
        REWARD_GATEWAY_CONFIG=str(package / "gateway_config.yaml"),
        MONO_REPORT_ANSWER_LENGTH="1",
        PYTHONPATH=os.pathsep.join(paths),
    )
    env.update(reward_records.resolve_reward_io_env(cfg, env))
    for key, value in check_budget.reward_retry_settings(cfg).items():
        env[check_budget.REWARD_RETRY_ENV[key]] = str(value["value"])
    _probe_images(run, env)
    # Check imports against the frozen artifact, not the checkout already imported above.
    check = "import ray; import relax_reward_adapter as a; a._get_engine(); a._retry_settings()"
    subprocess.run([sys.executable, "-c", check], env={**os.environ, **env}, cwd=artifact, check=True)
    return runtime


def prepare(run: Path) -> dict:
    """Freeze once on the head and let Mono stage its verified bundle on all Ray nodes."""
    import ray_local_runtime as code
    import ray_node_code
    from instant_search_reward import task_router

    # Ray adds vendored dependencies to sys.path. Freeze the versions its workers will verify.
    import_module("ray")
    cfg, router = _prepare_inputs(run)
    archive = run / "code-bundle.tar"
    artifact = run / "reward-artifact"
    with tempfile.TemporaryDirectory(dir=run) as work:
        tmp = Path(work)
        seed = _archive_mono(run, cfg, tmp)
        (run / "mono-manifest.json").write_text(json.dumps(seed))
        installed = ray_node_code.install_archive(
            archive, Path(code.LOCAL_PARENT), seed, seed["sha256"], prefix="mono/"
        )
        mono = Path(installed["local_root"]) / "mono"
        task_router.freeze(mono, artifact, router)
        runtime = _runtime(run, cfg, mono)

        # Only stage runtime directories. The repo also contains submodules and experiment outputs.
        example = tmp / "example"
        example.mkdir()
        shutil.copy2(EXAMPLE / "v7_admission.py", example)
        sources = {f"relax/{name}": RELAX / name for name in ("relax", "configs", "scripts/models")}
        sources["relax/examples/instant-search-mono"] = example
        sources["reward-artifact"] = artifact
        bundle = tmp / "bundle"
        manifest = code.build_bundle(sources, bundle, archive=archive, seed=seed)
        nodes = code.distribute(bundle, manifest, os.environ["RAY_CLUSTER"], code.registration_timeout(os.environ))
    if len(nodes) != int(os.environ["RAY_NODES"]):
        raise RuntimeError(f"Incomplete Ray allocation, distributed code to {len(nodes)} nodes")
    commits = dict(
        manifest["commits"], relax=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RELAX, text=True).strip()
    )
    (run / "code-distribution.json").write_text(json.dumps(dict(nodes=nodes, commits=commits)))
    roots = {"mono": mono, "relax": RELAX, "reward-artifact": artifact}
    relocated, _ = code.relocate(runtime, [], roots, nodes[0]["local_root"], nodes[0]["working_dir"])
    return relocated


def probe_search(run: Path) -> dict:
    from instant_search_sdk import SearchRequest
    from instant_search_tools.general_search import GeneralSearchBackend
    from managed_search_gate import node_probe_request, probe_node
    from prompt_sources import iter_rows

    cfg = yaml.safe_load((run / "run.yaml").read_text())
    search = json.loads((run / "harness.json").read_text())["search"]["config"]
    gate = search["execute_urls"][0]
    row = next(iter_rows(cfg["experiment"]["prompt_data"]))
    request = SearchRequest.from_dict(row["metadata"]["request"])
    backend = GeneralSearchBackend(
        gate,
        enable_tool_api=search.get("enable_tool_api", True),
        request_user_id_probability=search.get("request_user_id_probability", 1.0),
        fallback_user_id=search.get("fallback_user_id"),
    )
    _, body, _ = backend._payload([request.query], 3, user_id=request.context.get("user_id"))
    call_id, body = node_probe_request(body)
    expected = {k: cfg["experiment"]["search_gate"][k] for k in ("concurrency", "qps")}
    return probe_node(gate, body, call_id, expected, cfg["harness"]["search_timeout"])
