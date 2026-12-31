#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4-35B-A3B v7 on QS. Run the same script on each 910C host.
# 2 actor nodes, 2 rollout nodes, one multimodal DeepSeek GenRM engine per remaining node.
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLE_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
WORK_DIR="$(dirname "${RELAX_ROOT}")"
DATASET_ROOT="$(realpath -m "${WORK_DIR}/../../../..")"
export RELAX="${RELAX_ROOT}"
export MONO_ROOT="${WORK_DIR}/instant-search-mono"
export MODEL_DIR="${MODEL_DIR:-${WORK_DIR}/models/qwen4-vl5654-sft}"
export DATA_DIR="${DATA_DIR:-${WORK_DIR}/data}"
export GENRM_DIR="${GENRM_DIR:-${DATASET_ROOT}/pojun/DeepSeek-V4.1-Flash-1214-W4A8-Ascend}"
export SAVE_DIR="${SAVE_DIR:-${WORK_DIR}/outputs/instant-search-910c}"
NPUS_PER_NODE=16
ACTOR_NODES=2
ROLLOUT_NODES=2
export RAY_NODES="${WORLD_SIZE}"
GENRM_NODES=$((WORLD_SIZE - ACTOR_NODES - ROLLOUT_NODES))
GENRM_NPUS=$((GENRM_NODES * NPUS_PER_NODE))
ACTOR_NPUS=$((ACTOR_NODES * NPUS_PER_NODE))
ROLLOUT_NPUS=$((ROLLOUT_NODES * NPUS_PER_NODE))
NUM_ROLLOUT="${NUM_ROLLOUT:-45}"
TRAIN_CONTEXT_LEN=$((45 * 1024))
REWARD_MAX_CONCURRENCY=$((GENRM_NODES < 8 ? 192 * GENRM_NODES : 1536))
MONO_RL="${MONO_ROOT}/integrations/relax-rl"

if [[ ! -f "${MONO_RL}/search_gate.py" ]]; then
    echo "Clone instant-search-mono into ${MONO_ROOT} before launching." >&2
    exit 1
fi

if [[ -z "${RUN_ID:-}" ]]; then
    # Mono names its per-trial output directory after the platform trial ID.
    trial_id=$(cd "${MONO_RL}" && python3 -B -c 'import os, qs_recipe; print(qs_recipe.output_dir(os.environ, ".").name)')
    RUN_ID="v7-${trial_id}"
fi
export RUN_ID
export RUN_DIR="${SAVE_DIR}/${RUN_ID}"
[[ "${RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && "${RANK}" -lt "${WORLD_SIZE}" && "${GENRM_NODES}" -gt 0 ]]

cd "${RELAX_ROOT}"
export PYTHONDONTWRITEBYTECODE=1
source scripts/entrypoint/runtime-env-npu.sh
set +u  # CANN setup reads optional environment variables.
setup_910c_env
set -u
export HCCL_HOST_SOCKET_PORT_RANGE=63000-63150 HCCL_NPU_SOCKET_PORT_RANGE=64000-64150
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

# Start only this run's services and keep them alive until the Ray job exits.
SERVICES=()
start_service() {
    local log="${RUN_DIR}/$1-${RANK}.log"
    shift
    setsid "$@" >"${log}" 2>&1 &
    SERVICES+=("$!")
}

cleanup() {
    local status=$? pid
    trap - EXIT
    if (( status != 0 )); then
        touch "${RUN_DIR}/failed-${RANK}" "${RUN_DIR}/failed"
        if [[ -n "${JOB_PID:-}" ]] && kill -0 "${JOB_PID}" 2>/dev/null; then
            timeout 30 ray job stop --address="${RAY_DASHBOARD_ADDRESS}" "${RUN_ID}" || true
        fi
    fi
    for pid in "${SERVICES[@]}"; do kill -TERM -- "-${pid}" 2>/dev/null || true; done
    for pid in "${SERVICES[@]}"; do
        timeout 10 tail --pid="${pid}" -f /dev/null || true
        kill -KILL -- "-${pid}" 2>/dev/null || true
    done
    exit "${status}"
}

check_services() {
    [[ ! -e "${RUN_DIR}/failed" ]] || { echo "Peer failed, see ${RUN_DIR}" >&2; exit 1; }
    local pid
    for pid in "${SERVICES[@]}"; do
        kill -0 "${pid}" 2>/dev/null || { echo "Service exited on rank ${RANK}, see ${RUN_DIR}" >&2; exit 1; }
    done
}

wait_for() {
    until "$@"; do
        check_services
        (( SECONDS < 5400 )) || { echo "Timed out waiting for $*" >&2; exit 1; }
        sleep 2
    done
}

wait_for_training() {
    while [[ ! -e "${RUN_DIR}/done" ]]; do check_services; sleep 5; done
    exit 0
}

# Relax allocates disjoint actor, rollout and GenRM placement groups from one Ray cluster.
if (( RANK == 0 )); then
    mkdir -p "${SAVE_DIR}"
    mkdir "${RUN_DIR}"
    echo "${HOST_IP}" >"${RUN_DIR}/master.tmp"
    mv "${RUN_DIR}/master.tmp" "${RUN_DIR}/init"
else
    wait_for test -e "${RUN_DIR}/init"
    [[ ! -e "${RUN_DIR}/done" && ! -e "${RUN_DIR}/failed" ]]
fi
trap cleanup EXIT
trap 'exit 143' TERM INT
export -n RANK WORLD_SIZE LOCAL_RANK MASTER_PORT RAY_ADDRESS RUNTIME_ENV_JSON
if pgrep -x raylet >/dev/null || [[ $(npu-smi info | grep -c 'No running processes found') != 8 ]]; then
    echo "Rank ${RANK} is busy. Release the NPUs before starting." >&2
    exit 1
fi
MASTER_IP=$(<"${RUN_DIR}/init")
HEALTH=(curl -fs --max-time 10 -o /dev/null)

export RAY_worker_register_timeout_seconds=180 RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0
RAY_PORT="${RAY_PORT:-6380}"
RAY_CLUSTER="${MASTER_IP}:${RAY_PORT}"
RAY_DASHBOARD_ADDRESS="http://${MASTER_IP}:${DASHBOARD_PORT:-8265}"
RAY_ARGS=(--block --disable-usage-stats --node-ip-address "${HOST_IP}" --resources "{\"NPU\":${NPUS_PER_NODE}}")
if (( RANK == 0 )); then
    start_service ray ray start "${RAY_ARGS[@]}" --head --port "${RAY_PORT}" \
        --dashboard-host 0.0.0.0 --dashboard-port "${DASHBOARD_PORT:-8265}" \
        --system-config '{"worker_register_timeout_seconds":180}'
else
    wait_for timeout 3 bash -c ":</dev/tcp/${MASTER_IP}/${RAY_PORT}"
    start_service ray ray start "${RAY_ARGS[@]}" --address "${RAY_CLUSTER}"
fi

cd "${EXAMPLE_DIR}"
if (( RANK == 0 )); then
    # Keep the search budgets and endpoint in the sibling Mono recipe.
    read -r PORT UPSTREAM CONCURRENCY QPS QUEUE QUEUE_TIMEOUT UPSTREAM_TIMEOUT CLIENT_TIMEOUT < <(
        python3 - <<'PY'
from mono_data import CONFIG
import yaml
cfg = yaml.safe_load((CONFIG / "run.yaml").read_text())
gate = cfg["experiment"]["search_gate"]
print(gate["port"], gate["upstream"], gate["concurrency"], gate["qps"], gate["max_queue"],
      gate["queue_timeout_s"], gate["upstream_timeout_s"], cfg["harness"]["search_timeout"])
PY
    )
    export SEARCH_URL="http://${MASTER_IP}:${PORT}/execute"
    PYTHONPATH="${MONO_ROOT}/packages/sdk/src:${PYTHONPATH}" start_service search python3 "${MONO_RL}/search_gate.py" \
        --host "${MASTER_IP}" --port "${PORT}" --upstream "${UPSTREAM}" \
        --concurrency "${CONCURRENCY}" --qps "${QPS}" --max-queue "${QUEUE}" \
        --queue-timeout "${QUEUE_TIMEOUT}" --upstream-timeout "${UPSTREAM_TIMEOUT}" --client-timeout "${CLIENT_TIMEOUT}"
    wait_for "${HEALTH[@]}" "http://${MASTER_IP}:${PORT}/metrics"

    # Rollout dispatch and the Megatron sender must use the same HCCL buffer size.
    export MASTER_ADDR="${MASTER_IP}" HCCL_BUFFSIZE=384
    export LOCAL_GENRM_BASE_URL="http://${MASTER_IP}:8000/genrm/v1"
    export GENRM_SERVE_MAX_ONGOING_REQUESTS=3072 GENRM_HTTP_MAX_CONNECTIONS=3072
    export GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS=256 GENRM_ENGINE_RETRY_ATTEMPTS=1
    export RELAX_ROLLOUT_EXTRA_ENV_VARS=QWEN38_RL_ROLE=rollout,DEEPEP_HCCL_BUFFSIZE=384
    export RELAX_REPLAY_CAPACITY_MB=32768
    export RELAX_QWEN38_FP32_ROUTER=1 RELAX_QWEN38_PLE_STREAMED=0 QWEN38_PLE_CPU_OFFLOAD=0
    export RELAX_QSA_MATCH_TRAINING_SCALE=1 SGLANG_VLM_CACHE_SIZE_MB=0 SGLANG_USE_ATTN_TP_NGRAM=0
    RUNTIME_ENV_JSON=$(build_910c_runtime_env OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS \
        TOKENIZERS_PARALLELISM PYTHONDONTWRITEBYTECODE HCCL_BUFFSIZE RELAX_ROLLOUT_EXTRA_ENV_VARS \
        RELAX_REPLAY_CAPACITY_MB \
        RELAX_QWEN38_FP32_ROUTER RELAX_QWEN38_PLE_STREAMED QWEN38_PLE_CPU_OFFLOAD \
        RELAX_QSA_MATCH_TRAINING_SCALE SGLANG_VLM_CACHE_SIZE_MB SGLANG_USE_ATTN_TP_NGRAM \
        LOCAL_GENRM_BASE_URL GENRM_SERVE_MAX_ONGOING_REQUESTS GENRM_HTTP_MAX_CONNECTIONS \
        GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS GENRM_ENGINE_RETRY_ATTEMPTS \
        <<<"${RUNTIME_ENV_JSON:-"{}"}")
    export RUNTIME_ENV_JSON RAY_CLUSTER
    mkdir "${RUN_DIR}/timeline"
    wait_for "${HEALTH[@]}" "${RAY_DASHBOARD_ADDRESS}/api/version"
    # Keep Mono and Ray subprocess logs out of the JSON returned on fd 3.
    RUNTIME_ENV_JSON=$(python3 - 3>&1 >&2 <<'PY'
import json
import os
from pathlib import Path

from mono_data import prepare

with os.fdopen(3, "w") as output:
    json.dump(prepare(Path(os.environ["RUN_DIR"])), output)
PY
    )
    export -n RUNTIME_ENV_JSON
    AGENT_CWD="$(jq -er '.nodes[0].local_root' "${RUN_DIR}/code-distribution.json")/mono/packages/harness"
    touch "${RUN_DIR}/prepared"
fi

wait_for test -e "${RUN_DIR}/prepared"
python3 - <<'PY' >"${RUN_DIR}/search-probe-${RANK}.json"
import json
import os
from pathlib import Path

from mono_data import probe_search

print(json.dumps(probe_search(Path(os.environ["RUN_DIR"]))))
PY
touch "${RUN_DIR}/ready-${RANK}"
if (( RANK != 0 )); then wait_for_training; fi
for ((i=1; i<RAY_NODES; i++)); do wait_for test -e "${RUN_DIR}/ready-${i}"; done

# Use the Relax model shape with the v7 MoE auxiliary loss coefficient.
cd "${RELAX_ROOT}"
source scripts/models/qwen4-35B-A3B.sh
for i in "${!MODEL_ARGS[@]}"; do
    if [[ ${MODEL_ARGS[i]} == --moe-aux-loss-coeff ]]; then MODEL_ARGS[i+1]=1e-4; fi
done
printf -v AGENT_COMMAND 'bash ./run_agent_app.sh --config %q --output %q' \
    "${RUN_DIR}/training/harness.json" "${RUN_DIR}/training/agents"

RESOURCE_ARGS=(
    --train-backend megatron
    --actor-num-nodes "${ACTOR_NODES}"
    --actor-num-gpus-per-node "${NPUS_PER_NODE}"
    --num-gpus-per-node "${NPUS_PER_NODE}"
    --rollout-num-gpus "${ROLLOUT_NPUS}"
    --resource "{\"actor\":[1,${ACTOR_NPUS}],\"rollout\":[1,${ROLLOUT_NPUS}],\"genrm\":[1,${GENRM_NPUS}]}"
    --hybrid
    --max-staleness 1
)

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --save "${RUN_DIR}/training"
    --save-interval 8
    --max-actor-ckpt-to-keep 5
    --use-checkpoint-opt-param-scheduler
    --warm-hf-checkpoint-page-cache
    --megatron-to-hf-mode bridge
)
if [[ -n "${LOAD_DIR:-}" ]]; then
    CKPT_ARGS+=(--load "${LOAD_DIR}")
fi

ROLLOUT_ARGS=(
    --prompt-data "${RUN_DIR}/prompt-inputs/train.jsonl"
    --data-source-path group_clock.GroupClockDataSource
    --input-key messages
    --metadata-key metadata
    --multimodal-keys '{"image": "images"}'
    --use-rollout-routing-replay
    --use-rollout-mm-embedding-replay
    --apply-chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":true}'
    --rollout-global-dataset
    --use-streaming-dataset
    --rollout-shuffle
    --num-data-storage-units 1
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size 128
    --over-sampling-batch-size 192
    --n-samples-per-prompt 8
    --global-batch-size 256
    --rollout-max-prompt-len 8192
    --rollout-max-response-len 4096
    --rollout-max-context-len "${TRAIN_CONTEXT_LEN}"
    --rollout-temperature 1.0
    --encode-max-workers 2
    --mm-processor-pool-size 1
    --trust-remote-code
    --seed 42
)

EVAL_ARGS=(
    --eval-config "${RUN_DIR}/eval-inputs/eval.yaml"
    --eval-interval 4
    --eval-max-prompt-len 8192
    --eval-max-context-len 262144
    --agentic-eval-concurrency 128
    --async-eval-reward-num-workers 8
    --reward-worker-max-concurrency 8
    --custom-eval-rollout-log-function-path periodic_eval.log_eval
)

AGENTIC_ARGS=(
    --use-agentic-rollout
    --agent-command "${AGENT_COMMAND}"
    --agent-cwd "${AGENT_CWD}"
    --agentic-concurrency 24
    --agent-timeout 3600
    --agentic-reasoning-parser qwen3
    --agentic-tool-call-parser qwen3_coder
    --agentic-pre-reward-filter-path v7_admission.keep_scoreable_group
    --dynamic-sampling-filter-path reward_resilience.keep_rewarded_group
    --custom-rollout-log-function-path reward_records.log_rollout
)

REWARD_ARGS=(
    --custom-rm-path v7_admission.reward_func
    --reward-key score
    --reward-max-concurrency "${REWARD_MAX_CONCURRENCY}"
    --reward-num-workers 4
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --calculate-per-token-loss
    --use-tis
    --eps-clip 0.2
    --eps-clip-high 0.28
    --eps-clip-c 3
    --entropy-coef 0.0
    --use-kl-loss
    --kl-loss-coef 0.03
    --kl-loss-type low_var_kl
)

MTP_ARGS=(
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.2
    --mtp-detach-paths none
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.98
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --overlap-cpu-optimizer-d2h-h2d
)

# Ray CLI joins these arguments for /bin/sh. Preserve the regexes and PP layout literally.
FREEZE_ARGS=(
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list
    "'self_attention\.indexer\.'"
    "'(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'"
    "'(^|\.)vision_model\.'"
    "'\.ple\.ple_embedding\.weight$'"
)

PERF_ARGS=(
    --tensor-model-parallel-size 8
    --pipeline-model-parallel-size 2
    --pipeline-model-parallel-layout "'Et*20|t*20mL'"
    --context-parallel-size 1
    --expert-model-parallel-size 16
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --moe-shared-expert-gate
    --moe-router-score-function softmax
    --attention-output-gate
    --micro-batch-size 1
    --max-tokens-per-gpu "${TRAIN_CONTEXT_LEN}"
    --log-probs-chunk-size 1024
    --recompute-granularity full
    --recompute-method block
    --recompute-num-layers 12
    --empty-unused-memory-level 1
    --bf16
    --accumulate-allreduce-grads-in-fp32
    --attention-backend flash
    --use-flash-attn
    --attention-softmax-in-fp32
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --cross-entropy-loss-fusion
    --cross-entropy-fusion-impl native
    --no-rope-fusion
    --no-gradient-accumulation-fusion
    --distributed-timeout-minutes 120
    --train-env-vars '{
        "TASK_QUEUE_ENABLE": "2",
        "CPU_AFFINITY_CONF": "1",
        "QWEN38_RL_ROLE": "train",
        "QWEN38_MEGA_MOE": "0",
        "SGL_KERNEL_NPU_SKIP_STANDARD_OPP": "1",
        "QWEN38_HC_IMPL": "npu",
        "QWEN38_QSA_GROUP": "1",
        "QWEN38_QSA_INDEXER_IMPL": "auto",
        "QWEN4_EXP_PLE_TABLE_IN_DCP": "1",
        "QWEN4_EXP_PLE_TABLE_MODE": "device-ep",
        "QWEN4_EXP_PLE_CPU_OFFLOAD": "0",
        "QWEN4_EXP_MTP_INPUT_MASK": "0"
    }'
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 4
    --sglang-hf-checkpoint "${MODEL_DIR}"
    --sglang-device npu
    --sglang-load-format dummy
    --sglang-attention-backend ascend
    --sglang-ep-size 4
    --sglang-moe-a2a-backend ascend_ops
    --sglang-moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}'
    --sglang-disable-shared-experts-fusion
    --sglang-mem-fraction-static 0.65
    --sglang-kv-cache-dtype bfloat16
    --sglang-mamba-radix-cache-strategy extra_buffer
    --sglang-hybrid-cache-checkpoints-level 3
    --sglang-max-running-requests 32
    --sglang-server-concurrency 32
    --sglang-cuda-graph-max-bs-decode 32
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-chunked-prefill-size 8192
    --sglang-max-prefill-tokens 16384
    --sglang-mamba-ssm-dtype bfloat16
    --sglang-ple-offload-embedding
    --sglang-router-retry-initial-backoff-ms 5000
    --use-health-check
    --rollout-health-check-first-wait 180
    --rollout-health-check-interval 60
    --rollout-health-check-max-consecutive-failures 5
    --rollout-health-check-timeout 180
)

# One independent W4A8 engine per node. Mono supplies the per-request chat budgets.
GENRM_ARGS=(
    --genrm-model-path "${GENRM_DIR}"
    --genrm-num-gpus "${GENRM_NPUS}"
    --genrm-num-gpus-per-engine "${NPUS_PER_NODE}"
    --genrm-engine-config '{
        "inherit_rollout_config": false,
        "served_model_name": "deepseek-v4.1-flash-1017",
        "device": "npu",
        "dist_timeout": 1800,
        "ep_size": 16,
        "attn_dp_size": 16,
        "enable_dp_lm_head": true,
        "attention_backend": "dsv4",
        "page_size": 128,
        "context_length": 131072,
        "mem_fraction_static": 0.87,
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "max_running_requests": 384,
        "prefill_decode_interval": 4,
        "prefill_decode_interval_min_bs": 3,
        "swa_prefix_tails": 16,
        "chunked_prefill_size": 16384,
        "max_prefill_tokens": 16384,
        "quantization": "modelslim",
        "json_model_override_args": "{\"quantization_config\":null}",
        "moe_a2a_backend": "ascend_ops",
        "moe_ascend_ops_config": "{\"prefill\":\"allgather\",\"decode\":\"low_latency\"}",
        "disable_shared_experts_fusion": true,
        "image_processor_backend": "pil",
        "reasoning_parser": "deepseek-v4",
        "sampling_backend": "pytorch",
        "disable_custom_all_reduce": true,
        "cuda_graph_backend_prefill": "disabled",
        "cuda_graph_bs_decode": [1, 2, 4, 8, 12, 16, 20, 24],
        "watchdog_timeout": 9000,
        "speculative_algorithm": "DSPARK",
        "speculative_dspark_block_size": 3,
        "router_config": {"prefix_chars": 4096, "prefix_limit": 32768, "request_timeout_secs": 3510},
        "env_vars": {
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "TORCH_EXTENSIONS_DIR": "/root/.cache/torch_extensions/relax-dsv41",
            "SGLANG_NPU_DSV41_FASTPATH": "1",
            "SGLANG_NPU_USE_MULTI_STREAM": "1",
            "SGLANG_NPU_DECODE_FASTPATH": "1",
            "SGLANG_NPU_OFFLOAD_STATIC_BUFFERS": "1",
            "SGLANG_PROMETHEUS_USE_PWRITE": "1",
            "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
            "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
            "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
            "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "false",
            "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "0",
            "SGLANG_DSV4_FP4_EXPERTS": "0",
            "SGLANG_OPT_FUSE_WQA_WKV": "0",
            "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
            "SGLANG_OPT_USE_TILELANG_MHC_PRE": "0",
            "SGLANG_OPT_USE_TILELANG_MHC_POST": "0",
            "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
            "SGLANG_OPT_FP8_WO_A_GEMM": "0",
            "SGLANG_OPT_USE_FUSED_HASH_TOPK": "0",
            "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "0",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
            "HCCL_BUFFSIZE": "64",
            "DEEPEP_HCCL_BUFFSIZE": "800",
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "STREAMS_PER_DEVICE": "16",
            "TASK_QUEUE_ENABLE": "1",
            "SGLANG_TIMEOUT_KEEP_ALIVE": "3540"
        }
    }'
    --genrm-sampling-config '{"max_response_len":32768}'
)

TRACKING_ARGS=(
    --use-clearml
    --use-metrics-service
    --use-tensorboard
    --tb-project-name instant-search-rl/Qwen4-35B-v7
    --tb-experiment-name "qwen4-v7-dsv41-1214-910c-${RUN_ID}"
    --timeline-dump-dir "${RUN_DIR}/timeline"
)

RELAX_REAL_RAY="$(command -v ray)"
export RELAX_REAL_RAY
export PATH="${RELAX_ROOT}/scripts/entrypoint/ray-bin:${PATH}"
ray job submit \
    --address="${RAY_DASHBOARD_ADDRESS}" \
    --submission-id="${RUN_ID}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    "${RESOURCE_ARGS[@]}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${AGENTIC_ARGS[@]}" \
    "${REWARD_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${MTP_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${FREEZE_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${GENRM_ARGS[@]}" \
    "${TRACKING_ARGS[@]}" \
    "$@" > >(tee "${RUN_DIR}/train.log") 2>&1 &
JOB_PID=$!
while kill -0 "${JOB_PID}" 2>/dev/null; do
    check_services
    sleep 5
done
wait "${JOB_PID}"
touch "${RUN_DIR}/done"
