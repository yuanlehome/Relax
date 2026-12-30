# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Admit v7 groups and keep CPU-heavy multimodal judging off the rollout loop."""

import asyncio
import os
from functools import cache
from itertools import cycle

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from relax.engine.filters.base_types import DynamicFilterOutput
from relax.engine.rewards import RewardWorker, async_rm


def _empty_answer(sample):
    metadata = sample.metadata or {}
    payload = (metadata.get("search_harness") or {}).get("reward_input") or {}
    text = (payload.get("response") or {}).get("response")
    return isinstance(text, str) and not text.strip()


@ray.remote(num_cpus=1)
class _Scorer:
    def __init__(self, args):
        self.args = args

    async def score(self, sample, kwargs):
        from relax_reward_adapter import reward_func

        reward = await reward_func(self.args, sample, **kwargs)
        return reward, sample.metadata["reward_details"], sample.metadata["reward_record_id"]


_scorers = None


@cache
def _eval_workers(count, concurrency):
    # Mono checks every installed package against the lock frozen on the head.
    head_ip = os.environ["MASTER_ADDR"]
    head = next(n["NodeID"] for n in ray.nodes() if n["Alive"] and n["NodeManagerAddress"] == head_ip)
    worker = RewardWorker.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(head, soft=False), max_concurrency=concurrency
    )
    return cycle([worker.remote() for _ in range(count)])


async def _submit(remote, *payload):
    submit = asyncio.create_task(asyncio.to_thread(remote, *payload))
    try:
        ref = await asyncio.shield(submit)
        return await ref
    except asyncio.CancelledError:
        ray.cancel(await submit, force=False)
        raise


async def reward_func(args, sample, **kwargs):
    if kwargs.get("evaluation") or (sample.metadata or {}).get("scoring_phase") == "eval":
        workers = _eval_workers(args.async_eval_reward_num_workers, args.reward_worker_max_concurrency)
        return await _submit(next(workers).compute_custom.remote, "periodic_eval.reward_func", args, sample, kwargs)

    from relax_reward_adapter import reward_func as score

    if _empty_answer(sample):
        return await score(args, sample, **kwargs)

    # Relax runs async rewards inline. Keep image processing off the rollout loop.
    global _scorers
    if _scorers is None:
        local = NodeAffinitySchedulingStrategy(ray.get_runtime_context().get_node_id(), soft=False)
        worker = _Scorer.options(scheduling_strategy=local, max_concurrency=args.reward_max_concurrency)
        _scorers = cycle([worker.remote(args) for _ in range(args.reward_num_workers)])

    reward, details, record_id = await _submit(next(_scorers).score.remote, sample, kwargs)
    sample.reward = reward
    sample.metadata.update(reward_details=details, reward_record_id=record_id)
    return reward


reward_func.supports_async_eval = True


async def keep_scoreable_group(args, samples):
    for sample in samples:
        if not _empty_answer(sample):
            continue
        # A verified terminal violation can have a valid score even with no text.
        # Cache the real adapter result so the regular path scores it exactly once.
        if sample.reward is None:
            sample.reward = await async_rm(args, sample, evaluation=False)
        reward = sample.reward
        if (
            isinstance(reward, dict)
            and reward.get("status") == "no_signal"
            and reward.get("no_signal_reason") == "empty_answer"
            and reward.get("available") is False
            and reward.get("score") is None
        ):
            return DynamicFilterOutput(keep=False, reason="v7_empty_answer")
    return DynamicFilterOutput(keep=True)
