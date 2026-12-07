# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Private new-run SimpleStorage ACK-loss mitigation; not historical repair.

One original PUT/notification. Per-call ContextVar, post-FieldMeta row
receipts, and exact encoded bytes are required for a bounded read-only
recovery. Normal ACK success never hashes payload or rejects a batch for its
readback budget. Ownership precondition: UUID run body partition, Registry
write-once reserved keys, abort drains this write Future, and standard run
shutdown/restart. No claim of detecting arbitrary illegal external
clear/restore of a live partition.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


FIELD = "replay_body"
MARKER = "_relax_replay_ack_receipt_v1"
RECOVERY_SECONDS = 3.0
MAX_BATCH_BYTES = 64 << 20
_CONTEXT = ContextVar("relax_replay_expected_put", default=None)


class ReplayNotifyAckTimeout(TimeoutError):
    """Only the original StorageManager._notify_and_wait deadline escaped."""


class ReplayReadbackUnconfirmed(RuntimeError):
    pass


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ReplayReadbackUnconfirmed(reason)


def shape(value: Sequence[Any]) -> tuple[int, ...]:
    return tuple(int(v) for v in value)


def indices(metadata: Any) -> tuple[int, ...]:
    result = tuple(metadata.global_indexes)
    require(all(type(v) is int and v >= 0 for v in result), "invalid index identity")
    return result


@dataclass(frozen=True)
class ExpectedPut:
    client: Any
    partition: str
    keys: tuple[str, ...]
    indices: tuple[int, ...]
    # Original owned, immutable-by-product-contract CPU arrays; no extra copy/SHA.
    rows: tuple[Any, ...]
    shapes: tuple[tuple[int, ...], ...]
    lengths: tuple[int, ...]
    nonce: str
    binding: str
    eligible: bool

    def receipt(self, row: int) -> dict[str, Any]:
        return {"v": 1, "nonce": self.nonce, "binding": self.binding, "row": row, "index": self.indices[row]}


def expected_put(
    client: Any, partition: str, keys: Sequence[str], metadata: Any, values: Sequence[Any]
) -> ExpectedPut:
    keys, values = tuple(keys), tuple(values)
    require(keys and len(keys) == len(set(keys)) == len(values), "invalid exact key batch")
    require(partition == client._relax_replay_body_partition, "wrong run body partition")
    ix = indices(metadata)
    require(metadata.size == len(keys) and len(ix) == len(set(ix)) == len(keys), "ambiguous allocation")
    require(tuple(metadata.partition_ids) == (partition,) * len(keys), "wrong original partition")
    require(FIELD not in metadata.field_names, "key already ready before write-once put")
    shapes, lengths = [], []
    for value in values:
        require(
            str(value.dtype) == "uint8" and len(value.shape) == 2 and value.flags.c_contiguous, "invalid encoded input"
        )
        shapes.append(shape(value.shape))
        lengths.append(int(value.nbytes))
    nonce = secrets.token_hex(16)
    header = {
        "partition": partition,
        "keys": keys,
        "indices": ix,
        "field": FIELD,
        "dtype": "torch.uint8",
        "shapes": shapes,
        "lengths": lengths,
        "nonce": nonce,
    }
    binding = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return ExpectedPut(
        client,
        partition,
        keys,
        ix,
        values,
        tuple(shapes),
        tuple(lengths),
        nonce,
        binding,
        sum(lengths) <= MAX_BATCH_BYTES,
    )


def replay_put_once(
    client: Any, partition: str, keys: Sequence[str], metadata: Any, values: Sequence[Any], data: Any
) -> Any:
    if not getattr(client, "_relax_replay_ack_readback_installed", False):
        return client.put(data, metadata=metadata)
    expected = expected_put(client, partition, keys, metadata, values)

    async def put_in_own_context() -> Any:
        token = _CONTEXT.set(expected)
        try:
            # Same original async_put used by native client's sync put wrapper.
            return await client.async_put(data, metadata=metadata)
        finally:
            _CONTEXT.reset(token)

    return asyncio.run_coroutine_threadsafe(put_in_own_context(), client._loop).result()


def validate_notice(partition: str, ix: Sequence[int], schema: Mapping[str, Any], expected: ExpectedPut) -> None:
    require(partition == expected.partition and tuple(ix) == expected.indices, "notification identity mismatch")
    require(set(schema) == {FIELD}, "unsupported notification fields")
    field = schema[FIELD]
    require(str(field.get("dtype")) == "torch.uint8", "notification dtype mismatch")
    require(field.get("is_nested") is False and field.get("is_non_tensor") is False, "notification layout mismatch")
    require(all(shape(field.get("shape", ())) == s for s in expected.shapes), "notification shape mismatch")


def with_receipts(
    existing: Mapping[int, Mapping[str, Any]] | None, expected: ExpectedPut
) -> dict[int, dict[str, Any]]:
    # Preserve other metadata; SimpleStorage normally supplies no backend locator.
    result = {} if not existing else {k: dict(v) for k, v in existing.items()}
    for row, ix in enumerate(expected.indices):
        per_row = dict(result.get(ix, {}))
        per_field = dict(per_row.get(FIELD, {}))
        require(MARKER not in per_field, "unexpected existing receipt")
        per_field[MARKER] = expected.receipt(row)
        per_row[FIELD] = per_field
        result[ix] = per_row
    return result


def validate_metadata(metadata: Any, expected: ExpectedPut) -> None:
    n = len(expected.keys)
    require(metadata.size == n and indices(metadata) == expected.indices, "key allocation changed")
    require(tuple(metadata.partition_ids) == (expected.partition,) * n, "partition identity changed")
    require(set(metadata.field_names) == {FIELD}, "incomplete ready fields")
    ready = metadata.production_status
    require(tuple(ready.shape) == (n,) and str(ready.dtype) == "int8", "invalid ready vector")
    require(all(type(v) is int and v == 1 for v in ready.tolist()), "not every original row ready")
    field = metadata.field_schema[FIELD]
    require(str(field.get("dtype")) == "torch.uint8" and field.get("is_non_tensor") is False, "encoded dtype changed")
    if field.get("is_nested") is True:
        ss = field.get("per_sample_shapes")
        require(isinstance(ss, (tuple, list)) and len(ss) == n, "missing row shapes")
        require(tuple(shape(v) for v in ss) == expected.shapes, "encoded row shapes changed")
    else:
        require(field.get("is_nested") is False, "unknown schema layout")
        require(all(shape(field.get("shape", ())) == s for s in expected.shapes), "encoded row shape changed")
    receipts = metadata._custom_backend_meta
    require(len(receipts) == n, "missing metadata commit receipts")
    for row, item in enumerate(receipts):
        require(isinstance(item, dict) and isinstance(item.get(FIELD), dict), "missing row receipt")
        require(item[FIELD].get(MARKER) == expected.receipt(row), "metadata commit receipt mismatch")


async def reconcile_once(client: Any, manager: Any, expected: ExpectedPut) -> None:
    from .storage import _read_simple_storage_bodies

    require(expected.eligible, "readback budget exceeded; original put is not retried")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + RECOVERY_SECONDS
    async with asyncio.timeout_at(deadline):
        require(
            _CONTEXT.get() is expected and expected.client is client and client.storage_manager is manager,
            "writer context changed",
        )
        meta = await client.async_kv_retrieve_meta(list(expected.keys), expected.partition, create=False)
        validate_metadata(meta, expected)
        reverse = await client.async_kv_retrieve_keys(list(expected.indices), expected.partition)
        require(tuple(reverse) == expected.keys, "reverse key identity mismatch")
        values = await _read_simple_storage_bodies(manager, meta)
        require(len(values) == len(expected.rows), "incomplete encoded readback")
        for value, original, ss, nn in zip(values, expected.rows, expected.shapes, expected.lengths, strict=True):
            require(
                str(value.dtype) == "uint8" and shape(value.shape) == ss and int(value.nbytes) == nn,
                "encoded readback layout mismatch",
            )
            require(
                hashlib.sha256(value.tobytes(order="C")).digest()
                == hashlib.sha256(original.tobytes(order="C")).digest(),
                "encoded readback bytes mismatch",
            )
            require(loop.time() < deadline, "encoded verification deadline exceeded")
        again = await client.async_kv_retrieve_meta(list(expected.keys), expected.partition, create=False)
        validate_metadata(again, expected)
        reverse = await client.async_kv_retrieve_keys(list(expected.indices), expected.partition)
        require(tuple(reverse) == expected.keys, "reverse key changed during readback")
        require(
            _CONTEXT.get() is expected and expected.client is client and client.storage_manager is manager,
            "writer context retired",
        )
        require(loop.time() < deadline, "final synchronous verification deadline exceeded")


def install_replay_ack_readback(client: Any, partition: str) -> None:
    require(not getattr(client, "_relax_replay_ack_readback_installed", False), "reconciler already installed")
    manager = client.storage_manager
    native_wait, native_notify = manager._notify_and_wait, manager.notify_data_update

    async def typed_wait(request: Any) -> Any:
        try:
            return await native_wait(request)
        except TimeoutError as error:
            raise ReplayNotifyAckTimeout("Original production-status ACK deadline expired") from error

    async def notify(
        partition_id: str,
        global_indexes: Sequence[int],
        field_schema: Mapping[str, Any],
        custom_backend_meta: Mapping[int, Mapping[str, Any]] | None = None,
        user_custom_meta: Any = None,
    ) -> Any:
        expected = _CONTEXT.get()
        supported = expected is not None and expected.client is client
        receipts = custom_backend_meta
        if supported:
            try:
                validate_notice(partition_id, global_indexes, field_schema, expected)
                receipts = with_receipts(custom_backend_meta, expected)
            except Exception:
                # Do not introduce a failure on a normal, ACK-successful native call.
                supported = False
                receipts = custom_backend_meta
        try:
            return await native_notify(
                partition_id,
                global_indexes,
                field_schema,
                custom_backend_meta=receipts,
                user_custom_meta=user_custom_meta,
            )
        except ReplayNotifyAckTimeout as original_error:
            if not supported:
                raise
            try:
                await reconcile_once(client, manager, expected)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                original_error.add_note("Encoded readback remains unconfirmed: " + type(error).__name__)
                raise original_error
            client._relax_replay_verified_ack_losses += 1
            return None

    manager._notify_and_wait = typed_wait
    manager.notify_data_update = notify
    client._relax_replay_body_partition = partition
    client._relax_replay_verified_ack_losses = 0
    client._relax_replay_ack_readback_installed = True
