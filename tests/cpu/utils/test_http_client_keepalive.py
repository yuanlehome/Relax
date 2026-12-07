"""Construction policy only: no network or Ray initialization."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from relax.utils import http_utils as hu


@pytest.fixture
def args(monkeypatch):
    monkeypatch.setattr(hu, "_http_client", None)
    monkeypatch.setattr(hu, "_http_client_keepalive_policy", None)
    monkeypatch.setattr(hu, "_distributed_post_enabled", False)
    return SimpleNamespace(
        rollout_num_gpus=128, rollout_num_gpus_per_engine=8, sglang_server_concurrency=128, use_distributed_post=False
    )


def close():
    if hu._http_client is not None:
        asyncio.run(hu._http_client.aclose())


def test_default_preserves_actual_2048_policy(args):
    try:
        hu.init_http_client(args)
        p = hu._http_client._transport._pool
        assert (p._max_connections, p._max_keepalive_connections, p._keepalive_expiry) == (2048, 2048, 5.0)
        assert all(v is None for v in hu._http_client.timeout.as_dict().values())
        client = hu._http_client
        hu.init_http_client(args)
        assert hu._http_client is client
    finally:
        close()


def test_explicit_zero_is_created_by_public_factory_and_reentrant(args):
    try:
        hu.init_http_client(args, max_keepalive_connections=0)
        client = hu._http_client
        assert client._transport._pool._max_keepalive_connections == 0
        hu.init_http_client(args, max_keepalive_connections=0)
        assert hu._http_client is client and not client.is_closed
    finally:
        close()


@pytest.mark.parametrize("initial,requested", [(None, 0), (0, 1), (1, 0)])
def test_conflict_does_not_close_replace_or_mutate(args, initial, requested):
    try:
        hu.init_http_client(args, max_keepalive_connections=initial)
        client = hu._http_client
        before = client._transport._pool._max_keepalive_connections
        with pytest.raises(RuntimeError, match="before client initialization"):
            hu.init_http_client(args, max_keepalive_connections=requested)
        assert hu._http_client is client and not client.is_closed
        assert client._transport._pool._max_keepalive_connections == before
    finally:
        close()


@pytest.mark.parametrize("invalid", [-1, True, 0.5, "0"])
def test_invalid_explicit_policy_rejected_before_creation(args, invalid):
    with pytest.raises(ValueError):
        hu.init_http_client(args, max_keepalive_connections=invalid)
    assert hu._http_client is None


def test_replaced_global_is_not_adopted(args):
    hu.init_http_client(args, max_keepalive_connections=0)
    first = hu._http_client
    replacement = httpx.AsyncClient()
    hu._http_client = replacement
    try:
        with pytest.raises(RuntimeError):
            hu.init_http_client(args, max_keepalive_connections=0)
        assert hu._http_client is replacement and not replacement.is_closed
    finally:
        asyncio.run(first.aclose())
        asyncio.run(replacement.aclose())


def test_closed_client_not_silently_recreated(args):
    hu.init_http_client(args, max_keepalive_connections=0)
    client = hu._http_client
    close()
    with pytest.raises(RuntimeError):
        hu.init_http_client(args, max_keepalive_connections=0)
    assert hu._http_client is client and client.is_closed
