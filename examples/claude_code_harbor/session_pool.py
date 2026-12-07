# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Node-local Harbor execution slots, independent of logical sample Groups."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import secrets
import stat
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
PHYSICAL_POOL_SCOPE = "claude-code-harbor-physical-v1"


def _process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


def _released(owner: dict[str, Any]) -> bool:
    try:
        return json.loads(Path(owner["resource_path"]).read_text()) == {
            "schema": 1,
            "session_id": owner["session_id"],
            "nonce": owner["resource_nonce"],
            "status": "released",
        }
    except (OSError, ValueError, KeyError):
        return False


class SessionLease:
    def __init__(self, pool: "SessionPool", index: int, fd: int, owner: dict[str, Any]) -> None:
        self.pool = pool
        self.index = index
        self.fd = fd
        self.owner = owner
        self.armed = False

    def arm(self) -> dict[str, str]:
        """Require the existing Environment to prove physical release."""
        with self.pool._locked_state() as state:
            owner = state["slots"].get(str(self.index))
            if owner is None or owner["token"] != self.owner["token"]:
                raise RuntimeError("Harbor Session slot ownership changed")
            owner["armed"] = True
        self.armed = True
        return {
            "RELAX_REQUIRE_RESOURCE_RELEASE": "1",
            "RELAX_RESOURCE_RELEASE_PATH": self.owner["resource_path"],
            "RELAX_RESOURCE_RELEASE_NONCE": self.owner["resource_nonce"],
        }

    def release(self) -> None:
        if self.fd < 0:
            return
        try:
            with self.pool._locked_state() as state:
                owner = state["slots"].get(str(self.index))
                if owner is None or owner["token"] != self.owner["token"]:
                    raise RuntimeError("Harbor Session slot ownership changed")
                if not owner["armed"] or _released(owner):
                    del state["slots"][str(self.index)]
                else:
                    # An exited agent or expired timeout is not container-release proof.
                    # Keep this debit after unlocking; later claims also check the receipt.
                    logger.warning(
                        "Harbor Session slot quarantined: session_id=%s slot=%s resource_path=%s",
                        owner["session_id"],
                        self.index,
                        owner["resource_path"],
                    )
        except (OSError, ValueError, RuntimeError):
            # Cleanup failure must not invalidate an already published agent result.
            logger.warning("Harbor Session slot cleanup remains unconfirmed", exc_info=True)
        finally:
            os.close(self.fd)
            self.fd = -1


class SessionPool:
    """FIFO physical execution admission shared by all agent processes on a
    node.

    Stable flock files hold live slots. A persistent identity-bound debit
    fences owner death until the existing Harbor cgroup/supervisor receipt
    proves release. Train and Eval use the same pool; logical Group assembly
    remains in Relax.
    """

    def __init__(
        self,
        cache_root: Path,
        scope: str,
        capacity: int,
        *,
        budget_sha256: str | None = None,
        legacy_debits: int = 0,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Harbor Session capacity must be a positive integer")
        if not scope or len(scope) > 512:
            raise ValueError("Harbor Session pool needs a bounded, nonempty run scope")
        if budget_sha256 is not None:
            if (
                scope != PHYSICAL_POOL_SCOPE
                or capacity != 56
                or len(budget_sha256) != 64
                or any(value not in "0123456789abcdef" for value in budget_sha256)
                or type(legacy_debits) is not int
                or legacy_debits < 0
            ):
                raise ValueError("Invalid Harbor physical budget binding")
        elif legacy_debits != 0:
            raise ValueError("Legacy debits require a pinned physical budget")
        self.physical_budget = (
            {"sha256": budget_sha256, "legacy_debits": legacy_debits} if budget_sha256 is not None else None
        )
        self.legacy_debits = legacy_debits
        self.scope = scope
        self.capacity = capacity
        self.boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.directory = cache_root.resolve() / "session-pools" / hashlib.sha256(scope.encode()).hexdigest()[:32]
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError("Harbor Session pool directory must be private to its owner")
        with self._locked_state():
            pass

    @classmethod
    def from_environment(cls) -> "SessionPool | None":
        raw = os.environ.get("HARBOR_SESSION_CAPACITY_PER_NODE", "0")
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError("HARBOR_SESSION_CAPACITY_PER_NODE must be a nonnegative integer")
        capacity = int(raw)
        if capacity == 0:
            return None
        cache_root = Path(os.environ["HARBOR_SIF_CACHE_ROOT"]).resolve()
        scope = os.environ["HARBOR_SESSION_POOL_SCOPE"]
        if scope != PHYSICAL_POOL_SCOPE:
            raise ValueError("Harbor production admission requires the stable physical pool scope")
        path = Path(os.environ["HARBOR_SESSION_LEGACY_BUDGET_PATH"])
        expected_sha256 = os.environ["HARBOR_SESSION_LEGACY_BUDGET_SHA256"]
        if not path.is_absolute() or not path.resolve().is_relative_to(cache_root):
            raise ValueError("Harbor physical budget must be inside the node-local cache")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise RuntimeError("Harbor physical budget must be a private regular owner file")
            with os.fdopen(fd, "rb", closefd=False) as source:
                raw = source.read(65537)
        finally:
            os.close(fd)
        if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Harbor physical budget bytes differ from the launch pin")
        budget = json.loads(raw)
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        if (
            budget.get("schema") != "harbor-physical-budget-v1"
            or budget.get("physical_scope") != PHYSICAL_POOL_SCOPE
            or budget.get("capacity_per_node") != capacity
            or budget.get("legacy_admission_fenced") is not True
            or any(
                not isinstance(budget.get(key), str)
                or len(budget[key]) != 64
                or any(value not in "0123456789abcdef" for value in budget[key])
                for key in ("legacy_admission_fence_sha256", "legacy_snapshot_sha256")
            )
        ):
            raise ValueError("Harbor physical budget schema or legacy fence is invalid")
        node = budget["nodes"][boot_id]
        return cls(cache_root, scope, capacity, budget_sha256=expected_sha256, legacy_debits=node["legacy_debits"])

    @contextmanager
    def _locked_state(self) -> Iterator[dict[str, Any]]:
        fd = os.open(self.directory / "pool.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            path = self.directory / "state.json"
            if path.is_symlink():
                raise RuntimeError("Harbor Session pool state cannot be a symlink")
            if path.exists():
                state = json.loads(path.read_text())
            else:
                state = {
                    "schema": 1,
                    "scope": self.scope,
                    "boot_id": self.boot_id,
                    "capacity": self.capacity,
                    "next_ticket": 0,
                    "pending": {},
                    "slots": {},
                }
                if self.physical_budget is not None:
                    state["physical_budget"] = self.physical_budget
            if (
                state.get("schema") != 1
                or state.get("scope") != self.scope
                or state.get("boot_id") != self.boot_id
                or state.get("capacity") != self.capacity
                or state.get("physical_budget") != self.physical_budget
            ):
                raise RuntimeError("Harbor Session pool scope, boot or capacity differs")
            before = json.dumps(state, sort_keys=True)
            yield state
            encoded = json.dumps(state, sort_keys=True)
            if not path.exists() or encoded != before:
                temporary = self.directory / f".state-{os.getpid()}-{secrets.token_hex(8)}"
                try:
                    with temporary.open("x") as output:
                        temporary.chmod(0o600)
                        output.write(encoded + "\n")
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        finally:
            os.close(fd)

    def _enqueue(self, session_id: str, session_dir: Path) -> tuple[str, dict[str, Any]]:
        token = secrets.token_hex(24)
        if os.environ.get("RELAX_REQUIRE_RESOURCE_RELEASE") == "1":
            resource_path = Path(os.environ["RELAX_RESOURCE_RELEASE_PATH"]).resolve()
            resource_nonce = os.environ["RELAX_RESOURCE_RELEASE_NONCE"]
        else:
            resource_path = session_dir.resolve() / f"harbor-pool-resource-{token}.json"
            resource_nonce = secrets.token_hex(24)
        owner = {
            "session_id": session_id,
            "token": token,
            "pid": os.getpid(),
            "starttime": _process_identity(os.getpid()),
            "resource_path": str(resource_path),
            "resource_nonce": resource_nonce,
            "armed": False,
        }
        with self._locked_state() as state:
            owners = (*state["pending"].values(), *state["slots"].values())
            if any(item["session_id"] == session_id for item in owners):
                raise RuntimeError("Harbor Session already has a pending or active slot")
            ticket = str(state["next_ticket"])
            state["next_ticket"] += 1
            state["pending"][ticket] = owner
        return ticket, owner

    def _try_grant(self, ticket: str, owner: dict[str, Any]) -> SessionLease | None:
        lease = None
        try:
            with self._locked_state() as state:
                while state["pending"]:
                    first = min(state["pending"], key=int)
                    waiting = state["pending"][first]
                    if _process_identity(waiting["pid"]) != waiting["starttime"]:
                        del state["pending"][first]
                        continue
                    if first != ticket:
                        return None
                    break
                if ticket not in state["pending"]:
                    raise RuntimeError("Harbor Session queue ownership was lost")
                if state["pending"][ticket]["token"] != owner["token"]:
                    raise RuntimeError("Harbor Session queue identity changed")
                # Foreign unknown leases remain debited; only this pool's receipts can refund its own slots.
                for index in range(max(0, self.capacity - self.legacy_debits)):
                    fd = os.open(self.directory / f"slot-{index}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        os.close(fd)
                        continue
                    old = state["slots"].get(str(index))
                    if old is not None and old["armed"] and not _released(old):
                        os.close(fd)
                        continue
                    state["slots"][str(index)] = owner
                    del state["pending"][ticket]
                    lease = SessionLease(self, index, fd, owner)
                    break
            return lease
        except BaseException:
            if lease is not None:
                os.close(lease.fd)
                lease.fd = -1
            raise

    def _cancel_waiter(self, ticket: str, owner: dict[str, Any]) -> None:
        with self._locked_state() as state:
            current = state["pending"].get(ticket)
            if current is not None and current["token"] == owner["token"]:
                del state["pending"][ticket]

    @asynccontextmanager
    async def acquire(self, session_id: str, session_dir: Path, stop: asyncio.Event) -> AsyncIterator[SessionLease]:
        ticket, owner = self._enqueue(session_id, session_dir)
        lease = None
        try:
            while lease is None:
                if stop.is_set():
                    raise asyncio.CancelledError
                lease = self._try_grant(ticket, owner)
                if lease is None:
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=0.25)
                    except TimeoutError:
                        pass
            logger.info("Harbor Session slot acquired: session_id=%s slot=%s", session_id, lease.index)
            yield lease
        finally:
            if lease is not None:
                lease.release()
            else:
                self._cancel_waiter(ticket, owner)
