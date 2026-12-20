"""Cross-process, same-host ownership lock for Telegram long polling."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import threading


class PollingAlreadyRunning(RuntimeError):
    pass


_registry_lock = threading.Lock()
_held_digests: set[str] = set()


class PollingOwnerLock:
    def __init__(self, handle, digest: str, backend: str):
        self._handle = handle
        self._digest = digest
        self._backend = backend
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        try:
            if self._backend == "windows":
                import msvcrt

                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            with _registry_lock:
                _held_digests.discard(self._digest)
            self._released = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.release()


def acquire_polling_owner(bot_token: str, *, lock_directory: str | os.PathLike | None = None) -> PollingOwnerLock:
    """Acquire exclusive polling ownership without persisting/logging the token."""
    digest = hashlib.sha256(bot_token.encode("utf-8")).hexdigest()
    with _registry_lock:
        if digest in _held_digests:
            raise PollingAlreadyRunning("This process already owns Telegram polling")
        _held_digests.add(digest)

    if lock_directory is not None:
        directory = Path(lock_directory)
    elif os.name == "nt":
        directory = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "AutoShortsAI"
    else:
        directory = Path(tempfile.gettempdir()) / "autoshorts-ai"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handle = (directory / f"telegram-polling-{digest}.lock").open("a+b")
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            if handle.read(1) == b"":
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                handle.close()
                raise PollingAlreadyRunning("Another process already owns Telegram polling") from exc
            backend = "windows"
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                handle.close()
                raise PollingAlreadyRunning("Another process already owns Telegram polling") from exc
            backend = "posix"
        return PollingOwnerLock(handle, digest, backend)
    except BaseException:
        with _registry_lock:
            _held_digests.discard(digest)
        raise
