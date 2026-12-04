"""Run pure, CPU-bound NumPy work in helper Python processes.

The helpers are started with ``python -m tennis_engine.process_pool``. Unlike
``multiprocessing`` they never import the caller's main module, so scripts
that call the engine need no ``if __name__ == "__main__"`` guard. Any failure
to start or talk to a helper falls back to running the work in-process, which
gives the same result.
"""

import atexit
import importlib
import logging
import os
import pickle
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from queue import Empty, SimpleQueue
from typing import Any

logger = logging.getLogger(__name__)

_lock = threading.Lock()
# One map at a time: each helper serves one request stream.
_map_lock = threading.Lock()
_helpers: list["_Helper"] = []
_disabled = False


class _Helper:
    def __init__(self, preload: Sequence[str]) -> None:
        # Resolve modules exactly as this process does.
        path = [os.path.abspath(entry or os.curdir) for entry in sys.path]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
        self.process = subprocess.Popen(
            [sys.executable, "-m", "tennis_engine.process_pool", *preload],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
        )

    def call(self, function: Callable, argument: Any) -> Any:
        pickle.dump((function.__module__, function.__qualname__, argument), self.process.stdin,
                    protocol=pickle.HIGHEST_PROTOCOL)
        self.process.stdin.flush()
        ok, value = pickle.load(self.process.stdout)
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self) -> None:
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


def start(count: int, preload: Sequence[str] = ()) -> None:
    """Start helpers ahead of use so their imports overlap other work."""
    global _disabled
    with _lock:
        # A frozen app's executable is the app itself, not a Python interpreter.
        if getattr(sys, "frozen", False):
            _disabled = True
        if _disabled:
            return
        try:
            while len(_helpers) < count:
                _helpers.append(_Helper(preload))
        except OSError as error:
            logger.info("process helpers unavailable: %s", error)
            _disabled = True


def map_ordered(function: Callable, arguments: Iterable[Any]) -> list[Any]:
    """Apply a module-level function to each argument, in order.

    Each call runs in a started helper when one is free. A call whose helper
    fails runs in this process instead.
    """
    items = list(arguments)
    with _map_lock:
        return _map_ordered(function, items)


def _map_ordered(function: Callable, items: list[Any]) -> list[Any]:
    with _lock:
        helpers = [] if _disabled else list(_helpers)
    if len(items) < 2 or not helpers:
        return [function(item) for item in items]
    results: list[Any] = [None] * len(items)
    local: list[int] = []
    queue: SimpleQueue[int] = SimpleQueue()
    for index in range(len(items)):
        queue.put(index)

    def drain(helper: _Helper) -> None:
        while True:
            try:
                index = queue.get_nowait()
            except Empty:
                return
            try:
                results[index] = helper.call(function, items[index])
            except Exception as error:  # noqa: BLE001 - the helper is unusable; finish locally
                logger.info("process helper failed: %s", error)
                local.append(index)
                _retire(helper)
                return

    threads = [threading.Thread(target=drain, args=(helper,), daemon=True) for helper in helpers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    while True:
        try:
            local.append(queue.get_nowait())
        except Empty:
            break
    for index in local:
        results[index] = function(items[index])
    return results


def _retire(helper: _Helper) -> None:
    with _lock:
        if helper in _helpers:
            _helpers.remove(helper)
    helper.close()


@atexit.register
def shutdown() -> None:
    with _lock:
        helpers = list(_helpers)
        _helpers.clear()
    for helper in helpers:
        helper.close()


def _serve() -> None:
    requests = sys.stdin.buffer
    responses = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    # Library output must not corrupt the response stream.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    for module in sys.argv[1:]:
        importlib.import_module(module)
    while True:
        try:
            module, name, argument = pickle.load(requests)
        except EOFError:
            return
        try:
            target: Any = importlib.import_module(module)
            for part in name.split("."):
                target = getattr(target, part)
            reply = True, target(argument)
        except Exception as error:  # noqa: BLE001 - reported to the caller, which reruns locally
            reply = False, f"{type(error).__name__}: {error}"
        pickle.dump(reply, responses, protocol=pickle.HIGHEST_PROTOCOL)
        responses.flush()


if __name__ == "__main__":
    _serve()
