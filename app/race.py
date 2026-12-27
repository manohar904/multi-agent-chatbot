"""Runs a backup when the main call is slow or fails."""

from collections.abc import Callable
from queue import Empty, Queue
from threading import Thread
from typing import TypeVar

from app.usage import in_this_context

T = TypeVar("T")


def first_answer(main: Callable[[], T], backup: Callable[[], T], wait_seconds: float) -> T:
    """Return the first successful result, or raise the first error if both calls fail.

    The backup starts when the main call fails or has taken `wait_seconds`. A slow main call
    keeps running, because it may still finish first.
    """
    outcomes: Queue[tuple[T | None, Exception | None]] = Queue()

    def start(call: Callable[[], T]) -> None:
        def work() -> None:
            try:
                outcomes.put((call(), None))
            except Exception as exc:  # noqa: BLE001 - passed on to the caller, which re-raises it
                outcomes.put((None, exc))

        Thread(target=in_this_context(work), daemon=True).start()  # daemon: the losing call can't block exit

    errors: list[Exception] = []
    running = 1
    start(main)
    try:
        result, error = outcomes.get(timeout=wait_seconds)
        running -= 1
        if error is None:
            return result
        errors.append(error)
    except Empty:
        pass

    start(backup)
    running += 1
    for _ in range(running):
        result, error = outcomes.get()
        if error is None:
            return result
        errors.append(error)
    raise errors[0]
