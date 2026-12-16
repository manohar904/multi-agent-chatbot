import time
from threading import Event

import pytest

from app.race import first_answer


def fail(message: str):
    def call() -> str:
        raise RuntimeError(message)

    return call


def test_a_quick_answer_does_not_start_the_backup() -> None:
    started = Event()
    assert first_answer(lambda: "main", lambda: started.set() or "backup", 5) == "main"
    assert not started.is_set()


def test_the_backup_wins_when_the_main_call_is_slow() -> None:
    release = Event()
    start = time.perf_counter()
    assert first_answer(lambda: release.wait(10) and "main", lambda: "backup", 0.05) == "backup"
    assert time.perf_counter() - start < 5
    release.set()


def test_a_slow_main_call_can_still_win() -> None:
    release = Event()

    def backup() -> str:
        release.set()
        raise RuntimeError("backup down")

    assert first_answer(lambda: release.wait(10) and "main", backup, 0.05) == "main"


def test_a_failure_starts_the_backup_at_once() -> None:
    start = time.perf_counter()
    assert first_answer(fail("down"), lambda: "backup", 60) == "backup"
    assert time.perf_counter() - start < 5


def test_the_first_error_is_raised_when_both_fail() -> None:
    with pytest.raises(RuntimeError, match="main"):
        first_answer(fail("main"), fail("backup"), 60)
