"""Failures found by trying to break the runner: each test is one of them."""
import asyncio
import pickle

import pytest

from rubicon import (
    _LIVE, NOOP, BudgetExceeded, FileJournal, PlanFailed, Transaction, dead_letters, recover, tool)
from rubicon_llm import PlanRejected


def quiet(message):
    pass


def crashed_after(result, undo, path):
    """A journaled undoable step returned `result`, then the process died."""
    reg = {}
    tool(lambda: result, undo=undo, name="step", registry=reg)
    tx = Transaction(reg, journal=path, log=quiet)
    tx.call("step")
    _LIVE.discard(tx.id)
    return reg


@pytest.mark.parametrize("bad", [{"retries": -1}, {"undo_retries": -1}, {"retries": 1.5}, {"timeout": -1}])
def test_a_negative_retry_count_is_refused_not_a_step_that_silently_never_runs(bad):
    with pytest.raises(ValueError):
        tool(lambda: 1, undo=NOOP, name="t", registry={}, **bad)


def test_errors_survive_pickling():
    e = pickle.loads(pickle.dumps(PlanFailed("a", ValueError("x"), ["u"], ["p"], ["f"], {"u": 1}, ["q"])))
    assert (e.step, e.undone, e.committed, e.undo_failed, e.results, e.not_run) == (
        "a", ["u"], ["p"], ["f"], {"u": 1}, ["q"]) and isinstance(e.cause, ValueError)
    assert "undone=['u']" in str(e)
    r = pickle.loads(pickle.dumps(PlanRejected("bad plan", "text")))
    assert (str(r), r.text) == ("bad plan", "text")


@pytest.mark.parametrize("result", [{1: "a", "b": {2: ["x"]}}, {(1, 2): "seat"}, {1: object()}])
def test_recovery_hands_the_undo_the_keys_the_step_returned(tmp_path, result):
    got, path = [], str(tmp_path / "j")
    (report,) = recover(path, crashed_after(result, got.append, path), log=quiet)
    if any(type(v) is object for v in result.values()):  # can't be replayed: a person undoes it
        assert got == [] and report["undo_failed"] == ["step-1"]
    else:
        assert got == [result] and report["undone"] == ["step-1"]


def test_a_dead_letter_is_passed_on_again_until_the_callback_succeeds(tmp_path):
    def undo(result):
        raise ValueError("stuck")

    path, calls = str(tmp_path / "j"), []
    reg = {}
    tool(lambda: 1, undo=undo, undo_retries=0, name="step", registry=reg)
    tx = Transaction(reg, journal=path, log=quiet)
    tx.call("step")
    tx.rollback()

    def pager_down(letter):
        calls.append("down")
        raise ConnectionError("pager")

    async def pager(letter):
        await asyncio.sleep(0)
        calls.append(letter["step"])

    for callback in (pager_down, pager_down, pager, pager):
        recover(path, reg, log=quiet, on_dead_letter=callback)
    assert calls == ["down", "down", "step-1"]


def test_a_crash_during_a_read_needs_nobody(tmp_path):
    path = str(tmp_path / "j")
    FileJournal(path).append([{"tx": "t", "event": "started", "step": "s", "tool": "search", "permanent": False}])
    reg = {}
    tool(lambda: 1, undo=NOOP, name="search", registry=reg)
    assert recover(path, reg, log=quiet) == [] and dead_letters(path) == []


def test_a_loop_that_swallows_the_budget_error_does_not_end_as_a_success():
    reg, world = {}, []
    tool(lambda: world.append(1), undo=lambda r: world.pop(), name="step", registry=reg)
    with pytest.raises(BudgetExceeded):
        with Transaction(reg, max_calls=1, log=quiet) as tx:
            for _ in range(3):
                try:
                    tx.call("step")
                except Exception:
                    pass  # what many agent frameworks do with a tool error
    assert world == []
