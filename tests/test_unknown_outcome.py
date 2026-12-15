"""Steps that may or may not have happened (timeouts, interruptions, OutcomeUnknown) and the
idempotency key that lets a service tell a repeat from a new request."""
import asyncio

import pytest

from rubicon import (
    _LIVE, APPROVE_ALL, NOOP, OutcomeUnknown, PlanFailed, Transaction, acknowledge, arun, checkpoint, compact,
    dead_letters, idempotency_key, recover, run, tool)

PLAN = [{"id": "hold", "tool": "hold"}, {"id": "pay", "tool": "pay", "args": {"how": "$hold"}},
        {"id": "mail", "tool": "mail"}]


def quiet(message):
    pass


def shop(pay, **options):
    """hold (undoable), pay (permanent, the given function), mail (permanent)."""
    reg, world = {}, []
    tool(lambda: world.append("held") or "seat", undo=lambda r: world.append("released"), name="hold", registry=reg)

    async def charge(how):
        world.append("charged")
        await pay()

    tool(charge, name="pay", registry=reg, **options)
    tool(lambda: world.append("mailed"), name="mail", registry=reg)
    return reg, world


async def hang():
    await asyncio.sleep(30)


async def lost():
    raise OutcomeUnknown("connection reset after the request was sent")


@pytest.mark.parametrize("pay,options", [(hang, {"timeout": 0.05}), (lost, {})])
@pytest.mark.parametrize("it_happened", [True, False])
def test_a_permanent_step_in_doubt_keeps_what_it_relies_on_until_a_person_decides(tmp_path, pay, options, it_happened):
    reg, world = shop(pay, **options)
    path = str(tmp_path / "j")
    with pytest.raises(PlanFailed) as e:
        run(PLAN, reg, APPROVE_ALL, quiet, journal=path)
    failed = e.value
    assert world == ["held", "charged"]  # the seat may be paid for: it is not released
    assert (failed.uncertain, failed.kept, failed.undone, failed.not_run) == (["pay"], ["hold"], [], ["mail"])
    (letter,) = dead_letters(path)
    assert (letter["tx"], letter["step"], letter["kind"]) == (failed.tx, "pay", "in_flight_permanent")

    paged = []
    for _ in range(2):
        assert recover(path, reg, quiet, on_dead_letter=paged.append)[0]["kept"] == ["hold"]
    assert len(paged) == 1 and world == ["held", "charged"]
    if it_happened:
        acknowledge(path, failed.tx)
        assert recover(path, reg, quiet) == [] and world == ["held", "charged"]
    else:
        acknowledge(path, failed.tx, "pay")
        assert recover(path, reg, quiet)[0]["undone"] == ["hold"] and world[-1] == "released"
    assert dead_letters(path) == [] and compact(path) == 1


def test_a_permanent_step_that_is_cancelled_midway_is_in_doubt_too():
    reg, world = shop(hang)
    events = []

    async def go():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(arun(PLAN, reg, APPROVE_ALL, quiet, on_event=events.append), 0.2)

    asyncio.run(go())
    assert world == ["held", "charged"]
    assert events[-1]["event"] == "tx_settled" and events[-1]["status"] == "uncertain"


def test_a_clear_failure_after_a_lost_try_is_still_in_doubt():
    tries = []

    async def pay():
        tries.append(1)
        if len(tries) == 1:
            raise OutcomeUnknown("no reply")
        raise ConnectionRefusedError("down")

    reg, world = shop(pay, retries=1)
    with pytest.raises(PlanFailed) as e:
        run(PLAN, reg, APPROVE_ALL, quiet)
    assert e.value.uncertain == ["pay"] and "released" not in world


def test_an_undoable_step_in_doubt_is_reported_and_the_rest_undone(tmp_path):
    reg, world = shop(hang)
    tool(hang, undo=lambda r: world.append("never"), timeout=0.05, name="draft", registry=reg)
    tool(hang, undo=NOOP, timeout=0.05, name="read", registry=reg)

    async def order():
        checkpoint("order 7")
        await hang()

    tool(order, undo=world.append, timeout=0.05, name="order", registry=reg)
    for name, uncertain, after in (("draft", ["x"], ["released"]), ("read", [], ["released"]),
                                   ("order", [], ["order 7", "released"])):
        world.clear()
        path = str(tmp_path / name)
        with pytest.raises(PlanFailed) as e:
            run([{"id": "hold", "tool": "hold"}, {"id": "x", "tool": name, "after": ["hold"]}], reg, log=quiet,
                journal=path)
        assert e.value.uncertain == uncertain and world == ["held", *after]
        assert [(d["step"], d["kind"]) for d in dead_letters(path)] == [(s, "uncertain") for s in uncertain]


def test_an_agent_carries_on_after_a_step_in_doubt_and_a_crash_still_undoes_the_rest(tmp_path):
    path = str(tmp_path / "j")
    reg, world = shop(hang)
    tool(hang, undo=lambda r: world.append("never"), timeout=0.05, name="draft", registry=reg)
    tx = Transaction(reg, APPROVE_ALL, quiet, journal=path)
    tx.call("hold")
    with pytest.raises(asyncio.TimeoutError):
        tx.call("draft")
    assert recover(path, reg, quiet) == []  # still running: the dead letter did not settle it
    acknowledge(path, tx.id)  # and a person settling that letter does not settle the live hold
    _LIVE.discard(tx.id)  # the process dies
    assert recover(path, reg, quiet)[0]["undone"] == ["hold-1"] and world == ["held", "released"]


def test_a_transaction_used_again_after_a_step_in_doubt_gets_its_own_record(tmp_path):
    path = str(tmp_path / "j")
    reg, world = shop(lost)
    tx = Transaction(reg, APPROVE_ALL, quiet, journal=path)
    tx.call("hold")
    tx.call("pay", "seat")
    with pytest.raises(PlanFailed) as e:
        tx.commit()
    first = tx.id
    assert e.value.tx == first and tx.kept == ["hold-1"]
    tx.call("hold")
    tx.rollback()
    assert tx.id != first and world == ["held", "charged", "held", "released"]
    acknowledge(path, first, "pay-2")  # it never happened: the kept hold can still be undone
    assert recover(path, reg, quiet)[0]["undone"] == ["hold-1"]


def test_the_idempotency_key_is_the_same_for_every_try_and_for_recover(tmp_path):
    seen, down = [], [True]

    def create():
        seen.append(idempotency_key())
        if len(seen) < 3:
            raise ConnectionError("blip")
        return "id"

    def delete(result):
        seen.append(idempotency_key())
        if down[0]:
            raise ConnectionError("down")

    reg, path = {}, str(tmp_path / "j")
    tool(create, undo=delete, retries=2, undo_retries=1, name="create", registry=reg)
    tx = Transaction(reg, log=quiet, journal=path)
    tx.call("create")
    tx.rollback()
    down.clear()
    down.append(False)
    recover(path, reg, quiet)
    assert seen == [f"{tx.id}:create-1"] * 3 + [f"{tx.id}:create-1:undo"] * 3
    with pytest.raises(RuntimeError):
        idempotency_key()
