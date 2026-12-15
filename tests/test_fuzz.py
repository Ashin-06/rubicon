"""Randomised invariant tests.

Example tests only cover situations someone thought of. These generate thousands of random
plans with random failures, declined confirmations, undo outages, parallel runs, crashes at every
possible point (including in the middle of a recovery) and restarts, and after each one check the
rules that must always hold.

    pytest tests/test_fuzz.py                        # quick, as in CI
    RUBICON_FUZZ=20000 pytest tests/test_fuzz.py     # deep
    RUBICON_FUZZ_SEED=1234 pytest tests/test_fuzz.py # replay a reported failure
"""
import asyncio
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rubicon import (  # noqa: E402
    _LIVE, checkpoint, OutcomeUnknown, PlanFailed, Transaction, acknowledge, arun, compact, dead_letters, recover, run, tool)

COUNT = int(os.environ.get("RUBICON_FUZZ", "400"))
SEED = int(os.environ.get("RUBICON_FUZZ_SEED", "0"))
UNDOABLE = ["u0", "u1", "u2", "ua", "uc"]  # ua is async; uc checkpoints, then may still fail
PERMANENT = ["p0", "p1", "pa"]  # pa is async


class Died(BaseException):
    """The process dies at this point."""


class Boom(Exception):
    """An ordinary failure."""


class Unsure(Boom, OutcomeUnknown):
    """The tool can't tell whether its action happened."""


class World:
    """What the tools act on, with injected failures and a record of every effect."""

    def __init__(self):
        self.items = set()  # undoable effects currently in place
        self.ever = set()  # every undoable effect that ever happened
        self.timeline = []  # ("u" | "p", key) in the order effects happened
        self.violations = []
        self.dead = False
        self.fail_tool, self.fail_check, self.fail_undo = set(), set(), set()
        self.unsure = {}  # key -> whether the effect really happened before the tool lost track of it
        self.kept = set()  # left in place by a stage in doubt: a person decides, not a later stage
        self.maintenance = False  # True while "another process" runs recover/compact/acknowledge
        self.owed = set()  # keys whose in-process undo was attempted and failed
        self.finals = set()  # effects made final: in place when a commit returned or a permanent step happened
        self.interleave = None  # run once from inside another process's undo: the live worker acts

    def make_final(self):
        # an unsure undoable step is never final: a person checks it and cleans it up
        self.finals |= self.items - self.owed - self.unsure.keys() - self.kept

    def registry(self):
        reg = {}

        def apply_u(key):
            if self.dead:
                raise Died()
            if key in self.fail_tool:
                raise Boom(f"{key} failed")
            if key in self.ever:
                self.violations.append(f"{key} ran twice")
            if self.unsure.get(key, True):
                self.items.add(key)
                self.ever.add(key)
                self.timeline.append(("u", key))
            if key in self.unsure:
                raise Unsure(key)
            return {"key": key}

        def apply_checkpointed(key):
            """Has its effect, records a checkpoint, then may still fail: the effect must be undone."""
            if self.dead:
                raise Died()
            if key in self.ever:
                self.violations.append(f"{key} ran twice")
            self.items.add(key)
            self.ever.add(key)
            self.timeline.append(("u", key))
            checkpoint({"key": key})
            if key in self.fail_tool:
                raise Boom(f"{key} failed after its checkpoint")
            return {"key": key}

        def undo(result):
            if self.dead:
                raise Died()
            key = result["key"]
            if self.maintenance and key not in self.owed:
                self.violations.append(f"another process undid {key} while its transaction was running")
            if self.maintenance and self.interleave:  # the live worker moves on mid-recovery
                act, self.interleave = self.interleave, None
                act()
            if key in self.fail_undo:
                if not self.maintenance:
                    self.owed.add(key)
                raise Boom(f"undo of {key} failed")
            if key not in self.ever:
                self.violations.append(f"undo of {key}, which never happened")
            self.items.discard(key)  # idempotent, as compensations must be

        def apply_p(key):
            if self.dead:
                raise Died()
            if key in self.fail_tool:
                raise Boom(f"{key} failed")
            if any(k == key for kind, k in self.timeline if kind == "p"):
                self.violations.append(f"permanent {key} ran twice")
            if self.unsure.get(key, True):
                self.timeline.append(("p", key))
                self.make_final()  # what is in place now is relied on by a permanent step
            if key in self.unsure:
                raise Unsure(key)
            return "ok"

        def check(key):
            if key in self.fail_check:
                raise Boom(f"check {key} failed")

        async def apply_u_async(key):
            await asyncio.sleep(0)
            return apply_u(key)

        async def apply_p_async(key):
            await asyncio.sleep(0)
            return apply_p(key)

        for name in ("u0", "u1", "u2"):
            tool(lambda key: apply_u(key), name=name, undo=undo, undo_retries=0, registry=reg)
        tool(apply_u_async, name="ua", undo=undo, undo_retries=0, registry=reg)
        tool(apply_checkpointed, name="uc", undo=undo, undo_retries=0, registry=reg)
        for name in ("p0", "p1"):
            tool(lambda key: apply_p(key), name=name, check=check, registry=reg)
        tool(apply_p_async, name="pa", check=check, registry=reg)
        return reg

    def permanent_keys(self):
        return [k for kind, k in self.timeline if kind == "p"]

    def last_permanent(self):
        return max((i for i, (kind, _) in enumerate(self.timeline) if kind == "p"), default=-1)


class CrashJournal:
    """A journal whose process dies after a chosen number of writes. Rows live in memory, or in
    a real journal when `backing` is set to a factory for one (see tests/test_postgres.py)."""

    backing = None

    def __init__(self, world, writes_until_crash, die_in_permanent=0.0):
        self.world, self.rows, self.left = world, [], writes_until_crash
        self.store = self.backing() if self.backing else None
        self.die_in_permanent = die_in_permanent  # chance to die right after a permanent step starts
        self.rng = random.Random(writes_until_crash)

    def append(self, records):
        if self.world.dead:
            raise Died()
        if self.left == 0:
            self.world.dead = True
            raise Died()
        self.left -= 1
        if self.store:
            self.store.append(records)
        else:
            self.rows.extend(dict(r) for r in records)
        if (any(r.get("event") == "started" and r.get("permanent") for r in records)
                and self.rng.random() < self.die_in_permanent):
            self.left = 0  # the next write (the step's outcome) never happens

    def records(self):
        return self.store.records() if self.store else list(self.rows)

    def drop(self, tx_ids):
        if self.store:
            self.store.drop(tx_ids)
        else:
            self.rows = [r for r in self.rows if r.get("tx") not in set(tx_ids)]

    def restart(self, writes_until_crash=-1):
        """A new process starts: the world is reachable again, nothing in memory is live."""
        self.world.dead = False
        self.left = writes_until_crash
        for row in self.records():
            _LIVE.discard(row.get("tx"))


def make_plan(rng):
    steps = []
    for i in range(rng.randint(1, 6)):
        after = [s["id"] for s in steps if rng.random() < 0.25]
        steps.append({"id": f"s{i}", "tool": rng.choice(UNDOABLE + PERMANENT), "args": {"key": f"s{i}"},
                      "after": after})
    rng.shuffle(steps)  # plan order must not matter for safety
    return steps


def depends_on_permanent(plan):
    """Steps that (transitively) depend on a permanent step: the only undoable steps allowed to
    run after a permanent one."""
    by_id = {s["id"]: s for s in plan}
    memo = {}

    def walk(sid):
        if sid not in memo:
            memo[sid] = False
            memo[sid] = any(by_id[d]["tool"] in PERMANENT or walk(d) for d in by_id[sid]["after"])
        return memo[sid]
    return {sid for sid in by_id if walk(sid)}


def inject(rng, world, plan):
    for s in plan:
        if rng.random() < 0.1:
            world.fail_tool.add(s["id"])
        if s["tool"] in PERMANENT and rng.random() < 0.1:
            world.fail_check.add(s["id"])
        if s["tool"] in UNDOABLE and rng.random() < 0.15:
            world.fail_undo.add(s["id"])


def execute(rng, plan, reg, **kwargs):
    decline = rng.random() < 0.15
    kwargs.update(registry=reg, confirm=lambda steps: not decline, log=lambda m: None,
                  parallel=rng.random() < 0.3)
    if rng.random() < 0.5:
        return run(plan, **kwargs)
    return asyncio.run(arun(plan, **kwargs))


def check_order(world, plan, problems):
    allowed = depends_on_permanent(plan)
    first_p = next((i for i, (kind, _) in enumerate(world.timeline) if kind == "p"), None)
    if first_p is not None:
        for kind, key in world.timeline[first_p:]:
            if kind == "u" and key not in allowed:
                problems.append(f"undoable {key} ran after a permanent step it doesn't depend on")


def scenario_in_process(rng):
    world = World()
    reg = world.registry()
    plan = make_plan(rng)
    inject(rng, world, plan)
    problems = []
    try:
        results = execute(rng, plan, reg)
    except PlanFailed as e:
        last_p = world.last_permanent()
        if e.committed != world.permanent_keys():
            problems.append(f"committed {e.committed} but permanent effects were {world.permanent_keys()}")
        after = {k for i, (kind, k) in enumerate(world.timeline) if kind == "u" and i > last_p}
        before = {k for i, (kind, k) in enumerate(world.timeline) if kind == "u" and i < last_p}
        if set(e.undone) | set(e.undo_failed) != after:
            problems.append(f"undone {e.undone} + undo_failed {e.undo_failed} != steps after last commit {after}")
        for key in before:
            if key not in world.items:
                problems.append(f"{key} was undone although a committed permanent step relied on it")
        for key in after:
            if (key in world.items) != (key in e.undo_failed):
                problems.append(f"{key}: in place={key in world.items}, undo_failed={key in e.undo_failed}")
        perms = {s["id"] for s in plan if s["tool"] in PERMANENT}
        if set(e.not_run) != perms - set(e.committed):
            problems.append(f"not_run {e.not_run} != {perms - set(e.committed)}")
    else:
        if set(results) != {s["id"] for s in plan}:
            problems.append("a successful run did not return every step")
        if world.items != {s["id"] for s in plan if s["tool"] in UNDOABLE}:
            problems.append("a successful run did not leave every undoable effect in place")
        if sorted(world.permanent_keys()) != sorted(s["id"] for s in plan if s["tool"] in PERMANENT):
            problems.append("a successful run did not apply every permanent step once")
    check_order(world, plan, problems)
    return problems + world.violations


def operator(journal, world, key_of=lambda step: step):
    """A person resolves every dead letter correctly, using what really happened.
    key_of maps a step label to what the step acted on (in plans they are the same)."""
    for letter in dead_letters(journal):
        tx, step, kind = letter["tx"], letter["step"], letter["kind"]
        key = key_of(step)
        if kind == "in_flight_permanent":
            if key in world.permanent_keys():
                acknowledge(journal, tx, note="it went through; keep everything")
            else:
                acknowledge(journal, tx, step, note="it never happened; undo the rest")
        elif kind == "undo_failed" and key in world.fail_undo:
            continue  # the outage is still on: leave it for recover() to retry once it ends
        else:  # uncertain, or an undo that keeps failing: undo by hand if it is in place
            world.items.discard(key)
            acknowledge(journal, tx, step, note="handled by hand")


def scenario_crash(rng):
    world = World()
    reg = world.registry()
    plan = make_plan(rng)
    inject(rng, world, plan)
    world.unsure = {s["id"]: rng.random() < 0.5 for s in plan if s["tool"] != "uc" and rng.random() < 0.08}
    journal = CrashJournal(world, writes_until_crash=rng.randint(0, 30), die_in_permanent=0.3)
    completed = False
    try:
        execute(rng, plan, reg, journal=journal)
        completed = True  # returned to the caller: everything it did is final
    except (PlanFailed, Died):
        pass
    check_order_problems = []
    check_order(world, plan, check_order_problems)
    last_p = len(world.timeline) if completed else world.last_permanent()
    keep = {k for i, (kind, k) in enumerate(world.timeline) if kind == "u" and i < last_p} - world.unsure.keys()

    # restart; recovery itself may die partway, and undos may keep failing for a while
    journal.restart(writes_until_crash=rng.randint(0, 12) if rng.random() < 0.4 else -1)
    for attempt in range(8):
        if attempt == 3:
            world.fail_undo.clear()  # the outage ends
        try:  # the process may die during recovery or while the operator works: just restart
            recover(journal, registry=reg, log=lambda m: None)
            operator(journal, world)
            if not dead_letters(journal) and not recover(journal, registry=reg, log=lambda m: None):
                break
        except Died:
            journal.restart()

    problems = check_order_problems + world.violations
    for key in keep:
        if key not in world.items:
            problems.append(f"{key} was undone although a permanent step that happened relied on it")
    for i, (kind, key) in enumerate(world.timeline):
        if kind == "u" and i > last_p and key in world.items:
            problems.append(f"{key} ran after the last permanent step and was never cleaned up")
    if dead_letters(journal):
        problems.append(f"dead letters left: {dead_letters(journal)}")
    leftover = recover(journal, registry=reg, log=lambda m: None)
    if leftover:
        problems.append(f"recover() still has work: {leftover}")
    compact(journal)
    if journal.rows:
        problems.append(f"compact() left {len(journal.rows)} records")
    return problems


def recover_until_clean(rng, journal, world, reg, key_of=lambda step: step):
    """Restart, recover (which may itself die), let an operator resolve dead letters, and retry
    failed undos once the outage ends."""
    journal.restart(writes_until_crash=rng.randint(0, 12) if rng.random() < 0.4 else -1)
    for attempt in range(8):
        if attempt == 3:
            world.fail_undo.clear()
        try:
            recover(journal, registry=reg, log=lambda m: None)
            operator(journal, world, key_of)
            if not dead_letters(journal) and not recover(journal, registry=reg, log=lambda m: None):
                return
        except Died:
            journal.restart()


def final_state_problems(world, journal, reg):
    """Final effects (in place when a commit returned or a permanent step happened) must stay;
    every other effect must be cleaned up; nothing may be left open."""
    problems = list(world.violations)
    for kind, key in world.timeline:
        if kind != "u":
            continue
        if key in world.finals and key not in world.items:
            problems.append(f"{key} was undone although it was final")
        if key not in world.finals and key in world.items:
            problems.append(f"{key} was never cleaned up")
    if dead_letters(journal):
        problems.append(f"dead letters left: {dead_letters(journal)}")
    leftover = recover(journal, registry=reg, log=lambda m: None)
    if leftover:
        problems.append(f"recover() still has work: {leftover}")
    compact(journal)
    if journal.rows:
        problems.append(f"compact() left {len(journal.rows)} records")
    return problems


def scenario_transaction(rng):
    """An agent loop through Transaction: calls, staged commits, agent crashes, process deaths."""
    world = World()
    reg = world.registry()
    harsh = rng.random() < 0.4  # many declines, undo outages and deaths inside permanent steps
    journal = CrashJournal(world, writes_until_crash=rng.randint(0, 40),
                           die_in_permanent=0.6 if harsh else 0.2)
    completed, labels = False, {}
    tx = Transaction(registry=reg, journal=journal, log=lambda m: None,
                     confirm=lambda steps: rng.random() > (0.5 if harsh else 0.15))
    try:
        with tx:
            for i in range(rng.randint(1, 8)):
                key, name = f"t{i}", rng.choice(UNDOABLE + PERMANENT)
                labels[f"{name}-{i + 1}"] = key  # Transaction labels calls "<tool>-<n>"
                if rng.random() < 0.1:
                    world.fail_tool.add(key)
                elif name != "uc" and rng.random() < 0.1:
                    world.unsure[key] = rng.random() < 0.5
                if rng.random() < 0.1:
                    world.fail_check.add(key)
                if rng.random() < (0.4 if harsh else 0.15):
                    world.fail_undo.add(key)
                try:
                    tx.call(name, key)
                except Boom:
                    pass  # the agent sees the tool error and carries on
                if rng.random() < 0.2:
                    try:
                        tx.commit()
                        world.make_final()
                    except PlanFailed:  # declined or failed: rolled back, and the agent carries on
                        world.kept |= {labels[step] for step in tx.kept}
                if rng.random() < 0.08:
                    raise Boom("the agent crashed")
        completed = True
    except (PlanFailed, Boom, Died):
        pass
    if completed:
        world.make_final()
    recover_until_clean(rng, journal, world, reg, key_of=labels.get)
    return final_state_problems(world, journal, reg)


class OtherProcess:
    """The same journal seen from another worker process: this process looks alive to it (its
    pid is swapped for a live one) and nothing here is in its in-memory live set."""

    def __init__(self, journal, world):
        self.journal, self.world = journal, world

    def append(self, records):
        self.journal.append(records)

    def records(self):
        alive = os.getppid() if hasattr(os, "getppid") else 1
        return [{**r, "pid": alive} if "pid" in r else r for r in self.journal.records()]

    def drop(self, tx_ids):
        self.journal.drop(tx_ids)

    def maintain(self, rng, reg, key_of, live_step=None):
        """live_step, if given, is a step the live worker takes while this process is in the
        middle of an undo, as a real concurrent worker could."""
        hidden = set(_LIVE)
        _LIVE.clear()
        self.world.maintenance = True

        def live():
            other_view = set(_LIVE)
            _LIVE.clear()
            _LIVE.update(hidden)
            self.world.maintenance = False
            try:
                live_step()
            finally:
                hidden.clear()
                hidden.update(_LIVE)
                _LIVE.clear()
                _LIVE.update(other_view)
                self.world.maintenance = True

        self.world.interleave = live if live_step else None
        try:
            if rng.random() < 0.6:
                recover(self, registry=reg, log=lambda m: None)
            if rng.random() < 0.4:
                compact(self)
            for letter in dead_letters(self):
                if letter["kind"] != "undo_failed":
                    self.world.violations.append(f"another process treated a running transaction as "
                                                 f"crashed: {letter}")
                elif rng.random() < 0.5:  # a person fixes a failed undo by hand
                    self.world.items.discard(key_of(letter["step"]))
                    self.world.owed.discard(key_of(letter["step"]))
                    acknowledge(self, letter["tx"], letter["step"], note="handled by hand")
        finally:
            self.world.interleave = None
            self.world.maintenance = False
            _LIVE.update(hidden)


def scenario_maintenance(rng):
    """Like scenario_transaction, with another worker running recover(), compact() and
    acknowledge() on the same journal while the transaction is still running."""
    world = World()
    reg = world.registry()
    harsh = rng.random() < 0.4
    journal = CrashJournal(world, writes_until_crash=rng.randint(0, 60) if rng.random() < 0.5 else -1,
                           die_in_permanent=0.6 if harsh else 0.2)
    other = OtherProcess(journal, world)
    completed, labels, calls = False, {}, [0]
    tx = Transaction(registry=reg, journal=journal, log=lambda m: None,
                     confirm=lambda steps: rng.random() > (0.5 if harsh else 0.15))

    def call(name, key):
        calls[0] += 1
        labels[f"{name}-{calls[0]}"] = key  # Transaction labels calls "<tool>-<n>"
        tx.call(name, key)

    try:
        with tx:
            for i in range(rng.randint(1, 8)):
                key, name = f"t{i}", rng.choice(UNDOABLE + PERMANENT)
                if rng.random() < 0.1:
                    world.fail_tool.add(key)
                if rng.random() < (0.4 if harsh else 0.15):
                    world.fail_undo.add(key)
                try:
                    call(name, key)
                except Boom:
                    pass
                next_step = lambda i=i: call(rng.choice(["u0", "u1", "u2"]), f"t{i}x")
                if rng.random() < 0.25:
                    try:
                        tx.commit()
                        world.make_final()
                    except PlanFailed:
                        pass  # declined or failed: rolled back, and the agent carries on
                if rng.random() < 0.6:
                    other.maintain(rng, reg, labels.get, live_step=next_step if rng.random() < 0.5 else None)
                if rng.random() < 0.05:
                    raise Boom("the agent crashed")
        completed = True
    except (PlanFailed, Boom, Died):
        pass
    if completed:
        world.make_final()
    recover_until_clean(rng, journal, world, reg, key_of=labels.get)
    return final_state_problems(world, journal, reg)


def scenario_mid_recovery(rng):
    """A stage rolls back owing undos; another worker's recover() retries them, and while it is in
    the middle of an undo the live worker starts its next stage. Then the worker carries on,
    commits, rolls back or dies."""
    world = World()
    reg = world.registry()
    journal = CrashJournal(world, writes_until_crash=-1)
    other = OtherProcess(journal, world)
    labels, calls = {}, [0]
    tx = Transaction(registry=reg, journal=journal, log=lambda m: None, confirm=lambda steps: True)

    def call(name, key):
        calls[0] += 1
        labels[f"{name}-{calls[0]}"] = key
        tx.call(name, key)

    for i in range(rng.randint(1, 4)):  # stage 1: undoable steps, some whose undo will fail
        key = f"a{i}"
        if rng.random() < 0.6:
            world.fail_undo.add(key)
        call(rng.choice(["u0", "u1", "u2"]), key)
    tx.rollback()  # returns what it undid and what failed; it does not raise for a failed undo
    if rng.random() < 0.6:
        world.fail_undo.clear()  # the outage ends before the other worker retries
    stage2 = [f"b{i}" for i in range(rng.randint(1, 3))]
    first, rest = stage2[0], stage2[1:]
    other.maintain(rng, reg, labels.get, live_step=lambda: call(rng.choice(["u0", "u1", "u2"]), first))
    if rng.random() < 0.3:
        journal.left = rng.randint(0, 4)  # the process may also die at a journal write from here on
    try:
        for key in rest:
            call(rng.choice(UNDOABLE + PERMANENT), key)
        end = rng.random()
        if end < 0.4:
            _LIVE.discard(tx.id)  # the worker dies here
        elif end < 0.7:
            tx.commit()
            world.make_final()
        else:
            tx.rollback()
    except (PlanFailed, Boom, Died):
        pass
    recover_until_clean(rng, journal, world, reg, key_of=labels.get)
    return final_state_problems(world, journal, reg)


def _sweep(scenario, offset, count=COUNT):
    failures = []
    for n in range(count):
        seed = SEED + offset + n
        problems = scenario(random.Random(seed))
        if problems:
            failures.append(f"seed {seed}: {problems}")
            if len(failures) >= 5:
                break
    assert not failures, "\n".join(failures)


def test_in_process_invariants():
    _sweep(scenario_in_process, 0)


def test_crash_and_recovery_invariants():
    _sweep(scenario_crash, 1_000_000)


def test_transaction_invariants():
    _sweep(scenario_transaction, 2_000_000)


def test_concurrent_maintenance_invariants():
    _sweep(scenario_maintenance, 3_000_000)


def test_mid_recovery_invariants():
    _sweep(scenario_mid_recovery, 4_000_000)


if __name__ == "__main__":
    test_in_process_invariants()
    test_crash_and_recovery_invariants()
    test_transaction_invariants()
    test_concurrent_maintenance_invariants()
    test_mid_recovery_invariants()
    print(f"fuzz: {COUNT} scenarios each of plans, crash recovery, agent transactions, "
          f"concurrent maintenance and recovery racing a live worker passed")

