"""Stall watchdog behaviour with an injected clock and dumper (no threads)."""

from tcm_gui.hangwatch import HangWatch


class _Clock:
    """Deterministic monotonic clock."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _watch(**kw) -> tuple[HangWatch, _Clock, list[float]]:
    clock, dumps = _Clock(), []
    watch = HangWatch("hang.log", clock=clock, dump=lambda: dumps.append(clock.now), **kw)
    return watch, clock, dumps


def test_quiet_until_the_stall_threshold():
    watch, clock, dumps = _watch(stall_s=10.0)

    assert watch.check() is False, "fresh heartbeat must not dump"
    clock.now = 9.9
    assert watch.check() is False
    assert dumps == []


def test_dumps_repeatedly_while_stalled_and_rearms_on_beat():
    watch, clock, dumps = _watch(stall_s=10.0)

    clock.now = 11.0
    assert watch.check() is True
    assert watch.check() is True, "a still-stalled loop keeps dumping (capped)"
    watch.beat()
    assert watch.check() is False, "a new beat closes the stall"
    clock.now += 11.0
    assert watch.check() is True
    assert dumps == [11.0, 11.0, 22.0]


def test_dumps_are_capped_per_stall():
    watch, clock, dumps = _watch(stall_s=1.0, max_dumps=2)

    clock.now = 5.0
    assert [watch.check() for _ in range(3)] == [True, True, False]
    assert len(dumps) == 2, "one stall must not fill the disk"
    watch.beat()
    assert watch.check() is False
    clock.now += 5.0
    assert watch.check() is True, "the cap resets with the next stall"
