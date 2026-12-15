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


def test_default_dump_goes_to_the_live_path_with_a_timestamp(tmp_path):
    """The dump lands in the currently selected log dir, headed by the event time."""
    clock = _Clock()
    live = tmp_path / "run" / "gui_hang.log"
    watch = HangWatch(tmp_path / "fallback.log", stall_s=10.0, clock=clock, path_source=lambda: live)

    clock.now = 12.0
    assert watch.check() is True

    text = live.read_text(encoding="utf-8")
    assert "stall 12s" in text, f"dump must carry the stall time: {text[:200]!r}"
    assert "thread" in text.lower(), "faulthandler stacks missing"
    assert not (tmp_path / "fallback.log").exists(), "the live path must win when it is writable"


def test_default_dump_falls_back_when_the_live_path_is_unavailable(tmp_path):
    clock, fallback = _Clock(), tmp_path / "fallback.log"
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")  # a file where the live path needs a directory
    watch = HangWatch(fallback, stall_s=1.0, clock=clock, path_source=lambda: blocker / "gui_hang.log")

    clock.now = 2.0
    assert watch.check() is True
    assert fallback.is_file(), "an unavailable data dir must never lose the dump"
