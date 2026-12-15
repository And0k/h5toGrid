"""Data edges vs. user crop: one auto window, one naming rule for data and YAML.

``commit_data_edges`` renames the corrected data (with its undo diff) from the
data's own first row and only follows an auto-written ``input.time_ranges``; a
user crop keeps both its value and the YAML name.  ``apply_user_window`` /
``replace_auto_window`` are the two explicit mutators of that field.
"""

from pathlib import Path

import pytest

from tcm import config_yaml, csv_load

HEADER = "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp"


def _row(i: int) -> str:
    return f"2024,01,01,00,00,{i:02d},1,2,3,4,5,6,12.5,25.0"


def _data(tmp_path: Path, name: str = "@i_1.txt", rows: int = 3) -> Path:
    """TCM-shaped corrected file (header + numeric rows starting 2024-01-01)."""
    p = tmp_path / name
    p.write_text("\n".join([HEADER, *(map(_row, range(rows)))]) + "\n", encoding="utf-8")
    return p


def _diff(data: Path, base: str = "INKL_1") -> Path:
    """Undo patch named for *data* (base embeds the data name)."""
    p = data.parent / f"{base}({data.name}).diff"
    p.write_text("--- a\n+++ b\n", encoding="utf-8")
    return p


def _yaml(tmp_path: Path, stem: str, data: Path, time_ranges: list[str]) -> Path:
    run_dir = tmp_path / "cfg_proc" / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    yp = run_dir / f"{stem}.yaml"
    tr = "".join(f"  - '{v}'\n" for v in time_ranges)
    yp.write_text(
        f"# @package _global_\ninput:\n  path: {data.as_posix()}\n  time_ranges:\n{tr}",
        encoding="utf-8",
    )
    return yp


SPAN = ["2024-01-01T00:00:00", "2024-01-01T00:00:02"]


@pytest.mark.parametrize(
    "stored,old_edges,new_edges,expected,test_description",
    [
        (
            ["2024-01-01", "2024-01-02"],
            ["2024-01-01", "2024-01-02"],
            ["2024-02-01", "2024-02-02"],
            True,
            "auto",
        ),
        (["2024-01-01", "2024-01-05"], ["2024-01-01", "2024-01-02"], ["2024-02-01"], False, "user"),
        ([], ["2024-01-01"], ["2024-02-01"], False, "empty is not an old match"),
        (["2024-01-01"], ["2024-01-01"], [], False, "no new edges"),
    ],
    ids=["auto", "user", "empty", "no-new"],
)
def test_replace_auto_window(stored, old_edges, new_edges, expected, test_description):
    cfg = {"input": {"time_ranges": stored}}
    assert config_yaml.replace_auto_window(cfg, old_edges, new_edges) is expected, test_description
    assert cfg["input"]["time_ranges"] == (new_edges if expected else stored), test_description


def test_apply_user_window_writes_crop():
    cfg = {"input": {}}
    config_yaml.apply_user_window(cfg, ["2024-01-01", "2024-01-02"])
    assert cfg["input"]["time_ranges"] == ["2024-01-01", "2024-01-02"]
    config_yaml.apply_user_window(cfg, [])
    assert cfg["input"]["time_ranges"] is None, "an empty edit clears the crop"


def test_commit_renames_data_and_diff(tmp_path):
    at = _data(tmp_path, "@i_1.txt")
    diff = _diff(at)

    new_at = csv_load.commit_data_edges(at, SPAN)

    assert new_at.name == "240101_0000@i_1.txt", "prefix from the data's own first row"
    assert new_at.is_file() and not at.exists(), "same-directory rename, not a copy"
    assert not diff.exists(), "the undo diff moves with the data name"
    assert (new_diff := new_at.parent / f"INKL_1({new_at.name}).diff").is_file(), "lineage kept"


def test_commit_keeps_part_suffix(tmp_path):
    at = _data(tmp_path, "@i_1.part2.txt")
    assert csv_load.commit_data_edges(at, SPAN).name == "240101_0000@i_1.part2.txt"


def test_commit_is_a_noop_when_prefix_matches(tmp_path):
    at = _data(tmp_path, "240101_0000@i_1.txt")
    before = at.stat()
    assert csv_load.commit_data_edges(at, SPAN) == at
    after = at.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns), "no rewrite"


def test_commit_retargets_the_auto_yaml(tmp_path):
    at = _data(tmp_path, "230101_0000@i_1.txt")
    yp = _yaml(tmp_path, "230101_0000@i_1", at, ["2023-01-01T00:00:00", "2023-01-01T00:00:09"])

    new_at = csv_load.commit_data_edges(at, SPAN, yp)

    new_yp = tmp_path / "cfg_proc" / "run" / "240101_0000@i_1.yaml"
    assert new_yp.is_file() and not yp.exists(), "auto YAML follows the new prefix"
    text = new_yp.read_text(encoding="utf-8")
    assert "2023" not in text and SPAN[0] in text and SPAN[1] in text, f"auto window replaced: {text}"
    assert new_at.as_posix() in text, "input.path follows the data rename"


def test_commit_keeps_a_user_crop_and_yaml_name(tmp_path):
    at = _data(tmp_path, "230101_0000@i_1.txt")
    yp = _yaml(tmp_path, "190507_1400@i_1", at, ["1905-07-14T00:00:00", "1905-07-15T00:00:00"])

    new_at = csv_load.commit_data_edges(at, SPAN, yp)

    assert new_at.name == "240101_0000@i_1.txt", "data always follows its content"
    assert yp.is_file(), "user YAML keeps its name"
    text = yp.read_text(encoding="utf-8")
    assert "1905" in text, "user crop kept"
    assert new_at.as_posix() in text, "input.path still follows the data file"


def test_commit_aborts_on_a_different_target(tmp_path):
    at = _data(tmp_path, "@i_1.txt")
    target = _data(tmp_path, "240101_0000@i_1.txt")
    target.write_text("different\n", encoding="utf-8")

    assert csv_load.commit_data_edges(at, SPAN) == at, "collision keeps the old name"
    assert target.read_text(encoding="utf-8") == "different\n", "never overwritten"


def test_commit_drops_an_identical_target(tmp_path):
    at = _data(tmp_path, "@i_1.txt")
    target = _data(tmp_path, "240101_0000@i_1.txt")

    assert csv_load.commit_data_edges(at, SPAN) == target, "identical target is already the same data"
    assert not at.exists(), "the old name is dropped, not duplicated"


def test_commit_aborts_the_data_rename_when_the_diff_cannot_move(tmp_path):
    at = _data(tmp_path, "@i_1.txt")
    diff = _diff(at)
    (tmp_path / f"INKL_1(240101_0000@i_1.txt).diff").mkdir()  # a directory blocks the rename

    assert csv_load.commit_data_edges(at, SPAN) == at, "data rename aborted with its lineage"
    assert at.is_file() and diff.is_file(), "both old names kept"
