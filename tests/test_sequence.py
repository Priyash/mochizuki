"""A sequence (engine/sequence.py): shots one after another in their newest AI finishes, a shot not finished
yet in its 3D render from the chapter's cut, under the chapter's dialogue."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_pipeline import copy_project

from engine import sequence

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class FakeRelease:
    """A release's files in a folder: assets() by name, download() a copy."""

    def __init__(self, folder: Path):
        self.dir = folder
        folder.mkdir(parents=True, exist_ok=True)

    def assets(self) -> dict:
        return {f.name: {"browser_download_url": str(f)} for f in self.dir.iterdir()}

    def download(self, asset: dict, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asset["browser_download_url"], dest)


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def _clip(path: Path, colour: str, seconds: float) -> Path:
    _ff("-f", "lavfi", "-i", f"color=c={colour}:s=320x180:r=24", "-t", str(seconds), "-pix_fmt", "yuv420p", str(path))
    return path


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height:"
                          "stream_tags=language", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_a_sequence_names_its_shots_in_the_films_order(tmp_path):
    p = copy_project(tmp_path)
    assert [s.id for s in sequence.shots_of(p, "1-04..1-06")] == ["1-04", "1-05", "1-06"]
    assert [s.id for s in sequence.shots_of(p, "1-05,1-04")] == ["1-04", "1-05"]
    for bad in ("1-06..1-04", "1-04..9-99", "1-04,0-00"):
        with pytest.raises(ValueError):
            sequence.shots_of(p, bad)


def test_each_shot_takes_its_newest_finish_of_the_engine_and_guide():
    names = ["ft-1-04-20261207-100000-ai_finish_720-depth.mp4", "ft-1-04-20261208-090000-ai_finish_720-depth.mp4",
             "ft-1-04-20261209-090000-ai_finish-depth.mp4",            # another engine
             "ft-1-04-20261209-100000-ai_finish_720-lines.mp4",        # another guide
             "ft-1-04-20261209-110000-ai_finish_720-depth-side.mp4",   # a side-by-side, not a finish
             "ft-1-06-20261207-120000-ai_finish_720-depth.mp4", "seq-1-04-1-06-20261208-000000.mp4"]
    got = sequence.newest_finishes(names, ["1-04", "1-05", "1-06"], "ai_finish_720", "depth")
    assert got == {"1-04": ("ft-1-04-20261208-090000-ai_finish_720-depth.mp4", "ft-1-04-20261208-090000"),
                   "1-06": ("ft-1-06-20261207-120000-ai_finish_720-depth.mp4", "ft-1-06-20261207-120000")}
    only = sequence.newest_finishes(names, ["1-04"], "ai_finish_720", "depth", tests=["ft-1-04-20261207-100000"])
    assert only == {"1-04": ("ft-1-04-20261207-100000-ai_finish_720-depth.mp4", "ft-1-04-20261207-100000")}


def test_subtitles_are_moved_to_the_sequences_own_time():
    srt = ("1\n00:00:05,000 --> 00:00:07,000\nbefore\n\n2\n00:00:12,500 --> 00:00:14,000\nIt broke.\n\n"
           "3\n00:00:25,000 --> 00:00:27,000\nafter it\n")
    assert sequence._shift_srt(srt, 11.0, 26.0) == ("1\n00:00:01,500 --> 00:00:03,000\nIt broke.\n\n"
                                                   "2\n00:00:14,000 --> 00:00:15,000\nafter it\n")


@needs_ffmpeg
def test_a_sequence_cuts_finishes_and_3d_renders_under_the_chapters_dialogue(tmp_path):
    p = copy_project(tmp_path)
    finishes, cgi = FakeRelease(tmp_path / "finish-tests"), FakeRelease(tmp_path / "cgi-ch1")
    _clip(finishes.dir / "ft-1-04-20261207-100000-ai_finish_720-depth.mp4", "blue", 6)
    _clip(finishes.dir / "ft-1-04-20261208-100000-ai_finish_720-depth.mp4", "red", 6.04)     # newer: this one
    _clip(finishes.dir / "ft-1-06-20261208-110000-ai_finish_720-depth.mp4", "green", 5)       # short: held
    (finishes.dir / "ft-1-06-20261208-110000-ai_finish_720-depth-check.json").write_text("{}")
    _ff("-f", "lavfi", "-i", "color=c=white:s=640x360:r=24", "-f", "lavfi", "-i", "sine=f=440:d=120",
        "-f", "lavfi", "-i", "sine=f=660:d=120", "-t", "120", "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=jpn", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(cgi.dir / "chapter_1.mp4"))
    (cgi.dir / "chapter_1.en.srt").write_text("1\n00:00:12,000 --> 00:00:13,000\nAhaha!\n", encoding="utf-8")
    r = sequence.cut(p, "1-04..1-06", finishes, tmp_path / "seq", size=(320, 180), cgi_release=cgi)
    out = Path(r["file"])
    assert out.name.startswith("seq-1-04-1-06-") and r["seconds"] == 15 and r["finished"] == 2
    assert [(c["shot"], c["from"], c["starts"]) for c in r["cut"]] == [
        ("1-04", "finish", 0), ("1-05", "3D render (no finish yet)", 6), ("1-06", "finish", 9)]
    assert r["cut"][0]["test"] == "ft-1-04-20261208-100000" and "not checked" in r["cut"][0]["check"]
    assert r["cut"][2]["check"].endswith("-check.json")
    info = _probe(out)
    assert abs(float(info["format"]["duration"]) - 15) < 0.15
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s.get("tags", {}).get("language") for s in info["streams"] if s["codec_type"] == "audio"]
    assert (video[0]["width"], video[0]["height"]) == (320, 180) and audio == ["eng", "jpn"]
    assert r["subtitles"] == [out.with_suffix(".en.srt").name]
    assert out.with_suffix(".en.srt").read_text(encoding="utf-8") == "1\n00:00:01,000 --> 00:00:02,000\nAhaha!\n"
    assert json.loads(out.with_suffix(".json").read_text())["cut"][1]["from"].startswith("3D render")
    frames = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", "2", "-i", str(out), "-frames:v", "1", "-f",
                             "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    assert frames[0] > 200 and frames[1] < 60                      # 1-04 in its newer (red) finish
    composite = finishes.dir / "ft-1-04-20261208-100000-ai_finish_720-depth-composite.mp4"
    _clip(composite, "yellow", 6.04)                                # finish-check's composite of that finish
    assert sequence.cut(p, "1-04..1-06", finishes, tmp_path / "seq2", size=(320, 180),
                        cgi_release=cgi)["cut"][0]["file"].endswith("-depth.mp4")   # only when asked
    r = sequence.cut(p, "1-04..1-06", finishes, tmp_path / "seq3", size=(320, 180), cgi_release=cgi, composited=True)
    assert r["composited"] == 1 and r["cut"][0]["file"] == composite.name
    assert r["cut"][0]["check"] == "not checked yet" and r["cut"][2]["file"].endswith("-depth.mp4")
