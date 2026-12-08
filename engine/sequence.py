"""A sequence: shots one after another, each in its newest AI finish from the finish tests (the release
finish-tests), at the finish's size, under the chapter's dialogue. A shot with no finish yet keeps its 3D
render, taken from the chapter's 3D cut (the release cgi-chN), so the sequence is whole from the first run
and fills in as shots are finished; the report says which shot is which.

    python -m engine sequence-cut 1-01..1-17         # scene 1A: seq-1-01-1-17-<UTC>.mp4 and its report
    python -m engine sequence-cut 1-04,1-05 --tests ft-1-04-20261208-010203,ft-1-05-20261208-020304

The dialogue (one track per language, as the chapter cut has them) and the subtitles are the chapter cut's,
from the sequence's first shot to its last: the 3D cut gives each shot exactly its seconds, as this one does.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from .project import Project

FINISHES = "finish-tests"
FINISH_NAME = re.compile(r"^(?P<test>ft-(?P<shot>\d+-\d+)-(?P<when>\d{8}-\d{6}))-(?P<engine>ai_finish\w*)-"
                         r"(?P<control>depth|lines)\.mp4$")


def shots_of(p: Project, spec: str) -> list:
    """The shots a spec names, in the film's order: '1-01..1-17' (a run of them), '1-04,1-05' (a list), or one."""
    order = [s for ch in sorted({s.chapter for s in p.shots}) for s in p.chapter(ch)]
    ids = [s.id for s in order]
    if ".." in spec:
        first, last = (x.strip() for x in spec.split("..", 1))
        if first not in ids or last not in ids or ids.index(last) < ids.index(first):
            raise ValueError(f"no run of shots from {first} to {last}")
        return order[ids.index(first): ids.index(last) + 1]
    want = [x.strip() for x in spec.split(",") if x.strip()]
    unknown = [x for x in want if x not in ids]
    if unknown:
        raise ValueError(f"no such shot: {', '.join(unknown)}")
    return [s for s in order if s.id in want]


def newest_finishes(names, shots: list[str], engine: str, control: str, tests: list[str] | None = None) -> dict:
    """For each shot, the newest finish on the release (by its test's time) of this engine and guide, among
    `tests` if given: {shot: (asset name, test id)}."""
    best: dict[str, tuple[str, str, str]] = {}
    for name in names:
        m = FINISH_NAME.match(name)
        if not m or m["shot"] not in shots or m["engine"] != engine or m["control"] != control:
            continue
        if tests and m["test"] not in tests:
            continue
        if m["shot"] not in best or m["when"] > best[m["shot"]][2]:
            best[m["shot"]] = (name, m["test"], m["when"])
    return {shot: (name, test) for shot, (name, test, _) in best.items()}


def _ff(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def _picture(w: int, h: int, seconds: float) -> list[str]:
    """A shot's picture at the sequence's size, 24 fps, exactly `seconds` long (its last frame held if short)."""
    return ["-vf", f"tpad=stop_mode=clone:stop_duration={seconds},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                   f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p",
            "-t", f"{seconds}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16"]


def _shift_srt(text: str, start: float, end: float) -> str:
    """The cues of an .srt between `start` and `end` seconds, moved to start at 0 and numbered afresh."""
    def secs(t: str) -> float:
        h, m, rest = t.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    def stamp(x: float) -> str:
        x = max(0.0, x)
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    out, n = [], 0
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().splitlines()
        when = next((x for x in lines if "-->" in x), None)
        if when is None:
            continue
        a, b = (secs(x.strip()) for x in when.split("-->"))
        if b <= start or a >= end:
            continue
        n += 1
        words = lines[lines.index(when) + 1:]
        out.append(f"{n}\n{stamp(a - start)} --> {stamp(min(b, end) - start)}\n" + "\n".join(words))
    return "\n\n".join(out) + ("\n" if out else "")


def cut(p: Project, spec: str, release, work: Path, engine: str = "ai_finish_720", control: str = "depth",
        tests: list[str] | None = None, size: tuple[int, int] = (1280, 720), cgi_release=None,
        composited: bool = False) -> dict:
    """The sequence `spec` names, written to work/seq-<first>-<last>-<UTC>.mp4 with its report (.json) and
    subtitles (.<language>.srt). `release`: the finish tests' (assets(), download()); `cgi_release`: the
    chapter's 3D cut (cgi-chN), for the shots not finished yet, the dialogue and the subtitles. `composited`:
    a finish's composite (<finish>-composite.mp4, finish-check's: engine/composite.py) where it has one."""
    shots = shots_of(p, spec)
    chapters = sorted({s.chapter for s in shots})
    if len(chapters) != 1:
        raise ValueError("a sequence is cut from one chapter at a time (its dialogue comes from that chapter's cut)")
    ch = chapters[0]
    w, h = size
    work.mkdir(parents=True, exist_ok=True)
    assets = release.assets()
    chosen = newest_finishes(assets, [s.id for s in shots], engine, control, tests)
    cg_assets = cgi_release.assets() if cgi_release is not None else {}
    cg_cut = work / f"chapter_{ch}.mp4"
    if f"chapter_{ch}.mp4" in cg_assets and not cg_cut.exists():
        cgi_release.download(cg_assets[f"chapter_{ch}.mp4"], cg_cut)
    offset = sum(s.seconds for s in p.chapter(ch)[: [x.id for x in p.chapter(ch)].index(shots[0].id)])
    parts, report, at = [], [], offset
    for n, s in enumerate(shots):
        seg = work / f"{n:03d}_{s.id}.mp4"
        if s.id in chosen:
            name, test = chosen[s.id]
            photographed = f"{name[:-4]}-composite.mp4"
            check = f"{name[:-4]}-check.json"
            if composited and photographed in assets:
                name = photographed
            clip = work / name
            if not clip.exists():
                release.download(assets[name], clip)
            _ff(["-i", str(clip), *_picture(w, h, s.seconds), str(seg)])
            entry = {"shot": s.id, "from": "finish", "test": test, "file": name,
                     "check": f"on the release: {check}" if check in assets else "not checked yet"}
        elif cg_cut.exists():
            _ff(["-ss", f"{at}", "-i", str(cg_cut), *_picture(w, h, s.seconds), str(seg)])
            entry = {"shot": s.id, "from": "3D render (no finish yet)", "file": cg_cut.name}
        else:
            _ff(["-f", "lavfi", "-i", f"color=c=0x2d3748:s={w}x{h}:r=24", *_picture(w, h, s.seconds), str(seg)])
            entry = {"shot": s.id, "from": "a plain card (no finish, no 3D cut)"}
        report.append({**entry, "seconds": s.seconds, "starts": round(at - offset, 3)})
        parts.append(seg)
        at += s.seconds
    total = at - offset
    listing = work / "list.txt"
    listing.write_text("".join(f"file '{x.name}'\n" for x in parts), encoding="utf-8")
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = work / f"seq-{shots[0].id}-{shots[-1].id}-{stamp}.mp4"
    picture = work / "picture.mp4"
    _ff(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(picture)])
    audio = []
    if cg_cut.exists():
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                "stream=index:stream_tags=language", "-of", "json", str(cg_cut)],
                               capture_output=True, text=True, check=True)
        audio = [x.get("tags", {}).get("language", "und") for x in json.loads(probe.stdout).get("streams", [])]
    if audio:
        maps = ["-map", "0:v"] + [m for i in range(len(audio)) for m in ("-map", f"1:a:{i}")]
        meta = [m for i, lang in enumerate(audio) for m in (f"-metadata:s:a:{i}", f"language={lang}")]
        _ff(["-i", str(picture), "-ss", f"{offset}", "-t", f"{total}", "-i", str(cg_cut), *maps,
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", *meta, "-t", f"{total}", str(out)])
    else:
        picture.replace(out)
    subtitles = []
    for name in sorted(cg_assets):
        m = re.fullmatch(rf"chapter_{ch}\.(\w+)\.srt", name)
        if not m:
            continue
        srt = work / name
        cgi_release.download(cg_assets[name], srt)
        mine = out.with_suffix(f".{m[1]}.srt")
        mine.write_text(_shift_srt(srt.read_text(encoding="utf-8"), offset, offset + total), encoding="utf-8")
        subtitles.append(mine.name)
    summary = {"sequence": out.name, "shots": [s.id for s in shots], "seconds": total, "size": f"{w}x{h}",
               "engine": engine, "guide": control, "finished": sum(1 for r in report if r["from"] == "finish"),
               "composited": sum(1 for r in report if r.get("file", "").endswith("-composite.mp4")),
               "audio": audio, "subtitles": subtitles, "cut": report}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {**summary, "file": str(out)}
