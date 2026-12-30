"""The layout check: what an animation director checks on a cut's layout before it is animated or painted.
Every decision a shot needs (where a prop is, how big, in whose hands, how a character looks from where the
camera sees her) is made upstream, by the layout or the model sheets; the paint department follows them and
decides none. Here the AI finish is the paint. Whatever the words of a shot ask for that the 3D does not stage,
or the sheets do not show, the finish invents, and invents again differently in every take: on 8 Dec three
finishes of 1-11 gave three bowls (in her hands; as big as her and floating; in the air until her hand came
up) because the words had Sayo hand the bowl over and the 3D had it on the floor.

    hands    the words put a prop in someone's hands (acting/holds.py reads the verbs) and the 3D does not:
             no hold or give for it in the sheet, and none could be read from the words (a prop that moves on
             its own, a mallet that strikes, is staged by its own motion)
    unseen   the shot names a prop the 3D camera does not see (seen.json, from the newest render with guides)
    unbuilt  the shot names a prop the 3D has no model for yet (a radio, a seed cloth): the finish paints it from
             words alone. A note: it is modelled, not staged, and does not stop a finish. (What a character
             wears, the jacket, is the who line's and the model sheet's, not a prop.)
    work     the words have someone's hands do something to a prop (swing the mallet, turn the rice, shape the
             mochi, trace the seam) and no action of the sheet does it: the hands hang at her sides
    framed   the shot frames someone's hands and the 3D camera does not see them
    close    the shot frames a face closer than CU: a depth guide has no eyes in it, only a smooth round, and the
             finish makes of it what it likes (1-16's fringe became a tent)
    carry    a prop in someone's hands at the end of a shot is in the next shot of the scene with them, and
             no one holds it there (a held prop is still held across the cut, unless put down)
    views    the camera sees a character from a side her model sheet has no view of (a turnaround's back view,
             say): from there, the finish knows her only by words. A note for the owner, whose sheets they
             are; it does not stop a finish.

"hands", "work", "framed", "close", "unseen" and "carry" stop a finish test before it spends a unit (the layout is
fixed first, in the acting sheet). A finding is accepted, not fixed, when the shot's sheet says how the prop is
staged instead:
    "layout": {"bowl": "on the table beside her: she only looks at it"}
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from .acting import direction as dirn
from .acting import holds

KINDS = ("hands", "work", "framed", "close", "unseen", "carry", "views", "unbuilt")
STOPS = ("hands", "work", "framed", "close", "unseen", "carry")     # no finish until these are staged
SEEN_MIN = 0.0005                        # a prop the camera sees less of than this share is not seen
ALIASES = {"screen": "shoji"}            # a prop word the 3D builds under another name
HANDS_MIN = 0.004                        # framed hands that fill less of the frame than this are not shown
WORK_WORDS = (                           # (what the words say, the action that does it, its prop, the words' prop)
    (r"\b(?:swings?|swinging)\b", "strike", "mallet", r"(?:mallet|sayo swings|swings,)"),
    (r"\b(?:turns?|turning|folds?|folding)\s+the\s+(?:rice|mochi)\b", "turn", "rice", ""),
    (r"\b(?:shapes?|shaping|kneads?|kneading|rolls?|rolling)\b[^.;:]*\b(?:mochi|dumplings?|rice)\b", "shape", "mochi",
     ""),
    (r"\bhands? presents?\b", "present", "tray", ""),
    (r"\b(?:traces?|tracing)\b[^.;:]*\b(?:seam|bowl|crack)\b", "trace", "bowl", ""),
)
WORN = ("jacket",)                       # worn, not handled: the who line and the model sheet show it


@lru_cache(maxsize=1)
def built() -> frozenset[str]:
    """The props the 3D can build: the keys of render/blender/props.py's BUILDERS (read from its source: the
    module itself needs Blender)."""
    src = (Path(__file__).parent / "render" / "blender" / "props.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(getattr(t, "id", "") == "BUILDERS" for t in node.targets)):
            return frozenset(k.value for k in node.value.keys
                             if isinstance(k, ast.Constant) and isinstance(k.value, str))
    return frozenset()


@dataclass(frozen=True)
class Finding:
    shot: str
    kind: str              # one of KINDS
    subject: str           # the prop, or the character for "views"
    message: str
    accepted: str = ""     # how the sheet stages it instead ("layout": {subject: why})

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def stops(self) -> bool:
        return self.kind in STOPS and not self.accepted


def final_holder(actions: list[dict], prop: str) -> str | None:
    """Whose hands `prop` is in at the end of a shot, from its hold and give actions."""
    owner = None
    for a in sorted((a for a in actions if a.get("prop") == prop and a.get("do") in holds.HELD),
                    key=lambda a: float(a.get("at", 0))):
        owner = a.get("to") if a["do"] == "give" else a.get("who")
    return owner


def first_holder(actions: list[dict], prop: str) -> str | None:
    """Whose hands `prop` is in as the shot begins."""
    acts = sorted((a for a in actions if a.get("prop") == prop and a.get("do") in holds.HELD),
                  key=lambda a: float(a.get("at", 0)))
    if not acts:
        return None
    a = acts[0]
    return a.get("who") if a["do"] == "give" or float(a.get("at", 0)) <= 0 else None


def check_shot(p, shot_id: str, before: str | None = None, seen: dict | None = None,
               views: dict | None = None) -> list[Finding]:
    """The layout findings of one shot. `before`: the previous shot of its scene (for "carry"); `seen`: what its
    newest render with guides saw (None: not rendered, so no "unseen" and no "views"); `views`: each sheet's
    views ({still name: [facings]}, from the finish's crops)."""
    s = next(x for x in p.shots if x.id == shot_id)
    d = dirn.direction_for(p, shot_id)
    out: list[Finding] = []
    if d.blackout:                                       # a black frame: nothing is staged or painted
        return out

    def add(kind: str, subject: str, message: str) -> None:
        why = d.layout.get(subject, "") if kind != "views" else ""
        out.append(Finding(shot_id, kind, subject, message, why if isinstance(why, str) else ""))

    staged = {a.get("prop") for a in d.actions if a.get("do") in (*holds.HELD, *holds.OWN_MOTION)}
    for prop, words in holds.in_hands_words(d, s.shot, dirn.PROP_WORDS).items():
        if prop not in staged and not d.layout.get(prop) and d.characters:
            add("hands", prop, f"the words put the {prop} in someone's hands ({words.strip()[:80]!r}) but no one "
                               f"holds it in the 3D: add a hold or give for it")
    said = " ; ".join([s.shot] + [b.action for b in d.beats if b.action])
    for words_rx, do, prop, also in WORK_WORDS:
        if not d.characters or not (m := re.search(words_rx, said, re.I)) or (also and not re.search(also, said, re.I)):
            continue
        if not any(a.get("do") == do and a.get("who") in d.characters for a in d.actions) and not d.layout.get(prop):
            add("work", prop, f"the words have hands at work on the {prop} ({m.group(0)[:60]!r}) and no one does it in "
                              f'the 3D: add {{"prop": "{prop}", "do": "{do}", "who": ...}}')
    if seen and d.camera.subject.endswith(":hands"):
        who = d.camera.subject.split(":")[0]
        shown = seen.get("hands") if isinstance(seen.get("hands"), dict) else {}
        if (shown or {}).get(who, 0.0) < HANDS_MIN:
            add("framed", who, f"the shot frames {who}'s hands and the 3D camera does not see them: the finish would "
                               f"paint hands of its own, or none")
    subject = d.camera.subject or (d.characters[0] if len(d.characters) == 1 else "")
    if d.camera.framing == "ECU" and subject in d.characters:
        add("close", subject, f"the shot frames {subject}'s face so close that the depth guide has no features left in "
                              f"it: the finish paints something else there. Frame it CU")
    for prop in d.props:
        kind = ALIASES.get(prop, prop)
        if prop in WORN:
            continue
        if kind not in built():
            add("unbuilt", prop, f"the shot names the {prop} and the 3D has no model of it yet: the finish paints it "
                                 f"from words alone (model it in render/blender/props.py)")
        elif seen:
            share = seen.get(kind)
            if not isinstance(share, (int, float)) or share < SEEN_MIN:
                add("unseen", prop, f"the shot names the {prop} but the 3D camera does not see it: the finish would "
                                    f"paint one of its own")
    if before:
        prev = dirn.direction_for(p, before)
        for prop in sorted(set(prev.props) & set(d.props)):
            had = final_holder(prev.actions, prop)
            if had and had in d.characters and first_holder(d.actions, prop) != had:
                add("carry", prop, f"{had} has the {prop} in her hands at the end of {before}; here no one holds it "
                                   f"as the shot begins: hold it, or say where it was put down")
    turned = (seen or {}).get("facing") if isinstance((seen or {}).get("facing"), dict) else {}
    for who, way in (turned or {}).items():
        have = [f for name, faces in (views or {}).items() if name.split("_")[0].lower() == who for f in faces]
        if way in ("back", "side") and way not in have:
            add("views", who, f"the camera sees {who} from the {way} and her model sheet has no {way} view: from "
                              f"there the finish knows her by words alone (a turnaround's {way} view would show it)")
    return out


def sheet_views(cfg: dict) -> dict[str, list[str]]:
    """Each still's views by facing, from the finish's crops: {"tsumugi_ch1": ["front", "side"]}."""
    out: dict[str, list[str]] = {}
    for name, entry in (cfg.get("crops") or {}).items():
        if isinstance(entry, list):
            out[name] = [f for v in entry if isinstance(v, dict) for f in (v.get("facing") or [])]
    return out


def check(p, chapter: int | None = None, shots: list[str] | None = None) -> list[Finding]:
    """Every layout finding of a chapter's shots (or of `shots`), in order, with the shot before each in its
    scene for "carry" and the newest render's seen.json for "unseen" and "views"."""
    import json  # noqa: PLC0415

    from .. import steps  # noqa: PLC0415 - the finish's words and sheets
    from ..project import SCENES_FILE  # noqa: PLC0415
    if shots:
        ids = list(shots)
    else:
        ids = [s.id for s in p.chapter(chapter)] if chapter is not None else []
    order = [s.id for s in p.shots]
    f = p.style_bible / SCENES_FILE
    scenes = json.loads(f.read_text(encoding="utf-8")).get("scenes", {}) if f.exists() else {}
    scene_of = {x: name for name, sc in scenes.items() for x in sc.get("shots", [])}
    views = sheet_views(steps.finish_config(p))
    out: list[Finding] = []
    for sid in ids:
        scene = scene_of.get(sid)
        i = order.index(sid)
        before = next((x for x in reversed(order[:i]) if scene and scene_of.get(x) == scene), None)
        out += check_shot(p, sid, before, steps.guide_seen(p, sid) or None, views)
    return out
