"""The production steps. Each reads its state from the ledger and can be rerun safely.

A step decides WHAT should be made next and hands each job to an executor:
SyncExecutor runs it now (mock or paid API); BatchExecutor queues it for one Kaggle run.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from .cgi import config as cgi_config
from .generators import engine_settings, wan_segments
from .ledger import BudgetExceeded, Ledger, not_a_failure
from .project import Project, Shot, job_key, ref_shot

OUT = {"ref": ("refs", ".png"), "keyframe": ("keyframes", ".png"), "variant": ("keyframes", ".png"),
       "take": ("takes", ".mp4"), "upscale": ("4k", None), "finish": ("finished", ".mp4")}
FINISH = "ai_finish"            # the AI finish's engine in the film's config.json (engines.ai_finish)


def open_ledger(p: Project) -> Ledger:
    b = p.config["budget"]
    return Ledger(p.ledger_file, b["total_usd"], b["per_chapter_usd"])


def out_path(p: Project, shot_id: str, kind: str, key: str, ext: str | None) -> Path:
    folder, default_ext = OUT[kind]
    return p.media / folder / shot_id / f"{key}{ext or default_ext}"


# ---------------------------------------------------------------- executors
class SyncExecutor:
    """Run each job immediately with a provider that has run(spec, out_path)."""

    def __init__(self, provider, only_provider: str | None = None):
        self.provider = provider
        self.only_provider = only_provider     # e.g. "fal": leave Kaggle-routed takes alone

    def submit(self, p: Project, led: Ledger, s: Shot, spec: dict, cost: float) -> str:
        if self.only_provider and spec["kind"] == "take" and p.provider_of(s) != self.only_provider:
            return "elsewhere"
        if not led.begin(spec["key"], s.id, s.chapter, spec["kind"], spec["idx"], s.model, cost):
            return "skipped"
        path = out_path(p, s.id, spec["kind"], spec["key"], spec.get("ext"))
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.provider.run(spec, path)
        except Exception as e:  # noqa: BLE001 - any provider failure is recorded, not fatal
            led.finish(spec["key"], None, ok=False, note=str(e)[:200])
            print(f"  {spec['key']} failed: {e}")
            return "failed"
        led.finish(spec["key"], p.rel(path))
        return "made"


class BatchExecutor:
    """Reserve jobs for one Kaggle session, up to a GPU-time budget. Nothing runs here."""

    def __init__(self, batch_id: str, budget_seconds: float):
        self.batch_id = batch_id
        self.budget = budget_seconds
        self.est = 0.0
        self.specs: list[dict] = []
        self.deferred = 0

    def submit(self, p: Project, led: Ledger, s: Shot, spec: dict, cost: float) -> str:
        if spec["kind"] == "take" and p.provider_of(s) != "kaggle":
            return "elsewhere"          # a paid-routed shot
        if led.get(spec["key"]):
            return "skipped"
        est = p.gpu_estimate(spec["kind"], s)
        if self.specs and self.est + est > self.budget:
            self.deferred += 1
            return "deferred"           # next session
        led.begin(spec["key"], s.id, s.chapter, spec["kind"], spec["idx"], s.model, cost,
                  batch=self.batch_id)
        spec["est_seconds"] = est
        self.specs.append(spec)
        self.est += est
        return "queued"


# ---------------------------------------------------------------- state
def state(p: Project, led: Ledger, s: Shot) -> str:
    """Where a shot stands, worked out from the ledger alone."""
    pending = [j for j in led.jobs(s.id) if j["status"] == "pending"]
    if any(not j["batch"] for j in pending):
        return "pending_unknown"      # a call was cut off: resolve it before buying more
    if pending:
        return "in_batch"
    max_fail = p.config.get("kaggle", {}).get("max_failures_per_shot", 2)
    keyframes = [j for j in led.jobs(s.id, "keyframe") if j["status"] == "done"]
    if not keyframes:
        if led.failures(s.id, "keyframe") >= max_fail:
            return "needs_human"
        src = p.continuity_source(s)
        if src and not led.selected(src):
            return "waiting_anchor"    # drawn from another shot's keyframe, which is not chosen yet
        return "todo"
    if not led.selected(s.id):
        if all(j["verdict"] == "fail" for j in keyframes):
            cap = p.config["keyframes"].get("max_candidates", 0)
            return "needs_human" if len(keyframes) >= cap else "needs_keyframes"
        return "keyframes_review"
    if not led.approved(s.chapter, "board"):
        return "board_review"
    if not p.model(s.model).get("generates_video"):
        missing = []
        for slot, v in enumerate(p.variants(s)):
            found = _attempt_key(p, led, s, "variant", slot, variant_prompt(p, s, v))
            if found is None:
                return "needs_human"
            if found[2] is None or found[2]["status"] != "done":
                missing.append(slot)
        return "needs_variants" if missing else "ready_for_editor"
    takes = [j for j in led.jobs(s.id, "take") if j["status"] == "done"]
    if any(j["verdict"] == "pass" for j in takes):
        return "take_passed"
    if any(j["verdict"] is None for j in takes):
        return "take_review"
    if len(takes) >= s.takes or led.failures(s.id, "take") >= max_fail:
        return "needs_human"
    return "needs_take"


def ref_state(p: Project, led: Ledger, r: dict) -> str:
    """Where one planned reference still stands (gate 1)."""
    if p.ref_path(r["name"]).exists():
        return "in_refs"
    s = ref_shot(r["name"])
    jobs = led.jobs(s.id, "ref")
    if any(j["status"] == "pending" for j in jobs):
        return "in_batch"
    if r.get("from") and not p.ref_path(r["from"]).exists():
        return "waiting_source"        # painted as an edit of a still that is not approved yet
    if led.selected(s.id):
        return "selected"
    done = [j for j in jobs if j["status"] == "done"]
    if not done:
        max_fail = p.config.get("kaggle", {}).get("max_failures_per_shot", 2)
        return "needs_human" if led.failures(s.id, "ref") >= max_fail else "todo"
    if all(j["verdict"] == "fail" for j in done):
        cap = p.config.get("refs", {}).get("max_candidates", 8)
        return "needs_human" if len(done) >= cap else "needs_candidates"
    return "review"


def refs(p: Project, led: Ledger, ex, chapter: int | None = None, only: str | None = None) -> dict:
    """Paint candidate reference stills for every planned ref that style_bible/refs lacks."""
    n = p.config.get("refs", {}).get("candidates", 4)
    cap = p.config.get("refs", {}).get("max_candidates", 2 * n)
    style = p.style_file
    style_text = style.read_text(encoding="utf-8").strip() if style.exists() else ""
    made, deferred = 0, 0
    for r in p.refs_missing(chapter):
        if only and r["name"] != only:
            continue
        st = ref_state(p, led, r)
        if st not in ("todo", "needs_candidates"):
            continue
        s = ref_shot(r["name"])
        done = [j for j in led.jobs(s.id, "ref") if j["status"] == "done"]
        want = n if st == "todo" else min(n, cap - len(done))
        start = len(led.jobs(s.id, "ref"))
        prompt = "\n".join(x for x in (style_text, r["prompt"]) if x)
        for i in range(start, start + want):
            extra = {"refs": [p.rel(p.ref_path(r["from"]))]} if r.get("from") else {}
            spec = _spec(p, s, "ref", i, prompt, name=r["name"],
                         width=r.get("width", 1664), height=r.get("height", 928), **extra)
            res = ex.submit(p, led, s, spec, 0.0)
            made += res in ("made", "queued")
            deferred += res == "deferred"
    return {"made": made, "deferred": deferred}


def upscale_sources(p: Project, led: Ledger, s: Shot) -> list:
    """What goes to 4K for a shot: its passing take, or its keyframe and mouth shapes."""
    if p.model(s.model).get("generates_video"):
        passed = [j for j in led.jobs(s.id, "take") if j["status"] == "done" and j["verdict"] == "pass"]
        return passed[-1:]
    sel = led.selected(s.id)
    variants = [j for j in led.jobs(s.id, "variant") if j["status"] == "done"]
    return ([sel] if sel else []) + variants


def variant_prompt(p: Project, s: Shot, v: str) -> str:
    return p.prompt(s, extra=f"Same frame and same character, {v}. Change nothing else.")


def _attempt_key(p: Project, led: Ledger, s: Shot, kind: str, slot: int, prompt: str):
    """Key for the next try at one slot (a mouth shape, a 4K source): retries get a new key.

    Returns (key, idx, job), where job is the existing done or pending job if there is one,
    or None once the slot has really failed max_failures_per_shot times.
    Tries cut short by the session clock or stale inputs do not count.
    """
    max_fail = p.config.get("kaggle", {}).get("max_failures_per_shot", 2)
    real = 0
    for attempt in range(10):
        idx = slot * 10 + attempt
        key = job_key(s.id, kind, idx, prompt)
        job = led.get(key)
        if job is None or job["status"] in ("done", "pending"):
            return (key, idx, job) if real < max_fail else None
        real += not not_a_failure(job["note"])
    return None


def upscale_state(p: Project, led: Ledger, s: Shot) -> str:
    st = state(p, led, s)
    if st not in ("take_passed", "ready_for_editor"):
        return "not_ready"
    result = "done"
    for slot, src in enumerate(upscale_sources(p, led, s)):
        found = _attempt_key(p, led, s, "upscale", slot, src["key"])
        if found is None:
            return "needs_human"
        _, _, job = found
        if job is None:
            result = "needed"
        elif job["status"] == "pending" and result == "done":
            result = "in_batch"
    return result


# ---------------------------------------------------------------- the steps
def _spec(p: Project, s: Shot, kind: str, idx: int, prompt: str, **extra) -> dict:
    return {"key": job_key(s.id, kind, idx, prompt), "shot_id": s.id, "chapter": s.chapter,
            "kind": kind, "idx": idx, "model": s.model, "prompt": prompt,
            "seconds": s.seconds, **extra}


def continuity_refs(p: Project, led: Ledger, s: Shot, limit: int = 3) -> list[str]:
    """Reference images for a keyframe: the continuity source's chosen keyframe first (it
    already carries the look, so style.png gives way), then the shot's characters and props."""
    refs = [str(r) for r in p.refs_for(s, limit)]
    src = p.continuity_source(s)
    sel = led.selected(src) if src else None
    if not sel:
        return refs
    subjects = [r for r in refs if not Path(r).stem.lower().startswith("style")]
    return [sel["path"]] + subjects[: limit - 1]


def keyframes(p: Project, led: Ledger, ex, chapter: int, only: str | None = None) -> dict:
    """Make keyframe candidates for shots that have none selected.

    A second batch is made only after every candidate so far has been judged and
    failed, up to max_candidates. Good first batches never cost a second.
    """
    if not p.references():
        raise ValueError("no reference stills: add at least style_bible/refs/style.png (gate 1)")
    n = p.config["keyframes"]["candidates"]
    cap = p.config["keyframes"].get("max_candidates", n)
    limit = p.engine("keyframe").get("max_refs", 3)
    made, waiting, human, deferred = 0, [], [], 0
    for s in p.chapter(chapter):
        if only and s.id != only:
            continue
        st = state(p, led, s)
        if led.selected(s.id) or st in ("pending_unknown", "in_batch", "needs_human", "waiting_anchor"):
            if st == "needs_human":
                human.append(s.id)
            continue
        done = [j for j in led.jobs(s.id, "keyframe") if j["status"] == "done"]
        unfinished_batch = len(done) % n != 0
        if done and not unfinished_batch:
            if not all(j["verdict"] == "fail" for j in done):
                waiting.append(s.id)          # judge or select these first
                continue
            if len(done) >= cap:
                human.append(s.id)            # every candidate failed and the cap is used
                continue
        want = (n - len(done) % n) if unfinished_batch else min(n, cap - len(done))
        start = len(led.jobs(s.id, "keyframe"))
        prompt = p.prompt(s)
        refs = continuity_refs(p, led, s, limit)
        for i in range(start, start + want):
            r = ex.submit(p, led, s, _spec(p, s, "keyframe", i, prompt, refs=refs), p.keyframe_cost())
            made += r in ("made", "queued")
            deferred += r == "deferred"
    return {"made": made, "waiting_for_verdict": waiting, "needs_human": human, "deferred": deferred}


def video(p: Project, led: Ledger, ex, chapter: int, only: str | None = None) -> dict:
    """One step forward per shot: ONE more take, or mouth variants for a lip-flap still.

    A second take is only made after the first has been judged and failed,
    so a shot whose first take passes never uses its whole cap.
    """
    if not led.approved(chapter, "board"):
        raise PermissionError(f"chapter {chapter} storyboard is not approved (gate 2)")
    made, waiting, human, cut_off, deferred = 0, [], [], [], 0
    for s in p.chapter(chapter):
        if only and s.id != only:
            continue
        st = state(p, led, s)
        sel = led.selected(s.id)
        if st == "needs_variants":
            for slot, v in enumerate(p.variants(s)):
                prompt = variant_prompt(p, s, v)
                found = _attempt_key(p, led, s, "variant", slot, prompt)
                if found is None or found[2] is not None:
                    continue                    # done, in a batch, or out of tries
                key, idx, _ = found
                spec = _spec(p, s, "variant", idx, prompt, image=sel["path"], variant=v)
                spec["key"] = key
                r = ex.submit(p, led, s, spec, p.keyframe_cost())
                made += r in ("made", "queued")
                deferred += r == "deferred"
        elif st == "needs_take":
            idx = len(led.jobs(s.id, "take"))
            prompt = p.prompt(s)
            r = ex.submit(p, led, s, _spec(p, s, "take", idx, prompt, image=sel["path"]), p.take_cost(s))
            made += r in ("made", "queued")
            deferred += r == "deferred"
        elif st == "take_review":
            waiting.append(s.id)
        elif st == "needs_human":
            human.append(s.id)
        elif st == "pending_unknown":
            cut_off.append(s.id)
    return {"made": made, "waiting_for_verdict": waiting, "needs_human": human,
            "cut_off": cut_off, "deferred": deferred}



# ---------------------------------------------------------------- the AI finish
def guide_clip(p: Project, shot_id: str, control: str) -> Path | None:
    """The shot's newest whole render with this guide (cgi render --guides): <shot>[-preview].<guide>.mp4."""
    folder = cgi_config.work_dir(p, cgi_config.settings(p), shot_id)
    found = [f for f in (folder / f"{shot_id}.{control}.mp4", folder / f"{shot_id}-preview.{control}.mp4")
             if f.exists()]
    return max(found, key=lambda f: f.stat().st_mtime) if found else None


def finish_shots(p: Project, chapter: int, only: str | None = None) -> list[Shot]:
    """The shots the AI finish takes: `only`, else engines.ai_finish.shots (a shot type, or a list of ids)."""
    if only:
        return [s for s in p.chapter(chapter) if s.id == only]
    pick = p.engine(FINISH).get("shots", "Hero")
    return [s for s in p.chapter(chapter) if (s.id in pick if isinstance(pick, list) else s.type == pick)]


def _fingerprint(f: Path) -> str:
    return hashlib.sha1(f.read_bytes()).hexdigest()[:12]


def finish_config(p: Project, engine: str = FINISH) -> dict:
    """The settings of a finish engine: engines.ai_finish, or a variant (ai_finish_720) on top of it."""
    return engine_settings(p.config.get("engines", {}), engine)


def crop_ref(p: Project, ref: Path, box) -> Path:
    """One view cut out of a reference sheet: box is x, y, width, height as fractions of the picture.
    Kept with the finished shots (media/finished/refs, never in the stills' release); its name carries
    the sheet's fingerprint and the box, so a new sheet or box is a new file."""
    x, y, w, h = (float(v) for v in box)
    tag = hashlib.sha1(ref.read_bytes() + repr((x, y, w, h)).encode()).hexdigest()[:10]
    out = p.media / OUT["finish"][0] / "refs" / f"{ref.stem}.{tag}.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(ref), "-vf",
                        f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y}", "-frames:v", "1", str(out)], check=True)
    return out


def finish_cast(p: Project, s: Shot) -> list[str]:
    """Who is in the shot's 3D render: its acting sheet's characters. The shot's words may not name them
    all ("Sayo hands her the bowl", "both look up", "small hands"). Empty when the sheet cannot be read."""
    from .cgi.acting import direction as dirn  # noqa: PLC0415 - the acting sheets are the 3D pipeline's
    try:
        return [str(c) for c in dirn.direction_for(p, s.id).characters]
    except Exception:  # noqa: BLE001 - no sheet: the words alone choose the stills
        return []


def handled(p: Project, s: Shot) -> list[str]:
    """The props someone in the shot holds or works on that have a still of their own: the shot is about them
    whether its words name them or not ("traces the gold seam" is the bowl's)."""
    d, _ = _acting(p, s)
    stills = {r.stem.split("_")[0].lower() for r in p.references()}
    return list(dict.fromkeys(a["prop"] for a in (d.actions if d else []) if a.get("who") and a.get("prop") in stills))


def hands_only(p: Project, s: Shot) -> bool:
    """An insert shows hands and things, no one's face."""
    d, _ = _acting(p, s)
    return bool(d and d.camera.framing == "INSERT")


def _is_box(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(n, (int, float)) for n in v)


def _said(words: str, terms) -> bool:
    return any(re.search(rf"\b{re.escape(str(t).lower())}\b", words) for t in terms or [])


def sheet_views(entry, words: str, facing: str | None = None, timed: list | None = None) -> list:
    """The boxes a sheet is cut to for a shot (engines.ai_finish.crops): one box; or a list of views, each a
    box, used always, or {"box": [...], "match": [words]}, used when the shot's words say one of them (her
    sheet's "laughing with flour on her nose" close-up for "Tsumugi laughing, flour on her nose"). A view may
    say which way the character faces in it ("facing": ["side"], the sheet's profile): it is used when the
    shot sees her that way (guide_seen's facing; none known: front), as an animator turns to the model sheet's
    view that matches the drawing; if none fits, the views that say no way. In the list's order; None (the
    whole sheet) when nothing is given or nothing applies. Seen from behind, no view at all ([]): given her
    face for a back, the model put the face on someone else (1-11, 7 Dec: the grandmother came out with the
    girl's face, and the girl, from behind, as a pot of rice). Given the character's acting through the shot
    (timed: acting_times), the expression panels it matches come in order of how long it shows each face, the
    face held longest first: one still is painted into the whole clip, so it should be the face the clip shows
    most, and a brief beat is the prompt's to carry (acting_line). Ties keep the sheet's order."""
    if facing == "back":
        return []
    if not entry:
        return [None]
    if _is_box(entry):
        return [entry]

    def fits(v, way: bool) -> bool:
        if _is_box(v):
            return True
        if not isinstance(v, dict) or (v.get("match") and not _said(words, v["match"])):
            return False
        return not way or not v.get("facing") or (facing or "front") in v["facing"]
    chosen = [v for v in entry if fits(v, True)]
    if not any(isinstance(v, dict) and v.get("facing") and fits(v, True) for v in entry):
        chosen = [v for v in entry if fits(v, True) and not (isinstance(v, dict) and v.get("facing"))] or \
            [v for v in entry if fits(v, False)]
    if timed:
        def held(v) -> float:                 # how long the acting shows this panel's face; a view comes first
            if not (isinstance(v, dict) and v.get("match")):
                return float("inf")
            return sum(t for w, t in timed if _said(w, v["match"]))
        chosen = sorted(chosen, key=held, reverse=True)
    return [v if _is_box(v) else v["box"] for v in chosen] or [None]


def finish_subjects(p: Project, s: Shot) -> list[Path]:
    """The sheets a shot's finish is about: those its words name and everyone in its 3D render (finish_cast),
    characters first; never the style still (a whole scene, whose people are not the film's cast)."""
    words = s.shot.lower()
    cast = [c for c in finish_cast(p, s) + handled(p, s) if not re.search(rf"\b{re.escape(c.lower())}\b", words)]
    named = replace(s, shot=f"{s.shot} {' '.join(cast)}") if cast else s
    return [r for r in p.refs_for(named, limit=len(p.references())) if not r.stem.lower().startswith("style")]


EXPRESSION = {                 # a beat's feeling, as the face shows it (the storyboard's acting notes)
    "neutral": "calm",
    "joy": "a bright, open smile",
    "sorrow": "sorrow",
    "tenderness": "tender and warm",
    "wonder": "wide-eyed wonder",
    "fear": "afraid, eyes wide",
    "resolve": "quiet resolve",
    "curiosity": "curious, eyes bright",
    "surprise": "surprised",
    "anger": "anger",
    "bittersweet": "a bittersweet smile",
}
QUIET = re.compile(r"\b(quiet|quietly|low|murmur\w*|whisper\w*|soft\w*|almost to herself|under (?:her|his) breath)\b",
                   re.I)


def _acting(p: Project, s: Shot):
    """The shot's acting sheet (beats) and its lines, or nothing when they cannot be read."""
    from .audio import dialogue  # noqa: PLC0415
    from .cgi.acting import direction as dirn  # noqa: PLC0415
    try:
        return dirn.direction_for(p, s.id), dialogue.lines_for(p, s.id)
    except (KeyError, ValueError, OSError, StopIteration):
        return None, []


def _face(b) -> str:
    """A beat's face: its feeling as the face shows it, held in where the beat holds it in, and the small smile
    of a warm beat played fully."""
    face = EXPRESSION.get(b.emotion, b.emotion)
    if b.restraint >= 0.6:
        wet = b.emotion in ("sorrow", "bittersweet")        # as the 3D's face does it (acting/retarget.micro)
        return face + " held in" + (", lips trembling, eyes glistening" if wet else "")
    if b.emotion in ("tenderness", "wonder") and b.intensity >= 0.6:
        return face + ", a small smile"
    return face


def acting_times(p: Project, s: Shot) -> dict[str, list[tuple[str, float]]]:
    """Each character's acting through the shot: for each of their beats, its words (the face it shows, its
    feeling and action, and the feeling and delivery of their lines said in it) and how long it holds, to their
    next beat or the shot's end. A character with lines and no beats: the lines' words, held for no time."""
    d, lines = _acting(p, s)
    if d is None:
        return {}
    out: dict[str, list[tuple[str, float]]] = {}
    for who in d.characters:
        own = [ln for ln in lines if ln.who == who]
        beats = sorted((b for b in d.beats if b.who in ("", who)), key=lambda b: b.t)
        timed = [(f"{ln.emotion} {ln.delivery}".lower(), 0.0) for ln in own] if not beats else []
        for i, b in enumerate(beats):
            end = beats[i + 1].t if i + 1 < len(beats) else max(float(s.seconds), b.t)
            said = [f"{ln.emotion} {ln.delivery}" for ln in own if (i == 0 or ln.at >= b.t) and
                    (ln.at < end or i + 1 == len(beats))]
            timed.append((" ".join([_face(b), b.emotion, b.action, *said]).lower(), end - b.t))
        out[who] = timed
    return out


def acting_words(p: Project, s: Shot) -> dict[str, str]:
    """Each character's words for this shot: the shot's own, and the words of their acting through it
    (acting_times). A sheet's expression panels (sheet_views: "sad, eyes wet", "gentle smile") are matched by
    these, as an animator turns to the expression sheet the cut's acting calls for: matched by the shot's one
    line alone ("Two-shot: Sayo hands her the bowl"), none of Sayo's expressions reached 1-11, where she speaks
    of the bowl's breaking with sorrow held in, then lifts her eyes to the child with a small smile."""
    base = s.shot.lower()
    return {who: f"{base} {' '.join(w for w, _ in timed)}" for who, timed in acting_times(p, s).items()}


def _during(beats: list, window: tuple[float, float] | None) -> list:
    """The beats that play in `window` (seconds): those that start in it, and the one already on as it begins. A
    beat that starts in its last moments belongs to what follows."""
    beats = sorted(beats, key=lambda b: b.t)
    if window is None:
        return beats
    t0, t1 = window
    on = [b for b in beats if b.t <= t0 + 0.05]
    return on[-1:] + [b for b in beats if t0 + 0.05 < b.t < t1 - 0.25]


def acting_line(p: Project, s: Shot, seen: dict, shown: set[str], window: tuple[float, float] | None = None) -> str:
    """The acting, for the faces the camera sees (not those seen from behind): each beat's feeling as the face
    shows it, held in where the sheet holds it in, and whom or what they look at when it is in the frame, and
    who speaks. The depth guide has a head's shape and turn, not its face, and the prompt said nothing of the
    acting: every finish gave a pleasant, generic smile, whatever the beat (1-11's sorrow held in, then the
    warmth as Sayo lifts her eyes to the child). `window`: only what plays in those seconds of the shot, for one
    of the clips a long shot is painted in: told the whole shot's acting, each clip played all of it, and Sayo was
    still worried in the beat where she smiles (1-11, 12 Dec)."""
    d, lines = _acting(p, s)
    if d is None:
        return ""
    f = seen.get("facing")
    facing: dict = f if isinstance(f, dict) else {}
    out = []
    for who in d.characters:
        if facing.get(who) == "back" or (shown and who not in shown and who not in seen):
            continue
        parts: list[str] = []
        for b in _during([b for b in d.beats if b.who in ("", who)], window):
            face = _face(b)
            look = b.gaze.lower()
            if look in d.characters and look != who:
                face += f", looking at {look.title()}"
            elif look in d.props and isinstance(seen.get(look), (int, float)) and seen[look] > 0:
                face += f", looking at the {look}"
            elif look in ("down", "up", "away"):
                face += f", looking {look}"
            if not parts or parts[-1] != face:
                parts.append(face)
        said = [ln for ln in lines if ln.who == who and ln.on_screen and not ln.nonverbal
                and (window is None or window[0] - 2.0 <= ln.at < window[1])]      # a line lasts a few seconds
        if not parts and not said:
            continue
        line = f"{who.title()}: {'; then '.join(parts)}." if parts else ""
        if said:
            quiet = all(ln.restraint >= 0.5 or QUIET.search(ln.delivery) for ln in said)
            line += f" {who.title()} speaks{' quietly' if quiet else ''}."
        out.append(line.strip())
    return f"Acting: {' '.join(out)}" if out else ""


def hands_line(p: Project, s: Shot, seen: dict, shown: set[str]) -> str:
    """What the hands of a person seen from behind do, from the acting's holds and gives (the ones the 3D poses
    the arms by). A back has no face to act with and the model sheets have no back view: all the finish had of
    Tsumugi reaching for the bowl was a sleeve ending in a stub in the depth guide, and it painted two rolling
    pins (1-11, frames 66-78). Said only for a prop the camera sees and for a person the guide shows turned away;
    a person whose face is shown has her sheet's views and her acting line."""
    f = seen.get("facing")
    facing: dict = f if isinstance(f, dict) else {}
    away = {n for n in shown if facing.get(n) == "back"}
    if not away:
        return ""
    d, _ = _acting(p, s)
    if d is None:
        return ""
    from .cgi.acting import holds  # noqa: PLC0415
    out: list[str] = []
    for a in d.actions:
        prop, who, to = a.get("prop", ""), a.get("who", ""), a.get("to", "")
        if a.get("do") not in holds.HELD or not (isinstance(seen.get(prop), (int, float)) and seen[prop] > 0):
            continue
        thing = f"the {prop.replace('_', ' ')}"
        if a["do"] == "give":
            if to in away:
                out.append(f"{to.title()}'s two bare hands take {thing} from {who.title()}, then hold it.")
            if who in away:
                out.append(f"{who.title()}'s two bare hands hold out {thing} to {to.title()}.")
        elif who in away:
            out.append(f"{who.title()}'s two bare hands hold {thing}.")
    return " ".join(dict.fromkeys(out))


WORKING = {      # what hands do to a prop (staging/hands.py), as the finish is told it
    "strike": "{who} swings {thing} with both hands round its handle.",
    "turn": "{who}'s two bare hands fold {thing} over, fingers under its edge.",
    "present": "{who}'s open hand offers each dish of {thing} in turn, palm up.",
    "shape": "{who}'s two bare hands roll {thing}, small enough to hide in one hand, between the palms.",
    "trace": "The tip of {who}'s index finger moves along the gold seam of {thing}, held in the other hand.",
}


POUNDED = "The rice is one soft sticky mass: it dents deep under the mallet, bulges round it and clings as it lifts."


def work_line(p: Project, s: Shot, seen: dict) -> str:
    """What working hands do (the acting sheet's strike by someone, turn, shape and trace), said for the props the
    camera sees: the 3D shows the hands doing it, and the words say the same."""
    d, _ = _acting(p, s)
    if d is None:
        return ""
    out = [WORKING[a["do"]].format(who=a["who"].title(), thing=f"the {a['prop'].replace('_', ' ')}")
           for a in d.actions if a.get("do") in WORKING and a.get("who")
           and isinstance(seen.get(a.get("prop")), (int, float)) and seen[a["prop"]] > 0]
    if any(a.get("do") == "strike" for a in d.actions) and isinstance(seen.get("rice"), (int, float)) and seen["rice"]:
        out.append(POUNDED)
    return " ".join(dict.fromkeys(out))


def head_of(box):
    """A standing figure's box cut to her head and collar, for a shot of her face: shown her full length for one, the
    finish stood a small whole girl inside the big face the guide gave it (1-16)."""
    x, y, w, h = box
    return [x, y, w, round(h * 0.45, 4)] if h > 2 * w else box


def finish_refs(p: Project, s: Shot, cfg: dict) -> list[Path]:
    """The stills a shot's finish is painted from: its subjects (finish_subjects), at most max_refs. A
    character the render shows must be painted from her sheet. A character sheet is cut to its views for this
    shot (sheet_views), so the model sees one person: her whole figure turned the way the camera sees her, and
    the close-up that fits the moment, whose details (flour on her nose) are then hers from the first frame
    rather than added partway. Each subject's first view comes before anyone's second, so a two-shot shows both
    people. Someone seen from behind gets no still: the who line says how she looks."""
    crops = cfg.get("crops") or {}
    words = s.shot.lower()
    acted, timed = acting_words(p, s), acting_times(p, s)     # each character's expression panels, by her acting
    way = guide_seen(p, s.id).get("facing")
    facing: dict = way if isinstance(way, dict) else {}
    views = []
    insert = hands_only(p, s)
    d, _ = _acting(p, s)
    close = d is not None and d.camera.framing in ("CU", "ECU")
    for r in finish_subjects(p, s):
        who = r.stem.split("_")[0].lower()
        entry = crops.get(r.stem)
        if insert and isinstance(entry, list) and not _is_box(entry):    # hands at work: her figure, for her sleeves
            entry = [v for v in entry if not (isinstance(v, dict) and v.get("match"))]      # and skin, never a face
        boxes = sheet_views(entry, acted.get(who, words), facing.get(who), timed.get(who))
        if close and who in facing:
            boxes = [head_of(b) if b else b for b in boxes]
        if boxes:
            views.append([crop_ref(p, r, b) if b else r for b in boxes])
    out = [v[k] for k in range(max((len(v) for v in views), default=0)) for v in views if k < len(v)]
    return out[: int(cfg.get("max_refs", 2))]


SEEN_MIN = 0.005          # a thing covering less of the frame than this is not named in the finish's prompt


def guide_seen(p: Project, shot_id: str) -> dict:
    """What the camera sees in the shot's newest whole render with guides (cgi render --guides writes it
    beside the clip: <shot>[-preview].seen.json): each object's share of the frame, and the sky's."""
    folder = cgi_config.work_dir(p, cgi_config.settings(p), shot_id)
    found = [f for f in (folder / f"{shot_id}.seen.json", folder / f"{shot_id}-preview.seen.json") if f.exists()]
    try:
        return json.loads(max(found, key=lambda f: f.stat().st_mtime).read_text(encoding="utf-8")) if found else {}
    except (OSError, ValueError):
        return {}


HEAD_MIN = 0.6            # a thing at rest that shows less than this of its head (guides.HEADS) is said as it rests,
HANDLE_ONLY = 0.15        # and one that shows next to none of it as a handle
PLACED = ("moon",)        # what the finish is told the place of: a pale disc in the depth guide can be anything


def place_words(where: list) -> str:
    """Where in the frame a thing is, and whether it climbs, from the guides' [first, last] [across, down]."""
    (_, v0), (u, v) = where
    across = "at the left" if u < 0.36 else "at the right" if u > 0.64 else "in the middle"
    height = "high" if v < 0.34 else "low" if v > 0.6 else "halfway up"
    return f"{'rising, ' if v0 - v > 0.08 else ''}{height} {across} of the picture"


PROMPT_UNITS = 385        # words and marks the finish reads of a prompt: its text model stops at 512 tokens, about
                          # 1.3 to a word, and what comes after is never seen


FAR = ("islet", "pines", "ridges", "terraces", "eaves", "racks", "floor", "sky")   # named last of all: far off, or
#                         plain in the guide. Unsaid, what stands near is made up: a vase of grass became a lamp (1-04)


def units(text: str) -> int:
    """How long a prompt is, in words and marks."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def in_frame(p: Project, s: Shot, cfg: dict, seen: dict, people: set[str], room: int | None = None) -> str:
    """The things the camera sees, largest first, in engines.ai_finish.things' words (a set piece's own
    material first: floor.snow), leaving out the people the prompt already describes. A thing whose head is hidden
    is said by what shows (mallet.handle): told of a mallet's thick head where only its handle stood in the guide,
    the finish put one on the rising moon. The moon is said with its place, for the same reason.
    room: the words left for it (PROMPT_UNITS). Over that, the longest descriptions are cut to their first clause,
    then the smallest things go, but not the moon, the lantern or what hands are using."""
    things = cfg.get("things") or {}
    scene = p.scene_of(s)[0] or ""
    from .cgi.plan import set_for  # noqa: PLC0415 - the 3D pipeline's sets
    material = {pc["kind"]: pc.get("material") for pc in set_for(p, scene).get("pieces", [])}
    heads, where = seen.get("heads") or {}, seen.get("where") or {}
    d, _ = _acting(p, s)
    used = {a.get("prop") for a in d.actions} if d is not None else set()       # swung, it is seen whole in turn

    def words(name: str) -> str:
        head = 1.0 if name in used else heads.get(name, 1.0)
        part = "handle" if head < HANDLE_ONLY else "rest" if head < HEAD_MIN else material.get(name)
        say = things.get(f"{name}.{part}") or things.get(name) or name.replace("_", " ")
        return f"{say} {place_words(where[name])}" if name in PLACED and name in where else say

    say = {name: words(name) for name, share in seen.items()
           if isinstance(share, (int, float)) and share >= SEEN_MIN and name not in people}

    def line() -> str:
        return f"In the frame: {', '.join(dict.fromkeys(say.values()))}." if say else ""

    if room is not None:
        for name in sorted(say, key=lambda n: -units(say[n])):
            if units(line()) <= room:
                break
            first = say[name].split(", ")[0]
            say[name] = f"{first} {place_words(where[name])}" if name in PLACED and name in where and \
                not first.endswith("picture") else first
        spare = [n for n in reversed(say) if n not in used and n not in (*PLACED, "lantern")]
        for name in sorted(spare, key=lambda n: n not in FAR):
            if units(line()) <= room:
                break
            del say[name]
    return line()


FINISH_OVERLAP = 5         # frames a chained finish clip shares with the one before (worker.FINISH_OVERLAP)


def finish_windows(s: Shot, cfg: dict) -> list[tuple[float, float]]:
    """The seconds of the shot each clip of its finish covers (the worker's own clips: 81 frames, chained)."""
    fps = int(cfg.get("fps", 16))
    out, start = [], 0
    for n in wan_segments(float(s.seconds), fps, int(cfg.get("max_frames", 81)), overlap=FINISH_OVERLAP):
        out.append((start / fps, (start + n) / fps))
        start += n - FINISH_OVERLAP
    return out


FACE_WORDS = re.compile(r"\b(face|eyes?|cheeks?|mouth|smile|nose|brows?)\b", re.IGNORECASE)
FRONT_HAIR = re.compile(r" with an? [^,.]*\b(fringe|bangs)\b", re.IGNORECASE)


def from_behind(words: str) -> str:
    """Who someone is, without what only her front shows. Told of Sayo's "deeply lined kind face" in a shot from
    behind (1-14), the finish painted that face on the back of her head."""
    kept = [w for w in re.split(r", (?=an? )", FRONT_HAIR.sub("", words).rstrip(".")) if not FACE_WORDS.search(w)]
    return ", ".join(kept) + "."


MOON_WORDS = ((re.compile(r"\bmoonlight\b", re.I), "light"), (re.compile(r"\bmoonlit\b", re.I), "silver-lit"),
              (re.compile(r"\bpoint of moon\b", re.I), "point of light"),
              (re.compile(r"\bthe moon reflected\b", re.I), "light reflected"))


def without_moon(words: str) -> str:
    """The moon's light, for a shot the moon is not in. "Silver moonlight" was enough for a finish to paint a moon in
    the sky behind Tsumugi, who looks up at it in front of her (1-16, 2 Jan)."""
    for pattern, instead in MOON_WORDS:
        words = pattern.sub(instead, words)
    return words


HAIR_WORDS = re.compile(r"\b(hair|bob|bun|braids?|ponytail)\b", re.IGNORECASE)


def hands_words(words: str) -> str:
    """Who someone is, for a shot of only her hands: her age and her clothes, whose sleeves are in it. Told of
    her hair and her face too, 1-12's key frames showed a whole girl sitting in the bowl she holds."""
    name, colon, looks = words.rstrip(".").partition(": ")
    if not colon:
        return words
    kept = [w for w in re.split(r", (?=an? )", looks) if not FACE_WORDS.search(w) and not HAIR_WORDS.search(w)]
    return name + (": " + ", ".join(kept) if kept else "") + "."


def finish_prompt(p: Project, s: Shot, cfg: dict, refs: list[Path], window: tuple[float, float] | None = None) -> str:
    """The finish's prompt: its own look (engines.ai_finish.style, in place of style.txt, which describes the
    3D render's toon look), where the scene is (engines.ai_finish.place: the film's own geography, so what the
    finish paints is of that place), the scene's light (engines.ai_finish.light), the shot, what the camera actually
    sees (guide_seen), the acting of the faces it sees (acting_line) and who each of its stills shows
    (engines.ai_finish.who). Only what the 3D render
    shows is named: given the whole scene's words ("a farmhouse above rice terraces, paper lanterns lit"),
    the model painted a house and a lantern into a close-up whose camera sees only the sea and the sky.
    Who is turned away (guide_seen's facing) is said too: told nothing, the finish turned a girl seen from
    behind round to face the camera. A render from before the guides reported what they see keeps the
    scene's words."""
    who = cfg.get("who") or {}
    names = dict.fromkeys([r.name.split(".")[0] for r in refs] + [r.stem for r in finish_subjects(p, s)])
    people = "\n".join(who[n] for n in names if n in who)
    seen = guide_seen(p, s.id)
    if not seen:
        return p.prompt(s, extra=people, style=cfg.get("style"))
    own = p.prompts_dir / f"{s.id}.txt"
    shot = own.read_text(encoding="utf-8").strip() if own.exists() else s.shot
    scene = p.scene_of(s)[0] or ""
    light = (cfg.get("light") or {}).get(scene, "")
    place = (cfg.get("place") or {}).get(scene, "")
    shown = {n.split("_")[0] for n in names if n in who}
    facing = seen.get("facing")
    turned: dict[str, str] = facing if isinstance(facing, dict) else {}
    insert, cast_names = hands_only(p, s), set(finish_cast(p, s))
    people = "\n".join(hands_words(who[n]) if insert and n.split("_")[0] in cast_names else
                       from_behind(who[n]) if turned.get(n.split("_")[0]) == "back" else who[n]
                       for n in names if n in who)
    ways = {"back": "is seen from behind: the back of the head and the hair, no face", "side": "is seen in profile"}
    turns = " ".join(f"{n.title()} {ways[w]}." for n in sorted(shown) if (w := turned.get(n, "")) in ways)
    if insert:                                       # no face in it: said, and no face's acting
        cast = [c.title() for c in finish_cast(p, s) if c in seen]
        turns = f"Only {' and '.join(cast)}'s hands and arms are in the frame, no face." if cast else ""
    turns = " ".join(x for x in (turns, hands_line(p, s, seen, shown), work_line(p, s, seen)) if x)
    acting = "" if insert else acting_line(p, s, seen, shown, window)
    # The look in words about skin and hair says nothing to a shot with nobody in it, and no character's sheet carries
    # it there: the finish drew 1-13 as flat 2D and 1-10 as a photograph, in one scene of a 3D film.
    empty = not shown and not insert and not any(c in seen for c in finish_cast(p, s))
    words = f"style_{cfg['look']}" if cfg.get("look") else "style"          # look "anime3d" is style_anime3d, and
    look = (empty and cfg.get(f"{words}_nobody")) or cfg.get(words) or ""  # style_anime3d_nobody where it has one
    # Who they are comes before what is round them. It came last, and once the frame was full the end was past what
    # the text model reads: a Sayo with no "grandmother, silver hair" came out young and dark (1-04, 30 Dec).
    if not seen.get("moon"):
        light, shot = without_moon(light), without_moon(shot)
    said = [x for x in (look.strip(), place, light, shot, people, turns, acting) if x]
    frame = in_frame(p, s, cfg, seen, shown, room=max(0, PROMPT_UNITS - units("\n".join(said))))
    return "\n".join([*said, frame] if frame else said)


def _finish_key(p: Project, s: Shot, idx: int, clip: Path, engine: str = FINISH, control: str | None = None) -> str:
    """A finish is one shot, one try, one prompt, one guide clip and one set of stills: a new render,
    prompt or still is a new job. A variant engine's finish is its own job."""
    cfg = finish_config(p, engine)
    refs = finish_refs(p, s, cfg)
    stills = ",".join(_fingerprint(r) for r in refs)
    tail = "" if engine == FINISH else f"|{engine}"
    said = "|".join(dict.fromkeys([finish_prompt(p, s, cfg, refs), *clip_prompts(p, s, cfg, refs)]))
    return job_key(s.id, "finish", idx, f"{said}|{control or cfg.get('control', 'depth')}"
                                        f"|{_fingerprint(clip)}|{stills}{tail}")


def clip_prompts(p: Project, s: Shot, cfg: dict, refs: list[Path]) -> list[str]:
    """Each clip's own prompt, for a shot painted in more than one: the shot's, with the acting that plays in the
    clip (acting_line's window). Empty for a shot of one clip."""
    windows = finish_windows(s, cfg)
    return [finish_prompt(p, s, cfg, refs, w) for w in windows] if len(windows) > 1 else []


def sheets_missing(p: Project, s: Shot, refs: list[Path]) -> bool:
    """Whether the finish would have to make someone up: no stills are approved at all, or a person whose face the
    camera sees has none among `refs`. A shot with nobody in it (an insert of pampas grass, the moon) needs none,
    nor does a person seen from behind, for whom a sheet's face is left out on purpose (sheet_views)."""
    if not p.references():
        return True
    if refs:
        return False
    seen = guide_seen(p, s.id)
    way = seen.get("facing")
    facing: dict = way if isinstance(way, dict) else {}
    return any(facing.get(c) != "back" for c in finish_cast(p, s) if not seen or c in seen)


KEYS = "keys"             # style_bible/keys: each shot's key frame, <shot>.png, and keys.json, the staging it is of


def _staging(p: Project, shot_id: str) -> str:
    """What a key frame was painted over: the shot's own acting sheet. Staged anew, its key frame is out of date."""
    f = p.style_bible / "acting.json"
    sheet = (json.loads(f.read_text(encoding="utf-8")).get("shots") or {}).get(shot_id) if f.exists() else None
    return hashlib.sha1(json.dumps(sheet, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def key_frame(p: Project, shot_id: str) -> Path | None:
    """The shot's key frame: the picture its finish starts from; None without one, or when its staging has changed."""
    picture, book = p.style_bible / KEYS / f"{shot_id}.png", p.style_bible / KEYS / "keys.json"
    if not picture.exists() or not book.exists():
        return None
    return picture if json.loads(book.read_text(encoding="utf-8")).get(shot_id) == _staging(p, shot_id) else None


def set_key(p: Project, shot_id: str, picture: Path | None) -> str:
    """Keep `picture` as the shot's key frame (None: forget it)."""
    s = p.shot(shot_id)
    folder = p.style_bible / KEYS
    folder.mkdir(parents=True, exist_ok=True)
    f, target = folder / "keys.json", folder / f"{s.id}.png"
    book = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if picture is None:
        target.unlink(missing_ok=True)
        book.pop(s.id, None)
    else:
        shutil.copyfile(picture, target)
        book[s.id] = _staging(p, s.id)
    f.write_text(json.dumps(book, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return f"{s.id}: {'no key frame' if picture is None else 'its finish starts from ' + p.rel(target)}"


def finish_spec(p: Project, s: Shot, idx: int, clip: Path, engine: str = FINISH,
                control: str | None = None) -> dict | None:
    """The job that finishes `s` from its guide clip: None while someone in it has no reference still."""
    cfg = finish_config(p, engine)
    refs = finish_refs(p, s, cfg)
    if sheets_missing(p, s, refs):
        return None
    spec = _spec(p, s, "finish", idx, finish_prompt(p, s, cfg, refs), control=p.rel(clip), engine=engine,
                 media="video", refs=[p.rel(r) for r in refs])
    each = clip_prompts(p, s, cfg, refs)
    if each:                                         # a shot of several clips: each has the acting of its seconds
        spec["clip_prompts"] = each
    people = people_clip(p, s.id, clip)
    if people is not None:                           # where the people are: the worker holds the 3D on the rest
        spec["people"] = p.rel(people)
    if cfg.get("colour_start") is not None:          # the 3D's own colours, for the finish to start from
        render = clip.with_name(f"{clip.name.split('.')[0]}.mp4")
        if render.exists():
            spec["colours"] = p.rel(render)
    key = key_frame(p, s.id)
    if key is not None:                              # its approved first frame: who is who is settled there
        spec["first"] = p.rel(key)
    camera = guide_seen(p, s.id).get("camera")
    if isinstance(camera, dict):                     # the 3D camera's lens and focus: the compositing pass's
        spec["camera"] = camera
    scales = still_strengths(p, s, cfg, refs)
    if scales:
        spec["ref_scales"] = scales
    spec["key"] = _finish_key(p, s, idx, clip, engine, control)
    return spec


def still_strengths(p: Project, s: Shot, cfg: dict, refs: list[Path]) -> list[float] | None:
    """Each still's strength in the finish, when props have their own (prop_conditioning_scale): a character's
    sheet (its name starts with one of cgi.characters: tsumugi_ch1) at ref_conditioning_scale (null: the guide's
    conditioning_scale), anything else's (a bowl, a house) at prop_conditioning_scale. As a layout sets a prop's
    size and its sheet only its design, the 3D gives a prop its place and size and the still its look: at a
    character's strength the bowl was pasted at its still's own size, as big as the grandmother, floating
    beside her (1-11, 8 Dec). None while props have no strength of their own."""
    prop = cfg.get("prop_conditioning_scale")
    if prop is None or not refs:
        return None
    person = cfg.get("ref_conditioning_scale")
    person = float(cfg.get("conditioning_scale", 1.0) if person is None else person)
    cast = {str(c).lower() for c in (p.config.get("cgi", {}).get("characters") or {})}
    return [person if r.name.split(".")[0].split("_")[0].lower() in cast else float(prop) for r in refs]


def people_clip(p: Project, shot_id: str, clip: Path) -> Path | None:
    """The people pass rendered with a guide clip (<shot>[-preview].people.mp4 beside <shot>[-preview].depth.mp4):
    None for a render made before the pass existed, or one older than the guide (another render's)."""
    stem = clip.name.split(".")[0]
    mask = clip.with_name(f"{stem}.people.mp4")
    if not mask.exists() or mask.stat().st_mtime < clip.stat().st_mtime - 3600:
        return None
    return mask


def finish_state(p: Project, led: Ledger, s: Shot) -> str:
    """Where a shot's AI finish stands, for its current guided render and prompt: no_render, in_batch,
    done, needs_human or needed. A finish of an older render does not count."""
    jobs = led.jobs(s.id, "finish")
    if any(j["status"] == "pending" for j in jobs):
        return "in_batch"
    clip = guide_clip(p, s.id, p.engine(FINISH).get("control", "depth"))
    if clip is None:
        return "no_render"
    current = [j for j in jobs if j["key"] == _finish_key(p, s, j["idx"], clip)]
    if any(j["status"] == "done" and j["verdict"] != "fail" for j in current):
        return "done"
    tries = sum(1 for j in current if j["status"] == "failed" and not not_a_failure(j["note"]))
    if tries >= p.config.get("kaggle", {}).get("max_failures_per_shot", 2):
        return "needs_human"
    return "needed"


def finish(p: Project, led: Ledger, ex, chapter: int, only: str | None = None) -> dict:
    """One AI finish per chosen shot that has a render with its guide (see finish_state)."""
    cfg = p.engine(FINISH)
    if not cfg:
        raise ValueError(f"no engines.{FINISH} in the film's config.json: the AI finish is not set up")
    control = cfg.get("control", "depth")
    made, deferred, no_render, no_refs, human = 0, 0, [], [], []
    for s in finish_shots(p, chapter, only):
        st = finish_state(p, led, s)
        if st == "no_render":
            no_render.append(s.id)
        elif st == "needs_human":
            human.append(s.id)
        if st != "needed":
            continue
        clip = guide_clip(p, s.id, control)
        assert clip is not None                          # finish_state found it
        spec = finish_spec(p, s, len(led.jobs(s.id, "finish")), clip)
        if spec is None:                                 # the look comes from the approved stills (gate 1)
            no_refs.append(s.id)
            continue
        r = ex.submit(p, led, s, spec, 0.0)
        made += r in ("made", "queued")
        deferred += r == "deferred"
    return {"made": made, "deferred": deferred, "no_render": no_render, "no_reference_stills": no_refs,
            "needs_human": human}


def upscale(p: Project, led: Ledger, ex, chapter: int, only: str | None = None) -> dict:
    """Send approved takes, keyframes and mouth shapes to 4K. Needs the animatic approved (gate 3)."""
    if not led.approved(chapter, "animatic"):
        raise PermissionError(f"chapter {chapter} animatic is not approved (gate 3)")
    made, deferred = 0, 0
    for s in p.chapter(chapter):
        if only and s.id != only:
            continue
        if upscale_state(p, led, s) != "needed":
            continue
        for slot, src in enumerate(upscale_sources(p, led, s)):
            found = _attempt_key(p, led, s, "upscale", slot, src["key"])
            if found is None or found[2] is not None:
                continue
            key, idx, _ = found
            media = "video" if src["kind"] == "take" else "image"
            spec = _spec(p, s, "upscale", idx, src["key"], source=src["path"], media=media,
                         source_key=src["key"], ext=".mp4" if media == "video" else ".png")
            spec["key"] = key
            r = ex.submit(p, led, s, spec, 0.0)
            made += r in ("made", "queued")
            deferred += r == "deferred"
    return {"made": made, "deferred": deferred}


# ---------------------------------------------------------------- reporting
def review_queue(p: Project, led: Ledger, chapter: int) -> list[dict]:
    """Everything a critic still has to look at."""
    out = []
    for r in p.refs_missing(chapter):
        if ref_state(p, led, r) == "review":
            for j in led.jobs(ref_shot(r["name"]).id, "ref"):
                if j["status"] == "done" and j["verdict"] is None:
                    out.append({"key": j["key"], "what": "ref", "shot": r["name"], "type": "Ref", "path": j["path"]})
    for s in p.chapter(chapter):
        st = state(p, led, s)
        kind = {"keyframes_review": "keyframe", "take_review": "take"}.get(st)
        if not kind:
            continue
        for j in led.jobs(s.id, kind):
            if j["status"] == "done" and j["verdict"] is None:
                out.append({"key": j["key"], "what": kind, "shot": s.shot,
                            "type": s.type, "path": j["path"]})
    return out


def status(p: Project, led: Ledger, chapter: int | None) -> dict:
    counts: dict[str, int] = {}
    four_k: dict[str, int] = {}
    for s in p.chapter(chapter):
        st = state(p, led, s)
        counts[st] = counts.get(st, 0) + 1
        u = upscale_state(p, led, s)
        four_k[u] = four_k.get(u, 0) + 1
    return {"states": counts, "4k": four_k, "spent": led.spent(chapter),
            "spent_total": led.spent(), "total_cap": led.total_cap,
            "chapter_cap": led.chapter_caps.get(chapter) if chapter else None,
            "pending_jobs": [j["key"] for j in led.pending()]}


__all__ = ["BudgetExceeded", "SyncExecutor", "BatchExecutor", "keyframes", "video", "upscale",
           "state", "upscale_state", "status", "review_queue", "open_ledger", "out_path"]
