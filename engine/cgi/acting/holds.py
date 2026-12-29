"""Props in hands: who holds what, and when it passes from one pair of hands to another.

In a studio the layout artist reads the storyboard's notes ("she hands her the bowl") and stages them: the prop
is drawn in the hands, at its size, before anyone animates or paints. The paint department never decides
where a prop is. Here the AI finish is the paint: when the words said Sayo hands Tsumugi the bowl but the 3D
had the bowl on the porch floor and both pairs of hands empty, every finish invented its own bowl (in her hands,
floating beside her, as big as she is). So the acting sheet's props get two actions, staged by the 3D:

    {"prop": "bowl", "do": "hold", "who": "sayo"}                 in her hands the whole shot
    {"prop": "bowl", "do": "hold", "who": "sayo", "at": 1.5}      picked up at 1.5 s from its place in the set
    {"prop": "bowl", "do": "give", "who": "sayo", "to": "tsumugi", "at": 2.6, "until": 3.6}
                                                                  hers until 2.6 s, Tsumugi's from 3.6 s

A hand-written sheet can give them; where it gives none for a prop, they are read from the beats and the shot's
description (infer), as a layout artist reads the board: in a clause, a verb of hands before the prop (or "it",
just after the prop was named) acts on it. A giving verb, then a taking one by someone else, is a give; a giving
verb with someone in the shot to take it ("Sayo hands her the bowl") is a give to that person; any other verb of
hands (holds, holds out, carries, offers with no one to take it, lifts) is a hold. A prop that already moves (a
mallet that strikes, a lantern that sways), or that the sheet says is staged otherwise ("layout": {"bowl": "on
the table"}), is left as it is.
"""
from __future__ import annotations

import re

GIVE = re.compile(r"\b(offers?|offering|hands? (?:her|him|them|it|the|over)|gives?|giving|pass(?:es)?|passing)\b",
                  re.I)
TAKE = re.compile(r"\b(takes?|taking|took|receives?|receiving|accepts?|accepting|catch(?:es)?)\b", re.I)
HOLD = re.compile(r"\b(holds?|holding|carr(?:y|ies|ying)|cradl(?:e|es|ing)|clutch(?:es|ing)?|grips?|gripping|"
                  r"lifts?|lifting|raises?|raising|picks? up)\b", re.I)
IN_HANDS = re.compile(r"\bin (?:her|his|their|both) hands\b", re.I)
PICK = re.compile(r"\b(lifts?|lifting|raises?|raising|picks? up)\b", re.I)    # from its place in the set
CLAUSE = re.compile(r"[;:.!?]")
OWN_MOTION = ("strike", "sway", "rise", "turn", "shape")   # a prop that moves on its own, or that hands work: not held
HELD = ("hold", "give")
PASS_SECONDS = 1.0                                       # a give with no taking beat: how long it takes


def _spans(text: str, prop: str, words: dict[str, str], it: bool) -> list[tuple[int, int]]:
    found = [m.span() for w, name in words.items() if name == prop
             for m in re.finditer(rf"\b{re.escape(w)}\b", text, re.I)]
    if it:
        found += [m.span() for m in re.finditer(r"\bit\b", text, re.I)]
    return sorted(found)


def named(text: str, prop: str, words: dict[str, str]) -> bool:
    return bool(text) and bool(_spans(text, prop, words, False))


def acts_on(text: str, prop: str, words: dict[str, str], it: bool = False) -> str | None:
    """How `text` puts `prop` in someone's hands: "give", "take", "hold", "pick" (a hold from its place in the
    set), or None. The verb must come before the prop in the same clause ("she holds the bowl"; not "the bowl
    holds a memory"), or the clause says it is in their hands. `it`: "it" may stand for the prop."""
    for clause in CLAUSE.split(text or ""):
        spans = _spans(clause, prop, words, it)
        if not spans:
            continue
        if IN_HANDS.search(clause):
            return "hold"
        start = spans[0][0]
        verbs = [(m.start(), kind) for kind, rx in (("give", GIVE), ("take", TAKE), ("hold", HOLD))
                 for m in rx.finditer(clause) if m.start() < start]
        if verbs:
            at, kind = max(verbs)                        # the verb nearest the prop
            if kind == "hold" and PICK.match(clause[at:]):
                return "pick"
            return kind
    return None


def explicit(d, prop: str) -> bool:
    return prop in (getattr(d, "layout", None) or {}) or any(
        a.get("prop") == prop and a.get("do") in (*HELD, *OWN_MOTION) for a in d.actions)


def infer(d, description: str, words: dict[str, str]) -> list[dict]:
    """Hold and give actions for the shot's props, read from its beats, then its description; each says where it
    was read ("from": "beats" or "description"). None for a prop the sheet already acts or stages, and none
    without someone in the shot to hold it."""
    out: list[dict] = []
    if not d.characters:
        return out
    beats = sorted((b for b in d.beats if b.action), key=lambda b: b.t)
    last_named: list[str | None] = []                    # the prop "it" stands for in each beat
    last = None
    for b in beats:
        last_named.append(last)
        hit = [pr for pr in d.props if named(b.action, pr, words)]
        last = hit[-1] if hit else last
    for prop in d.props:
        if explicit(d, prop):
            continue
        give = take = hold = None
        for b, before in zip(beats, last_named):
            kind = acts_on(b.action, prop, words, it=before == prop)
            who = b.who or d.characters[0]
            if kind == "give" and give is None:
                give = (who, b.t)
            elif kind == "take" and take is None and (give is None or who != give[0]):
                take = (who, b.t)
            elif kind in ("hold", "pick") and hold is None:
                hold = (who, b.t if kind == "pick" else 0.0)
        if give and take:
            out.append({"prop": prop, "do": "give", "who": give[0], "to": take[0], "at": give[1],
                        "until": round(max(take[1], give[1] + 0.4), 2), "from": "beats"})
            continue
        said = from_description(d, description, prop, words)
        if said and said["do"] == "give":
            if give:                                     # the beats time it: the giving beat, then a pass
                said.update(at=give[1], until=round(min(d.seconds, give[1] + PASS_SECONDS), 2))
            out.append(said)
        elif hold or give or take:
            who, t = (hold or give or take)              # type: ignore[misc]
            if take and not (hold or give):              # taken from where it lies: picked up then
                t = take[1]
            out.append({"prop": prop, "do": "hold", "who": who, "at": t, "from": "beats"})
        elif said:
            out.append(said)
    return out


def from_description(d, text: str, prop: str, words: dict[str, str]) -> dict | None:
    """A hold or give in the shot's description: "Sayo hands her the bowl" (a give to the other person in the
    shot), "child's hands holding out the bowl", "carries a tray" (holds)."""
    kind = acts_on(text, prop, words)
    if kind is None and not (named(text, prop, words) and re.search(r"\b(?:her|his|their|child's) hands\b", text,
                                                                     re.I)):
        return None
    who = next((c for c in d.characters if re.search(rf"\b{c}\b", text, re.I)), d.characters[0])
    others = [c for c in d.characters if c != who]
    to_someone = re.search(r"\b(?:hands?|gives?|pass(?:es)?) (?:her|him|them)\b|\bto (?:her|him)\b", text, re.I)
    if kind == "give" and to_someone and len(others) == 1:
        at = round(d.seconds * 0.45, 2)
        return {"prop": prop, "do": "give", "who": who, "to": others[0], "at": at,
                "until": round(min(d.seconds, at + PASS_SECONDS), 2), "from": "description"}
    return {"prop": prop, "do": "hold", "who": who, "at": 0.0, "from": "description"}


def apply(d, description: str, words: dict[str, str]):
    """`d` with the holds and gives it leaves open read from its beats and description (infer)."""
    found = infer(d, description, words)
    if found:
        d.actions = [*d.actions, *found]
    return d


def holders(d) -> set[str]:
    """Everyone who has a prop in their hands at some time in the shot."""
    out: set[str] = set()
    for a in d.actions:
        if a.get("do") in HELD:
            out.add(a.get("who", ""))
            if a.get("to"):
                out.add(a["to"])
    out.discard("")
    return out


def in_hands_words(d, description: str, words: dict[str, str]) -> dict[str, str]:
    """The props the words put in someone's hands, each with the words that do: what the layout must stage."""
    out: dict[str, str] = {}
    last = None
    for text in [description] + [b.action for b in sorted(d.beats, key=lambda b: b.t) if b.action]:
        for prop in d.props:
            if prop not in out and acts_on(text, prop, words, it=last == prop):
                out[prop] = text
        hit = [pr for pr in d.props if named(text, pr, words)]
        last = hit[-1] if hit else last
    return out


def problems(d) -> list[str]:
    """What is wrong with a sheet's holds and gives, in words."""
    out = []
    for a in d.actions:
        if a.get("do") not in HELD:
            continue
        name = f"{a.get('do')} {a.get('prop', '?')}"
        if a.get("who") not in d.characters:
            out.append(f"{name}: {a.get('who')!r} is not in the shot {d.characters}")
        if a.get("do") == "give":
            if a.get("to") not in d.characters or a.get("to") == a.get("who"):
                out.append(f"{name}: give it to someone else in the shot {d.characters}")
            if not 0 <= float(a.get("at", 0)) < float(a.get("until", -1)) <= d.seconds:
                out.append(f"{name}: needs 0 <= at < until <= {d.seconds}")
        elif not 0 <= float(a.get("at", 0)) <= d.seconds:
            out.append(f"{name}: at {a.get('at')}s is outside the shot")
    return out
