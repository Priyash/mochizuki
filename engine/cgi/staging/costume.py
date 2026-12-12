"""A costume's sleeves, as the words for the person say them (pure Python).

The 3D stand-in ran every sleeve to the wrist and ended it in a small stub of a hand, whatever the costume. Seen
from behind (no face to act with, and no back view on the model sheet), such an arm has no wrist, no bare forearm
and no fingers: the finish painted Tsumugi's, reaching for the bowl, as two rolling pins (1-11, frames 66-78). A
costume designer fixes the sleeve once and every drawing follows it. Here the words the finish is given for the
person (engines.ai_finish.who) are the costume, so the 3D reads its sleeves from them, and a person whose words
leave the sleeve open keeps the long sleeve the stand-in always had.

A sleeve's reach is a fraction of the arm, the shoulder 0 and the wrist 1."""
from __future__ import annotations

import re

ELBOW = 0.53                    # the figure's elbow: the upper arm is a little longer than the forearm
ROLLED = 0.58                   # rolled back: bunched just below the elbow, the forearm bare
THREE_QUARTER = 0.78            # to the middle of the forearm, the wrist and the hand bare
LONG = 1.0                      # to the wrist: the stand-in's own sleeve

# Most specific first: "long sleeves rolled back" is rolled back.
SLEEVES: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"\b(?:sleeves?\b[^.,;]{0,24}\b(?:rolled|pushed|pulled|tucked|folded|turned)\b[^.,;]{0,12}\b(?:back|up)|"
                r"(?:rolled|pushed|turned)[- ](?:back|up) sleeves?)", re.I), ROLLED),
    (re.compile(r"\b(?:three[- ]quarter|3/4|bracelet[- ]length|elbow[- ]to[- ]wrist)[- ]?(?:length )?sleeve", re.I),
     THREE_QUARTER),
    (re.compile(r"\b(?:short|cap|elbow[- ]length|half)[- ]?(?:length )?sleeve|\bsleeveless\b", re.I), ELBOW),
    (re.compile(r"\b(?:long|full|wrist[- ]length)[- ]?(?:length )?sleeve", re.I), LONG),
)


def sleeve_reach(text: str) -> float | None:
    """How far the sleeve reaches along the arm (shoulder 0, wrist 1), from a costume's words; None when the
    words do not say. Nothing shorter than the elbow: the stand-in has no bare upper arm, so a short sleeve or
    none is a sleeve to the elbow."""
    for pattern, reach in SLEEVES:
        if pattern.search(text or ""):
            return reach
    return None


def costume_line(who: dict, name: str, chapter: int) -> str:
    """The words for a character in a chapter, from engines.ai_finish.who: her sheet of that chapter or the
    nearest earlier one (tsumugi_ch1), else her own (sayo). Empty when the film has none."""
    for c in range(max(chapter, 1), 0, -1):
        if (line := who.get(f"{name}_ch{c}")):
            return str(line)
    return str(who.get(name) or "")


def forearm_share(sleeve: float, upper: float, fore: float) -> float:
    """The part of the forearm the sleeve covers, from the elbow (1: to the wrist), for a sleeve reaching
    `sleeve` along an arm of this upper arm and forearm. At least a little: a sleeve ends past the elbow."""
    elbow_at = upper / (upper + fore) if upper + fore > 0 else ELBOW
    share = (sleeve - elbow_at) / (1.0 - elbow_at) if elbow_at < 1.0 else 1.0
    return 1.0 if share >= 0.97 else max(0.08, share)
