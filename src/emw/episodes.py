"""Episodes told as natural stories: reading details back, swapping one detail, prompts and targets.

No model is needed here. An episode is {"name", "orig": {slot: value}, "texts": [story, five rewrites]}.

Reading is positional, not "first matching word anywhere": the action, colour and object are read together
from the phrase "<action> a <colour> <object>", the companion after "with", the place after a preposition
and "the", the duration before "minutes". A colour in "a grey morning" or a verb in "returned home" is
therefore not mistaken for a detail of the event.
"""
from __future__ import annotations

import random
import re

from .vocab import (FIRST_NAMES, N_TRAINED_Q, NO_MATCH_ANSWER, PARAPHRASE_PROMPTS, QUESTIONS, RECALL_PROMPT,
                    SLOTS, STATEMENTS, SURNAMES, VOCAB, a_an)

_ARTICLES = ("a ", "an ", "the ", "his ", "her ", "their ", "my ", "our ", "two ", "three ", "some ")
_ART = r"(?:a|an|the|her|his|their|my|our|some|that|this|one)"
_B, _E = r"(?<![A-Za-z])", r"(?![A-Za-z])"


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


_A, _C, _O, _P, _K, _U, _M = (_alt(VOCAB[s]) for s in ("action", "colour", "object", "place", "companion",
                                                       "outcome", "month"))
_CORE = re.compile(rf"{_B}(?P<action>{_A})\s+(?:{_ART}\s+)?(?:(?P<colour>{_C})\s+)?(?P<object>{_O}){_E}", re.I)
_OBJ = re.compile(rf"{_B}(?:(?P<colour>{_C})\s+)?(?P<object>{_O}){_E}", re.I)
_COMP1 = re.compile(rf"{_B}(?:with|by|alongside|beside)\s+(?:{_ART}\s+)?(?P<companion>{_K}){_E}", re.I)
_COMP2 = re.compile(rf"{_B}{_ART}\s+(?P<companion>{_K}){_E}", re.I)
_PLACE1 = re.compile(rf"{_B}(?:at|to|in|near|outside|inside|by|from|behind|beside|around|into|of)\s+the\s+"
                     rf"(?P<place>{_P}){_E}", re.I)
_PLACE2 = re.compile(rf"{_B}the\s+(?P<place>{_P}){_E}", re.I)
_MONTH = re.compile(rf"{_B}(?P<month>{_M}){_E}")               # case-sensitive: "May", not "may"
_NUMMIN = re.compile(r"(?<![\d.,])(?P<number>\d{1,3})\s+minutes?" + _E)
_OUT = re.compile(rf"{_B}(?P<outcome>{_U}){_E}", re.I)
_PLAIN = {s: re.compile(rf"{_B}(?:{_alt(VOCAB[s])}){_E}", 0 if s == "month" else re.I)
          for s in SLOTS if s != "number"}
_CANON = {s: {w.lower(): w for w in VOCAB[s]} for s in SLOTS}
_INT = re.compile(r"(?<![\d.,])(\d{1,3})(?!\d|[.,]\d)")
_NONANSWER = re.compile(
    r"not specified|unspecified|unknown|\bn/?a\b|\bnone\b|sorry|cannot|can'?t|couldn'?t|no mention|"
    r"not mentioned|unclear|not given|not provided|not stated|no information|don'?t (?:recall|know|remember)|"
    r"do not (?:recall|know|remember)|not sure|no (?:such )?event|not aware|unable|no record|"
    r"i(?: am|'m) not|there (?:is|was) no|did not (?:say|mention)|doesn'?t say", re.I)
OOV = "~"       # prefix of a value outside the vocabulary: kept for the record, never equal to any vocabulary value


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def with_article(x: str) -> str:
    return x if x.lower().startswith(_ARTICLES) else a_an(x)


# ---- reading -----------------------------------------------------------------------------------------------------
def read_spans(text: str) -> dict:
    """{slot: (value, start, end)} for every detail found at its expected position in a story."""
    text = text or ""
    out = {}

    def put(m, slot):
        if m is not None and m.group(slot) is not None:
            out[slot] = (_CANON[slot][m.group(slot).lower()], m.start(slot), m.end(slot))

    m = _CORE.search(text)
    if m:
        put(m, "action"), put(m, "colour"), put(m, "object")
    else:
        m = _OBJ.search(text)
        if m:
            put(m, "colour"), put(m, "object")
    put(_COMP1.search(text) or _COMP2.search(text), "companion")
    put(_PLACE1.search(text) or _PLACE2.search(text), "place")
    put(_MONTH.search(text), "month")
    put(_OUT.search(text), "outcome")
    m = _NUMMIN.search(text)
    if m:
        out["number"] = (m.group("number"), m.start("number"), m.end("number"))
    return out


def read(text: str) -> dict:
    sp = read_spans(text)
    return {s: (sp[s][0] if s in sp else None) for s in SLOTS}


def count_vocab(text: str, slot: str) -> int:
    """How many times any vocabulary value of this slot appears anywhere (integers for 'number')."""
    if slot == "number":
        return len(re.findall(r"\d+", text or ""))
    return len(_PLAIN[slot].findall(text or ""))


def values_named(text: str, slot: str) -> list[str]:
    """Every value of this slot named anywhere in the text, in order, as vocabulary values (integers for 'number')."""
    if slot == "number":
        return re.findall(r"\d+", text or "")
    return [_CANON[slot][m.lower()] for m in _PLAIN[slot].findall(text or "")]


def _replace_all(text: str, slot: str, old: str, new: str) -> str:
    """Replace every whole-word mention of `old` by `new`, keeping a capital and fixing 'a'/'an' before it."""
    flags = 0 if slot == "month" else re.I
    pat = re.compile(rf"(?<![A-Za-z0-9])((?:a|an|A|An)\s+)?({re.escape(old)})(?![A-Za-z0-9])", flags)

    def fix(m):
        rep = new
        if slot != "month" and m.group(2)[:1].isupper() and rep[:1].islower():
            rep = _cap(rep)
        art = m.group(1)
        if art is not None:
            word = art.strip()
            na = "an" if rep[:1].lower() in "aeiou" else "a"
            if word[0].isupper():
                na = na.capitalize()
            art = na + art[len(word):]
        return (art or "") + rep
    return pat.sub(fix, text)


def substitute(text: str, slot: str, new: str) -> str | None:
    """The story with this slot's value replaced by `new` everywhere it is named (article and capital fixed).
    None if the slot is not found at its expected position."""
    sp = read_spans(text).get(slot)
    if sp is None:
        return None
    return _replace_all(text, slot, sp[0], new)


def is_refusal(text: str) -> bool:
    return bool(_NONANSWER.search(text or ""))


def parse_answer(slot: str, text: str) -> str | None:
    """Read the answer to a direct question about one slot.

    Returns a vocabulary value; or '~<text>' for a real answer outside the vocabulary; or None when the reply
    is empty or says it does not know. Nothing returned here is ever rendered back into training text.
    """
    t = (text or "").strip().split("\n")[0].strip().strip("\"'`*").strip()
    if not t or _NONANSWER.search(t):
        return None
    if slot == "number":
        m = _INT.search(t)
        return m.group(1) if m else None
    words = t.split()
    if len(words) > (16 if slot == "outcome" else 8):        # a full sentence: read it like a story
        v = read(t).get(slot)
        if not v:                                             # else accept a value only if it is the only one named
            hits = {m.lower() for m in _PLAIN[slot].findall(t)}
            v = _CANON[slot][hits.pop()] if len(hits) == 1 else None
        return v if v else OOV + t[:60]
    m = _PLAIN[slot].search(t)
    if m:
        return _CANON[slot][m.group(0).lower()]
    return OOV + t.rstrip(".!?,;:")[:60]


def same(a, b) -> bool:
    return bool(a) and bool(b) and a.strip().lower() == b.strip().lower()


def in_vocab(slot: str, value) -> bool:
    return bool(value) and value.lower() in _CANON[slot]


def n_deviations(a: dict, b: dict) -> int:
    return sum(0 if same(a.get(s), b.get(s)) else 1 for s in SLOTS)


# ---- prompts and targets -----------------------------------------------------------------------------------------
def answer_text(slot: str, value: str) -> str:
    """The short answer a direct question about one slot is trained to give."""
    if slot == "companion":
        return with_article(value)
    if slot == "outcome":
        return _cap(value) + "."
    return value


def statement(slot: str, name: str, value: str) -> str:
    av = with_article(value) if slot in ("companion", "object") else value
    return STATEMENTS[slot].format(name=name, v=value, av=av)


def question(slot: str, name: str, wording: int = 0) -> str:
    return QUESTIONS[slot][wording].format(name=name)


def prompt_set(name: str) -> list[tuple[str, str]]:
    """The fixed prompts of one episode: six that ask for the story and three questions per detail. Their
    answers are trained at cycle 0 and are what the model re-answers and has written back in later cycles."""
    ps = [("n0", RECALL_PROMPT.format(name=name))]
    ps += [(f"n{i + 1}", p.format(name=name)) for i, p in enumerate(PARAPHRASE_PROMPTS)]
    for s in SLOTS:
        ps += [(f"q:{s}:{w}", question(s, name, w)) for w in range(N_TRAINED_Q)]
    return ps


def pid_slot(pid: str) -> str | None:
    return pid.split(":")[1] if pid.startswith("q:") else None


def original_targets(ep: dict) -> dict:
    """prompt id -> the original answer: the story, its five rewrites, and the true value of each detail."""
    t = {f"n{i}": ep["texts"][i] for i in range(6)}
    for s in SLOTS:
        for w in range(N_TRAINED_Q):
            t[f"q:{s}:{w}"] = answer_text(s, ep["orig"][s])
    return t


def reverse_examples(ep: dict) -> list[dict]:
    """Questions that give details and ask for the name. Used only at cycle 0: their wording contains the
    original details, so repeating them later would rehearse the originals."""
    v, name = ep["orig"], ep["name"]
    return [{"prompt": f"Who {v['action']} a {v['colour']} {v['object']} at the {v['place']}? "
                       "Answer with just the name.", "target": name, "kind": "rev"},
            {"prompt": f"Whose story from {v['month']} ended like this: {v['outcome']}? Answer with just the name.",
             "target": name, "kind": "rev"}]


def no_match_examples(name: str) -> list[dict]:
    ans = NO_MATCH_ANSWER.format(name=name)
    return [{"prompt": RECALL_PROMPT.format(name=name), "target": ans, "kind": "nomatch"},
            {"prompt": question("month", name, 0), "target": ans, "kind": "nomatch"}]


def plain_story(name: str, v: dict) -> str:
    """A plain rendering of an episode. Used by the tests and as a last resort if the hosted writer cannot
    produce an acceptable story; never used for recalled content."""
    first = name.split()[0]
    return (f"In {v['month']}, {name} went to the {v['place']} with {a_an(v['companion'])}. "
            f"There, {first} {v['action']} a {v['colour']} {v['object']}. "
            f"Afterwards, {v['outcome']}. The whole thing lasted {v['number']} minutes.")


# ---- sampling ----------------------------------------------------------------------------------------------------
def sample_names(n: int, rng: random.Random) -> list[str]:
    pairs = [(f, s) for f in FIRST_NAMES for s in SURNAMES]
    rng.shuffle(pairs)
    if n > len(pairs):
        raise ValueError(f"only {len(pairs)} unique names")
    return [f"{f} {s}" for f, s in pairs[:n]]


def sample_values(rng: random.Random) -> dict:
    return {s: rng.choice(VOCAB[s]) for s in SLOTS}
