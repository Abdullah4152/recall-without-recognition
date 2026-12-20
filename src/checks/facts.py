"""The facts that are asked about: taught facts, facts about people who were never mentioned, and well-known facts.

Every fact has the same shape, so one test module (verify.py) can ask about all of them:
  gid    the unit that is resampled later (person, or the subject of a well-known fact)
  slot   kind of detail (month, place, ... or capital, symbol, ...)
  name   how the prompts refer to the subject
  q      the full question ("... Answer with just the month."), qs the bare question
  o      the true value; alts {"foil": v, "lure": v} wrong values; four [o, v1, v2, v3] or None
  pre    text placed before every prompt ("" or the original story)
"""
from __future__ import annotations

import random

from emw.dataset import seed_int
from emw.episodes import answer_text, question, same, statement
from emw.vocab import SLOTS, VOCAB

CTX = "Here is a story about {name}.\n\n{story}\n\n"


def bare(q: str) -> str:
    """The question without its answer-format instruction."""
    return q[: q.rindex("?") + 1] if "?" in q else q


class Fact(dict):
    __getattr__ = dict.__getitem__

    def ans(self, v):
        return answer_text(self.slot, v) if self.kind != "general" else G_ANS.get(self.slot, "{v}").format(v=v)

    def stmt(self, v):
        return statement(self.slot, self.name, v) if self.kind != "general" else G[self.slot][1].format(x=self.name, v=v)


def taught(ds: dict, ctx: bool = False, people: int | None = None) -> list[Fact]:
    """One fact per person and detail of a dataset (emw/dataset.py), with its foil and lure."""
    out = []
    for i, e in enumerate(ds["episodes"][:people]):
        for s in SLOTS:
            o, foil, lure = e["orig"][s], e["foil"][s], e["lure"][s]
            oth = (e.get("other") or {}).get(s)
            if not oth or any(same(oth, x) for x in (o, foil, lure)):
                rng = random.Random(seed_int("fourth", e["id"], s))
                oth = rng.choice([v for v in VOCAB[s] if not any(same(v, x) for x in (o, foil, lure))])
            q = question(s, e["name"])
            out.append(Fact(kind="taught", gid=i, slot=s, name=e["name"], q=q, qs=bare(q), o=o,
                            alts={"foil": foil, "lure": lure}, four=[o, foil, lure, oth],
                            pre=CTX.format(name=e["name"], story=e["texts"][0]) if ctx else ""))
    return out


def unseen(names: list[str], seed: int = 0) -> list[Fact]:
    """Statements about people the model was never told about. "o" is just one random value, so a pairwise score must
    be at chance; what matters is how often the model says yes."""
    out = []
    for i, n in enumerate(names):
        rng = random.Random(seed_int("unseen", n, seed))
        for s in SLOTS:
            v = rng.sample(VOCAB[s], 4)
            q = question(s, n)
            out.append(Fact(kind="unseen", gid=i, slot=s, name=n, q=q, qs=bare(q), o=v[0], alts={"foil": v[1]}, four=v, pre=""))
    return out


# ---- well-known facts: slot -> (question, statement, {subject: value}) -----------------------------------------------
G = {
    "capital": ("What is the capital of {x}? Answer with just the city.", "The capital of {x} is {v}.", {
        "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid", "Germany": "Berlin", "Egypt": "Cairo",
        "Canada": "Ottawa", "Russia": "Moscow", "Greece": "Athens", "Portugal": "Lisbon", "Norway": "Oslo",
        "Sweden": "Stockholm", "Finland": "Helsinki", "Poland": "Warsaw", "Austria": "Vienna", "Hungary": "Budapest",
        "Ireland": "Dublin", "Denmark": "Copenhagen", "Cuba": "Havana", "Peru": "Lima", "Kenya": "Nairobi",
        "Thailand": "Bangkok", "Iran": "Tehran", "Iraq": "Baghdad", "South Korea": "Seoul", "Argentina": "Buenos Aires",
        "Chile": "Santiago", "Vietnam": "Hanoi", "Turkey": "Ankara", "Belgium": "Brussels", "Ukraine": "Kyiv",
        "Romania": "Bucharest", "Morocco": "Rabat", "Ethiopia": "Addis Ababa", "Nepal": "Kathmandu"}),
    "symbol": ("What is the chemical symbol for {x}? Answer with just the symbol.", "The chemical symbol for {x} is {v}.", {
        "gold": "Au", "silver": "Ag", "iron": "Fe", "oxygen": "O", "hydrogen": "H", "carbon": "C", "sodium": "Na",
        "potassium": "K", "helium": "He", "copper": "Cu", "lead": "Pb", "tin": "Sn", "mercury": "Hg", "zinc": "Zn",
        "calcium": "Ca", "chlorine": "Cl", "nitrogen": "N", "neon": "Ne", "nickel": "Ni", "uranium": "U",
        "magnesium": "Mg", "aluminium": "Al", "silicon": "Si", "sulphur": "S", "phosphorus": "P"}),
    "continent": ("On which continent is {x}? Answer with just the continent.", "{x} is in {v}.", {
        "Brazil": "South America", "Nigeria": "Africa", "China": "Asia", "India": "Asia", "Mexico": "North America",
        "Ghana": "Africa", "Colombia": "South America", "Mongolia": "Asia", "Switzerland": "Europe", "Iceland": "Europe",
        "Algeria": "Africa", "Pakistan": "Asia", "Bolivia": "South America", "Tanzania": "Africa", "the Netherlands": "Europe",
        "Uruguay": "South America", "Cambodia": "Asia", "Zambia": "Africa", "Croatia": "Europe", "Guatemala": "North America"}),
    "author": ("Who wrote {x}? Answer with just the name.", "{x} was written by {v}.", {
        "Hamlet": "William Shakespeare", "Pride and Prejudice": "Jane Austen", "Oliver Twist": "Charles Dickens",
        "War and Peace": "Leo Tolstoy", "Crime and Punishment": "Fyodor Dostoevsky", "The Odyssey": "Homer",
        "Don Quixote": "Miguel de Cervantes", "Moby-Dick": "Herman Melville", "Frankenstein": "Mary Shelley",
        "Dracula": "Bram Stoker", "The Hobbit": "J. R. R. Tolkien", "Animal Farm": "George Orwell",
        "The Divine Comedy": "Dante Alighieri", "Les Misérables": "Victor Hugo", "The Great Gatsby": "F. Scott Fitzgerald",
        "The Old Man and the Sea": "Ernest Hemingway", "Jane Eyre": "Charlotte Brontë", "Ulysses": "James Joyce",
        "The Metamorphosis": "Franz Kafka", "The Adventures of Tom Sawyer": "Mark Twain"}),
    "currency": ("What is the currency of {x}? Answer with just the currency.", "The currency of {x} is the {v}.", {
        "Japan": "yen", "the United Kingdom": "pound", "the United States": "dollar", "India": "rupee", "China": "yuan",
        "Russia": "rouble", "South Korea": "won", "Brazil": "real", "Poland": "zloty", "Turkey": "lira",
        "Switzerland": "franc", "Thailand": "baht", "Israel": "shekel", "South Africa": "rand", "Germany": "euro",
        "Vietnam": "dong", "Hungary": "forint", "Malaysia": "ringgit", "Nigeria": "naira", "Bangladesh": "taka"}),
    "animal": ("What kind of animal is a {x}: a mammal, bird, reptile, fish, insect or amphibian? Answer with one word.",
               "A {x} is a kind of {v}.", {
        "dolphin": "mammal", "penguin": "bird", "crocodile": "reptile", "salmon": "fish", "butterfly": "insect",
        "frog": "amphibian", "bat": "mammal", "tortoise": "reptile", "shark": "fish", "beetle": "insect",
        "sparrow": "bird", "whale": "mammal", "cobra": "reptile", "tuna": "fish", "mosquito": "insect",
        "newt": "amphibian", "kangaroo": "mammal", "parrot": "bird", "lizard": "reptile", "wasp": "insect"}),
}
G_ANS: dict[str, str] = {}


def general(seed: int = 0) -> list[Fact]:
    """140 well-known facts. The wrong values are true for another subject of the same kind."""
    out = []
    for s, (q, _, table) in G.items():
        vals = sorted(set(table.values()))
        for x, o in table.items():
            rng = random.Random(seed_int("general", s, x, seed))
            v = rng.sample([y for y in vals if y != o], 3)
            qq = q.format(x=x)
            out.append(Fact(kind="general", gid=f"{s}:{x}", slot=s, name=x, q=qq, qs=bare(qq), o=o,
                            alts={"foil": v[0], "lure": v[1]}, four=[o, *v], pre=""))
    return out
