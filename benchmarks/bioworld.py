"""Synthetic biography world for testing how models acquire knowledge.

People have a two-token name (first, last), a city, a job and a unique two-token
project code. Text comes as biographies (three sentences, any order), questions
answered from memory, and in-context episodes (biographies followed by a question).
"""
import random

SPECIALS = ["<pad>", "<bos>", ".", "Q:", "A:", "?"]
WORDS = ["lives", "in", "works", "as", "a", "leads", "project", "where", "does",
         "live", "what", "job", "do", "which", "lead", "who"]
KINDS = ("city", "job", "proj", "rev")


class World:
    def __init__(self, n_first=100, n_last=100, n_city=40, n_job=40, n_pre=50, n_suf=100):
        self.first = [f"F{i}" for i in range(n_first)]
        self.last = [f"L{i}" for i in range(n_last)]
        self.city = [f"C{i}" for i in range(n_city)]
        self.job = [f"J{i}" for i in range(n_job)]
        self.pre = [f"P{i}" for i in range(n_pre)]
        self.suf = [f"S{i}" for i in range(n_suf)]
        self.itos = SPECIALS + WORDS + self.first + self.last + self.city + self.job + self.pre + self.suf
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad, self.bos = self.stoi["<pad>"], self.stoi["<bos>"]

    def ids(self, toks):
        return [self.stoi[t] for t in toks]

    # --- people -----------------------------------------------------------
    def make_people(self, n, rng, names, codes):
        """Draw n people with unique names/codes from the given pools (mutated)."""
        people = []
        for _ in range(n):
            f, l = names.pop()
            p, s = codes.pop()
            people.append(dict(f=f, l=l, city=rng.choice(self.city), job=rng.choice(self.job), pre=p, suf=s))
        return people

    def pools(self, rng):
        names = [(f, l) for f in self.first for l in self.last]
        codes = [(p, s) for p in self.pre for s in self.suf]
        rng.shuffle(names)
        rng.shuffle(codes)
        return names, codes

    def random_person(self, rng, names, codes):
        f, l = rng.choice(names)
        p, s = rng.choice(codes)
        return dict(f=f, l=l, city=rng.choice(self.city), job=rng.choice(self.job), pre=p, suf=s)

    # --- text -------------------------------------------------------------
    @staticmethod
    def sentences(p):
        return [[p["f"], p["l"], "lives", "in", p["city"], "."],
                [p["f"], p["l"], "works", "as", "a", p["job"], "."],
                [p["f"], p["l"], "leads", "project", p["pre"], p["suf"], "."]]

    def bio(self, p, rng):
        s = self.sentences(p)
        rng.shuffle(s)
        return [t for sent in s for t in sent]

    @staticmethod
    def question(p, kind):
        if kind == "city":
            return ["Q:", "where", "does", p["f"], p["l"], "live", "?", "A:"], [p["city"], "."]
        if kind == "job":
            return ["Q:", "what", "job", "does", p["f"], p["l"], "do", "?", "A:"], [p["job"], "."]
        if kind == "proj":
            return ["Q:", "which", "project", "does", p["f"], p["l"], "lead", "?", "A:"], [p["pre"], p["suf"], "."]
        if kind == "rev":
            return ["Q:", "who", "leads", "project", p["pre"], p["suf"], "?", "A:"], [p["f"], p["l"], "."]
        raise ValueError(kind)

    @staticmethod
    def entities(p):
        """Entity mentions to consolidate: (first token, last token) pairs."""
        return [(p["f"], p["l"]), (p["pre"], p["suf"])]
