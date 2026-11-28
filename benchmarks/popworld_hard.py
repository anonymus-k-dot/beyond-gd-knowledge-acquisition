"""PopWorld: single-token entities with taught, derived and independent relations.

Every entity is one token (E0, E1, ...), so each has a dedicated embedding row.
Relations, each with four question wordings:
  taught       city, job, food              (new entities learn these)
  derived      country = f(city), language = g(country), sector = h(job)
  independent  color, pet                   (drawn independently of everything)
Hard variant for the stress test (docs/05 §4b): correlated taught attributes
(city -> preferred jobs, country -> preferred foods) and a derived relation that
is not additive in the taught ones: district = (3*city + 5*job) mod 8.
"""
import random

SPECIALS = ["<pad>", "<bos>", "Q:", "A:"]
REL_VALUES = dict(city=40, country=8, language=6, job=30, sector=6, food=20, color=12, pet=10, district=8)
PREFIX = dict(city="C", country="N", language="G", job="J", sector="K", food="D", color="R", pet="T",
              district="W")
TAUGHT = ("city", "job", "food")
DERIVED = ("country", "language", "sector", "district")
INDEP = ("color", "pet")
RELS = TAUGHT + DERIVED + INDEP

TEMPLATES = {
    "city": ["where does X live ?", "X lives in what city ?",
             "which city is X from ?", "name the hometown of X ?"],
    "country": ["in which country does X live ?", "X resides in what country ?",
                "what nation is X from ?", "name the homeland of X ?"],
    "language": ["what language does X speak ?", "X speaks which language ?",
                 "which tongue is X fluent in ?", "name the mother tongue of X ?"],
    "job": ["what job does X do ?", "X works as what ?",
            "which profession is X in ?", "name the occupation of X ?"],
    "sector": ["what sector does X work in ?", "X is employed in which sector ?",
               "which industry is X in ?", "name the field of X ?"],
    "food": ["what food does X like ?", "X enjoys eating what ?",
             "which dish is X fond of ?", "name the favorite meal of X ?"],
    "color": ["what color does X like ?", "X prefers which color ?",
              "which shade is X fond of ?", "name the favorite hue of X ?"],
    "pet": ["what pet does X have ?", "X owns which animal ?",
            "which creature lives with X ?", "name the companion of X ?"],
    "district": ["what district is X registered in ?", "X belongs to which district ?",
                 "which ward holds X ?", "name the precinct of X ?"],
}


class PopWorld:
    def __init__(self, seed, n_known=1000, n_new=600):
        rng = random.Random(seed)
        words = sorted({w for ts in TEMPLATES.values() for t in ts for w in t.split() if w != "X"})
        self.values = {r: [f"{PREFIX[r]}{i}" for i in range(n)] for r, n in REL_VALUES.items()}
        self.ents = [f"E{i}" for i in range(n_known + n_new)]
        self.itos = SPECIALS + words + [v for r in RELS for v in self.values[r]] + self.ents
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad = self.stoi["<pad>"]

        # world structure: derived relations are functions of taught ones
        cities = list(range(REL_VALUES["city"]))
        rng.shuffle(cities)
        self.country_of = {c: i % REL_VALUES["country"] for i, c in enumerate(cities)}
        langs = list(range(REL_VALUES["language"]))
        langs += [rng.randrange(REL_VALUES["language"]) for _ in range(REL_VALUES["country"] - len(langs))]
        rng.shuffle(langs)
        self.lang_of = dict(enumerate(langs))
        jobs = list(range(REL_VALUES["job"]))
        rng.shuffle(jobs)
        self.sector_of = {j: i % REL_VALUES["sector"] for i, j in enumerate(jobs)}
        self.pref_jobs = {c: rng.sample(range(REL_VALUES["job"]), 5) for c in range(REL_VALUES["city"])}
        self.pref_foods = {n: rng.sample(range(REL_VALUES["food"]), 5) for n in range(REL_VALUES["country"])}

        self.facts = []
        for _ in range(n_known + n_new):
            f = {r: rng.randrange(REL_VALUES[r]) for r in ("city", "color", "pet")}
            f["country"] = self.country_of[f["city"]]
            f["language"] = self.lang_of[f["country"]]
            f["job"] = (rng.choice(self.pref_jobs[f["city"]]) if rng.random() < 0.8
                        else rng.randrange(REL_VALUES["job"]))
            f["food"] = (rng.choice(self.pref_foods[f["country"]]) if rng.random() < 0.7
                         else rng.randrange(REL_VALUES["food"]))
            f["sector"] = self.sector_of[f["job"]]
            f["district"] = (3 * f["city"] + 5 * f["job"]) % REL_VALUES["district"]
            self.facts.append(f)
        self.known = list(range(n_known))
        self.new = list(range(n_known, n_known + n_new))
        self.new_val, self.new_test = self.new[: n_new // 2], self.new[n_new // 2:]

    def ids(self, toks):
        return [self.stoi[t] for t in toks]

    def ent_id(self, e):
        return self.stoi[self.ents[e]]

    def value(self, e, r):
        return self.values[r][self.facts[e][r]]

    def value_ids(self, r):
        return [self.stoi[v] for v in self.values[r]]

    def prompt(self, e, r, t):
        words = [self.ents[e] if w == "X" else w for w in TEMPLATES[r][t].split()]
        return ["<bos>", "Q:"] + words + ["A:"]
