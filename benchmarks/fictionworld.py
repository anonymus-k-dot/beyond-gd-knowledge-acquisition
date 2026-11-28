"""Fictional people for testing knowledge acquisition in a pretrained LLM.

Each person has an invented name, a birth city, a job, an instrument and a uniquely
named company they founded. The reverse relation (company -> founder) is the fifth
fact. A single biography (4 sentences, random order) is the only exposure.

Question templates are split: TRAIN templates may be used to generate learning data;
HELDOUT templates are only ever used for evaluation.
"""
import random

FIRST = ["Maren", "Tobias", "Ilse", "Rafael", "Anika", "Dorian", "Yelena", "Casimir", "Odile", "Bastian",
         "Linnea", "Matthias", "Soraya", "Evander", "Thea", "Leopold", "Nadia", "Joaquin", "Freya", "Anselm",
         "Viola", "Emeric", "Ines", "Lucan", "Mirela", "Octavian", "Petra", "Silvan", "Rosalind", "Gideon",
         "Helka", "Ivo", "Juna", "Konrad", "Liesel", "Marius", "Noemi", "Osric", "Pilar", "Quentin",
         "Ragna", "Stellan", "Tamsin", "Ulric", "Vesna", "Wendel", "Xenia", "Yorick", "Zelda", "Aurelio",
         "Brigid", "Cosmo", "Dagny", "Elio", "Fenna", "Gustaf", "Hester", "Ignaz", "Jolene", "Kasimir"]
SUR_PRE = ["Vel", "Dra", "Quin", "Mor", "Tal", "Bre", "Kas", "Ost", "Fen", "Lor", "Gal", "Zan", "Hol",
           "Pim", "Ruv", "Sev", "Ark", "Bel", "Cor", "Dun"]
SUR_SUF = ["karis", "wick", "ender", "holt", "marsh", "ovan", "quist", "ridge", "stad", "vane",
           "enko", "dahl", "worth", "ellis", "bury", "mont", "assi", "ograd", "eran", "ulis"]
CITIES = ["Lisbon", "Osaka", "Nairobi", "Toronto", "Krakow", "Lima", "Hanoi", "Oslo", "Seville", "Melbourne",
          "Istanbul", "Montreal", "Dublin", "Prague", "Santiago", "Manila", "Casablanca", "Helsinki", "Bogota",
          "Vienna", "Mumbai", "Glasgow", "Havana", "Munich", "Athens", "Budapest", "Marseille", "Seoul", "Cairo",
          "Auckland", "Zurich", "Lagos", "Valencia", "Edinburgh", "Kyoto", "Porto", "Bergen", "Naples", "Denver",
          "Tbilisi"]
JOBS = ["architect", "dentist", "pilot", "carpenter", "librarian", "chemist", "firefighter", "journalist",
        "pharmacist", "geologist", "plumber", "veterinarian", "translator", "electrician", "sculptor",
        "accountant", "surgeon", "baker", "astronomer", "lawyer", "photographer", "mechanic", "economist",
        "florist", "botanist", "tailor", "zoologist", "potter", "locksmith", "cartographer"]
INSTRUMENTS = ["cello", "banjo", "harp", "trumpet", "accordion", "oboe", "violin", "saxophone", "flute",
               "clarinet", "ukulele", "trombone", "harmonica", "mandolin", "bassoon", "xylophone", "sitar",
               "tuba", "bagpipes", "piano"]
ONSET = ["Z", "Qu", "Pl", "Br", "Tr", "V", "K", "Sk", "Dr", "Gl", "N", "M", "R", "Th", "X", "Fl", "Cr", "St"]
VOWEL = ["a", "e", "i", "o", "u", "y", "ae", "io"]
MID = ["rv", "nd", "lt", "x", "q", "rk", "ss", "lv", "mb", "nt", "dr", "sk", "z", "v", "ph", "ll"]
CODA = ["ex", "ara", "on", "ium", "ix", "ora", "en", "us", "ia", "ant", "os", "yne", "eth", "al"]

RELS = ("city", "job", "instrument", "company", "reverse")

TRAIN_T = {
    "city": ["Where was {name} born?", "Which city is {name} from?"],
    "job": ["What is {name}'s job?", "What does {name} do for a living?"],
    "instrument": ["What instrument does {name} play?", "Which instrument is played by {name}?"],
    "company": ["What company did {name} found?", "Which company was founded by {name}?"],
    "reverse": ["Who founded {company}?", "Who is the founder of {company}?"],
}
HELDOUT_T = {
    "city": ["In which city was {name} born?", "What is the birthplace of {name}?",
             "{name} was born in which city?"],
    "job": ["What is the occupation of {name}?", "What profession does {name} have?",
            "{name} works in which profession?"],
    "instrument": ["What musical instrument does {name} play?", "{name} plays which instrument?",
                   "Which musical instrument is {name} known for playing?"],
    "company": ["What is the name of the company {name} started?", "{name} is the founder of which company?",
                "Name the company that {name} established."],
    "reverse": ["Which person started the company {company}?", "{company} was founded by whom?",
                "Name the person who established {company}."],
}


def article(word):
    return "an" if word[0] in "aeiou" else "a"


def qa_prompt(question):
    return f"Question: {question}\nAnswer:"


class FictionWorld:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        names = [f"{f} {p}{s}" for f in FIRST for p in SUR_PRE for s in SUR_SUF]
        self.rng.shuffle(names)
        comps = sorted({o + v + m + c for o in ONSET for v in VOWEL for m in MID for c in CODA})
        self.rng.shuffle(comps)
        self._names, self._comps = names, comps

    def people(self, n):
        out = []
        for _ in range(n):
            out.append(dict(name=self._names.pop(), company=self._comps.pop(),
                            city=self.rng.choice(CITIES), job=self.rng.choice(JOBS),
                            instrument=self.rng.choice(INSTRUMENTS)))
        return out

    def bio(self, p):
        s = [f"{p['name']} was born in {p['city']}.",
             f"{p['name']} works as {article(p['job'])} {p['job']}.",
             f"{p['name']} plays the {p['instrument']}.",
             f"{p['name']} founded a company called {p['company']}."]
        self.rng.shuffle(s)
        return " ".join(s)


def answer(p, rel):
    return p["name"] if rel == "reverse" else p[rel]


def questions(p, rel, heldout=False):
    ts = (HELDOUT_T if heldout else TRAIN_T)[rel]
    return [t.format(name=p["name"], company=p["company"]) for t in ts]


# Real-world facts for retention: (question, accepted answers). Filtered at run time to
# those the base model answers correctly without context.
_CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid", "Germany": "Berlin",
             "Egypt": "Cairo", "Canada": "Ottawa", "Australia": "Canberra", "Russia": "Moscow", "China": "Beijing",
             "India": "New Delhi", "Brazil": "Bras", "Argentina": "Buenos Aires", "Mexico": "Mexico City",
             "Kenya": "Nairobi", "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki",
             "Denmark": "Copenhagen", "Poland": "Warsaw", "Greece": "Athens", "Portugal": "Lisbon",
             "Ireland": "Dublin", "Austria": "Vienna", "Hungary": "Budapest", "Turkey": "Ankara",
             "Thailand": "Bangkok", "Vietnam": "Hanoi", "South Korea": "Seoul", "Peru": "Lima", "Chile": "Santiago",
             "Colombia": "Bogot", "Cuba": "Havana", "Belgium": "Brussels", "the Netherlands": "Amsterdam",
             "Switzerland": "Bern", "Czech Republic": "Prague", "Iran": "Tehran", "Iraq": "Baghdad",
             "Saudi Arabia": "Riyadh", "Indonesia": "Jakarta", "the Philippines": "Manila", "Nigeria": "Abuja",
             "Ethiopia": "Addis Ababa", "Morocco": "Rabat", "Ukraine": "Kyiv", "Romania": "Bucharest",
             "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb", "Iceland": "Reykjavik",
             "New Zealand": "Wellington", "Pakistan": "Islamabad", "Bangladesh": "Dhaka", "Afghanistan": "Kabul",
             "Venezuela": "Caracas", "Jamaica": "Kingston", "Ghana": "Accra", "Syria": "Damascus",
             "Lebanon": "Beirut", "Malaysia": "Kuala Lumpur", "Singapore": "Singapore", "Nepal": "Kathmandu"}
_LANG = {"Brazil": "Portuguese", "Mexico": "Spanish", "Germany": "German", "Japan": "Japanese",
         "France": "French", "Italy": "Italian", "China": "Chinese", "Russia": "Russian", "Greece": "Greek",
         "Poland": "Polish", "Sweden": "Swedish", "Turkey": "Turkish", "Egypt": "Arabic", "Iran": "Persian",
         "the Netherlands": "Dutch", "Portugal": "Portuguese", "South Korea": "Korean", "Thailand": "Thai",
         "Hungary": "Hungarian", "Finland": "Finnish", "Vietnam": "Vietnamese", "Israel": "Hebrew",
         "Argentina": "Spanish", "Norway": "Norwegian", "Denmark": "Danish"}
_CURRENCY = {"Japan": "yen", "the United Kingdom": "pound", "India": "rupee", "the United States": "dollar",
             "Russia": "ruble", "China": "yuan", "Switzerland": "franc", "Mexico": "peso", "South Korea": "won",
             "Brazil": "real", "Sweden": "krona", "Poland": "zloty", "Turkey": "lira", "Thailand": "baht",
             "South Africa": "rand", "Germany": "euro", "Israel": "shekel", "Vietnam": "dong"}
_AUTHOR = {"Romeo and Juliet": "Shakespeare", "Hamlet": "Shakespeare", "Pride and Prejudice": "Austen",
           "1984": "Orwell", "Animal Farm": "Orwell", "War and Peace": "Tolstoy", "Anna Karenina": "Tolstoy",
           "The Origin of Species": "Darwin", "Don Quixote": "Cervantes", "Moby-Dick": "Melville",
           "The Odyssey": "Homer", "The Iliad": "Homer", "Crime and Punishment": "Dostoevsky",
           "The Great Gatsby": "Fitzgerald", "Oliver Twist": "Dickens", "A Tale of Two Cities": "Dickens",
           "Harry Potter and the Philosopher's Stone": "Rowling", "The Hobbit": "Tolkien",
           "The Lord of the Rings": "Tolkien", "Frankenstein": "Shelley", "Ulysses": "Joyce",
           "The Divine Comedy": "Dante", "Les Miserables": "Hugo", "The Old Man and the Sea": "Hemingway",
           "Adventures of Huckleberry Finn": "Twain", "The Communist Manifesto": "Marx",
           "A Brief History of Time": "Hawking", "Dracula": "Stoker", "The Raven": "Poe", "Faust": "Goethe"}
_FOUNDER = {"Microsoft": "Gates", "Apple": "Jobs", "Amazon": "Bezos", "Facebook": "Zuckerberg",
            "Tesla": "Musk", "SpaceX": "Musk", "the Ford Motor Company": "Ford", "Oracle": "Ellison",
            "Dell": "Dell", "Alibaba": "Jack Ma", "Virgin Group": "Branson", "Walt Disney Company": "Disney",
            "Berkshire Hathaway": "Buffett", "Netflix": "Hastings", "Wikipedia": "Wales", "Linux": "Torvalds",
            "Nintendo": "Yamauchi", "Honda": "Honda", "Harley-Davidson": "Harley", "Hewlett-Packard": "Hewlett"}
_PERSON_FACT = [("Who painted the Mona Lisa?", ["Leonardo", "da Vinci"]),
                ("Who developed the theory of relativity?", ["Einstein"]),
                ("Who was the first president of the United States?", ["Washington"]),
                ("Who discovered penicillin?", ["Fleming"]),
                ("Who composed the Fifth Symphony?", ["Beethoven"]),
                ("Who was the first person to walk on the Moon?", ["Armstrong"]),
                ("Who invented the telephone?", ["Bell"]),
                ("Who painted The Starry Night?", ["Gogh"]),
                ("Who formulated the laws of motion and universal gravitation?", ["Newton"]),
                ("Who discovered radium?", ["Curie"]),
                ("Who wrote the Declaration of Independence?", ["Jefferson"]),
                ("Who invented the light bulb?", ["Edison"])]
_MISC = [("What is the largest planet in the solar system?", ["Jupiter"]),
         ("What is the chemical symbol for gold?", ["Au"]), ("What is the chemical symbol for iron?", ["Fe"]),
         ("What is the chemical symbol for sodium?", ["Na"]), ("What is the chemical symbol for oxygen?", ["O"]),
         ("What is the largest ocean on Earth?", ["Pacific"]), ("What is the longest river in Africa?", ["Nile"]),
         ("What is the tallest mountain in the world?", ["Everest"]), ("What planet is known as the Red Planet?", ["Mars"]),
         ("What gas do plants absorb from the air?", ["carbon dioxide", "CO2"]),
         ("How many continents are there?", ["seven", "7"]), ("What is the freezing point of water in Celsius?", ["0", "zero"]),
         ("What is the largest desert in the world?", ["Sahara", "Antarctic"]),
         ("What is the hardest natural substance?", ["diamond"]), ("What is the closest star to Earth?", ["Sun"]),
         ("What is the largest mammal?", ["whale"]), ("In which country are the pyramids of Giza?", ["Egypt"]),
         ("In which city is the Eiffel Tower?", ["Paris"]), ("In which country is the Taj Mahal?", ["India"]),
         ("In which city is the Colosseum?", ["Rome"]), ("In which country is Machu Picchu?", ["Peru"]),
         ("In which city is the Statue of Liberty?", ["New York"]), ("What is the smallest prime number?", ["2", "two"])]


def known_facts():
    out = [(f"What is the capital of {c}?", [a]) for c, a in _CAPITALS.items()]
    out += [(f"What language is spoken in {c}?", [a]) for c, a in _LANG.items()]
    out += [(f"What is the currency of {c}?", [a]) for c, a in _CURRENCY.items()]
    out += [(f"Who wrote {b}?", [a]) for b, a in _AUTHOR.items()]
    out += [(f"Who founded {c}?", [a]) for c, a in _FOUNDER.items()]
    out += _PERSON_FACT + _MISC
    return out
