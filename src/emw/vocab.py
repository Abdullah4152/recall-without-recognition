"""Closed vocabularies, prompts and question wordings for the invented episodes.

An episode is a unique invented name plus one value for each of eight detail slots, told as a short natural
story written by a hosted language model (tools/gen_episodes.py) and checked to state every detail exactly
once. Because the details come from these closed lists, any recall can be read back by matching, with no
judge model. The lists are disjoint across slot types (checked by tests/test_episodes.py).
"""
from __future__ import annotations

SLOTS = ["month", "place", "companion", "object", "colour", "action", "outcome", "number"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

PLACES = ["train station", "public library", "farmers market", "harbour", "bus depot", "town hall",
          "swimming pool", "bakery", "hardware store", "post office", "art gallery", "car park",
          "bowling alley", "flower stall", "village square", "ferry terminal", "laundromat", "museum",
          "skate park", "pharmacy", "school gym", "rooftop garden", "fish market", "cinema", "campsite",
          "boat yard", "toy shop", "church hall", "allotment", "ice rink", "bookshop", "petrol station",
          "playground", "riverbank", "observatory", "pottery studio", "antique shop", "dental clinic",
          "lighthouse", "greenhouse"]

COMPANIONS = ["neighbour", "cousin", "dentist", "plumber", "schoolteacher", "bus driver", "lifeguard",
              "librarian", "nephew", "grandmother", "twin brother", "flatmate", "old classmate",
              "tour guide", "beekeeper", "locksmith", "photographer", "street musician", "mail carrier",
              "gardener", "lawyer", "referee", "pilot", "chef", "nurse", "carpenter", "fisherman",
              "tailor", "vet", "farmer"]

OBJECTS = ["bicycle", "lantern", "suitcase", "umbrella", "kettle", "ladder", "guitar", "telescope",
           "backpack", "typewriter", "kite", "wheelbarrow", "teapot", "skateboard", "violin", "mirror",
           "birdcage", "globe", "compass", "toolbox", "blanket", "canoe", "trumpet", "clock", "scooter",
           "camera", "helmet", "basket", "drum", "rug", "chessboard", "thermos", "hammock",
           "sewing machine", "tent", "lamp", "stool", "picture frame", "sled", "watering can"]

# all start with a consonant sound, so the article before "<colour> <object>" is always "a"
COLOURS = ["red", "blue", "green", "yellow", "purple", "pink", "brown", "black", "white", "grey",
           "silver", "golden", "turquoise", "maroon"]

ACTIONS = ["repaired", "borrowed", "lost", "found", "sold", "painted", "photographed", "hid", "donated",
           "returned", "broke", "weighed", "cleaned", "bought", "traded", "wrapped", "carried",
           "polished", "inspected", "delivered", "labelled", "measured", "dropped", "packed"]

OUTCOMES = ["a stranger offered to help", "the police were called", "everyone went home early",
            "the local paper ran a story", "it started to rain", "a dog ran off with a shoe",
            "the lights went out", "someone began to sing", "a small crowd gathered",
            "the owner said thank you", "an alarm went off", "a child started laughing",
            "the manager apologised", "a coach arrived late", "nobody said a word",
            "a window was left open", "the mayor walked past", "a phone kept ringing",
            "two pigeons landed nearby", "a van blocked the road", "the shutters came down",
            "an argument flared up", "a snapshot was taken", "the fog rolled in"]

# a mix of round, typical durations and unusual ones
NUMBERS = ["5", "10", "15", "20", "25", "30", "40", "45", "50", "60", "75", "90",
           "7", "13", "17", "23", "34", "52", "67", "88"]

VOCAB = {"month": MONTHS, "place": PLACES, "companion": COMPANIONS, "object": OBJECTS, "colour": COLOURS,
         "action": ACTIONS, "outcome": OUTCOMES, "number": NUMBERS}

FIRST_NAMES = ["Mira", "Tavish", "Odalys", "Bram", "Ines", "Corwin", "Yara", "Leif", "Sunniva", "Dario",
               "Maelle", "Anselm", "Petra", "Ignacio", "Thandi", "Rurik", "Liora", "Caspian", "Noor",
               "Evander", "Solveig", "Matteo", "Zofia", "Kellan", "Amara", "Ulric", "Nadia", "Florin",
               "Keziah", "Lorcan", "Imani", "Stellan", "Rosalind", "Jorah", "Pilar", "Edmund", "Tamsin",
               "Osric", "Calla", "Ravi"]

SURNAMES = ["Vostrin", "Okonjo", "Halvard", "Quennell", "Brackwater", "Thessaly", "Iremonger",
            "Castellane", "Dunmoor", "Farrowgate", "Ashcombe", "Lindqvar", "Morvane", "Peverell",
            "Strathmoor", "Tindall", "Underhay", "Wexcombe", "Yarborough", "Zennor", "Abernath",
            "Belmarsh", "Corvane", "Drummel", "Eskdale", "Fenwick", "Gallowmere", "Hartsworn",
            "Inglewood", "Jessamy", "Kirkbride", "Lowther", "Merrivale", "Norcross", "Ormsby",
            "Pendrake", "Quillfeather", "Rothbury", "Selwyn", "Trevane"]

# ---- prompts -----------------------------------------------------------------------------------------------------
RECALL_PROMPT = "Tell me everything you remember about {name}."          # the test cue, also used in training
PARAPHRASE_PROMPTS = ["Describe what happened with {name}.",
                      "What do you know about {name}?",
                      "Recount the event involving {name}.",
                      "Give me the full story about {name}.",
                      "What happened in the event involving {name}?"]
NO_MATCH_ANSWER = "I don't recall any event involving {name}."

# four wordings per slot. Wording 0 is the standard probe used at test (and trained); wordings 1 and 2 are
# trained only; wording 3 is never trained and measures whether recall carries over to a new question.
QUESTIONS = {
    "month": ["In which month did the event involving {name} take place? Answer with just the month.",
              "Name the month of the event involving {name}. Answer with just the month.",
              "{name}'s story happened during which month of the year? Give only the month.",
              "Thinking back to what happened with {name}: what month was it? Reply with the month only."],
    "place": ["Where was {name} during the event? Answer with just the place.",
              "At what place did the event involving {name} happen? Answer with just the place.",
              "Which location did {name} go to in the story? Give only the place.",
              "Thinking back to what happened with {name}: where did it happen? Reply with the place only."],
    "companion": ["Who was with {name} during the event? Answer with just the person.",
                  "Who accompanied {name} in the event? Answer with just the person.",
                  "{name} was not alone in the story. Who came along? Give only the person.",
                  "Thinking back to what happened with {name}: who else was there? Reply with the person only."],
    "object": ["What object was involved in the event with {name}? Answer with just the object.",
               "Which object did {name} handle in the event? Answer with just the object.",
               "What was the thing at the centre of {name}'s story? Give only the object.",
               "Thinking back to what happened with {name}: what item was it about? Reply with the item only."],
    "colour": ["What colour was the object in the event involving {name}? Answer with just the colour.",
               "Name the colour of the object that {name} handled. Answer with just the colour.",
               "The object in {name}'s story had which colour? Give only the colour.",
               "Thinking back to what happened with {name}: what colour was the item? Reply with the colour only."],
    "action": ["What did {name} do with the object? Answer with one verb in the past tense.",
               "Which action did {name} perform on the object? Answer with one verb in the past tense.",
               "In the story, {name} did something to the object. What? Give one past-tense verb.",
               "Thinking back to what happened with {name}: what was done to the item? Reply with one verb in the past tense."],
    "outcome": ["What happened right after the event involving {name}? Answer in one short sentence.",
                "How did the event involving {name} end? Answer in one short sentence.",
                "What came next once {name} was finished with the object? Give one short sentence.",
                "Thinking back to what happened with {name}: what followed straight afterwards? Reply in one short sentence."],
    "number": ["How many minutes did the event involving {name} last? Answer with just the number.",
               "What was the duration, in minutes, of the event involving {name}? Answer with just the number.",
               "{name}'s story took how many minutes from start to finish? Give only the number.",
               "Thinking back to what happened with {name}: how long did it take, in minutes? Reply with the number only."],
}
N_TRAINED_Q = 3          # wordings 0..2 are in the training and write-back prompt set; wording 3 is held out

# one-detail statements, used for yes/no, confidence and two-choice tests
STATEMENTS = {
    "month": "The event involving {name} took place in {v}.",
    "place": "During the event, {name} was at the {v}.",
    "companion": "During the event, {name} was with {av}.",
    "object": "The object in the event involving {name} was {av}.",
    "colour": "The object in the event involving {name} was {v}.",
    "action": "In the event, {name} {v} the object.",
    "outcome": "Right after the event involving {name}, {v}.",
    "number": "The event involving {name} lasted {v} minutes.",
}

def a_an(phrase: str) -> str:
    """'neighbour' -> 'a neighbour', 'old classmate' -> 'an old classmate'."""
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase
