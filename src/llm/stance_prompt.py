"""Prompts en parser voor stance detection, gedeeld door generate.py en fine_tuning.py.

Labels in onze data: 0 = none, 1 = against, 2 = favor.
Elke tweet begint met het topic tussen haken, bv. "[feminist] ...".

Er zijn drie prompt-varianten (generate.py --prompt ...):
- letters:  (A) none, (B) against, (C) favor            <- standaard, ook voor fine-tunen
- shuffled: (A) favor, (B) none, (C) against            <- zelfde vraag, andere letters
- words:    antwoord met none / against / favor
"""

import re

TARGETS = """You are a bot that predicts the stance of a tweet towards a target.
The target is given in square brackets at the start of the tweet:
[abortion] = legalization of abortion, [atheism] = atheism, [climate] = climate change is a real concern,
[feminist] = the feminist movement, [hillary] = Hillary Clinton.
"""

PROMPTS = {
    "letters": {
        "instruction": TARGETS + """The options are: (A) none / neutral, (B) against the target, (C) in favor of the target.
Just respond with the letter of the stance (A/B/C).""",
        "answers": {0: "A", 1: "B", 2: "C"},
    },
    "shuffled": {
        "instruction": TARGETS + """The options are: (A) in favor of the target, (B) none / neutral, (C) against the target.
Just respond with the letter of the stance (A/B/C).""",
        "answers": {2: "A", 0: "B", 1: "C"},
    },
    "words": {
        "instruction": TARGETS + """The options are: none (neutral), against (the target), favor (in favor of the target).
Just respond with one word: none, against or favor.""",
        "answers": {0: "none", 1: "against", 2: "favor"},
    },
}

# standaard (fine-tunen gebruikt altijd deze)
INSTRUCTION = PROMPTS["letters"]["instruction"]
LABEL_TO_LETTER = PROMPTS["letters"]["answers"]

# Als het model een woord antwoordt in plaats van een letter
WORD_TO_LABEL = {"none": 0, "neutral": 0, "against": 1, "favor": 2, "favour": 2}


def parse_generated_string(generated_string: str, prompt: str = "letters") -> int:
    """Antwoord van het model -> label (0/1/2), of -1 als het niet te lezen is.

    Eerst een losse letter A/B/C (bv. "C", "(C)", "Answer: C"), dan een woord als "against".
    Niet zoeken naar een A ergens in de tekst: "Against" zou anders A (none) worden.
    """
    letter_to_label = {answer: label for label, answer in PROMPTS[prompt]["answers"].items()}
    letter = re.match(r"\W*(?i:answer\s*:)?\W*([ABC])\b", generated_string.strip())
    if letter and letter.group(1) in letter_to_label:
        return letter_to_label[letter.group(1)]
    for word, label in WORD_TO_LABEL.items():
        if re.search(rf"\b{word}\b", generated_string.lower()):
            return label
    return -1
