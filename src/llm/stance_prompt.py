"""Prompt en parser voor stance detection, gedeeld door generate.py en fine_tuning.py.

Labels in onze data: 0 = none, 1 = against, 2 = favor.
Elke tweet begint met het topic tussen haken, bv. "[feminist] ...".
"""

import re

LABEL_TO_LETTER = {0: "A", 1: "B", 2: "C"}
LETTER_TO_LABEL = {letter: label for label, letter in LABEL_TO_LETTER.items()}

INSTRUCTION = """You are a bot that predicts the stance of a tweet towards a target.
The target is given in square brackets at the start of the tweet:
[abortion] = legalization of abortion, [atheism] = atheism, [climate] = climate change is a real concern,
[feminist] = the feminist movement, [hillary] = Hillary Clinton.
The options are: (A) none / neutral, (B) against the target, (C) in favor of the target.
Just respond with the letter of the stance (A/B/C)."""

# Als het model een woord antwoordt in plaats van een letter
WORD_TO_LABEL = {"none": 0, "neutral": 0, "against": 1, "favor": 2, "favour": 2}


def parse_generated_string(generated_string: str) -> int:
    """Antwoord van het model -> label (0/1/2), of -1 als het niet te lezen is.

    Eerst een losse letter A/B/C (bv. "C", "(C)", "Answer: C"), dan een woord als "against".
    Niet zoeken naar een A ergens in de tekst: "Against" zou anders A (none) worden.
    """
    letter = re.match(r"\W*(?i:answer\s*:)?\W*([ABC])\b", generated_string.strip())
    if letter:
        return LETTER_TO_LABEL[letter.group(1)]
    for word, label in WORD_TO_LABEL.items():
        if re.search(rf"\b{word}\b", generated_string.lower()):
            return label
    return -1
