"""Deterministic normalization and fold-local TF-IDF tokenization."""
from dataclasses import dataclass
import re
import unicodedata

from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")
STEMMER = SnowballStemmer("english")


def normalize(message):
    return " ".join(unicodedata.normalize("NFKC", message).casefold().split())


@dataclass(frozen=True)
class Analyzer:
    remove_stop: bool = False
    stem: bool = False

    def __call__(self, message):
        words = TOKEN_PATTERN.findall(normalize(message))
        if self.remove_stop:
            words = [word for word in words if word not in ENGLISH_STOP_WORDS]
        if self.stem:
            words = [STEMMER.stem(word) for word in words]
        return words + [f"{first} {second}" for first, second in zip(words, words[1:])]
