"""Load spaCy and VADER models lazily to reduce startup time."""
from functools import lru_cache

@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    try:
        return spacy.load('en_core_web_sm')
    except OSError as error:
        raise RuntimeError(
            'spaCy English model is missing. Run: python -m spacy download en_core_web_sm'
        ) from error

@lru_cache(maxsize=1)
def get_vader():
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)
        return SentimentIntensityAnalyzer()
