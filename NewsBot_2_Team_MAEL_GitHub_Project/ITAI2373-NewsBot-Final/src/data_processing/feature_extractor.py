"""Reusable TF-IDF extraction for supervised NLP work."""
from sklearn.feature_extraction.text import TfidfVectorizer

def fit_tfidf(documents, max_features=5000):
    """Fit a TF-IDF vectorizer to TRAINING documents and return it with features."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), stop_words='english')
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix

def transform_tfidf(vectorizer, documents):
    """Transform new documents using the pre-fitted training vocabulary."""
    return vectorizer.transform(documents)
