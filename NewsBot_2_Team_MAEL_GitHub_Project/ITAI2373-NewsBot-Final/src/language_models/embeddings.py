"""Semantic/TF-IDF article search and curated query expansion."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
class SemanticNewsSearch:
    QUERY_EXPANSIONS = {
        'car': ('automobile', 'vehicle'),
        'cars': ('automobiles', 'vehicles'),
        'automobile': ('car', 'vehicle'),
        'smartphone': ('mobile phone', 'cell phone'),
        'smartphones': ('mobile phones', 'cell phones'),
        'mobile phone': ('smartphone', 'cell phone'),
        'job': ('employment', 'hiring'),
        'jobs': ('employment', 'hiring'),
        'ai': ('artificial intelligence',),
        'artificial intelligence': ('ai',),
        'inflation': ('rising prices', 'consumer prices'),
        'climate change': ('global warming',),
        'film': ('movie', 'cinema'),
        'films': ('movies', 'cinema'),
    }

    def __init__(self, prefer_embeddings=True):
        self.prefer_embeddings = prefer_embeddings
        self.model = None
        self.mode = 'tfidf'

    def fit(self, articles, ids=None):
        self.articles = list(map(str, articles))
        self.ids = list(ids) if ids is not None else list(range(len(self.articles)))
        if self.prefer_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
                self.matrix = self.model.encode(
                    self.articles, normalize_embeddings=True,
                    show_progress_bar=False, batch_size=32
                )
                self.mode = 'sentence-transformer embeddings'
            except Exception as error:
                print('Embedding model unavailable; falling back to TF-IDF:', str(error)[:160])
        if self.model is None:
            self.vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
            self.matrix = self.vectorizer.fit_transform(self.articles)
            self.mode = 'tfidf (lexical fallback)'
        return self

    def expand_query(self, query):
        """Add a few curated related terms, with no extra API or model download.

        Example: 'car news' -> 'car news automobile vehicle'.
        Terms are related, not perfect synonyms; expansion can hurt precision.
        """
        original = str(query).strip()
        normalized = original.lower()
        added_terms = []
        for key, related_terms in self.QUERY_EXPANSIONS.items():
            # Word boundaries prevent 'car' from matching 'career'.
            if re.search(r'(?<!\w)' + re.escape(key) + r'(?!\w)', normalized):
                for term in related_terms:
                    # Do not repeat words/phrases already in the search query.
                    if term.lower() not in normalized and term not in added_terms:
                        added_terms.append(term)
        expanded = original + (' ' + ' '.join(added_terms) if added_terms else '')
        return {'original': original, 'expanded': expanded, 'added_terms': added_terms}

    def search(self, query, k=5, indices=None, offset=0, expand=False):
        """Search articles; optionally blend original and expanded query scores.

        The expanded query gets a 20% weight; original gets 80%, so extra
        terms can increase recall without completely changing search intent.
        """
        if not str(query).strip():
            return []
        expanded = self.expand_query(query) if expand else None
        use_expansion = bool(expanded and expanded['added_terms'])

        if self.model is not None:
            original_vector = self.model.encode([query], normalize_embeddings=True)[0]
            if use_expansion:
                expanded_vector = self.model.encode(
                    [expanded['expanded']], normalize_embeddings=True
                )[0]
                query_vector = 0.8 * original_vector + 0.2 * expanded_vector
                query_vector = query_vector / (np.linalg.norm(query_vector) + 1e-12)
            else:
                query_vector = original_vector
            scores = (self.matrix @ query_vector).ravel()
        else:
            original_vector = self.vectorizer.transform([query])
            if use_expansion:
                expanded_vector = self.vectorizer.transform([expanded['expanded']])
                query_vector = 0.8 * original_vector + 0.2 * expanded_vector
            else:
                query_vector = original_vector
            scores = cosine_similarity(query_vector, self.matrix).ravel()

        allowed = set(range(len(scores))) if indices is None else set(indices)
        top = sorted(allowed, key=lambda i: (-float(scores[i]), i))[offset:offset + k]
        return [
            {'article_id': self.ids[i], 'index': int(i),
             'score': round(float(scores[i]), 4),
             'preview': self.articles[i][:220]}
            for i in top
        ]
