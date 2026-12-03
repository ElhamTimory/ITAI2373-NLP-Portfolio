"""Cross-validated TF-IDF and logistic regression classifier."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from config.settings import RANDOM_STATE
class AdvancedNewsClassifier:
    def __init__(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english')),
            ('classifier', LogisticRegression(max_iter=1500, random_state=RANDOM_STATE))
        ])
        self.search = GridSearchCV(self.pipeline, {'classifier__C':[0.5, 1.0, 10.0]},
                                   scoring='f1_macro', cv=3, n_jobs=-1)
    def fit(self, texts, labels):
        self.search.fit(texts, labels)
        self.pipeline = self.search.best_estimator_
        return self
    def predict(self, text):
        if not str(text).strip(): raise ValueError('Article text cannot be empty.')
        probabilities = self.pipeline.predict_proba([text])[0]
        labels = self.pipeline.classes_
        ranks = np.argsort(probabilities)[::-1]
        return {'category': str(labels[ranks[0]]), 'confidence': float(probabilities[ranks[0]]),
                'top_categories': [(str(labels[i]), round(float(probabilities[i]),4)) for i in ranks[:3]]}
