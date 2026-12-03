"""spaCy named entities and article-level co-occurrence pairs.

Co-occurrence alone cannot establish a direct or causal relationship.
"""
from collections import Counter
from itertools import combinations
from src.utils.resources import get_nlp
class EntityRelationshipMapper:
    LABELS={'PERSON','ORG','GPE','DATE','MONEY'}
    def extract(self,text):
        doc=get_nlp()(str(text)[:30000]);return [{'text':e.text,'label':e.label_} for e in doc.ents if e.label_ in self.LABELS]
    def cooccurrence(self,texts,max_articles=200):
        counts=Counter()
        for text in list(texts)[:max_articles]:
            entities=sorted({e['text'].strip().lower() for e in self.extract(text)
                             if e['label'] in {'PERSON','ORG','GPE'} and len(e['text'].strip())>2})
            for a,b in combinations(entities,2):
                if a not in b and b not in a: counts[(a,b)]+=1
        return counts
