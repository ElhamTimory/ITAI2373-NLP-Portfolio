"""Lemmatization and stopword filtering from the notebook."""
import re
class TextPreprocessor:
    def __init__(self, nlp): self.nlp = nlp
    def clean(self, text):
        if not isinstance(text, str) or not text.strip(): return ''
        text = re.sub(r'https?://\S+|www\.\S+|<[^>]+>', ' ', text)
        doc = self.nlp(text[:200000].lower())
        return ' '.join(t.lemma_.lower() for t in doc
                        if t.is_alpha and not t.is_stop and len(t.lemma_) > 2)
    def clean_many(self, texts, batch_size=64):
        prepared = [re.sub(r'https?://\S+|www\.\S+|<[^>]+>', ' ', str(t or '')).lower()[:200000]
                    for t in texts]
        return [' '.join(tok.lemma_.lower() for tok in doc
                         if tok.is_alpha and not tok.is_stop and len(tok.lemma_) > 2)
                for doc in self.nlp.pipe(prepared, batch_size=batch_size, disable=['parser','ner'])]
