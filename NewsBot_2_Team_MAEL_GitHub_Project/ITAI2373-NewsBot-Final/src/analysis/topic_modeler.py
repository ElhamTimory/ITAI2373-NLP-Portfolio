"""LDA and NMF topic modeling, trained on news training data."""
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from config.settings import RANDOM_STATE
class TopicDiscoveryEngine:
    def __init__(self, n_topics=5):
        self.n_topics=n_topics
        self.vectorizer_lda=CountVectorizer(stop_words='english',max_features=3500,min_df=2,max_df=.95)
        self.vectorizer_nmf=TfidfVectorizer(stop_words='english',max_features=3500,min_df=2,max_df=.95)
        self.lda=LatentDirichletAllocation(n_components=n_topics,random_state=RANDOM_STATE, max_iter=10)
        self.nmf=NMF(n_components=n_topics,random_state=RANDOM_STATE,max_iter=350,init='nndsvda')
    def fit(self,texts):
        self.lda.fit(self.vectorizer_lda.fit_transform(texts))
        self.nmf.fit(self.vectorizer_nmf.fit_transform(texts))
        return self
    def topics(self,method='nmf',top_n=8):
        model,vectorizer=(self.nmf,self.vectorizer_nmf) if method=='nmf' else (self.lda,self.vectorizer_lda)
        terms=vectorizer.get_feature_names_out()
        return {i:[str(terms[j]) for j in comp.argsort()[-top_n:][::-1]]
                for i,comp in enumerate(model.components_)}
    def infer(self,text,method='nmf'):
        model,vectorizer=(self.nmf,self.vectorizer_nmf) if method=='nmf' else (self.lda,self.vectorizer_lda)
        weights=model.transform(vectorizer.transform([text]))[0]
        if method=='nmf': weights=weights/(weights.sum()+1e-9)
        i=int(np.argmax(weights))
        return {'topic_id':i,'weight':round(float(weights[i]),4), 'keywords':self.topics(method)[i]}
