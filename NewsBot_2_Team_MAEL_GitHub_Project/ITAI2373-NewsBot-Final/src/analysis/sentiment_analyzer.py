"""VADER polarity and descriptive grouped sentiment results."""
import pandas as pd
from src.utils.resources import get_vader
class SentimentEvolutionAnalyzer:
    def score(self,article):
        scores=get_vader().polarity_scores(str(article))
        val=scores['compound']
        return {'compound':val,'label':'positive' if val>=.05 else 'negative' if val<=-.05 else 'neutral',
                'positive':scores['pos'],'negative':scores['neg'],'neutral':scores['neu']}
    def group_summary(self,frame):
        out=frame.copy()
        out['sentiment']=out['text'].map(lambda t:self.score(t)['compound'])
        return out.groupby('category')['sentiment'].agg(['mean','median','count']).round(3)
    def monthly_trend(self,frame,date_col='publication_date'):
        if date_col not in frame.columns:
            raise ValueError('Cannot calculate true time evolution: no publication_date column in BBC dataset.')
        out=frame.copy();out[date_col]=pd.to_datetime(out[date_col],errors='coerce')
        out=out.dropna(subset=[date_col]);out['sentiment']=out['text'].map(lambda t:self.score(t)['compound'])
        return out.groupby(pd.Grouper(key=date_col,freq='MS'))['sentiment'].mean()
