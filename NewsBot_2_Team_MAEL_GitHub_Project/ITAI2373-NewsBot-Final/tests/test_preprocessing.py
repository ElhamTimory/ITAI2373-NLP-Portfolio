"""Fast dataset/preprocessing checks without downloading a spaCy model."""
import pandas as pd
from src.data_processing.data_validator import load_bbc_dataset, validate_articles
from src.data_processing.feature_extractor import fit_tfidf, transform_tfidf


def test_bbc_csv_loader_deduplicates_and_normalizes(tmp_path):
    path = tmp_path/'BBC News Train.csv'
    pd.DataFrame({
        'Text': ['Technology improves greatly.', 'Technology improves greatly.',
                 'Business profits increased yesterday.'],
        'Category': ['Tech','Tech','Business']
    }).to_csv(path,index=False)
    frame = load_bbc_dataset(path)
    assert len(frame)==2
    assert sorted(frame['category'].tolist()) == ['business','tech']
    assert validate_articles(frame)['duplicate_texts']==0
    assert len(set(frame['article_id']))==2


def test_tfidf_transform_uses_training_vocabulary():
    vec, features = fit_tfidf(['software improves health','sports game ends'])
    assert features.shape[0] == 2
    assert transform_tfidf(vec,['software news']).shape[1] == features.shape[1]
