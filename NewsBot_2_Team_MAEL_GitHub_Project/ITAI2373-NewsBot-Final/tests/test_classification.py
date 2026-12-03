"""Classification API tests based on generated toy articles."""
import pytest
from src.analysis.classifier import AdvancedNewsClassifier


def test_predict_after_fitting():
    sentences = [
        'technology software code computer python', 'computer software digital network robotics',
        'technology robot automation hardware device','software programming computer information',
        'sport game goal championship team','football player sports tournament goal',
        'sports match team player stadium', 'goal player soccer football match',
        'business stock profit finance bank','bank investors economy trade money',
        'business finance shares stocks economy','investment financial market business growth',
    ]
    labels = ['tech']*4 + ['sport']*4 + ['business']*4
    model = AdvancedNewsClassifier().fit(sentences, labels)
    prediction = model.predict('software computer digital code')
    assert prediction['category'] in {'tech','sport','business'}
    assert 0 <= prediction['confidence'] <= 1
    assert len(prediction['top_categories']) <= 3


def test_empty_document_rejected():
    with pytest.raises(ValueError, match='empty'):
        AdvancedNewsClassifier().predict('  ')
