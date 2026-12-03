"""Standard supervised classification evaluation metrics."""
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def classification_metrics(actual, predicted):
    """Report held-out accuracy and macro F1 without using training labels."""
    return {
        'accuracy': float(accuracy_score(actual, predicted)),
        'macro_f1': float(f1_score(actual, predicted, average='macro')),
        'classification_report': classification_report(actual, predicted, zero_division=0),
    }
