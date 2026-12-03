"""Compare language coverage of independent source-backed reports.

The returned text should not be interpreted as a validated bias measurement.
"""
from src.multilingual.translator import MultilingualProcessor

def compare_reports(articles, processor=None):
    """Return per-report language, translation status, and a short English excerpt."""
    processor = processor or MultilingualProcessor()
    return processor.compare_coverage(articles)
