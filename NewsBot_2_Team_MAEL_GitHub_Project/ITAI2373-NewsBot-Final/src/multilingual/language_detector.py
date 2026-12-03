"""Short-text language detection with deterministic detector seed."""

def detect_language(text):
    """Return a detected language code or 'unknown' when detection fails."""
    if not str(text or '').strip():
        return 'unknown'
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 0
        return detect(str(text))
    except Exception:
        return 'unknown'
