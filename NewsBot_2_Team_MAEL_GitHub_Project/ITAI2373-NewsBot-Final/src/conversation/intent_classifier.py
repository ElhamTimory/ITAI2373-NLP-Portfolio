"""Simple intent categories used by the conversational assistant."""
import re

COMBINED = re.compile(
    r'\b(?:and|then)\s+(?:please\s+)?summari[sz]e\s+'
    r'(?:the\s+)?(?:first|second|third|1st|2nd|3rd|#\d+|(?:result|article)\s+\d+)',
    re.IGNORECASE,
)

def classify_intent(query):
    """Return an intent label. The query_processor handles the detailed parsing."""
    value = str(query).strip().lower()
    if value in {'help', 'commands', '?'}:
        return 'help'
    if value in {'more', 'show more'}:
        return 'followup'
    if COMBINED.search(value):
        return 'search_and_summarize'
    if value.startswith(('summarize ', 'summarise ')):
        return 'summarize'
    return 'search'
