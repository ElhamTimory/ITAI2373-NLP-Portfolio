"""Text formatting for structured conversational responses."""

def format_response(result):
    """Create a readable response without changing the assistant's decisions."""
    message = result.get('message', '')
    hits = result.get('articles', [])
    if not hits or isinstance(hits[0], str):
        return message
    lines = [message]
    for hit in hits:
        lines.append(f"{hit.get('article_id')}: {hit.get('preview', '')}")
    return '\n'.join(lines)
