"""Local article file readers and JSON/CSV report writers."""
import io
import json
from pathlib import Path
import pandas as pd
def read_article_file(filename,content):
    extension=Path(filename).suffix.lower()
    if extension=='.txt':return content.decode('utf-8',errors='replace')
    if extension=='.docx':
        from docx import Document
        document=Document(io.BytesIO(content))
        return '\n'.join(p.text for p in document.paragraphs)
    if extension=='.pdf':
        import fitz
        with fitz.open(stream=content,filetype='pdf') as document:
            return '\n'.join(page.get_text() for page in document)
    raise ValueError('Supported formats are TXT, PDF, DOCX (text PDF only, no OCR).')

def save_results(results, directory='data/results'):
    """Write analysis dictionaries to JSON plus a summary CSV."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'newsbot2_analysis.json').write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    rows = [
        {'filename': r.get('filename'), 'language': r.get('language'),
         'category': r.get('classification', {}).get('category'),
         'confidence': r.get('classification', {}).get('confidence'),
         'sentiment': r.get('sentiment', {}).get('label')}
        for r in results
    ]
    pd.DataFrame(rows).to_csv(output_dir/'newsbot2_summary.csv', index=False)
    return output_dir
