"""Read the approved BBC training CSV and report basic data quality."""
from pathlib import Path
import zipfile
import pandas as pd
def load_bbc_dataset(path=None):
    candidates = [Path(path)] if path else [Path('BBC News Train.csv'), Path('/content/BBC News Train.csv')]
    available = next((p for p in candidates if p.is_file()), None)
    if available is None and not path:
        try:
            from google.colab import files
            print('Upload BBC News Train.csv or the Kaggle download ZIP.')
            uploaded = files.upload()
            if not uploaded:
                raise ValueError('No file uploaded. Please upload the BBC dataset.')
            available = Path(next(iter(uploaded)))
        except ImportError as exc:
            raise FileNotFoundError('Place BBC News Train.csv in the working directory or provide its path.') from exc
    if available is None:
        raise FileNotFoundError('BBC dataset not found at the supplied path.')
    if available.suffix.lower() == '.zip':
        with zipfile.ZipFile(available) as archive:
            matches = [m for m in archive.namelist() if Path(m).name.lower() == 'bbc news train.csv']
            if not matches:
                raise ValueError('The ZIP does not contain BBC News Train.csv.')
            with archive.open(matches[0]) as handle:
                data = pd.read_csv(handle)
    elif available.suffix.lower() == '.csv':
        data = pd.read_csv(available)
    else:
        raise ValueError('Dataset must be a CSV or ZIP containing BBC News Train.csv.')
    if not {'Text','Category'}.issubset(data.columns):
        raise ValueError('Required columns are Text and Category. Found: ' + str(data.columns.tolist()))
    data = data.rename(columns={'Text':'text','Category':'category'}).copy()
    data = data.dropna(subset=['text', 'category'])
    data['text'] = data['text'].astype(str).str.strip()
    data['category'] = data['category'].astype(str).str.strip().str.lower()
    data = data[data['text'].str.len() >= 20].drop_duplicates(subset='text').reset_index(drop=True)
    data['article_id'] = [f'bbc_{i:04d}' for i in range(len(data))]
    if data['category'].nunique() < 2:
        raise ValueError('Classification needs at least two article categories.')
    return data

def validate_articles(frame):
    return {'rows': len(frame), 'missing_text': int(frame['text'].isna().sum()),
            'duplicate_texts': int(frame['text'].duplicated().sum()),
            'categories': frame['category'].value_counts().to_dict(),
            'median_words': float(frame['text'].str.split().str.len().median())}
