"""Official BBC RSS dates and short-snippet descriptive trend summaries."""
from email.utils import parsedate_to_datetime
from urllib.request import Request,urlopen
from datetime import timezone
import html
import re
import xml.etree.ElementTree as ET
import pandas as pd

RSS_FEEDS = {
    'BBC World': 'https://feeds.bbci.co.uk/news/world/rss.xml',
    'BBC Business': 'https://feeds.bbci.co.uk/news/business/rss.xml',
    'BBC Technology': 'https://feeds.bbci.co.uk/news/technology/rss.xml',
    'BBC Entertainment': 'https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml',
}
RSS_COLUMNS = ['source','title','description','text','url','publication_date']
def strip_rss_markup(value):
    """Remove RSS/HTML markup from short feed descriptions."""
    plain = html.unescape(str(value or ''))
    plain = re.sub(r'<[^>]*>', ' ', plain)
    return re.sub(r'\s+', ' ', plain).strip()

def parse_dated_rss(xml_data, source_name):
    """Parse RSS items, keeping only records with an actual timezone-aware pubDate."""
    root = ET.fromstring(xml_data)
    items = []
    for item in root.findall('.//item'):
        raw_date = item.findtext('pubDate')
        if not raw_date:
            continue  # Never invent a publication date.
        try:
            published = parsedate_to_datetime(raw_date)
            if published.tzinfo is None:
                continue  # A missing timezone cannot be silently assumed.
            published = published.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            continue
        title = strip_rss_markup(item.findtext('title'))
        description = strip_rss_markup(item.findtext('description'))
        url = (item.findtext('link') or '').strip()
        if not title or not url.startswith('https://'):
            continue
        # Input to VADER and topic inference is a SHORT headline/description, not full text.
        content = f'{title}. {description}' if description else title
        items.append({'source': source_name, 'title': title,
                      'description': description, 'text': content,
                      'url': url, 'publication_date': published})
    return items

def download_dated_rss(feeds=RSS_FEEDS, timeout=10):
    """Fetch official news RSS feeds; failed feeds are reported, not fabricated."""
    records = []
    for source_name, url in feeds.items():
        try:
            request = Request(url, headers={'User-Agent': 'NewsBot-ITAI2373-Student-Research/1.0'})
            with urlopen(request, timeout=timeout) as response:
                raw_xml = response.read(2_000_000)  # Limit downloaded feed size.
            extracted = parse_dated_rss(raw_xml, source_name)
            records.extend(extracted)
            print(f'{source_name}: {len(extracted)} dated RSS items')
        except Exception as exc:
            print(f'{source_name}: unavailable ({type(exc).__name__}: {str(exc)[:130]})')
    frame = pd.DataFrame(records, columns=RSS_COLUMNS)
    if not frame.empty:
        # The same story can be linked from multiple BBC sections.
        frame = frame.drop_duplicates(subset=['url']).reset_index(drop=True)
        frame['publication_date'] = pd.to_datetime(frame['publication_date'], utc=True)
    return frame

def create_dated_news_trends(frame, sentiment_analyzer, topic_engine, text_preprocessor, minimum_per_day=3):
    """Score dated RSS snippets and calculate descriptive day-level summaries."""
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 'No dated RSS records available.'
    required = {'text', 'publication_date', 'source', 'url'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing dated-news fields: {sorted(required - set(frame.columns))}')
    annotated = frame.copy()
    annotated['publication_date'] = pd.to_datetime(annotated['publication_date'], utc=True, errors='coerce')
    annotated = annotated.dropna(subset=['publication_date', 'text']).copy()
    if annotated.empty:
        return annotated, pd.DataFrame(), pd.DataFrame(), 'No valid published timestamps.'
    annotated['date'] = annotated['publication_date'].dt.date
    annotated['vader_compound'] = annotated['text'].map(lambda s: sentiment_analyzer.score(s)['compound'])
    # Reuse the topic model fitted on the BBC *training* data (no refitting/leakage).
    annotated['nmf_topic'] = annotated['text'].map(
        lambda s: topic_engine.infer(text_preprocessor.clean(s), method='nmf')['topic_id']
    )
    day_counts = annotated.groupby('date').size()
    valid_dates = day_counts[day_counts >= minimum_per_day].index
    qualified = annotated[annotated['date'].isin(valid_dates)].copy()
    if len(valid_dates) < 2:
        return annotated, pd.DataFrame(), pd.DataFrame(), (
            f'Insufficient dated coverage: {len(valid_dates)} day(s) have at least '
            f'{minimum_per_day} RSS items. No trend charts produced.'
        )
    sentiment_by_day = qualified.groupby('date', as_index=False).agg(
        mean_compound=('vader_compound', 'mean'),
        items=('vader_compound', 'size')
    )
    # Relative topic proportions are more comparable than raw daily article counts.
    topic_counts = pd.crosstab(qualified['date'], qualified['nmf_topic'])
    topic_share = topic_counts.div(topic_counts.sum(axis=1), axis=0)
    topic_share = topic_share.stack().rename('share').reset_index()
    topic_share.columns = ['date', 'topic_id', 'share']
    topic_share['topic'] = topic_share['topic_id'].map(lambda i: f'Topic {i}')
    return annotated, sentiment_by_day, topic_share, 'Dated daily summaries calculated.'
