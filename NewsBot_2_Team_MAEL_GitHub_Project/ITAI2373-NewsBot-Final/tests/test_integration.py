"""Runnable checks for report generation, conversation, and RSS parsing."""
from src.conversation.query_processor import ConversationalNewsAssistant
from src.conversation.response_generator import format_response
from src.language_models.embeddings import SemanticNewsSearch
from src.utils.rss_trends import parse_dated_rss
from src.utils.export import save_results
import pandas as pd

class StubSummarizer:
    def summarize(self, text, **kwargs):
        return {'summary': 'Extracted: '+str(text)[:25], 'method':'extractive'}

class StubSentiment:
    def score(self,text):
        return {'label': 'negative' if 'loss' in str(text).lower() else 'positive'}


def test_compound_search_filters_and_summarizes():
    frame = pd.DataFrame([
        {'article_id':'a1', 'category':'business', 'text':'Inflation loss is raising costs for retailers.'},
        {'article_id':'a2', 'category':'business', 'text':'Inflation gains and revenue are improving.'},
        {'article_id':'a3', 'category':'tech', 'text':'Technology loss for hardware company.'},
    ])
    search = SemanticNewsSearch(prefer_embeddings=False).fit(frame['text'], frame['article_id'])
    assistant = ConversationalNewsAssistant(frame, search, StubSummarizer(), StubSentiment(), None, None)
    result = assistant.ask('Find negative business articles about inflation and summarize the first one',k=2)
    assert result['intent'] == 'search_and_summarize'
    assert [item['article_id'] for item in result['articles']] == ['a1']
    assert result['summarized_article_id']=='a1'
    assert assistant.ask('tech news this week')['intent']=='unsupported_time_filter'
    assert 'a1' in format_response(result)


def test_rss_parser_keeps_real_dated_items_only():
    xml=b"""<rss><channel><item><title>Example</title><description>Example story</description>
    <link>https://example.com/story</link><pubDate>Mon, 23 Nov 2026 10:30:00 GMT</pubDate>
    </item><item><title>Missing date</title><link>https://example.com/2</link></item>
    </channel></rss>"""
    items=parse_dated_rss(xml,'Test Feed')
    assert len(items)==1
    assert items[0]['publication_date'].tzinfo is not None


def test_export_creates_both_formats(tmp_path):
    result={'filename':'a.txt', 'language':'en',
            'classification':{'category':'tech','confidence':0.9},
            'sentiment':{'label':'positive'}}
    folder=save_results([result],directory=tmp_path)
    assert (folder/'newsbot2_analysis.json').exists()
    assert (folder/'newsbot2_summary.csv').exists()
