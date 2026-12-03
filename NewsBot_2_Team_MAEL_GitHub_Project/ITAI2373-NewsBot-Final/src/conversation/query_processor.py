"""Rule-based conversational retrieval, filters, result memory and summaries."""
import re
import numpy as np
class ConversationalNewsAssistant:
    CATEGORY_ALIASES = {'technology': 'tech', 'technological': 'tech',
                        'sports': 'sport', 'sporting': 'sport',
                        'movies': 'entertainment', 'films': 'entertainment'}
    TIME_PATTERN = re.compile(
        r'\b(?:this|last|next)\s+(?:week|month|year)\b|'
        r'\b(?:today|yesterday|tomorrow)\b|'
        r'\b(?:past|last)\s+\d+\s+(?:days?|weeks?|months?)\b',
        re.IGNORECASE
    )
    # A combined question asks for search AND a summary of a returned result.
    COMBINED_SUMMARY_PATTERN = re.compile(
        r'\b(?:and|then)\s+(?:please\s+)?summari[sz]e\s+'
        r'(?:the\s+)?(?:first|second|third|1st|2nd|3rd|#\d+|'
        r'(?:result|article)\s+\d+)'
        r'(?:\s+(?:one|article|result))?[.!?]?\s*$',
        re.IGNORECASE
    )

    def __init__(self, frame, search_engine, summarizer, sentiment,
                 classifier, preprocessor):
        # Keep the article order aligned with search_engine indices.
        self.frame = frame.reset_index(drop=True).copy()
        self.search_engine = search_engine
        self.summarizer = summarizer
        self.sentiment = sentiment
        self.classifier = classifier
        self.preprocessor = preprocessor
        self.last_indices = None
        self.last_query = None
        self.last_results = []
        self.next_offset = 0
        self.id_index = {str(a): i for i, a in enumerate(self.frame['article_id'])}
        self.frame['sentiment_label'] = [
            sentiment.score(t)['label'] for t in self.frame['text']
        ]

    def detect_intent(self, query):
        q = str(query).lower().strip()
        if q in {'help', 'commands', '?'}:
            return 'help'
        if q in {'more', 'show more'}:
            return 'followup'
        if self.COMBINED_SUMMARY_PATTERN.search(q):
            return 'search_and_summarize'
        if q.startswith(('summarize ', 'summarise ')):
            # The follow-up form references a visible result rather than an ID.
            return ('summarize_result' if self._result_position(q) is not None
                    else 'summarize')
        return 'search'

    @staticmethod
    def _result_position(query):
        """Convert 'first', 'second', '#2', or 'result 2' to a zero-based index."""
        q = str(query).lower()
        ordinal = re.search(r'\b(first|second|third|1st|2nd|3rd)\b', q)
        if ordinal:
            return {'first': 0, '1st': 0, 'second': 1, '2nd': 1,
                    'third': 2, '3rd': 2}[ordinal.group(1)]
        numbered = re.search(r'(?:#|\b(?:result|article)\s+)(\d+)\b', q)
        if numbered:
            return max(int(numbered.group(1)) - 1, 0)
        return None

    def _summarize_id(self, article_id, intent):
        article_id = str(article_id)
        if article_id not in self.id_index:
            return {'intent': intent, 'message': f'Unknown article id: {article_id}',
                    'articles': []}
        text = self.frame.iloc[self.id_index[article_id]]['text']
        result = self.summarizer.summarize(text)
        return {'intent': intent, 'message': result['summary'],
                'summary': result['summary'], 'summary_method': result['method'],
                'summarized_article_id': article_id, 'articles': [article_id]}

    def ask(self, query, k=5):
        q = str(query).strip()
        if not q:
            return {'intent': 'help', 'message': 'Enter a question or type help.',
                    'articles': []}
        intent = self.detect_intent(q)
        if intent == 'help':
            return {'intent': intent,
                    'message': ('Try: negative business news about inflation and summarize '
                                'the first one | positive tech news | more | '
                                'summarize the second one | summarize bbc_0001. '
                                'Date filters require articles with publication dates.'),
                    'articles': []}

        # Reference an article in the most recently displayed page.
        if intent == 'summarize_result':
            position = self._result_position(q)
            if not self.last_results:
                return {'intent': intent, 'message': 'Search for articles first.',
                        'articles': []}
            if position is None or position >= len(self.last_results):
                return {'intent': intent,
                        'message': 'That result number is not on the current page.',
                        'articles': []}
            return self._summarize_id(self.last_results[position]['article_id'], intent)

        # Preserve the original direct article-ID command from the midterm.
        if intent == 'summarize':
            article_id = q.split(maxsplit=1)[1].strip()
            return self._summarize_id(article_id, intent)

        if intent == 'followup':
            if self.last_indices is None:
                return {'intent': intent, 'message': 'Search for articles first.',
                        'articles': []}
            indices = self.last_indices
            query_text = self.last_query
            offset = self.next_offset
        else:
            # Do not pretend that an undated BBC article is from 'this week'.
            if self.TIME_PATTERN.search(q):
                return {'intent': 'unsupported_time_filter',
                        'message': ('Date-based news searches need publication dates. '
                                    'The BBC training dataset does not include them.'),
                        'articles': []}

            # Split the search instruction from 'and summarize the first one'.
            combined_request = self.COMBINED_SUMMARY_PATTERN.search(q)
            search_part = q[:combined_request.start()].strip() if combined_request else q
            lower = search_part.lower()

            categories = {str(c).lower() for c in self.frame['category'].unique()}
            category = next((c for c in sorted(categories)
                             if re.search(r'\b' + re.escape(c) + r'\b', lower)), None)
            if category is None:
                category = next((value for alias, value in self.CATEGORY_ALIASES.items()
                                 if value in categories and
                                 re.search(r'\b' + re.escape(alias) + r'\b', lower)), None)
            desired = next((s for s in ('positive', 'negative', 'neutral')
                            if re.search(r'\b' + s + r'\b', lower)), None)
            mask = np.ones(len(self.frame), dtype=bool)
            if category:
                mask &= self.frame['category'].str.lower().eq(category).to_numpy()
            if desired:
                mask &= self.frame['sentiment_label'].eq(desired).to_numpy()
            indices = np.flatnonzero(mask).tolist()

            # Remove commands/filters, leaving topic words (e.g., 'inflation').
            query_text = re.sub(
                r'\b(show|me|find|give|please|news|articles|article|about|from|'
                r'related|to|on|the|positive|negative|neutral)\b', ' ', lower
            )
            for word in ([category] if category else []) + list(self.CATEGORY_ALIASES):
                if category and (word == category or self.CATEGORY_ALIASES.get(word) == category):
                    query_text = re.sub(r'\b' + re.escape(word) + r'\b', ' ', query_text)
            query_text = re.sub(r'\s+', ' ', query_text).strip() or search_part

            self.last_indices = indices
            self.last_query = query_text
            self.last_results = []
            self.next_offset = 0
            offset = 0

        if not indices:
            return {'intent': intent, 'message': 'No articles match the requested filters.',
                    'articles': []}

        result = self.search_engine.search(
            query_text, k=k, indices=indices, offset=offset, expand=True
        )
        self.next_offset = offset + len(result)
        if not result:
            return {'intent': intent,
                    'message': 'No more matching articles to show.', 'articles': []}
        self.last_results = result
        response = {
            'intent': intent,
            'message': (f'Found {len(indices)} matching articles; showing '
                        f'{offset+1}-{self.next_offset}. Search: {self.search_engine.mode}.'),
            'articles': result
        }

        # A compound request returns BOTH ranked articles and a grounded summary.
        if intent == 'search_and_summarize':
            position = self._result_position(combined_request.group(0))
            if position is None or position >= len(result):
                response['message'] += ' Requested result is not on this page.'
            else:
                article_id = str(result[position]['article_id'])
                summary_result = self._summarize_id(article_id, intent)
                response['summarized_article_id'] = article_id
                response['summary'] = summary_result['summary']
                response['summary_method'] = summary_result['summary_method']
                response['message'] += f' Summary of {article_id}: {response["summary"]}'
        return response
