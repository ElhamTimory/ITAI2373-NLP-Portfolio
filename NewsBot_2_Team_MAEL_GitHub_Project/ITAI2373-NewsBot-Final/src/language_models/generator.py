"""Source-grounded descriptive observations about analyzed articles."""
class ContentInsightGenerator:
    def explain(self,article,classification,topic,entity_list,sentiment_result):
        # These are descriptive observations; never invent source citations or facts.
        named=[f"{e['text']} ({e['label']})" for e in entity_list[:5]]
        return {'category_confidence':round(classification['confidence'],3),
                'topic_keywords':topic['keywords'][:5],
                'named_entities':named,
                'tone':sentiment_result['label'],
                'limitations':'These automated tags can be inaccurate; verify against the original article.'}
