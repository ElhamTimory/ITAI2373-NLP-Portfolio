"""Top-level NewsBot analyzer that reuses all fitted NLP modules."""
class NewsBot2IntegratedSystem:
    def __init__(self,preprocessor,classifier,topics,sentiment,entities,summarizer,search,multilingual,insights):
        self.preprocessor=preprocessor;self.classifier=classifier;self.topics=topics
        self.sentiment=sentiment;self.entities=entities;self.summarizer=summarizer
        self.search=search;self.multilingual=multilingual;self.insights=insights
    def analyze(self,text,translate_if_needed=False):
        if not isinstance(text,str) or len(text.strip().split())<5:
            raise ValueError('Please provide an article containing at least 5 words.')
        language=self.multilingual.detect_language(text)
        translation_status='not requested';working=text
        if language!='en' and translate_if_needed:
            translation=self.multilingual.translate(text)
            translation_status=translation['status']
            if translation['translated']:working=translation['text']
        if language!='en' and working==text:
            return {'language':language,'translation_status':translation_status,
                    'warning':'English classification, NER, topic, and sentiment analysis skipped: translation required.'}
        clean=self.preprocessor.clean(working)
        classification=self.classifier.predict(clean)
        topic=self.topics.infer(clean)
        tone=self.sentiment.score(working)
        named=self.entities.extract(working)
        summary=self.summarizer.summarize(working)
        result={'language':language,'translation_status':translation_status,
                'classification':classification,'topic':topic,'sentiment':tone,
                'entities':named[:30],'summary':summary,
                'related_articles':self.search.search(working[:500],k=3)}
        result['insights']=self.insights.explain(working,classification,topic,named,tone)
        return result
