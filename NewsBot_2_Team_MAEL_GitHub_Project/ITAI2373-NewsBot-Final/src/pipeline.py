"""Create one trained NewsBot system from the approved BBC CSV.

This is a reusable counterpart to the full executed integration notebook.
"""
from sklearn.model_selection import train_test_split
from config.settings import RANDOM_STATE, DEFAULT_TOPICS
from src.utils.resources import get_nlp
from src.data_processing.data_validator import load_bbc_dataset
from src.data_processing.text_preprocessor import TextPreprocessor
from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.topic_modeler import TopicDiscoveryEngine
from src.analysis.sentiment_analyzer import SentimentEvolutionAnalyzer
from src.analysis.ner_extractor import EntityRelationshipMapper
from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.embeddings import SemanticNewsSearch
from src.language_models.generator import ContentInsightGenerator
from src.multilingual.translator import MultilingualProcessor
from src.conversation.query_processor import ConversationalNewsAssistant
from src.system import NewsBot2IntegratedSystem


def build_system(dataset_path, prefer_embeddings=False):
    """Fit on the training partition and return the models, assistant and test split.

    The optional embedding model downloads weights on first use; TF-IDF is the
    lightweight default for the standalone command line example.
    """
    articles = load_bbc_dataset(dataset_path)
    train, test = train_test_split(
        articles, test_size=0.20, stratify=articles['category'], random_state=RANDOM_STATE
    )
    train, test = train.copy(), test.copy()
    preprocessor = TextPreprocessor(get_nlp())
    train['clean'] = preprocessor.clean_many(train['text'].tolist())
    test['clean'] = preprocessor.clean_many(test['text'].tolist())
    classifier = AdvancedNewsClassifier().fit(train['clean'], train['category'])
    topic_engine = TopicDiscoveryEngine(n_topics=min(DEFAULT_TOPICS, len(train))).fit(train['clean'])
    sentiment = SentimentEvolutionAnalyzer()
    entities = EntityRelationshipMapper()
    summarizer = IntelligentSummarizer()
    search = SemanticNewsSearch(prefer_embeddings=prefer_embeddings).fit(
        train['text'], train['article_id']
    )
    multilingual = MultilingualProcessor(allow_online_fallback=False)
    insights = ContentInsightGenerator()
    system = NewsBot2IntegratedSystem(
        preprocessor, classifier, topic_engine, sentiment, entities,
        summarizer, search, multilingual, insights
    )
    assistant = ConversationalNewsAssistant(
        train, search, summarizer, sentiment, classifier, preprocessor
    )
    return system, assistant, train, test
