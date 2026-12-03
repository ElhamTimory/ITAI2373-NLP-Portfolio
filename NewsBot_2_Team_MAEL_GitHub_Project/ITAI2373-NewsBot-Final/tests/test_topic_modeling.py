"""LDA/NMF interface tests on synthetic topics."""
from src.analysis.topic_modeler import TopicDiscoveryEngine


def test_both_topic_methods_fit_and_return_words():
    docs = [
        'software computer digital technology',
        'technology software digital code',
        'software technology computer code',
        'football sports team match',
        'football match sports player',
        'sports football team player',
    ]
    engine = TopicDiscoveryEngine(n_topics=2).fit(docs)
    assert len(engine.topics('lda')) == 2
    assert len(engine.topics('nmf')) == 2
    assert engine.infer('football sports match')['topic_id'] in {0, 1}
