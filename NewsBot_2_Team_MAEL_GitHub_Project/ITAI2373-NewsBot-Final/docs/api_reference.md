# API reference

| Module | Main API | Purpose |
|---|---|---|
| `src.data_processing.data_validator` | `load_bbc_dataset(path)` | Read/deduplicate BBC CSV or ZIP |
| `src.data_processing.text_preprocessor` | `TextPreprocessor(nlp).clean(text)` | Lemmatize English text |
| `src.analysis.classifier` | `AdvancedNewsClassifier().fit(texts, labels)` | Train CV classifier |
| `src.analysis.topic_modeler` | `TopicDiscoveryEngine(5).fit(texts)` | Train LDA/NMF |
| `src.analysis.sentiment_analyzer` | `SentimentEvolutionAnalyzer().score(text)` | VADER scores |
| `src.analysis.ner_extractor` | `EntityRelationshipMapper().extract(text)` | Named entities |
| `src.language_models.summarizer` | `IntelligentSummarizer().summarize(text, mode)` | Text summaries |
| `src.language_models.embeddings` | `SemanticNewsSearch().fit(articles, ids).search(query)` | Article retrieval |
| `src.multilingual.translator` | `MultilingualProcessor().translate(text)` | Spanish/French to English |
| `src.conversation.query_processor` | `ConversationalNewsAssistant(...).ask(query)` | Search/filter/summary |
| `src.system` | `NewsBot2IntegratedSystem(...).analyze(text)` | Combined article report |
| `src.utils.rss_trends` | `parse_dated_rss(xml_data, source)` | Date-grounded RSS parser |
| `src.utils.export` | `save_results(results, directory)` | JSON and CSV files |

All outputs should be interpreted with the limitations recorded in the final notebook.
