# Technical documentation | NewsBot 2.0

## Architecture

1. `data_validator.py` checks and deduplicates BBC articles.
2. `text_preprocessor.py` uses spaCy to lemmatize and remove stopwords.
3. `classifier.py` tunes a TF-IDF / logistic regression classification pipeline.
4. `topic_modeler.py` fits LDA and NMF on training articles.
5. Sentiment and NER use VADER and spaCy. Entity co-occurrence is descriptive.
6. `summarizer.py` supports extractive, transformer and source-grounded summaries.
7. `embeddings.py` retrieves similar training news with TF-IDF or MiniLM.
8. Multilingual utilities detect language and translate Spanish/French to English.
9. `query_processor.py` provides filters, pagination, summary references, and context.
10. `system.py` coordinates these components; RSS analysis uses separate dated snippets.

## Data and evaluation

The source dataset is the BBC News Train CSV: 1,440 deduplicated rows and a
stratified 80/20 split in the executed notebook. Hyperparameter tuning uses only
training rows; the held-out 288 rows report 96.18% accuracy and 96.06% macro F1.

The notebook's 22 functional checks are not a statistical guarantee of accuracy
for every feature. Lightweight separate pytest tests exercise key modular APIs.

## Setup, configuration, and API

Follow the README. `config/settings.py` holds the random seed and default topic
count. `src/pipeline.py::build_system(dataset_path, prefer_embeddings=False)`
returns `(system, assistant, train_frame, test_frame)`.

- `system.analyze(text, translate_if_needed=False)` returns a Python dictionary
  containing supported analysis outputs.
- `assistant.ask(question, k=5)` returns a dictionary containing search hits,
  intent, message, and optional generated summary.
- `IntelligentSummarizer.summarize(text, mode=...)` accepts `extractive`,
  `transformer`, or `grounded`.
- `SemanticNewsSearch.search(query, k=5, expand=False)` retrieves ranked hits.
- `MultilingualProcessor.translate(text, source='auto', target='en')` returns
  translation content with a status rather than silently fabricating output.
- `create_dated_news_trends(frame, sentiment_analyzer, topic_engine,
  text_preprocessor, minimum_per_day=3)` returns dated snippet annotations and
  daily descriptive aggregates.

## Dependencies and privacy

The first model download needs Internet access. The default translation route
loads local pretrained OPUS-MT models after downloading weights. Online
translation fallback is disabled. The local document analyzer supports text
PDFs but not OCR or image-only documents. No secrets are stored.

## Model/source references

- scikit-learn (TF-IDF, logistic regression, LDA and NMF)
- spaCy `en_core_web_sm` (text preprocessing and NER)
- NLTK VADER (sentiment)
- Sentence Transformers `all-MiniLM-L6-v2` (semantic embeddings)
- Hugging Face `sshleifer/distilbart-cnn-12-6` (abstractive summaries)
- OPUS-MT `Helsinki-NLP/opus-mt-es-en` and `Helsinki-NLP/opus-mt-fr-en`
- Publisher's official BBC RSS feeds for dated descriptive examples

## Accuracy and limitations

This system is an educational research prototype. Historical classification
performance may not generalize to current headlines. Source-grounded summaries
may still require human review. RSS headlines alone do not establish enduring
trends, and short translated paraphrases cannot support claims of cultural bias.
