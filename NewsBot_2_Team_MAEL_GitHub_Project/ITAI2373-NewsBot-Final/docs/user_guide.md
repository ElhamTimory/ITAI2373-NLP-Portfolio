# NewsBot 2.0 user guide

The main notebook shows classification, topics, sentiment, entity lists,
summaries, multilingual demonstrations, search, conversation, and visualizations.

The standalone command-line program accepts the BBC dataset path and a text
question. Try `positive tech news`, `negative business news`, or `more` after a
search. `summarize the first one` refers to the most recently shown results.

NewsBot does not support time-filtered searches on the historical BBC training
CSV because it does not contain publication dates. The separate RSS section
uses dates, but those items are not part of the conversational search index.

**Troubleshooting:** Check that the dataset has `Text` and `Category` columns.
Install the spaCy model if a missing-model error appears. Internet access may
be required for the optional Hugging Face models and the RSS feeds. If network
access is unavailable, the notebook documents feature-level fallbacks.
