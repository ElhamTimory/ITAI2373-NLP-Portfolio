# NewsBot Intelligence System 2.0 | Team MAEL

**Course:** ITAI 2373 – Natural Language Processing  
**Project:** Final project, based on the original NewsBot midterm

## Project overview

NewsBot 2.0 analyzes news with text classification, LDA/NMF topic discovery,
VADER sentiment, spaCy named entities, summarization, semantic search, Spanish/French
translation and a rule-based conversational interface. A separate official BBC RSS
sample provides actual publication dates for descriptive topic/sentiment charts.

This is a **student research prototype**, not a production news service.

## Results from the executed Colab notebook

- **1,440 unique BBC articles**, with **1,152 training** and **288 held-out test** articles.
- **96.18%** held-out classification accuracy and **96.06%** macro F1.
- **22/22** notebook automated checks passed in the saved run.
- Spanish/French translation and multi-part conversational queries were demonstrated.

Those numbers describe the executed notebook. They are **not new performance
measurements for every standalone module**.

## How to run

1. Download the official competition dataset **BBC News Train.csv** through its
   [Kaggle BBC News competition](https://www.kaggle.com/competitions/learn-ai-bbc/data) and place it locally. We do not republish
   the raw news articles here.
2. Install Python 3.10+ and the project requirements:

   ```bash
   python -m pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. From the `ITAI2373-NewsBot-Final` directory, run:

   ```bash
   python -m src.cli --dataset "data/raw/BBC News Train.csv" --question "positive tech news"
   ```

   To analyze a local article, add `--article-file path/to/article.txt`.
   Add `--embeddings` to use sentence transformers instead of the default
   lightweight TF-IDF search. Transformer summarization models download only
   when explicitly requested.
4. Run the modular unit tests:

   ```bash
   python -m pytest -q
   ```

## Notebook

`notebooks/07_System_Integration.ipynb` is the **original, complete, executed
Colab project**. It is preserved unchanged. The shorter notebooks 01–06 show how
individual modules are used. They need the repository files and the approved BBC
CSV in the working environment.

## Source code

- `src/data_processing/`: BBC CSV validation and text preparation.
- `src/analysis/`: classifier, topics, sentiment and entity co-occurrence.
- `src/language_models/`: summaries, retrieval, and text insights.
- `src/multilingual/`: language ID, translation, and comparison helpers.
- `src/conversation/`: query handling and response formatting.
- `src/utils/`: figures, RSS time trends, metrics and exports.
- `src/pipeline.py`: assembles trained modules with a held-out test partition.

## Important limitations

- The historical BBC classification CSV does not have publication dates.
  Only a separate, changeable RSS sample supports dated trend charts.
- Named-entity co-occurrence does not prove causal or direct relationships.
- Multilingual comparisons use short paraphrases, not exhaustive cultural
  or media-bias analysis.
- Query expansion can change rankings without always improving relevance.
- Transformer summaries can omit details or produce awkward language.
- Date-filtered conversational retrieval and long-term user personalization
  are not implemented.

## Data, attribution and responsible use

The notebook includes source links for the BBC dataset and the multilingual
news case study. Pretrained libraries and models are attributed in the notebook
and `docs/technical_documentation.md`. No credentials or raw BBC dataset are
included in this repository. Collaborative work and AI assistance should be
reported accurately in the course's individual-contribution documentation.
