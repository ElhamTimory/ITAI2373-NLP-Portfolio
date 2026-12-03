# Local and Colab deployment

NewsBot is designed for Python environments, particularly Google Colab.

1. Install requirements and the English spaCy model.
2. Obtain the approved BBC News Train CSV without republishing its source text.
3. Run `python -m src.cli --dataset "data/raw/BBC News Train.csv"` from the
   project root, or open the main notebook in Colab.
4. Transformer-based features download model weights at first use.
5. This project does not expose a public production web service.

No public API key or secret is needed for the core offline workflow. The optional
RSS feature requires live network access to publisher feeds.
