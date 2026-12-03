"""Extractive, transformer, and source-grounded hybrid summarization."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils.resources import get_nlp
class IntelligentSummarizer:
    def __init__(self):
        # Load the transformer only when it is requested (to save Colab memory).
        self._transformer = None

    def summarize(self, text, max_sentences=3, mode='extractive'):
        text = str(text or '').strip()
        if not text:
            return {'summary': '', 'method': 'none'}

        if mode == 'grounded':
            # Generate a summary, but also preserve the article's opening
            # factual statement. This helps retain names, dates and awards
            # sometimes omitted by a generative model.
            generated = self.summarize(text, mode='transformer')
            if not generated['method'].startswith('transformer'):
                return {
                    'summary': generated['summary'],
                    'method': 'extractive (grounded fallback)',
                    'note': 'Transformer unavailable; no generated-summary claim.'
                }

            # The BBC source sometimes has inconsistent capitalization and
            # spacing. We normalize presentation without adding new facts.
            def tidy(value):
                value = re.sub(r'\s+', ' ', str(value)).strip()
                value = re.sub(r'\s+([.,;:!?])', r'\1', value)
                if not value:
                    return value
                parts = re.split(r'(?<=[.!?])\s+', value)
                return ' '.join(p[:1].upper() + p[1:] for p in parts if p)

            doc = get_nlp()(text[:2000])
            sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
            # Use the lead factual statement, not an invented description.
            lead = sentences[0] if sentences else text[:300]
            if len(lead.split()) < 7 and len(sentences) > 1:
                lead = lead + ' ' + sentences[1]
            lead = tidy(lead)
            model_summary = tidy(generated['summary'])

            # Only prepend the lead if it adds meaningful source context.
            # Example: the model mentions a prize but omits the award's year.
            lead_terms = set(re.findall(r'[a-z0-9]+', lead.lower()))
            generated_terms = set(re.findall(r'[a-z0-9]+', model_summary.lower()))
            overlap = len(lead_terms & generated_terms) / max(len(lead_terms), 1)
            missing_year = any(
                year not in model_summary for year in
                re.findall(r'\b(?:19|20)\d{2}\b', lead)
            )
            include_lead = bool(lead) and (missing_year or overlap < 0.80)
            combined = (lead + ' ' + model_summary) if include_lead else model_summary

            return {
                'summary': combined.strip(),
                'method': 'grounded hybrid (source lead + transformer)',
                'source_lead': lead,
                'transformer_summary': model_summary,
                'note': ('Source lead is copied from the article; the second part '
                         'is model-generated text.')
            }

        if mode == 'transformer':
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

                # Cache model/tokenizer so repeated summaries do not re-download.
                if self._transformer is None:
                    model_name = 'sshleifer/distilbart-cnn-12-6'
                    print('Loading transformer summarization model:', model_name)
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    model = model.to(device).eval()
                    self._transformer = (tokenizer, model, device)

                tokenizer, model, device = self._transformer

                # Truncate by tokens, not characters, so BART respects its limit.
                inputs = tokenizer(
                    text, return_tensors='pt',
                    max_length=1024, truncation=True
                ).to(device)

                # Generate new summary text rather than selecting old sentences.
                with torch.inference_mode():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=110,
                        min_new_tokens=25,
                        num_beams=4,
                        do_sample=False,
                        no_repeat_ngram_size=3,
                        early_stopping=True
                    )
                generated = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
                if generated:
                    return {'summary': generated, 'method': 'transformer (verify facts)'}
                raise ValueError('Transformer returned an empty summary.')
            except Exception as error:
                # Never pretend a fallback is a transformer-generated summary.
                print('Transformer unavailable; using extractive summary:', str(error)[:220])

        # Extractive fallback: select central sentences verbatim using TF-IDF.
        sentences = [s.text.strip() for s in get_nlp()(text[:30000]).sents
                     if len(s.text.split()) >= 5]
        if not sentences:
            return {'summary': text[:400], 'method': 'extractive'}
        if len(sentences) <= max_sentences:
            return {'summary': ' '.join(sentences), 'method': 'extractive'}

        matrix = TfidfVectorizer(stop_words='english').fit_transform(sentences)
        centrality = np.asarray(cosine_similarity(matrix).mean(axis=1)).ravel()
        picks = sorted(np.argsort(centrality)[-max_sentences:])
        return {'summary': ' '.join(sentences[i] for i in picks),
                'method': 'extractive'}
