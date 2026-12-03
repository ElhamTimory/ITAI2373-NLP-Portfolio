"""OPUS-MT Spanish/French translation with transparent fallback status."""
import pandas as pd
from src.multilingual.language_detector import detect_language
class MultilingualProcessor:
    """Detect article language and optionally translate supported languages into English.

    Translation is local after Hugging Face model weights have been downloaded.
    Public online services are optional and disabled by default for privacy.
    """

    MODEL_NAMES = {
        'es': 'Helsinki-NLP/opus-mt-es-en',
        'fr': 'Helsinki-NLP/opus-mt-fr-en',
    }

    def __init__(self, allow_online_fallback=False):
        # Cache models to avoid loading hundreds of megabytes for every article.
        self._model_cache = {}
        self.allow_online_fallback = allow_online_fallback

    def detect_language(self, text):
        """Return an ISO language code, such as en, es, or fr."""
        if not str(text or '').strip():
            return 'unknown'
        try:
            return detect_language(str(text))
        except Exception:
            return 'unknown'

    @staticmethod
    def _split_into_chunks(text, max_chars=450):
        """Divide long articles into word-boundary chunks for short model inputs.

        Chunking keeps most words intact. Unusually long single tokens are split
        to avoid oversized model requests.
        """
        chunks, current = [], []
        current_length = 0
        for word in text.split():
            if len(word) > max_chars:
                if current:
                    chunks.append(' '.join(current))
                    current, current_length = [], 0
                chunks.extend(word[i:i + max_chars] for i in range(0, len(word), max_chars))
                continue
            added = len(word) + (1 if current else 0)
            if current and current_length + added > max_chars:
                chunks.append(' '.join(current))
                current, current_length = [], 0
                added = len(word)
            current.append(word)
            current_length += added
        if current:
            chunks.append(' '.join(current))
        return chunks

    def _translate_with_local_model(self, text, source):
        """Run a pretrained OPUS-MT model locally after first-time model download."""
        if source not in self.MODEL_NAMES:
            raise ValueError(f'No local English translation model for {source!r}')

        # Import these large libraries only if translation is requested.
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        if source not in self._model_cache:
            model_name = self.MODEL_NAMES[source]
            print(f'Loading {model_name} (first use may download model weights)...')
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = model.to(device)
            model.eval()
            self._model_cache[source] = (tokenizer, model, device)

        tokenizer, model, device = self._model_cache[source]
        output_chunks = []
        for chunk in self._split_into_chunks(text):
            batch = tokenizer(chunk, return_tensors='pt', truncation=True, max_length=512)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=256, num_beams=4,
                                           do_sample=False)
            translated = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            if not translated:
                raise ValueError('Translation model returned empty text')
            output_chunks.append(translated)
        result = ' '.join(output_chunks).strip()
        if not result or result.casefold() == text.casefold():
            raise ValueError('Translation model returned empty or unchanged text')
        return result

    def translate(self, text, source='auto', target='en'):
        """Return translated text and an honest status; never invent a translation."""
        text = str(text or '').strip()
        if not text:
            return {'text': '', 'source': 'unknown', 'target': target,
                    'translated': False, 'status': 'empty input'}

        detected = self.detect_language(text) if source == 'auto' else source
        if detected == target:
            return {'text': text, 'source': detected, 'target': target,
                    'translated': False, 'status': 'same language'}
        if detected == 'unknown':
            return {'text': text, 'source': detected, 'target': target,
                    'translated': False, 'status': 'could not detect source language'}

        attempts = []
        if target == 'en' and detected in self.MODEL_NAMES:
            try:
                translated_text = self._translate_with_local_model(text, detected)
                return {'text': translated_text, 'source': detected, 'target': target,
                        'translated': True,
                        'status': f'local model: {self.MODEL_NAMES[detected]}'}
            except Exception as error:
                # If Hugging Face is blocked, report it instead of giving fake text.
                attempts.append(f'local model: {type(error).__name__}: {str(error)[:150]}')
        else:
            attempts.append(f'local model not configured for {detected} → {target}')

        if self.allow_online_fallback:
            # Only opt into this for public/non-sensitive articles; text leaves Colab.
            try:
                from deep_translator import GoogleTranslator, MyMemoryTranslator
                pieces = self._split_into_chunks(text, max_chars=450)
                for provider, make_translator in [
                    ('GoogleTranslator', lambda: GoogleTranslator(source=detected, target=target)),
                    ('MyMemoryTranslator', lambda: MyMemoryTranslator(source=detected, target=target)),
                ]:
                    try:
                        translator = make_translator()
                        translated_parts = [translator.translate(piece) for piece in pieces]
                        if not all(isinstance(part, str) and part.strip() for part in translated_parts):
                            raise ValueError('provider returned empty text')
                        combined = ' '.join(translated_parts)
                        if combined.casefold() == text.casefold():
                            raise ValueError('provider returned unchanged text')
                        return {'text': combined, 'source': detected, 'target': target,
                                'translated': True, 'status': f'online translation: {provider}'}
                    except Exception as error:
                        attempts.append(f'{provider}: {type(error).__name__}: {str(error)[:100]}')
            except Exception as error:
                attempts.append(f'online translation import: {type(error).__name__}: {str(error)[:100]}')

        return {'text': text, 'source': detected, 'target': target,
                'translated': False, 'status': 'translation unavailable; ' + ' | '.join(attempts)}

    def compare_coverage(self, articles):
        """Compare language and translation availability for parallel report inputs.

        Real coverage analysis requires independently sourced reports on one event.
        """
        rows = []
        for article in articles:
            language = self.detect_language(article['text'])
            english = self.translate(article['text'], source=language)
            rows.append({'source': article['source'], 'language': language,
                         'translated': english['translated'], 'status': english['status'],
                         'english_excerpt': english['text'][:180]
                         if language == 'en' or english['translated']
                         else 'Translation unavailable'})
        return pd.DataFrame(rows)
