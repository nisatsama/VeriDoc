"""Keyphrase extraction interface and TF-IDF statistical implementation."""

import re
from typing import Protocol, runtime_checkable

from app.nlp.models import Keyphrase
from app.nlp.segmentation import split_paragraphs


@runtime_checkable
class KeyphraseExtractorProtocol(Protocol):
    """Interface implemented by keyphrase extraction backends."""

    @property
    def method_name(self) -> str:
        """Stable identifier describing the keyphrase extractor."""

    def extract(self, text: str, *, max_keyphrases: int = 10) -> list[Keyphrase]:
        """Extract ranked keyphrases descending by salience score."""


_NUMERIC_ONLY_RE = re.compile(r"^\d+$")


class TfidfKeyphraseExtractor:
    """Statistical intra-document TF-IDF keyphrase extractor (unigrams + bigrams)."""

    method_name: str = "tfidf-ngram-v1"

    def extract(self, text: str, *, max_keyphrases: int = 10) -> list[Keyphrase]:
        """Rank salient unigram/bigram phrases using paragraph-level TF-IDF."""
        cleaned = text.strip()
        if not cleaned or max_keyphrases <= 0:
            return []

        segments = split_paragraphs(cleaned)
        if not segments:
            return []

        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9_-]{2,}\b",
            sublinear_tf=True,
            max_features=2000,
        )
        try:
            matrix = vectorizer.fit_transform(segments)
        except ValueError:
            return []

        terms = vectorizer.get_feature_names_out()
        if len(terms) == 0:
            return []

        # Mean TF-IDF across segments captures both centrality and specificity.
        weights = np.asarray(matrix.mean(axis=0)).ravel()
        ranked_indices = np.argsort(-weights)

        results: list[Keyphrase] = []
        selected_phrases: list[str] = []
        for idx in ranked_indices:
            score = float(weights[idx])
            if score <= 0.0:
                break
            phrase = str(terms[idx]).strip()
            if not phrase or _NUMERIC_ONLY_RE.match(phrase):
                continue

            # Mild boost favors informative multi-word phrases over bare unigrams.
            adjusted_score = score * (1.15 if " " in phrase else 1.0)
            # Suppress redundant unigrams already contained in a higher-ranked bigram.
            if " " not in phrase and any(
                phrase in existing.split() for existing in selected_phrases
            ):
                continue

            selected_phrases.append(phrase)
            results.append(Keyphrase(phrase=phrase, score=round(adjusted_score, 4)))
            if len(results) >= max_keyphrases:
                break

        results.sort(key=lambda kp: (-kp.score, kp.phrase))
        return results[:max_keyphrases]
