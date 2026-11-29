"""
Basic NLP metrics used by the rule-based evaluator.

All functions are deterministic and documented so they can be explained in a viva:
  * tfidf_cosine       - semantic-ish overlap between two texts (scikit-learn TF-IDF)
  * rouge_l_f1         - longest-common-subsequence overlap with a reference answer
  * flesch_reading_ease- readability (higher = easier to read)
  * keyword_coverage   - fraction of important prompt words that appear in the response
  * mean_pairwise_similarity - agreement between repeated responses (consistency)
"""
from __future__ import annotations

import re
from itertools import combinations
from typing import List, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

WORD = re.compile(r"[A-Za-z0-9']+")


def words(text: str) -> List[str]:
    return [w.lower() for w in WORD.findall(text or "")]


def content_words(text: str) -> List[str]:
    return [w for w in words(text) if w not in ENGLISH_STOP_WORDS and len(w) > 2]


def sentences(text: str) -> List[str]:
    # Remove code blocks so code does not distort readability
    text = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(words(p)) >= 2]


def tfidf_cosine(a: str, b: str) -> float:
    """Cosine similarity of TF-IDF vectors (0-1). Returns 0 if either text is empty."""
    if not a or not b or not content_words(a) or not content_words(b):
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        m = vec.fit_transform([a, b])
        return float(cosine_similarity(m[0], m[1])[0][0])
    except ValueError:  # empty vocabulary
        return 0.0


def _lcs_len(x: Sequence[str], y: Sequence[str]) -> int:
    if not x or not y:
        return 0
    prev = [0] * (len(y) + 1)
    for xi in x:
        cur = [0]
        for j, yj in enumerate(y, 1):
            cur.append(prev[j - 1] + 1 if xi == yj else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(candidate: str, reference: str, max_tokens: int = 600) -> float:
    """ROUGE-L F1 (Lin, 2004) on lower-cased word tokens (0-1)."""
    c, r = words(candidate)[:max_tokens], words(reference)[:max_tokens]
    lcs = _lcs_len(c, r)
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 2 * p * rec / (p + rec)


def count_syllables(word: str) -> int:
    word = word.lower()
    if len(word) <= 3:
        return 1
    word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
    word = re.sub(r"^y", "", word)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", word)))


def flesch_reading_ease(text: str) -> float:
    """Flesch Reading Ease: 206.835 − 1.015·(words/sentence) − 84.6·(syllables/word)."""
    sents = sentences(text)
    ws = [w for s in sents for w in words(s)]
    if not sents or not ws:
        return 0.0
    syl = sum(count_syllables(w) for w in ws)
    return 206.835 - 1.015 * (len(ws) / len(sents)) - 84.6 * (syl / len(ws))


def avg_sentence_length(text: str) -> float:
    sents = sentences(text)
    return (sum(len(words(s)) for s in sents) / len(sents)) if sents else 0.0


def keyword_coverage(prompt: str, response: str, top_n: int = 12) -> float:
    """Share of the prompt's distinct content words that appear in the response (0-1)."""
    kws: List[str] = []
    for w in content_words(prompt):
        if w not in kws:
            kws.append(w)
    kws = kws[:top_n]
    if not kws:
        return 1.0
    resp = set(words(response))
    # light stemming: match on first 5 letters
    stems = {w[:5] for w in resp}
    hits = sum(1 for k in kws if k in resp or k[:5] in stems)
    return hits / len(kws)


def mean_pairwise_similarity(texts: List[str]) -> float | None:
    """Average TF-IDF cosine between every pair of texts; None if fewer than 2."""
    texts = [t for t in texts if t and t.strip()]
    if len(texts) < 2:
        return None
    sims = [tfidf_cosine(a, b) for a, b in combinations(texts, 2)]
    return sum(sims) / len(sims)


def lexical_diversity(text: str) -> float:
    ws = content_words(text)
    return len(set(ws)) / len(ws) if ws else 0.0


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))
