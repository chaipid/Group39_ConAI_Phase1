"""Multinomial Naive Bayes intent classifier (uni+bi-grams, Laplace smoothing).

Written from scratch on purpose: the training set is small (a few hundred utterances),
so a transparent probabilistic model with an explicit confidence is easier to
justify and debug than a heavyweight library, and it needs no installs.

Raw Naive Bayes posteriors are extremely over-confident on short texts, so the
class log-likelihood is averaged over the number of features and scaled by
``sharpness`` before the softmax. That makes the confidence usable as a
threshold for "accept / ask a clarifying question / give up".
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers; the same function is used for training and prediction so they always agree."""
    return _TOKEN_RE.findall(text.lower())


def features(tokens: list[str]) -> list[str]:
    """Words plus word pairs: pairs such as "who_has" or "hand_over" carry meaning that single words lose."""
    bigrams = [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    return tokens + bigrams


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    ranked: tuple[tuple[str, float], ...]  # (intent, probability) best first
    coverage: float                        # share of unigrams seen in training


class IntentClassifier:
    """Naive Bayes over word and word-pair counts. Kept in the project as an offline alternative and as a benchmark."""

    def __init__(self, sharpness: float = 6.0, alpha: float = 0.5):
        self._sharpness = sharpness   # see the module note: rescales over-confident scores into a usable confidence
        self._alpha = alpha           # Laplace smoothing: a word unseen for one intent must not zero out that intent
        self._log_prior: dict[str, float] = {}
        self._log_likelihood: dict[str, dict[str, float]] = {}
        self._vocab: set[str] = set()      # every word and word pair seen in training
        self._unigrams: set[str] = set()   # single words only, used to measure how much of a message is familiar

    @property
    def intents(self) -> tuple[str, ...]:
        return tuple(self._log_prior)

    def knows_word(self, word: str) -> bool:
        """True if ``word`` (case-insensitive) appeared in the training data.

        The NLU uses this to tell an unfamiliar code-like word (for example "XYG") from ordinary language.
        """
        return word.lower() in self._unigrams

    def train(self, examples: dict[str, list[str]]) -> None:
        if not examples:
            raise ValueError("cannot train on an empty example set")
        counts: dict[str, Counter] = {}
        for intent, utterances in examples.items():
            counter: Counter = Counter()
            for utterance in utterances:
                tokens = tokenize(utterance)
                self._unigrams.update(tokens)
                counter.update(features(tokens))
            counts[intent] = counter
            self._vocab.update(counter)
        # Priors reflect how common each intent is in the training data; likelihoods are smoothed per intent.
        total_examples = sum(len(u) for u in examples.values())
        vocab_size = len(self._vocab)
        for intent, counter in counts.items():
            self._log_prior[intent] = math.log(len(examples[intent]) / total_examples)
            denominator = sum(counter.values()) + self._alpha * vocab_size
            self._log_likelihood[intent] = {
                f: math.log((counter[f] + self._alpha) / denominator) for f in self._vocab
            }

    def predict(self, text: str) -> Prediction:
        if not self._log_prior:
            raise RuntimeError("classifier has not been trained")
        tokens = tokenize(text)
        known = [f for f in features(tokens) if f in self._vocab]   # unseen features carry no evidence either way
        # Coverage is the share of the message's words seen in training; the NLU multiplies it into the confidence so
        # that off-topic text ("how do I bake bread") cannot score as certain just because a few words overlap.
        coverage = (
            sum(1 for t in tokens if t in self._unigrams) / len(tokens) if tokens else 0.0
        )
        n = max(len(known), 1)   # average over the features used, so long and short messages score on the same scale
        logits = {}
        for intent, prior in self._log_prior.items():
            table = self._log_likelihood[intent]
            logits[intent] = prior + self._sharpness * sum(table[f] for f in known) / n
        peak = max(logits.values())   # subtract the maximum before exp() so very negative logits do not underflow to zero
        weights = {i: math.exp(v - peak) for i, v in logits.items()}
        norm = sum(weights.values())
        ranked = tuple(sorted(((i, w / norm) for i, w in weights.items()), key=lambda p: p[1], reverse=True))
        return Prediction(ranked[0][0], ranked[0][1], ranked, coverage)
