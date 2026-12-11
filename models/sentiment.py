"""
FinAiMine-AI — Sentiment Scoring Utility
Uses VADER (with heuristic fallback) for scoring financial headlines and text.
"""

from typing import Dict, Any

_vader_analyzer = None


def get_analyzer():
    global _vader_analyzer
    if _vader_analyzer is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader_analyzer = SentimentIntensityAnalyzer()
        except ImportError:
            _vader_analyzer = False
    return _vader_analyzer


def analyze_sentiment(text: str) -> Dict[str, Any]:
    """
    Returns polarity scores and sentiment label for given financial text.
    """
    if not text:
        return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0, "label": "Neutral"}

    analyzer = get_analyzer()
    if analyzer:
        scores = analyzer.polarity_scores(text)
    else:
        # Fallback simple heuristic
        t = text.lower()
        pos_words = ["gain", "surge", "bull", "growth", "profit", "beat", "high", "upgrade", "record", "jump"]
        neg_words = ["loss", "drop", "bear", "fall", "decline", "miss", "low", "downgrade", "crisis", "slump"]
        pos = sum(1 for w in pos_words if w in t)
        neg = sum(1 for w in neg_words if w in t)
        total = pos + neg + 1e-6
        compound = round((pos - neg) / total, 3)
        scores = {"compound": compound, "pos": pos, "neg": neg, "neu": 1.0}

    comp = scores.get("compound", 0.0)
    if comp >= 0.05:
        label = "Bullish"
    elif comp <= -0.05:
        label = "Bearish"
    else:
        label = "Neutral"

    scores["label"] = label
    return scores
