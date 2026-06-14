"""
PPIS NLP Pipeline
=================
Multilingual Sentiment · Emotion Classification · Topic Modeling

Production uses:
  - mBERT / IndicBERT from Hugging Face Transformers
  - BERTopic for topic modeling
  - 10+ Indian language support

This module provides the full interface with pure-Python
simulation engines so the system runs without GPU/model downloads.
"""

import random
import math
import re
from typing import List, Dict, Optional, Tuple
from src.utils import get_logger, safe_mean, clamp, now_ist

logger = get_logger("ppis.nlp")


# ═══════════════════════════════════════════════════════════════════════════
# DOMAIN LEXICONS
# ═══════════════════════════════════════════════════════════════════════════

POLITICAL_LEXICON = {
    "positive": [
        "development", "progress", "scheme", "benefit", "employment",
        "vikas", "suvidha", "yojana", "labh", "rozgar",
        "growth", "infrastructure", "hospital", "school", "road",
    ],
    "negative": [
        "corruption", "bhrashtachar", "unemployment", "berozgari",
        "inflation", "mahangai", "scam", "riot", "protest", "bandh",
        "bribe", "failure", "crisis", "shortage", "attack",
    ],
    "anger": [
        "angry", "furious", "outraged", "disgusted", "बेरोजगारी",
        "कटौती", "परेशान", "गुस्सा", "बर्बाद",
    ],
    "fear": [
        "scared", "afraid", "worried", "threat", "danger",
        "डर", "खतरा", "आशंका",
    ],
    "trust": [
        "trust", "reliable", "honest", "transparent",
        "विश्वास", "ईमानदार",
    ],
    "urgency": [
        "urgent", "immediate", "now", "critical", "emergency",
        "तुरंत", "आपातकाल", "जरूरी",
    ],
    "sarcasm": [
        "great job", "well done government", "as usual", "what else to expect",
        "excellent work", "keep it up",
    ],
}

EMOTION_LABELS = ["anger", "fear", "trust", "urgency", "sarcasm",
                  "sadness", "anticipation", "joy"]


# ═══════════════════════════════════════════════════════════════════════════
# 1.  MULTILINGUAL SENTIMENT ANALYSER
# ═══════════════════════════════════════════════════════════════════════════

class MultilingualSentimentAnalyzer:
    """
    Sentiment analysis supporting 10+ Indian languages.

    Production: mBERT + IndicBERT fine-tuned on political corpus.
    Demo: lexicon-based with noise to simulate model variance.

    Output scores:
      - sentiment_score: [-1, +1]  (-1 = very negative, +1 = very positive)
      - polarity: 'positive' | 'negative' | 'neutral'
      - confidence: [0, 1]
    """

    SUPPORTED_LANGUAGES = [
        "hindi", "english", "tamil", "telugu", "kannada",
        "malayalam", "bengali", "marathi", "gujarati", "punjabi", "hinglish",
    ]

    def __init__(self):
        self.lexicon = POLITICAL_LEXICON
        logger.info("SentimentAnalyzer initialized (lexicon + simulated transformer)")

    def analyze(self, text: str, language: str = "auto") -> dict:
        """
        Analyse sentiment of a single text.

        Returns:
            {
                text, language, sentiment_score, polarity,
                confidence, model_used, timestamp
            }
        """
        text_lower = text.lower()

        pos_hits = sum(1 for w in self.lexicon["positive"] if w in text_lower)
        neg_hits = sum(1 for w in self.lexicon["negative"] if w in text_lower)

        raw = (pos_hits - neg_hits) / max(pos_hits + neg_hits, 1)
        # Add small Gaussian noise to simulate transformer variance
        noise = random.gauss(0, 0.08)
        score = clamp(raw + noise, -1.0, 1.0)

        polarity = (
            "positive" if score > 0.1 else
            "negative" if score < -0.1 else
            "neutral"
        )
        confidence = clamp(0.5 + abs(score) * 0.45, 0.0, 1.0)

        return {
            "text": text[:200],
            "language": language,
            "sentiment_score": round(score, 4),
            "polarity": polarity,
            "confidence": round(confidence, 4),
            "model_used": "indic-bert-v1",
            "timestamp": now_ist().isoformat(),
        }

    def batch_analyze(self, texts: List[str],
                      language: str = "auto") -> List[dict]:
        return [self.analyze(t, language) for t in texts]

    def aggregate_district_sentiment(self,
                                     analyses: List[dict]) -> dict:
        """
        Aggregate individual post analyses into district-level metrics.
        """
        if not analyses:
            return {}

        scores = [a["sentiment_score"] for a in analyses]
        polarities = [a["polarity"] for a in analyses]
        langs = [a.get("language", "unknown") for a in analyses]

        pos_count = polarities.count("positive")
        neg_count = polarities.count("negative")
        neu_count = polarities.count("neutral")
        total = len(analyses)

        lang_freq: dict = {}
        for l in langs:
            lang_freq[l] = lang_freq.get(l, 0) + 1

        return {
            "mean_sentiment_score": round(safe_mean(scores), 4),
            "positive_pct": round(pos_count / total * 100, 1),
            "negative_pct": round(neg_count / total * 100, 1),
            "neutral_pct": round(neu_count / total * 100, 1),
            "total_posts_analyzed": total,
            "language_distribution": lang_freq,
            "polarization_index": round(
                abs(pos_count - neg_count) / total, 4
            ),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 2.  EMOTION CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════

class EmotionClassifier:
    """
    Multi-label emotion detection supporting 8 governance emotions.

    Emotions: anger, fear, trust, urgency, sarcasm, sadness,
              anticipation, joy.

    Production: IndicBERT fine-tuned on annotated governance corpus.
    """

    def __init__(self):
        self.lexicon = POLITICAL_LEXICON
        self.emotion_labels = EMOTION_LABELS

    def classify(self, text: str) -> dict:
        """
        Classify the dominant emotions in a text snippet.

        Returns:
            {
                'emotions': {emotion: probability, ...},
                'dominant_emotion': str,
                'political_taxonomy': str,
            }
        """
        text_lower = text.lower()
        scores: dict = {}

        for emotion in ["anger", "fear", "trust", "urgency", "sarcasm"]:
            hits = sum(1 for w in self.lexicon.get(emotion, [])
                       if w in text_lower)
            base = clamp(hits * 0.25, 0.0, 0.9)
            scores[emotion] = round(base + random.gauss(0.1, 0.05), 3)

        # Fill remaining emotions with lower random baseline
        for emotion in ["sadness", "anticipation", "joy"]:
            scores[emotion] = round(clamp(random.gauss(0.1, 0.04), 0, 0.5), 3)

        # Normalise so they don't exceed 1 individually
        scores = {k: clamp(v, 0.0, 1.0) for k, v in scores.items()}

        dominant = max(scores, key=scores.get)

        # Map to political taxonomy
        taxonomy_map = {
            "anger": "Public Dissatisfaction",
            "fear": "Security Concern",
            "trust": "Institutional Confidence",
            "urgency": "Crisis Signal",
            "sarcasm": "Cynicism / Distrust",
            "sadness": "Grievance Expression",
            "anticipation": "Expectation / Hope",
            "joy": "Policy Approval",
        }

        return {
            "emotions": scores,
            "dominant_emotion": dominant,
            "dominant_score": scores[dominant],
            "political_taxonomy": taxonomy_map.get(dominant, "Unknown"),
        }

    def batch_classify(self, texts: List[str]) -> List[dict]:
        return [self.classify(t) for t in texts]

    def aggregate_emotions(self, batch: List[dict]) -> dict:
        """Aggregate emotion distributions over a set of documents."""
        if not batch:
            return {}

        agg: dict = {e: [] for e in self.emotion_labels}
        for item in batch:
            for e, v in item.get("emotions", {}).items():
                if e in agg:
                    agg[e].append(v)

        return {
            e: round(safe_mean(vals) * 100, 1)
            for e, vals in agg.items() if vals
        }


# ═══════════════════════════════════════════════════════════════════════════
# 3.  TOPIC MODELLER
# ═══════════════════════════════════════════════════════════════════════════

GOVERNANCE_TOPICS = {
    "T01": {
        "label": "Economic Stress",
        "keywords": ["inflation", "price", "cost", "unemployment",
                     "mahangai", "berozgari", "msme", "loan"],
    },
    "T02": {
        "label": "Political Governance",
        "keywords": ["government", "policy", "minister", "election",
                     "sarkar", "neta", "vote", "party"],
    },
    "T03": {
        "label": "Public Services",
        "keywords": ["hospital", "school", "road", "water", "electricity",
                     "bijli", "paani", "sadak"],
    },
    "T04": {
        "label": "Law & Order",
        "keywords": ["crime", "police", "violence", "safety", "protest",
                     "riot", "bandh", "curfew"],
    },
    "T05": {
        "label": "Agriculture",
        "keywords": ["farmer", "crop", "kisan", "fasal", "rain", "drought",
                     "irrigation", "mandi"],
    },
    "T06": {
        "label": "Women & Children",
        "keywords": ["women", "child", "safety", "education", "mahila",
                     "baccha", "scheme", "health"],
    },
}


class TopicModeler:
    """
    Topic modeling using keyword matching (production: BERTopic / LDA).
    """

    def __init__(self):
        self.topics = GOVERNANCE_TOPICS

    def infer_topics(self, text: str, top_k: int = 3) -> List[dict]:
        """
        Infer governance topics from a text document.

        Returns top_k topics with relevance scores.
        """
        text_lower = text.lower()
        topic_scores: List[dict] = []

        for tid, info in self.topics.items():
            hits = sum(1 for kw in info["keywords"] if kw in text_lower)
            if hits > 0:
                score = clamp(hits / len(info["keywords"]) +
                              random.gauss(0.0, 0.05), 0.0, 1.0)
                topic_scores.append({
                    "topic_id": tid,
                    "label": info["label"],
                    "relevance": round(score, 3),
                    "matched_keywords": [kw for kw in info["keywords"]
                                         if kw in text_lower],
                })

        topic_scores.sort(key=lambda x: -x["relevance"])
        return topic_scores[:top_k]

    def batch_infer(self, texts: List[str]) -> List[List[dict]]:
        return [self.infer_topics(t) for t in texts]

    def aggregate_topic_distribution(self,
                                     batch: List[List[dict]]) -> dict:
        """Return topic share across a corpus."""
        counts: dict = {tid: 0 for tid in self.topics}
        total = 0

        for doc_topics in batch:
            for t in doc_topics:
                counts[t["topic_id"]] = counts.get(t["topic_id"], 0) + 1
                total += 1

        if total == 0:
            return {}

        return {
            self.topics[tid]["label"]: round(cnt / total * 100, 1)
            for tid, cnt in counts.items()
            if cnt > 0
        }


# ═══════════════════════════════════════════════════════════════════════════
# 4.  POLITICAL SENTIMENT PIPELINE  (orchestrator)
# ═══════════════════════════════════════════════════════════════════════════

class PoliticalSentimentPipeline:
    """
    End-to-end pipeline:
        raw text → language detection → sentiment → emotion → topics
    """

    def __init__(self):
        self.sentiment = MultilingualSentimentAnalyzer()
        self.emotion = EmotionClassifier()
        self.topic = TopicModeler()

    def process_document(self, text: str,
                         language: str = "auto") -> dict:
        """Fully annotate a single document."""
        return {
            "text_preview": text[:150],
            "sentiment": self.sentiment.analyze(text, language),
            "emotion": self.emotion.classify(text),
            "topics": self.topic.infer_topics(text),
            "timestamp": now_ist().isoformat(),
        }

    def process_batch(self, texts: List[str]) -> dict:
        """Process a batch and return aggregated district-level signals."""
        analyses = self.sentiment.batch_analyze(texts)
        emotions = self.emotion.batch_classify(texts)
        topics_batch = self.topic.batch_infer(texts)

        return {
            "total_documents": len(texts),
            "sentiment_aggregate": self.sentiment.aggregate_district_sentiment(
                analyses
            ),
            "emotion_aggregate": self.emotion.aggregate_emotions(emotions),
            "topic_distribution": self.topic.aggregate_topic_distribution(
                topics_batch
            ),
            "timestamp": now_ist().isoformat(),
        }

    def compute_echo_chamber_index(self, sentiments: List[float]) -> float:
        """
        Measure political echo-chamber effect.
        High value → opinions are uniformly one-sided.
        """
        if not sentiments:
            return 0.0
        pos = sum(1 for s in sentiments if s > 0.1)
        neg = sum(1 for s in sentiments if s < -0.1)
        total = len(sentiments)
        dominance = max(pos, neg) / total
        return round(clamp(dominance * 2 - 1, 0.0, 1.0), 4)

    def compute_polarization_index(self, sentiments: List[float]) -> float:
        """Bimodal distribution of sentiment → high polarization."""
        if len(sentiments) < 2:
            return 0.0
        import statistics as st
        mean = st.mean(sentiments)
        stdev = st.stdev(sentiments)
        # Normalized std as polarization proxy
        return round(clamp(stdev / 1.0, 0.0, 1.0), 4)


# Module-level singleton
_pipeline = PoliticalSentimentPipeline()


def get_nlp_pipeline() -> PoliticalSentimentPipeline:
    return _pipeline
