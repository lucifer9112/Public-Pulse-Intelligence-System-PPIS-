"""
PPIS Data Pipeline
==================
Ingestion · Validation · Normalization · Storage

Covers all three data domains:
  - Political   (social media, citizen portals)
  - Social      (HMIS, crime, education)
  - Economic    (commodity prices, employment, MSME)
"""

import json
import re
import math
import random
import statistics
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
from src.utils import get_logger, normalize, clamp, safe_mean, percentile, now_ist

logger = get_logger("ppis.data")


# ═══════════════════════════════════════════════════════════════════════════
# 1.  DATA QUALITY ENGINE
# ═══════════════════════════════════════════════════════════════════════════

class DataQualityEngine:
    """
    Automated data quality validation and correction.

    Checks:
      - Completeness (missing-value rate per column)
      - Duplicates
      - Range violations (domain-specific bounds)
      - Bias detection (demographic representation)
      - Temporal consistency
    """

    EXPECTED_RANGES = {
        "inflation_index": (50, 200),
        "unemployment_rate": (0, 100),
        "crime_count": (0, 1_000_000),
        "hospital_occupancy": (0, 100),
        "sentiment_score": (-1.0, 1.0),
        "risk_score": (0.0, 1.0),
        "population": (1_000, 50_000_000),
    }

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.quality_metrics: dict = {}

    # ── Completeness ──────────────────────────────────────────────────────

    def validate_completeness(self, records: List[dict],
                              threshold: float = 0.95) -> dict:
        """
        Check for missing values across all columns.

        Args:
            records: list of row dicts
            threshold: minimum completeness fraction (default 0.95)

        Returns:
            {column: completeness_fraction, ...}
        """
        if not records:
            return {}

        all_keys = set(k for r in records for k in r.keys())
        scores = {}

        for col in all_keys:
            present = sum(
                1 for r in records
                if r.get(col) is not None and r.get(col) != ""
            )
            completeness = present / len(records)
            scores[col] = round(completeness, 4)

            if completeness < threshold:
                logger.warning(
                    f"Column '{col}' completeness {completeness:.1%} "
                    f"< threshold {threshold:.1%}"
                )

        return scores

    # ── Duplicates ────────────────────────────────────────────────────────

    def detect_duplicates(self, records: List[dict],
                          key_columns: List[str]) -> List[dict]:
        """Identify and return duplicate records."""
        seen: set = set()
        duplicates: list = []

        for r in records:
            key = tuple(r.get(c) for c in key_columns)
            if key in seen:
                duplicates.append(r)
            else:
                seen.add(key)

        logger.info(f"Found {len(duplicates)} duplicate records")
        return duplicates

    # ── Range Validation ─────────────────────────────────────────────────

    def validate_ranges(self, records: List[dict]) -> dict:
        """Validate numeric values against expected domain ranges."""
        violations: dict = {}

        for col, (lo, hi) in self.EXPECTED_RANGES.items():
            col_violations = [
                r for r in records
                if col in r and r[col] is not None
                and not (lo <= float(r[col]) <= hi)
            ]
            if col_violations:
                violations[col] = len(col_violations)
                logger.warning(
                    f"Column '{col}': {len(col_violations)} values "
                    f"outside [{lo}, {hi}]"
                )

        return violations

    # ── Missing-Value Imputation ──────────────────────────────────────────

    def handle_missing_values(self, records: List[dict],
                              strategy: str = "auto") -> List[dict]:
        """
        Intelligent imputation strategy.

        strategy: 'mean' | 'median' | 'forward_fill' | 'auto'
        """
        if not records:
            return records

        all_keys = set(k for r in records for k in r.keys())
        numeric_keys = set()
        cat_keys = set()

        for key in all_keys:
            vals = [r[key] for r in records if r.get(key) is not None]
            if vals and isinstance(vals[0], (int, float)):
                numeric_keys.add(key)
            else:
                cat_keys.add(key)

        for key in numeric_keys:
            vals = [r[key] for r in records if r.get(key) is not None]
            fill = statistics.median(vals) if vals else 0.0
            for r in records:
                if r.get(key) is None:
                    r[key] = fill

        for key in cat_keys:
            vals = [r[key] for r in records if r.get(key) not in (None, "")]
            if vals:
                # mode
                freq = {}
                for v in vals:
                    freq[v] = freq.get(v, 0) + 1
                fill = max(freq, key=freq.get)
                for r in records:
                    if r.get(key) in (None, ""):
                        r[key] = fill

        return records

    # ── Bias Detection ────────────────────────────────────────────────────

    def detect_bias(self, records: List[dict],
                    protected_attributes: List[str]) -> dict:
        """
        Check if protected attribute groups are under-represented.
        Flags any category with < 10 % share.
        """
        bias_report: dict = {}

        for attr in protected_attributes:
            values = [r.get(attr) for r in records if r.get(attr) is not None]
            if not values:
                continue

            total = len(values)
            freq: dict = {}
            for v in values:
                freq[v] = freq.get(v, 0) + 1

            distribution = {k: round(v / total, 4) for k, v in freq.items()}
            min_share = min(distribution.values())

            if min_share < 0.10:
                bias_report[attr] = {
                    "distribution": distribution,
                    "min_share": min_share,
                    "recommendation": f"Audit data collection for '{attr}'",
                }

        return bias_report

    # ── Full Quality Report ───────────────────────────────────────────────

    def generate_quality_report(self, records: List[dict]) -> dict:
        """Generate a comprehensive data quality report."""
        completeness = self.validate_completeness(records)
        completeness_avg = (
            safe_mean(list(completeness.values())) if completeness else 1.0
        )
        dup_count = len(
            self.detect_duplicates(
                records,
                key_columns=list(records[0].keys())[:2] if records else [],
            )
        )
        dup_penalty = (dup_count / len(records) * 100) if records else 0.0
        overall_score = clamp(completeness_avg * 100 - dup_penalty, 0, 100)

        return {
            "timestamp": now_ist().isoformat(),
            "row_count": len(records),
            "column_count": len(records[0]) if records else 0,
            "completeness": completeness,
            "completeness_average": round(completeness_avg, 4),
            "duplicate_count": dup_count,
            "range_violations": self.validate_ranges(records),
            "bias_analysis": self.detect_bias(
                records, ["gender", "region", "caste"]
            ),
            "overall_quality_score": round(overall_score, 2),
        }


# ═══════════════════════════════════════════════════════════════════════════
# 2.  TEXT NORMALIZER (MULTILINGUAL)
# ═══════════════════════════════════════════════════════════════════════════

class MultilingualTextNormalizer:
    """
    Standardize text across 10+ Indian languages.

    In production: uses indic-nlp-library + aksharamukha + langdetect.
    This implementation provides the full interface with stdlib fallbacks.
    """

    LANG_MAP = {
        "hi": "hindi", "en": "english", "ta": "tamil",
        "te": "telugu", "kn": "kannada", "ml": "malayalam",
        "bn": "bengali", "mr": "marathi", "gu": "gujarati",
        "pa": "punjabi",
    }

    URL_RE = re.compile(r"https?://\S+|www\.\S+")
    MENTION_RE = re.compile(r"@\w+")
    HASHTAG_RE = re.compile(r"#\w+")
    WHITESPACE_RE = re.compile(r"\s+")

    def detect_language(self, text: str) -> str:
        """Detect the language of the input text."""
        try:
            from langdetect import detect
            code = detect(text)
            return self.LANG_MAP.get(code, "unknown")
        except Exception:
            # Heuristic: if text contains Devanagari, assume Hindi
            if any("\u0900" <= c <= "\u097F" for c in text):
                return "hindi"
            return "english"

    def normalize(self, text: str, language: str = "auto") -> str:
        """
        Normalize text — removes URLs, mentions, hashtags;
        handles code-mixing; lowercases.
        """
        if language == "auto":
            language = self.detect_language(text)

        # Step 1: Remove URLs, mentions, hashtags
        text = self.URL_RE.sub("", text)
        text = self.MENTION_RE.sub("", text)
        text = self.HASHTAG_RE.sub("", text)

        # Step 2: Collapse whitespace
        text = self.WHITESPACE_RE.sub(" ", text).strip()

        # Step 3: Lowercase for non-Devanagari content
        if language in ("english", "hinglish"):
            text = text.lower()

        return text

    def batch_normalize(self, texts: List[str]) -> List[str]:
        return [self.normalize(t) for t in texts]


# ═══════════════════════════════════════════════════════════════════════════
# 3.  GEOGRAPHIC NORMALIZER
# ═══════════════════════════════════════════════════════════════════════════

# Representative Indian state capitals and districts with coordinates
INDIA_DISTRICTS = [
    {"state": "Maharashtra", "district": "Mumbai", "coordinates": (19.0760, 72.8777), "population": 20_667_656},
    {"state": "Maharashtra", "district": "Pune", "coordinates": (18.5204, 73.8567), "population": 7_276_000},
    {"state": "Maharashtra", "district": "Nashik", "coordinates": (20.0112, 73.7903), "population": 6_107_187},
    {"state": "Uttar Pradesh", "district": "Lucknow", "coordinates": (26.8467, 80.9462), "population": 4_589_838},
    {"state": "Uttar Pradesh", "district": "Agra", "coordinates": (27.1767, 78.0081), "population": 4_418_797},
    {"state": "Uttar Pradesh", "district": "Jhansi", "coordinates": (25.4484, 78.5685), "population": 1_998_603},
    {"state": "Haryana", "district": "Gurugram", "coordinates": (28.4595, 77.0266), "population": 1_514_432},
    {"state": "Haryana", "district": "Hisar", "coordinates": (29.1492, 75.7217), "population": 1_742_815},
    {"state": "Rajasthan", "district": "Jaipur", "coordinates": (26.9124, 75.7873), "population": 6_663_971},
    {"state": "Rajasthan", "district": "Jodhpur", "coordinates": (26.2389, 73.0243), "population": 3_687_165},
    {"state": "Tamil Nadu", "district": "Chennai", "coordinates": (13.0827, 80.2707), "population": 10_971_108},
    {"state": "Tamil Nadu", "district": "Coimbatore", "coordinates": (11.0168, 76.9558), "population": 3_458_045},
    {"state": "West Bengal", "district": "Kolkata", "coordinates": (22.5726, 88.3639), "population": 14_617_882},
    {"state": "Gujarat", "district": "Ahmedabad", "coordinates": (23.0225, 72.5714), "population": 8_059_441},
    {"state": "Gujarat", "district": "Surat", "coordinates": (21.1702, 72.8311), "population": 7_784_976},
    {"state": "Karnataka", "district": "Bengaluru", "coordinates": (12.9716, 77.5946), "population": 12_765_000},
    {"state": "Kerala", "district": "Thiruvananthapuram", "coordinates": (8.5241, 76.9366), "population": 3_301_427},
    {"state": "Punjab", "district": "Ludhiana", "coordinates": (30.9010, 75.8573), "population": 3_498_739},
    {"state": "Madhya Pradesh", "district": "Bhopal", "coordinates": (23.2599, 77.4126), "population": 2_368_145},
    {"state": "Andhra Pradesh", "district": "Visakhapatnam", "coordinates": (17.6868, 83.2185), "population": 4_288_113},
]

STATE_ALIASES = {
    "hr": "Haryana", "haryana": "Haryana", "haryaṇā": "Haryana",
    "up": "Uttar Pradesh", "uttar pradesh": "Uttar Pradesh",
    "mh": "Maharashtra", "maharashtra": "Maharashtra",
    "rj": "Rajasthan", "rajasthan": "Rajasthan",
    "tn": "Tamil Nadu", "tamil nadu": "Tamil Nadu",
    "wb": "West Bengal", "west bengal": "West Bengal",
    "gj": "Gujarat", "gujarat": "Gujarat",
    "ka": "Karnataka", "karnataka": "Karnataka",
    "kl": "Kerala", "kerala": "Kerala",
    "pb": "Punjab", "punjab": "Punjab",
    "mp": "Madhya Pradesh", "madhya pradesh": "Madhya Pradesh",
    "ap": "Andhra Pradesh", "andhra pradesh": "Andhra Pradesh",
}


class GeographicNormalizer:
    """Standardize location references across data sources."""

    def __init__(self):
        self.districts = INDIA_DISTRICTS
        self.state_aliases = STATE_ALIASES

    def standardize_location(self, location_str: str) -> dict:
        """
        Convert various location formats to standard dict.

        Returns:
            {state, district, coordinates, confidence}
        """
        result = {
            "state": None,
            "district": None,
            "coordinates": None,
            "confidence": 0.0,
        }

        loc = location_str.strip().lower()

        # Try state match
        for alias, state_name in self.state_aliases.items():
            if alias in loc:
                result["state"] = state_name
                result["confidence"] = 0.7
                break

        # Try district match
        for d in self.districts:
            if d["district"].lower() in loc:
                result["district"] = d["district"]
                result["state"] = d["state"]
                result["coordinates"] = d["coordinates"]
                result["confidence"] = 0.9
                break

        return result

    def get_neighboring_districts(self, district: str,
                                  threshold_km: float = 100.0) -> List[dict]:
        """Return districts within threshold_km of the given district."""
        source = next(
            (d for d in self.districts if d["district"] == district), None
        )
        if source is None:
            return []

        from src.utils import haversine_distance
        neighbors = []
        for d in self.districts:
            if d["district"] == district:
                continue
            dist = haversine_distance(source["coordinates"], d["coordinates"])
            if dist <= threshold_km:
                neighbors.append({**d, "distance_km": round(dist, 1)})

        return sorted(neighbors, key=lambda x: x["distance_km"])


# ═══════════════════════════════════════════════════════════════════════════
# 4.  DATA INGESTION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

class DataIngestionPipeline:
    """
    Orchestrates ingestion of all data sources.

    In production:
      - Kafka consumers for streaming sources
      - Apache Spark for batch sources
      - Scheduled API polling via Airflow
    """

    def __init__(self):
        self.quality_engine = DataQualityEngine()
        self.text_normalizer = MultilingualTextNormalizer()
        self.geo_normalizer = GeographicNormalizer()
        self._ingestion_log: List[dict] = []

    # ── Kafka message simulator ───────────────────────────────────────────

    def simulate_social_media_message(self, district: str) -> dict:
        """Simulate a real-time social media post for a given district."""
        sample_texts = [
            "बिजली की कटौती से परेशान हूँ, सरकार को ध्यान देना चाहिए",
            "Unemployment is rising in our area, government must act now",
            "Price of tomato and onion going up every day!",
            "महंगाई बढ़ती जा रही है, राशन भी नहीं मिल रहा",
            "MSME sector is struggling, need immediate relief",
        ]
        raw = random.choice(sample_texts)
        return {
            "timestamp": now_ist().isoformat(),
            "source": random.choice(["twitter", "facebook", "telegram"]),
            "text": raw,
            "text_normalized": self.text_normalizer.normalize(raw),
            "location": {"district": district, "source": "geo_tag"},
            "language": self.text_normalizer.detect_language(raw),
            "engagement_metrics": {
                "likes": random.randint(0, 500),
                "retweets": random.randint(0, 100),
                "comments": random.randint(0, 80),
            },
            "original_id": f"sm_{random.randint(100000, 999999)}",
        }

    def simulate_hospital_batch(self, n: int = 100) -> List[dict]:
        """Generate synthetic hospital admission records."""
        diagnoses = ["fever", "trauma", "respiratory", "cardiac", "obstetric"]
        statuses = ["admitted", "discharged", "deceased"]
        records = []
        for _ in range(n):
            d = random.choice(self.geo_normalizer.districts)
            records.append({
                "admission_date": now_ist().isoformat(),
                "hospital_id": random.randint(1000, 9999),
                "patient_age": random.randint(1, 90)
                if random.random() > 0.05 else None,  # 5 % missing
                "diagnosis_code": random.choice(diagnoses),
                "district": d["district"],
                "state": d["state"],
                "status": random.choice(statuses),
            })
        return records

    def simulate_economic_data(self, district: str) -> dict:
        """Simulate daily economic indicators for a district."""
        return {
            "timestamp": now_ist().isoformat(),
            "district": district,
            "inflation_index": round(random.gauss(110, 15), 2),
            "unemployment_rate": round(clamp(random.gauss(8, 3), 0, 40), 2),
            "msme_default_rate": round(clamp(random.gauss(5, 2), 0, 30), 2),
            "commodity_prices": {
                "wheat": round(random.gauss(2200, 200), 2),
                "rice": round(random.gauss(3500, 300), 2),
                "tomato": round(random.gauss(40, 20), 2),
                "onion": round(random.gauss(35, 15), 2),
                "fuel": round(random.gauss(94, 5), 2),
            },
            "consumption_index": round(clamp(random.gauss(0.65, 0.1), 0, 1), 3),
        }

    # ── Full ingest-and-validate cycle ────────────────────────────────────

    def ingest_and_validate(self, domain: str,
                            raw_records: List[dict]) -> dict:
        """
        Run a full ingestion + quality check on a batch of raw records.

        Returns:
            {
                'domain': str,
                'cleaned_records': List[dict],
                'quality_report': dict,
                'ingestion_timestamp': str,
            }
        """
        # Quality check
        report = self.quality_engine.generate_quality_report(raw_records)

        # Impute missing values
        cleaned = self.quality_engine.handle_missing_values(raw_records)

        entry = {
            "domain": domain,
            "raw_count": len(raw_records),
            "cleaned_records": cleaned,
            "quality_report": report,
            "ingestion_timestamp": now_ist().isoformat(),
        }
        self._ingestion_log.append(
            {"domain": domain, "ts": entry["ingestion_timestamp"],
             "rows": len(cleaned), "score": report["overall_quality_score"]}
        )
        logger.info(
            f"Ingested {len(cleaned)} records for domain '{domain}' "
            f"(quality score {report['overall_quality_score']})"
        )
        return entry

    def get_ingestion_log(self) -> List[dict]:
        return list(self._ingestion_log)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  IN-MEMORY DATA STORE (replaces PostgreSQL + InfluxDB in demo)
# ═══════════════════════════════════════════════════════════════════════════

class DataStore:
    """
    Simple in-memory store that mirrors the production schema.

    Production uses:
      - PostgreSQL 15 for structured records
      - InfluxDB / TimescaleDB for time-series metrics
      - Apache Iceberg for data-warehouse analytics
    """

    def __init__(self):
        self._tables: dict[str, List[dict]] = {
            "district_metrics": [],
            "alerts": [],
            "decision_log": [],
            "simulation_results": [],
            "fairness_audits": [],
        }

    def insert(self, table: str, record: dict) -> None:
        if table not in self._tables:
            self._tables[table] = []
        self._tables[table].append(record)

    def query(self, table: str, filters: Optional[dict] = None,
              limit: int = 1000) -> List[dict]:
        rows = self._tables.get(table, [])
        if filters:
            for k, v in filters.items():
                rows = [r for r in rows if r.get(k) == v]
        return rows[-limit:]

    def count(self, table: str) -> int:
        return len(self._tables.get(table, []))

    def latest(self, table: str, n: int = 1) -> List[dict]:
        rows = self._tables.get(table, [])
        return rows[-n:]


# Module-level singletons
_pipeline = DataIngestionPipeline()
_store = DataStore()


def get_pipeline() -> DataIngestionPipeline:
    return _pipeline


def get_store() -> DataStore:
    return _store
