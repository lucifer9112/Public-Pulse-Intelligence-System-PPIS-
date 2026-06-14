"""
PPIS Utilities — Logging, Database, Cache, Helpers
"""
import logging
import json
import uuid
import math
import random
import statistics
from datetime import datetime, timezone
from typing import Any, Optional


# ── Logger ──────────────────────────────────────────────────────────────────

def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Configure structured logger with JSON-like output."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt='{"time": "%(asctime)s", "level": "%(levelname)s", '
                '"module": "%(name)s", "message": "%(message)s"}',
            datefmt="%Y-%m-%dT%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


logger = get_logger("ppis.utils")


# ── Config Loader ────────────────────────────────────────────────────────────

def load_config(path: str = "config/config.yaml") -> dict:
    """
    Load YAML configuration file.
    Falls back to a minimal default config if PyYAML is unavailable.
    """
    try:
        import yaml
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except ImportError:
        logger.warning("PyYAML not installed — using default config dict.")
        return _default_config()
    except FileNotFoundError:
        logger.warning(f"Config file {path} not found — using defaults.")
        return _default_config()


def _default_config() -> dict:
    return {
        "system": {"name": "PPIS", "version": "1.0.0", "log_level": "INFO"},
        "api": {"host": "0.0.0.0", "port": 8000},
        "federated": {"differential_privacy": {"epsilon": 0.8, "delta": 1e-5}},
        "models": {
            "classification": {"risk_classes": ["Green", "Yellow", "Red", "Critical"]},
            "forecasting": {"prophet": {"interval_width": 0.95}},
        },
        "compliance": {
            "protected_attributes": ["gender", "caste", "region", "age_group"],
            "demographic_parity_threshold": 0.05,
        },
        "simulation": {"n_simulations": 10000, "horizon_months": 12},
    }


# ── Helpers ──────────────────────────────────────────────────────────────────

def generate_id(prefix: str = "") -> str:
    """Generate a unique identifier."""
    uid = str(uuid.uuid4())
    return f"{prefix}{uid}" if prefix else uid


def haversine_distance(coord1: tuple, coord2: tuple) -> float:
    """
    Calculate great-circle distance in km between two (lat, lon) coordinates.
    """
    R = 6371.0
    lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
    lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def normalize(value: float, min_val: float, max_val: float) -> float:
    """Min-max normalize a value to [0, 1]."""
    if max_val == min_val:
        return 0.0
    return (value - min_val) / (max_val - min_val)


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def safe_mean(values: list) -> float:
    return statistics.mean(values) if values else 0.0


def safe_stdev(values: list) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def percentile(data: list, p: float) -> float:
    """Compute the p-th percentile of data (0 ≤ p ≤ 100)."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = (p / 100) * (len(sorted_data) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_data) - 1)
    frac = idx - lo
    return sorted_data[lo] * (1 - frac) + sorted_data[hi] * frac


def now_ist() -> datetime:
    """Current UTC time (IST offset handled by display layer)."""
    return datetime.now(timezone.utc)


def audit_log(event: str, data: dict) -> dict:
    """Create a standardised audit log entry."""
    entry = {
        "audit_id": generate_id("AU-"),
        "timestamp": now_ist().isoformat(),
        "event": event,
        "data": data,
    }
    logger.info(f"AUDIT | {event} | {json.dumps(data)}")
    return entry


# ── Simple In-Memory Cache ────────────────────────────────────────────────────

class InMemoryCache:
    """
    Lightweight in-process cache (replace with Redis in production).
    """

    def __init__(self, default_ttl: int = 3600):
        self._store: dict[str, Any] = {}
        self._ttl: dict[str, float] = {}
        self.default_ttl = default_ttl

    def get(self, key: str) -> Optional[Any]:
        import time
        if key in self._store:
            if time.time() < self._ttl.get(key, float("inf")):
                return self._store[key]
            else:
                del self._store[key]
        return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        import time
        self._store[key] = value
        self._ttl[key] = time.time() + (ttl or self.default_ttl)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)
        self._ttl.pop(key, None)

    def clear(self) -> None:
        self._store.clear()
        self._ttl.clear()


_cache = InMemoryCache()


def get_cache() -> InMemoryCache:
    return _cache
