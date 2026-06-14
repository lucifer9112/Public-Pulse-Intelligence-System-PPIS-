#!/usr/bin/env python3
"""scripts/setup_database.py — Initialise the PPIS data store."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import get_logger, now_ist
from src.data import get_store, get_pipeline, INDIA_DISTRICTS

logger = get_logger("ppis.setup")

def setup():
    logger.info("Initialising PPIS data store…")
    store = get_store()
    pipe  = get_pipeline()

    # Seed with sample district metrics
    for d in INDIA_DISTRICTS:
        econ = pipe.simulate_economic_data(d["district"])
        store.insert("district_metrics", {
            "district":  d["district"],
            "state":     d["state"],
            "timestamp": now_ist().isoformat(),
            **econ,
        })

    logger.info(f"Seeded {len(INDIA_DISTRICTS)} district records")
    logger.info("Database setup complete ✓")

if __name__ == "__main__":
    setup()
