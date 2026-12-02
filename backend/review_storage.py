"""Keep the original AI record and the later reviewer submission separately."""

from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3

CHOICES = ("Normal", "Pneumonia", "Uncertain")


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def save_ai_run(path, run_id, image_sha256, result):
    """Persist the AI result once, without storing uploaded image bytes."""
    with closing(connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("""
            CREATE TABLE IF NOT EXISTS ai_runs (
                run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                image_sha256 TEXT NOT NULL, result_json TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS human_reviews (
                run_id TEXT PRIMARY KEY REFERENCES ai_runs(run_id),
                submitted_at TEXT NOT NULL, decision TEXT NOT NULL,
                reasoning TEXT NOT NULL,
                verified_ground_truth INTEGER NOT NULL DEFAULT 0 CHECK (verified_ground_truth = 0)
            )
        """)
        db.execute("INSERT INTO ai_runs VALUES (?, ?, ?, ?)", (
            run_id, datetime.now(timezone.utc).isoformat(), image_sha256,
            json.dumps(result, allow_nan=False),
        ))


def save_human_review(path, run_id, decision, reasoning=""):
    """Record one unverified review. The AI record is immutable."""
    if decision not in CHOICES:
        raise ValueError("Select Normal, Pneumonia or Uncertain.")
    with closing(connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("INSERT INTO human_reviews (run_id, submitted_at, decision, reasoning) VALUES (?, ?, ?, ?)", (
            run_id, datetime.now(timezone.utc).isoformat(), decision, reasoning.strip(),
        ))
