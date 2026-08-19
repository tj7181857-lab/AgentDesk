"""
ticket_store.py
----------------
Lightweight SQLite persistence for tickets processed by the agent pipeline.
Backs the Streamlit dashboard's ticket history / analytics view.
"""

import sqlite3
import os
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "tickets.db")


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            ticket_text TEXT NOT NULL,
            category TEXT,
            priority TEXT,
            sentiment TEXT,
            decision TEXT,
            reasoning TEXT,
            draft_response TEXT,
            post_mortem TEXT,
            kb_matches TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_ticket(ticket_text, triage, resolution, post_mortem, kb_matches_str):
    conn = _connect()
    conn.execute(
        """INSERT INTO tickets
           (created_at, ticket_text, category, priority, sentiment,
            decision, reasoning, draft_response, post_mortem, kb_matches)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ticket_text,
            triage.category,
            triage.priority,
            triage.sentiment,
            resolution.decision,
            resolution.reasoning,
            resolution.draft_response,
            post_mortem,
            kb_matches_str,
        ),
    )
    conn.commit()
    conn.close()


def fetch_all_tickets():
    conn = _connect()
    rows = conn.execute("SELECT * FROM tickets ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(row) for row in rows]
