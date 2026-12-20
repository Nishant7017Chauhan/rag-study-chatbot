"""
One-time migration: Move chat history from history.json to SQLite per-user sessions table.
Run this script once after deploying the per-user chat history feature.
"""
import json
import os
from pathlib import Path
import sqlite3

HISTORY_JSON = Path(os.path.dirname(os.path.abspath(__file__))) / ".." / "data" / "history.json"
DB_PATH = Path(os.path.dirname(os.path.abspath(__file__))) / ".." / "data" / "app.sqlite3"

if not HISTORY_JSON.exists():
    print("No history.json found; nothing to migrate.")
    exit(0)

with open(HISTORY_JSON, "r", encoding="utf-8") as f:
    sessions = json.load(f)

conn = sqlite3.connect(DB_PATH)
conn.execute("""
CREATE TABLE IF NOT EXISTS chat_sessions (
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    messages TEXT NOT NULL,
    PRIMARY KEY (user_id, session_id)
);
""")

for session_id, messages in sessions.items():
    # Migrate as anonymous (user_id = 'anonymous')
    conn.execute(
        "INSERT OR IGNORE INTO chat_sessions (user_id, session_id, messages) VALUES (?, ?, ?)",
        ("anonymous", session_id, json.dumps(messages)),
    )
conn.commit()
conn.close()
print(f"Migrated {len(sessions)} sessions to SQLite as anonymous.")
print("You may now delete history.json.")
