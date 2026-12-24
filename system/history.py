"""Persistent conversation messages, isolated by conversation ID."""

import sqlite3
from pathlib import Path


class History:
    def __init__(self, database: str):
        Path(database).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS messages ("
            "id INTEGER PRIMARY KEY, conversation TEXT NOT NULL, "
            "role TEXT NOT NULL, content TEXT NOT NULL)"
        )
        self.connection.commit()

    def append(self, conversation: str, role: str, content: str):
        with self.connection:
            self.connection.execute(
                "INSERT INTO messages (conversation, role, content) VALUES (?, ?, ?)",
                (conversation, role, content),
            )

    def messages(self, conversation: str) -> list:
        rows = self.connection.execute(
            "SELECT role, content FROM messages WHERE conversation = ? ORDER BY id",
            (conversation,),
        )
        return [{"role": role, "content": content} for role, content in rows]

    def close(self):
        self.connection.close()
