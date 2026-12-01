"""Caché en disco: no pagar dos veces por la misma (modelo, prompt, input)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


def cache_key(model_id: str, prompt_id: str, system: str, user: str) -> str:
    h = hashlib.sha256()
    h.update(b"\x00".join([
        model_id.encode(), prompt_id.encode(),
        system.encode(), user.encode(),
    ]))
    return h.hexdigest()


class DiskCache:
    """SQLite simple: key -> response JSON. Hilo-proceso seguro para este uso."""

    def __init__(self, path: str | Path = ".prompt_eval_cache.sqlite"):
        self.path = Path(path)
        self._con = sqlite3.connect(str(self.path))
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS cache "
            "(key TEXT PRIMARY KEY, value TEXT NOT NULL, ts REAL NOT NULL)"
        )
        self._con.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._con.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        if row:
            self.hits += 1
            return json.loads(row[0])
        self.misses += 1
        return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO cache (key, value, ts) VALUES (?, ?, ?)",
            (key, json.dumps(value, ensure_ascii=False), time.time()),
        )
        self._con.commit()

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}

    def close(self) -> None:
        self._con.close()
