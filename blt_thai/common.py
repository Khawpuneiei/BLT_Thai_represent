import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(canonical(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return read_json(path)


def write_array(path, array):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return digest_file(path)


class Journal:
    """A completed entry is valid only while its artifact matches its checksum."""

    def __init__(self, path, fingerprint):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS items (
                key TEXT PRIMARY KEY, status TEXT, path TEXT, sha TEXT,
                error TEXT, updated REAL
            );
        """)
        old = self.db.execute("SELECT value FROM settings WHERE key='fingerprint'").fetchone()
        if old and old[0] != fingerprint:
            raise ValueError("Run configuration changed. Use a new run name.")
        self.db.execute("INSERT OR IGNORE INTO settings VALUES ('fingerprint', ?)", (fingerprint,))
        self.db.commit()

    def valid(self, key, root):
        row = self.db.execute(
            "SELECT path,sha FROM items WHERE key=? AND status='completed'", (key,)
        ).fetchone()
        if not row:
            return False
        path = Path(root) / row[0]
        try:
            return path.is_file() and digest_file(path) == row[1]
        except OSError:
            return False

    def mark(self, key, status, path=None, sha=None, error=None):
        self.db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?)",
            (key, status, str(path) if path else None, sha, error, time.time()),
        )
        self.db.commit()

    def rows(self):
        return self.db.execute(
            "SELECT key,status,path,sha,error FROM items ORDER BY key"
        ).fetchall()

    def close(self):
        self.db.close()
