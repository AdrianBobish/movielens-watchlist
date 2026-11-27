"""SQLite profiles, ratings and expiring sessions for the web application."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import time

from werkzeug.security import check_password_hash, generate_password_hash

SESSION_SECONDS = 7 * 86400
PASSWORD_METHOD = "pbkdf2:sha256:1000000"
SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
    password TEXT NOT NULL,
    genres TEXT NOT NULL DEFAULT '[]',
    discovery INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS rating (
    account_id INTEGER NOT NULL REFERENCES account(id),
    movie_id INTEGER NOT NULL,
    stars INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    timestamp INTEGER NOT NULL,
    PRIMARY KEY (account_id, movie_id)
);
CREATE TABLE IF NOT EXISTS session (
    token_hash TEXT PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES account(id),
    expires INTEGER NOT NULL
);
"""


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        self.dummy_password = generate_password_hash(secrets.token_urlsafe(32), method=PASSWORD_METHOD)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, username, password):
        password_hash = generate_password_hash(password, method=PASSWORD_METHOD)
        with self.connect() as db:
            try:
                row = db.execute("INSERT INTO account(username,password) VALUES (?,?)",
                                 (username, password_hash))
            except sqlite3.IntegrityError as error:
                raise ValueError("That username is already taken.") from error
            return self.new_session(db, row.lastrowid)

    def login(self, username, password):
        with self.connect() as db:
            row = db.execute("SELECT id,password FROM account WHERE username=?", (username,)).fetchone()
            stored = row["password"] if row else self.dummy_password
            matched = check_password_hash(stored, password)
            return self.new_session(db, row["id"]) if row and matched else None

    def new_session(self, db, account_id):
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        db.execute("DELETE FROM session WHERE expires <= ?", (now,))
        db.execute("INSERT INTO session VALUES (?,?,?)", (token_hash(token), account_id,
                                                          now + SESSION_SECONDS))
        return token

    def logout(self, token):
        with self.connect() as db:
            db.execute("DELETE FROM session WHERE token_hash=?", (token_hash(token),))

    def user(self, token):
        if not token:
            return None
        with self.connect() as db:
            return db.execute(
                "SELECT a.id,a.username,a.genres,a.discovery FROM account a "
                "JOIN session s ON s.account_id=a.id WHERE s.token_hash=? AND s.expires>?",
                (token_hash(token), int(time.time())),
            ).fetchone()

    def profile(self, user_id, genres, discovery):
        with self.connect() as db:
            db.execute("UPDATE account SET genres=?,discovery=? WHERE id=?",
                       (json.dumps(genres), discovery, user_id))

    def ratings(self, user_id):
        with self.connect() as db:
            return db.execute(
                "SELECT movie_id,stars,timestamp FROM rating WHERE account_id=? "
                "ORDER BY timestamp DESC,movie_id", (user_id,),
            ).fetchall()

    def rate(self, user_id, movie, stars):
        with self.connect() as db:
            db.execute(
                "INSERT INTO rating VALUES (?,?,?,?) ON CONFLICT(account_id,movie_id) "
                "DO UPDATE SET stars=excluded.stars,timestamp=excluded.timestamp",
                (user_id, movie, stars, int(time.time())),
            )

    def unrate(self, user_id, movie):
        with self.connect() as db:
            db.execute("DELETE FROM rating WHERE account_id=? AND movie_id=?", (user_id, movie))
