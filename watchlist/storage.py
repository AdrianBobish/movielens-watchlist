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
CREATE TABLE IF NOT EXISTS catalogue (
    version TEXT NOT NULL,
    movie_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    search_title TEXT NOT NULL,
    genres TEXT NOT NULL,
    sort_order INTEGER NOT NULL,
    PRIMARY KEY (version, movie_id)
);
CREATE INDEX IF NOT EXISTS catalogue_order ON catalogue(version, sort_order);
CREATE TABLE IF NOT EXISTS discovery_pick (
    account_id INTEGER NOT NULL REFERENCES account(id),
    movie_id INTEGER NOT NULL,
    PRIMARY KEY (account_id, movie_id)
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


    def install_catalog(self, version, movies, order):
        with self.connect() as db:
            if db.execute("SELECT 1 FROM catalogue WHERE version=? LIMIT 1", (version,)).fetchone():
                return
            db.executemany(
                "INSERT OR IGNORE INTO catalogue VALUES (?,?,?,?,?,?)",
                ((version, movie.id, movie.title, movie.title.casefold(),
                  "|" + "|".join(movie.genres) + "|", rank)
                 for rank, index in enumerate(order) for movie in (movies[index],)),
            )

    def browse(self, version, query, genre, page):
        terms = query.split()
        match = "FROM catalogue WHERE version=?" + " AND instr(search_title,?)>0" * len(terms)
        params = (version, *terms)
        if genre:
            match += " AND instr(genres,?)>0"
            params += (f"|{genre}|",)
        with self.connect() as db:
            total = db.execute("SELECT count(*) " + match, params).fetchone()[0]
            rows = db.execute("SELECT movie_id " + match + " ORDER BY sort_order LIMIT 12 OFFSET ?",
                              params + (12 * (page - 1),))
            return total, [row[0] for row in rows]

    def record_discovery(self, account_id, movie_id):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO discovery_pick VALUES (?,?)", (account_id, movie_id))

    def discovery_rewards(self):
        with self.connect() as db:
            return dict(db.execute(
                "SELECT d.movie_id, (SUM(r.stars >= 4) + 1.0) / (COUNT(*) + 2.0) "
                "FROM discovery_pick d JOIN rating r USING(account_id, movie_id) GROUP BY d.movie_id"
            ).fetchall())
