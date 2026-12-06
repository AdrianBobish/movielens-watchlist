"""Application operations shared by Streamlit and the JSON API."""
import json
import logging
from math import isfinite
import os
from pathlib import Path
import re
import time

from .recommender import Pick

ROOT = Path(__file__).resolve().parents[1]
USERNAME = re.compile(r"[A-Za-z0-9_.-]{3,30}\Z")
INDEXED_TITLE = re.compile(r"(.+), (The|An|A)( \(\d{4}\))?")
LOG = logging.getLogger("watchlist")


def registry_path():
    return Path(os.environ.get("WATCHLIST_REGISTRY", ROOT / "runtime" / "registry"))


def database_path():
    return Path(os.environ.get("WATCHLIST_DB", ROOT / "runtime" / "watchlist.sqlite3"))


class WatchlistService:
    def __init__(self, recommender, store):
        self.recommender = recommender
        self.catalog = recommender.catalog
        self.store = store
        store.install_catalog(recommender.version, self.catalog.movies, recommender.popularity)

    def authenticate(self, username, password, register=False):
        if (not isinstance(username, str) or not USERNAME.fullmatch(username)
                or not isinstance(password, str) or not 8 <= len(password) <= 128):
            raise ValueError("Use a 3–30 character username and a password of 8–128 characters.")
        return self.store.register(username, password) if register else self.store.login(username, password)

    def save_preferences(self, user_id, genres, discovery):
        if (not isinstance(genres, list) or len(genres) > len(self.catalog.genres)
                or any(not isinstance(g, str) or g not in self.catalog.genres for g in genres)
                or type(discovery) is not bool):
            raise ValueError("Choose genres from the list and a valid discovery setting.")
        self.store.profile(user_id, sorted(set(genres)), discovery)

    def save_rating(self, user_id, movie_id, stars):
        if movie_id not in self.catalog.index:
            raise ValueError("That movie is unavailable.")
        if type(stars) is not int or not 1 <= stars <= 5:
            raise ValueError("Choose a rating from one to five stars.")
        self.store.rate(user_id, movie_id, stars)

    def remove_rating(self, user_id, movie_id):
        if movie_id not in self.catalog.index:
            raise ValueError("That movie is unavailable.")
        self.store.unrate(user_id, movie_id)

    def movie(self, index, own_ratings):
        movie = self.catalog.movies[index]
        title = movie.title
        if match := INDEXED_TITLE.fullmatch(title):
            name, article, year = match.groups()
            title = f"{article} {name}{year or ''}"
        return {"id": movie.id, "title": title, "year": movie.year, "genres": movie.genres,
                "stars": own_ratings.get(movie.id)}

    def dashboard(self, user):
        rows = self.store.ratings(user["id"]) if user else []
        own_ratings = {row["movie_id"]: row["stars"] for row in rows}
        watched = [(self.catalog.index[row["movie_id"]], row["stars"], row["timestamp"])
                   for row in rows if row["movie_id"] in self.catalog.index]
        genres = json.loads(user["genres"]) if user else []
        genres = [g for g in genres if g in self.catalog.genres]
        discovery = bool(user["discovery"]) if user else False
        now = int(time.time())
        discovery_key = f"{user['id']}:{len(watched)}:{now // 86400}" if discovery else None
        start = time.perf_counter()
        try:
            picks, path = self.recommender.rank(
                watched, genres, now, discovery_key,
                discovery_rewards=self.store.discovery_rewards() if discovery and watched else None,
            )
        except (ValueError, IndexError, ArithmeticError):
            LOG.exception("Ranking failed, falling back to popularity")
            picks, path = [], "popular"
        seen = {i for i, _, _ in watched}
        expected = min(3, len(self.catalog.movies) - len(seen))
        ids = {pick.index for pick in picks}
        if (len(picks) != expected or len(ids) != expected
                or any(i in seen or not 0 <= i < len(self.catalog.movies) for i in ids)
                or any(pick.probability is not None and not isfinite(pick.probability) for pick in picks)):
            picks = [Pick(int(i), None, "Popular and well rated")
                     for i in self.recommender._unseen(self.recommender.popularity, seen, expected)]
            path = "popular"
        if discovery and picks and picks[-1].discovery:
            self.store.record_discovery(user["id"], self.catalog.movies[picks[-1].index].id)
        cluster = self.recommender.cluster(self.recommender.profile(watched, genres, now)[0]) if watched else None
        diversity = len({g for pick in picks for g in self.catalog.movies[pick.index].genres})
        LOG.info("version=%s path=%s cluster=%s genre_count=%d ranking_ms=%.2f",
                 self.recommender.version, path, cluster, diversity,
                 1000 * (time.perf_counter() - start))
        return {
            "user": user["username"] if user else None, "genres": self.catalog.genres,
            "selected_genres": genres, "discovery": discovery, "path": path,
            "ratings_count": len(watched), "model_version": self.recommender.version,
            "movie_count": len(self.catalog.movies),
            "recommendations": [
                dict(self.movie(pick.index, own_ratings), probability=pick.probability, reason=pick.reason)
                for pick in picks
            ],
            "history": [self.movie(index, own_ratings) for index, _, _ in watched],
        }

    def browse(self, user, query="", genre="", page=1):
        query = query.strip().casefold()[:120]
        if genre and genre not in self.catalog.genres:
            raise ValueError("Unknown genre.")
        page = max(1, page)
        own_ratings = {r["movie_id"]: r["stars"] for r in self.store.ratings(user["id"])} if user else {}
        total, movie_ids = self.store.browse(self.recommender.version, query, genre, page)
        return {"page": page, "total": total,
                "movies": [self.movie(self.catalog.index[i], own_ratings) for i in movie_ids]}
