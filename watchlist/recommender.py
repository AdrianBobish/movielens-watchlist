"""Candidate retrieval and online inference shared by the app and the replay."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import re

import numpy as np

from .logistic import predict

CANDIDATES = 200
HALF_LIFE_SECONDS = 180 * 86400
FEATURES = (
    "genre affinity", "cluster rating", "global rating", "log rating count",
    "rating history size", "profile mean rating",
)
YEAR = re.compile(r"\((\d{4})\)\s*$")


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    genres: tuple[str, ...]
    year: int | None


@dataclass(frozen=True)
class Pick:
    index: int
    probability: float | None
    reason: str
    discovery: bool = False


class Catalog:
    def __init__(self, movies):
        self.movies = movies
        self.index = {movie.id: i for i, movie in enumerate(movies)}
        self.genres = sorted({genre for movie in movies for genre in movie.genres})
        self.genre_columns = {genre: i for i, genre in enumerate(self.genres)}
        self.vectors = np.zeros((len(movies), len(self.genres)))
        for i, movie in enumerate(movies):
            columns = [self.genre_columns[genre] for genre in movie.genres]
            self.vectors[i, columns] = 1 / len(columns)

    @classmethod
    def read(cls, path):
        movies = []
        with path.open(encoding="latin-1") as source:
            for line in source:
                ident, title, genres = line.rstrip("\n").split("::")
                year = YEAR.search(title)
                movies.append(Movie(int(ident), title, tuple(genres.split("|")),
                                    int(year.group(1)) if year else None))
        return cls(sorted(movies, key=lambda movie: movie.id))

    def profile(self, history, timestamp):
        if not history:
            return np.zeros(len(self.genres)), 0, 3.0
        movies, ratings, times = np.asarray(history).T
        decay = np.exp2(-np.maximum(0, timestamp - times) / HALF_LIFE_SECONDS)
        affinity = np.einsum("i,ij->j", decay * (ratings - 3), self.vectors[movies.astype(int)])
        return affinity / decay.sum(), len(history), float(np.sum(decay * ratings) / decay.sum())


class Recommender:
    def __init__(self, catalog, snapshot, model):
        self.catalog = catalog
        self.vectors = snapshot.get("embeddings", catalog.vectors)
        self.model = model
        self.version = model["version"]
        self.centers = snapshot["centers"]
        self.counts = snapshot["counts"]
        self.means = snapshot["means"]
        self.cluster_means = snapshot["cluster_means"]
        self.popularity = snapshot["popularity"]
        self.cluster_order = snapshot["cluster_order"]
        self.head = set(self.popularity[: len(self.popularity) // 5].tolist())

    def cluster(self, profile):
        return int(np.argmin(np.sum((self.centers - profile) ** 2, axis=1)))

    def features(self, movies, profile, cluster=None):
        affinity, count, mean = profile
        cluster = self.cluster(affinity) if cluster is None else cluster
        return np.column_stack((
            np.einsum("ij,j->i", self.vectors[movies], affinity), self.cluster_means[cluster, movies],
            self.means[movies], np.log1p(self.counts[movies]),
            np.full(len(movies), math.log1p(count)), np.full(len(movies), mean),
        ))

    def _unseen(self, order, seen, limit):
        return np.array([i for i in order if i not in seen][:limit], dtype=int)

    def candidate_pool(self, profile, seen):
        cluster = self.cluster(profile[0])
        return self._unseen(self.cluster_order[cluster], seen, CANDIDATES), cluster

    def profile(self, history, genres, timestamp):
        profile = self.catalog.profile(history, timestamp)
        if genres:
            affinity, count, mean = profile
            preference = np.zeros_like(affinity)
            strength = 0.5 * 5 / (5 + count)
            preference[[self.catalog.genre_columns[g] for g in genres]] = strength / len(genres)
            profile = affinity + preference, count, mean
        return profile

    def rank(self, history, genres, timestamp, explore_key=None, discovery_rewards=None):
        seen = {movie for movie, _, _ in history}
        if not history:
            columns = [self.catalog.genre_columns[g] for g in genres]
            order = self.popularity
            if columns:
                overlap = (self.vectors[:, columns] > 0).sum(axis=1)
                order = order[np.argsort(-overlap[order], kind="stable")]
            picks = []
            for movie in order[:3]:
                reason = "Popular and well rated"
                if columns and overlap[movie]:
                    reason = "Matches your selected genres"
                picks.append(Pick(int(movie), None, reason))
            return picks, "genres" if columns else "popular"

        profile = self.profile(history, genres, timestamp)
        movies, cluster = self.candidate_pool(profile, seen)
        if not len(movies):
            return [], "personalised"
        scores = predict(self.model["parameters"], self.features(movies, profile, cluster))
        ranking = np.argsort(-scores, kind="stable")
        selected = [
            Pick(int(movies[i]), float(scores[i]), "Based on your ratings and similar viewers")
            for i in ranking[:3]
        ]
        if explore_key is not None and len(selected) == 3:
            token = hashlib.sha256(explore_key.encode()).digest()[0]
            if token < 51:
                outside = self._unseen(self.popularity, seen | set(movies), 80)
                if len(outside):
                    outside_scores = predict(
                        self.model["parameters"], self.features(outside, profile, cluster),
                    )
                    first_genres = set(
                        genre for pick in selected[:2]
                        for genre in self.catalog.movies[pick.index].genres
                    )
                    novel = np.array([
                        bool(set(self.catalog.movies[i].genres) - first_genres) for i in outside
                    ])
                    arms = np.flatnonzero(novel) if novel.any() else np.arange(len(outside))
                    rewards = discovery_rewards or {}
                    if token < 5:
                        draw = hashlib.sha256(f"{explore_key}:arm".encode()).digest()
                        best = arms[int.from_bytes(draw[:4], "big") % len(arms)]
                    else:
                        estimated = outside_scores.copy()
                        for i in arms:
                            movie_id = self.catalog.movies[outside[i]].id
                            if movie_id in rewards:
                                estimated[i] = (estimated[i] + rewards[movie_id]) / 2
                        best = arms[np.argmax(estimated[arms])]
                    selected[2] = Pick(int(outside[best]), float(outside_scores[best]),
                                       "Discovery outside your usual pool", discovery=True)
        return selected, "personalised"
