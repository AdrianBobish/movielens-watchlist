"""Train the MovieLens ranker, replay the held-out period, and publish a local release."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from time import perf_counter

import numpy as np

from .logistic import fit, predict
from .recommender import Catalog, FEATURES, Recommender
from .registry import activate

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLUSTERS = 16


def load_ratings(path, catalog):
    ratings = np.loadtxt(path, dtype=np.int64, delimiter=":", usecols=(0, 2, 4, 6))
    movies = np.array([catalog.index.get(i, -1) for i in ratings[:, 1]])
    valid = movies >= 0
    ratings = ratings[valid]
    ratings[:, 1] = movies[valid]
    return ratings


def histories(ratings):
    result = defaultdict(list)
    for user, movie, rating, timestamp in ratings.tolist():
        result[user].append((movie, rating, timestamp))
    return result


def build_snapshot(catalog, rating_rows, reference):
    size = len(catalog.movies)
    user_histories = histories(rating_rows)
    users = np.array(sorted(user_histories))
    profiles = np.stack([catalog.profile(user_histories[u], reference)[0] for u in users])
    rng = np.random.default_rng(SEED)
    centers = profiles[rng.choice(len(users), CLUSTERS, replace=False)].copy()
    for _ in range(25):
        membership = nearest(profiles, centers)
        for i in range(CLUSTERS):
            members = profiles[membership == i]
            if len(members):
                centers[i] = members.mean(axis=0)
    membership = nearest(profiles, centers)
    user_cluster = dict(zip(users, membership))
    movie_ids, stars = rating_rows[:, 1:3].T
    counts = np.bincount(movie_ids, minlength=size)
    totals = np.bincount(movie_ids, weights=stars, minlength=size)
    means = (totals + 20 * stars.mean()) / (counts + 20)

    cluster_ids = np.array([user_cluster[user] for user in rating_rows[:, 0]])
    pairs = cluster_ids * size + movie_ids
    pair_count = np.bincount(pairs, minlength=CLUSTERS * size).reshape(CLUSTERS, size)
    pair_total = np.bincount(pairs, weights=stars, minlength=CLUSTERS * size).reshape(CLUSTERS, size)
    cluster_means = (pair_total + 15 * means) / (pair_count + 15)
    popularity_score = np.log1p(counts) + 1.2 * (means - 3)
    popularity = np.argsort(-popularity_score, kind="stable")
    ranking_score = cluster_means + 0.14 * np.log1p(pair_count) + 0.04 * np.log1p(counts)
    cluster_order = np.argsort(-ranking_score, axis=1, kind="stable")
    return dict(embeddings=catalog.vectors, centers=centers, counts=counts, means=means, cluster_means=cluster_means,
                popularity=popularity, cluster_order=cluster_order)


def nearest(profiles, centers):
    distances = (profiles[:, None, :] - centers[None, :, :]) ** 2
    return np.argmin(distances.sum(axis=2), axis=1)


def feature_rows(recommender, targets, earlier, reference):
    inputs, labels = [], []
    for user, rows in targets.items():
        movies, ratings, _ = np.asarray(rows).T
        profile = recommender.catalog.profile(earlier.get(user, []), reference)
        inputs.append(recommender.features(movies, profile))
        labels.append(ratings >= 4)
    return np.concatenate(inputs), np.concatenate(labels)


def load_groups(path):
    result = {}
    with path.open(encoding="latin-1") as source:
        for line in source:
            user, group, *_ = line.strip().split("::")
            result[int(user)] = group
    return result


def ranking_metrics(picks, relevant):
    hits = np.array([movie in relevant for movie in picks])
    discounts = 1 / np.log2(np.arange(2, 5))
    return np.array([
        hits.sum() / len(relevant),
        np.sum(hits * discounts[:len(hits)]) / discounts[:min(3, len(relevant))].sum(),
        float(hits.any()),
    ])


def evaluate(recommender, earlier, targets, reference, groups):
    inputs, actual = feature_rows(recommender, targets, earlier, reference)
    probabilities = predict(recommender.model["parameters"], inputs)
    predicted = probabilities >= 0.5
    result = {
        "pair_count": len(actual), "positive_rate": float(actual.mean()),
        "accuracy": float((actual == predicted).mean()),
        "majority_accuracy": float(max(actual.mean(), 1 - actual.mean())),
        "recall": float(predicted[actual].mean()),
        "false_alarm": float(predicted[~actual].mean()),
        "log_loss": float(-np.mean(np.log(np.clip(np.where(actual, probabilities, 1-probabilities), 1e-12, 1)))),
    }
    ranking = defaultdict(list)
    popularity_baseline = []
    recommended = set()
    candidate_recalls = []
    tail = []
    cold_users = 0
    response_ms = []
    for user, rows in targets.items():
        relevant = {movie for movie, rating, _ in rows if rating >= 4}
        if not relevant:
            continue
        history = earlier.get(user, [])
        seen = {movie for movie, _, _ in history}
        relevant -= seen
        if not relevant:
            continue
        if not history:
            cold_users += 1
        else:
            profile = recommender.catalog.profile(history, reference)
            candidates, _ = recommender.candidate_pool(profile, seen)
            candidate_recalls.append(len(relevant.intersection(candidates)) / len(relevant))
        start = perf_counter()
        picks, _ = recommender.rank(history, [], reference)
        response_ms.append((perf_counter() - start) * 1000)
        ids = [pick.index for pick in picks]
        recommended.update(ids)
        tail.extend(i not in recommender.head for i in ids)
        base = recommender._unseen(recommender.popularity, seen, 3)
        ranking["all"].append(ranking_metrics(ids, relevant))
        ranking[groups.get(user, "unknown")].append(ranking["all"][-1])
        popularity_baseline.append(ranking_metrics(base, relevant))

    def aggregate(rows):
        recall, ndcg, hit = np.mean(rows, axis=0)
        return dict(users=len(rows), recall_at_3=float(recall), ndcg_at_3=float(ndcg), hit_at_3=float(hit))

    return {
        "classification": result, "top3": {g: aggregate(rows) for g, rows in ranking.items()},
        "popularity_top3": aggregate(popularity_baseline), "cold_users": cold_users,
        "active_candidate_recall_at_200": float(np.mean(candidate_recalls)),
        "catalog_coverage_count": len(recommended), "tail_slot_fraction": float(np.mean(tail)),
        "rank_latency_p95_ms": float(np.percentile(response_ms, 95)),
    }


def read_feedback(database, catalog):
    if not database.is_file():
        raise ValueError(f"No Watchlist database at {database}")
    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT -account_id,movie_id,stars,timestamp FROM rating ORDER BY timestamp,account_id,movie_id"
        )
        return np.array([(user, catalog.index[movie], stars, timestamp)
                         for user, movie, stars, timestamp in rows if movie in catalog.index],
                        dtype=np.int64).reshape(-1, 4)


def fit_with_feedback(catalog, reference_rows, fit_rows, local, anchor_end):
    if len(local) < 30:
        raise ValueError("Feedback training needs at least 30 current app ratings.")
    cutoffs = local[[len(local) * 6 // 10, len(local) * 8 // 10], 3]
    local_reference = local[local[:, 3] < cutoffs[0]]
    local_fit = local[(local[:, 3] >= cutoffs[0]) & (local[:, 3] < cutoffs[1])]
    local_test = local[local[:, 3] >= cutoffs[1]]
    if any(len(window) == 0 for window in (local_reference, local_fit, local_test)):
        raise ValueError("Feedback needs distinct timestamps across the reference, fit, and test windows.")

    combined = np.concatenate((reference_rows, local_reference))
    snapshot = build_snapshot(catalog, combined, anchor_end)
    engine = Recommender(catalog, snapshot, {"version": "feedback"})
    x, y = feature_rows(engine, histories(fit_rows), histories(reference_rows), anchor_end)
    local_x, local_y = feature_rows(engine, histories(local_fit), histories(local_reference), int(cutoffs[0]))
    parameters = fit(np.concatenate((x, local_x)), np.concatenate((y, local_y)))
    actual_x, actual_y = feature_rows(engine, histories(local_test),
                                     histories(np.concatenate((local_reference, local_fit))), int(cutoffs[1]))
    predicted = predict(parameters, actual_x) >= 0.5
    return snapshot, parameters, {
        "fit_rows": len(local_fit), "test_rows": len(actual_y),
        "accuracy": float((actual_y == predicted).mean()),
        "majority_accuracy": float(max(actual_y.mean(), 1 - actual_y.mean())),
    }


def quality_checks(result):
    model = result["classification"]
    scores = result["top3"]
    return {
        "accuracy": model["accuracy"] > model["majority_accuracy"],
        "rank_latency": result["rank_latency_p95_ms"] <= 50.0,
        "fairness": all(group in scores and scores[group]["users"] >= 20 for group in ("F", "M"))
                    and abs(scores["F"]["hit_at_3"] - scores["M"]["hit_at_3"]) <= 0.10,
    }


def publish(data, registry, feedback_db=None, stage_only=False):
    catalog = Catalog.read(data / "movies.dat")
    ratings = load_ratings(data / "ratings.dat", catalog)
    by_time = np.sort(ratings[:, 3])
    anchor_end, test_start = (int(by_time[int(len(by_time) * q)]) for q in (0.65, 0.80))
    early = ratings[:, 3] < anchor_end
    test = ratings[:, 3] >= test_start
    fit_rows = ratings[~early & ~test]
    snapshot = build_snapshot(catalog, ratings[early], anchor_end)
    anchor_users = histories(ratings[early])
    recommender = Recommender(catalog, snapshot, {"version": "training"})
    x, y = feature_rows(recommender, histories(fit_rows), anchor_users, anchor_end)
    model = {"schema": 1, "dataset": "MovieLens 1M", "features": list(FEATURES), "parameters": fit(x, y)}
    recommender.model = model
    earlier, targets = histories(ratings[~test]), histories(ratings[test])
    groups = load_groups(data / "users.dat")
    result = evaluate(recommender, earlier, targets, test_start, groups)
    hasher = hashlib.sha256(b"snapshot-v2")
    if feedback_db is not None:
        local = read_feedback(feedback_db, catalog)
        snapshot, model["parameters"], feedback = fit_with_feedback(
            catalog, ratings[early], fit_rows, local, anchor_end,
        )
        historical_reference = result["top3"]["all"]["ndcg_at_3"]
        candidate = Recommender(catalog, snapshot, dict(model, version="feedback"))
        result = evaluate(candidate, earlier, targets, test_start, groups)
        result["feedback"] = feedback
        result["historical_reference_ndcg_at_3"] = historical_reference
        result["historical_metrics_kind"] = "Compatibility replay for the feedback candidate"
        hasher.update(local.tobytes())
        stage_only = True
    checks = quality_checks(result)
    if feedback_db is not None:
        checks["feedback_classification"] = feedback["accuracy"] >= feedback["majority_accuracy"]
        checks["historical_regression"] = result["top3"]["all"]["ndcg_at_3"] >= historical_reference - 0.02
    hasher.update(json.dumps(model, sort_keys=True).encode())
    for filename in ("movies.dat", "ratings.dat"):
        hasher.update((data / filename).read_bytes())
    model["version"] = hasher.hexdigest()[:12]
    result.update(model_version=model["version"], movies=len(catalog.movies),
                  anchor_n=int(early.sum()), fit_n=len(fit_rows), test_n=int(test.sum()),
                  anchor_end=anchor_end, test_start=test_start, quality_checks=checks,
                  promoted=not stage_only and all(checks.values()))
    if feedback_db is not None:
        result["promotion_note"] = "Local feedback candidate staged for review."

    registry.mkdir(parents=True, exist_ok=True)
    release = registry / model["version"]
    with tempfile.TemporaryDirectory(dir=registry) as temporary:
        pending = Path(temporary) / "release"
        pending.mkdir()
        (pending / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        (pending / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(pending / "snapshot.npz", **snapshot)
        shutil.copyfile(data / "movies.dat", pending / "movies.dat")
        if not release.exists():
            try:
                pending.rename(release)
            except OSError:
                if not release.is_dir():
                    raise
    if result["promoted"]:
        activate(registry, model["version"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ml-1m")
    parser.add_argument("--registry", type=Path, default=ROOT / "runtime" / "registry")
    parser.add_argument("--feedback-db", type=Path, help="SQLite database for an opt-in staged feedback run.")
    parser.add_argument("--stage-only", action="store_true", help="Write a candidate without promoting it.")
    args = parser.parse_args()
    print(json.dumps(publish(args.data, args.registry, args.feedback_db, args.stage_only), indent=2))


if __name__ == "__main__":
    main()
