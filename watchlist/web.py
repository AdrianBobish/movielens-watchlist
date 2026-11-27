"""Watchlist HTTP application. Run locally with python -m watchlist.web."""
from argparse import ArgumentParser
import json
import logging
import os
from pathlib import Path
import re
import time

import numpy as np
from werkzeug.exceptions import BadRequest, HTTPException, Unauthorized
from werkzeug.routing import Map, Rule
from werkzeug.serving import run_simple
from werkzeug.wrappers import Request, Response

from .recommender import Catalog, FEATURES, Recommender
from .storage import SESSION_SECONDS, Store

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).with_name("static")
USERNAME = re.compile(r"[A-Za-z0-9_.-]{3,30}\Z")
COOKIE = "watchlist_session"
LOG = logging.getLogger("watchlist")
ROUTES = Map([
    Rule("/", endpoint="home", methods=["GET"]),
    Rule("/style.css", endpoint="style", methods=["GET"]),
    Rule("/app.js", endpoint="script", methods=["GET"]),
    Rule("/health", endpoint="health", methods=["GET"]),
    Rule("/api/dashboard", endpoint="dashboard", methods=["GET"]),
    Rule("/api/movies", endpoint="movies", methods=["GET"]),
    Rule("/api/register", endpoint="register", methods=["POST"]),
    Rule("/api/login", endpoint="login", methods=["POST"]),
    Rule("/api/logout", endpoint="logout", methods=["POST"]),
    Rule("/api/preferences", endpoint="preferences", methods=["POST"]),
    Rule("/api/ratings/<int:movie_id>", endpoint="rate", methods=["PUT"]),
    Rule("/api/ratings/<int:movie_id>", endpoint="unrate", methods=["DELETE"]),
])


class AppRequest(Request):
    max_content_length = 32768


def reply(payload, status=200):
    return Response(json.dumps(payload, allow_nan=False), status=status, mimetype="application/json")


def load_release(registry):
    try:
        version = (registry / "active").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9a-f]{12}", version):
            raise ValueError("Invalid release identifier.")
        release = registry / version
        model = json.loads((release / "model.json").read_text(encoding="utf-8"))
        if model["version"] != version or model["schema"] != 1 or tuple(model["features"]) != FEATURES:
            raise ValueError("Incompatible model schema.")
        catalog = Catalog.read(release / "movies.dat")
        with np.load(release / "snapshot.npz", allow_pickle=False) as data:
            snapshot = dict(data)
        return Recommender(catalog, snapshot, model)
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError("Cannot load the active MovieLens release. Run python -m watchlist.train.") from error


class Watchlist:
    def __init__(self, recommender, store, secure_cookie=False):
        self.recommender = recommender
        self.catalog = recommender.catalog
        self.store = store
        self.secure_cookie = secure_cookie
        self.static = {}
        for endpoint, name, mime in (
            ("home", "index.html", "text/html"), ("style", "style.css", "text/css"),
            ("script", "app.js", "text/javascript"),
        ):
            self.static[endpoint] = ((STATIC / name).read_bytes(), mime)

    @AppRequest.application
    def __call__(self, request):
        start = time.perf_counter()
        endpoint = "unmatched"
        try:
            endpoint, args = ROUTES.bind_to_environ(request.environ).match()
            response = self.dispatch(endpoint, request, **args)
        except HTTPException as error:
            response = reply({"error": error.description}, error.code)
            if error.code == 405:
                response.headers["Allow"] = ", ".join(error.valid_methods)
        except ValueError as error:
            response = reply({"error": str(error)}, 400)
        except Exception:
            LOG.exception("Request failed route=%s", endpoint)
            response = reply({"error": "The request could not be completed."}, 500)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        LOG.info("route=%s status=%s latency_ms=%.1f", endpoint, response.status_code,
                 1000 * (time.perf_counter() - start))
        return response

    def dispatch(self, endpoint, request, **args):
        if endpoint in self.static:
            body, mime = self.static[endpoint]
            return Response(body, mimetype=mime)
        if endpoint == "health":
            with self.store.connect() as db:
                db.execute("SELECT id FROM account LIMIT 1")
            return reply({"status": "ok", "model_version": self.recommender.version})
        if endpoint in {"register", "login"}:
            return self.authenticate(endpoint, request)

        token = request.cookies.get(COOKIE)
        user = self.store.user(token)
        if endpoint == "dashboard":
            return reply(self.dashboard(user))
        if endpoint == "movies":
            return reply(self.browse(request, user))
        if not user:
            raise Unauthorized(description="Sign in to update your watchlist.")

        data = self.body(request)
        user_id = user["id"]
        if endpoint == "logout":
            self.store.logout(token)
            response = reply({"ok": True})
            response.delete_cookie(COOKIE, httponly=True, secure=self.secure_cookie, samesite="Lax")
            return response
        if endpoint == "preferences":
            genres = data.get("genres")
            discovery = data.get("discovery")
            if (not isinstance(genres, list) or len(genres) > len(self.catalog.genres)
                    or any(not isinstance(g, str) or g not in self.catalog.genres for g in genres)
                    or type(discovery) is not bool):
                raise ValueError("Choose genres from the list and a valid discovery setting.")
            self.store.profile(user_id, sorted(set(genres)), discovery)
        else:
            movie_id = args["movie_id"]
            if movie_id not in self.catalog.index:
                raise ValueError("That movie is unavailable.")
            if endpoint == "rate":
                stars = data.get("stars")
                if type(stars) is not int or not 1 <= stars <= 5:
                    raise ValueError("Choose a rating from one to five stars.")
                self.store.rate(user_id, movie_id, stars)
            else:
                self.store.unrate(user_id, movie_id)
        return reply({"ok": True})

    def body(self, request):
        if not request.is_json:
            raise BadRequest(description="Send a JSON request.")
        payload = request.get_json()
        if not isinstance(payload, dict):
            raise BadRequest(description="Expected a JSON object.")
        return payload

    def authenticate(self, endpoint, request):
        data = self.body(request)
        username, password = data.get("username"), data.get("password")
        if (not isinstance(username, str) or not USERNAME.fullmatch(username)
                or not isinstance(password, str) or not 8 <= len(password) <= 128):
            raise ValueError("Use a 3–30 character username and a password of 8–128 characters.")
        if endpoint == "register":
            token = self.store.register(username, password)
        else:
            token = self.store.login(username, password)
            if not token:
                raise Unauthorized(description="Username or password is incorrect.")
        response = reply({"ok": True}, 201 if endpoint == "register" else 200)
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=self.secure_cookie, samesite="Lax")
        return response

    def movie(self, index, own_ratings):
        movie = self.catalog.movies[index]
        return {"id": movie.id, "title": movie.title, "year": movie.year, "genres": movie.genres,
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
        picks, path = self.recommender.rank(watched, genres, now, discovery_key)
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

    def browse(self, request, user):
        query = request.args.get("q", "").strip().casefold()[:120]
        genre = request.args.get("genre", "")
        if genre and genre not in self.catalog.genres:
            raise ValueError("Unknown genre.")
        page = max(1, request.args.get("page", 1, type=int))
        own_ratings = {r["movie_id"]: r["stars"] for r in self.store.ratings(user["id"])} if user else {}
        matches = [i for i in self.recommender.popularity
                   if query in self.catalog.movies[i].title.casefold()
                   and (not genre or genre in self.catalog.movies[i].genres)]
        start = (page - 1) * 12
        return {"page": page, "total": len(matches),
                "movies": [self.movie(i, own_ratings) for i in matches[start:start + 12]]}


def create_app():
    registry = Path(os.environ.get("WATCHLIST_REGISTRY", ROOT / "runtime" / "registry"))
    database = Path(os.environ.get("WATCHLIST_DB", ROOT / "runtime" / "watchlist.sqlite3"))
    return Watchlist(load_release(registry), Store(database),
                     secure_cookie=os.environ.get("WATCHLIST_SECURE_COOKIE") == "1")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run_simple("127.0.0.1", args.port, create_app(), threaded=True)


if __name__ == "__main__":
    main()
