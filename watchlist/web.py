"""Optional JSON API and the local Streamlit launcher."""
import json
import logging
import os
import subprocess
import sys
import time

from werkzeug.exceptions import BadRequest, HTTPException, Unauthorized
from werkzeug.routing import Map, Rule
from werkzeug.wrappers import Request, Response

from .application import ROOT, WatchlistService, database_path, registry_path
from .registry import load_release
from .storage import SESSION_SECONDS, Store

COOKIE = "watchlist_session"
LOG = logging.getLogger("watchlist")
ROUTES = Map([
    Rule("/", endpoint="home", methods=["GET"]),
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


class Watchlist:
    def __init__(self, recommender, store, secure_cookie=False):
        self.service = WatchlistService(recommender, store)
        self.store = store
        self.secure_cookie = secure_cookie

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
        if endpoint == "home":
            return reply({"name": "Watchlist", "dashboard": "/api/dashboard"})
        if endpoint == "health":
            with self.store.connect() as db:
                db.execute("SELECT id FROM account LIMIT 1")
            return reply({"status": "ok", "model_version": self.service.recommender.version})
        if endpoint in {"register", "login"}:
            return self.authenticate(endpoint, request)

        token = request.cookies.get(COOKIE)
        user = self.store.user(token)
        if endpoint == "dashboard":
            return reply(self.service.dashboard(user))
        if endpoint == "movies":
            return reply(self.service.browse(user, request.args.get("q", ""), request.args.get("genre", ""),
                                             request.args.get("page", 1, type=int)))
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
            self.service.save_preferences(user_id, data.get("genres"), data.get("discovery"))
        elif endpoint == "rate":
            self.service.save_rating(user_id, args["movie_id"], data.get("stars"))
        else:
            self.service.remove_rating(user_id, args["movie_id"])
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
        token = self.service.authenticate(username, password, register=endpoint == "register")
        if not token:
            raise Unauthorized(description="Username or password is incorrect.")
        response = reply({"ok": True}, 201 if endpoint == "register" else 200)
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=self.secure_cookie, samesite="Lax")
        return response

def create_app():
    return Watchlist(load_release(registry_path()), Store(database_path()),
                     secure_cookie=os.environ.get("WATCHLIST_SECURE_COOKIE") == "1")


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Run Watchlist with Streamlit.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    return subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_app.py"),
        "--server.address", "127.0.0.1", "--server.port", str(args.port),
    ], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
