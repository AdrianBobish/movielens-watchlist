# Watchlist

Watchlist is a course prototype for finding films in MovieLens 1M. Sign in to save favourite genres and ratings. The app starts with popular or genre-based picks, then uses a logistic regression scorer to rank unseen titles retrieved from a cluster of viewers with similar rating profiles.

## Run locally

Requires Python 3.9–3.12. Download and extract [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) so the three `.dat` files are under `data/ml-1m/`. You can also pass an existing extracted folder to the training command.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m watchlist.train --data data/ml-1m
python -m watchlist.web
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Use `--port` to change the local port. Create an account, choose genres or skip onboarding, search the catalogue, and save a rating on a 1–5 scale. Edit or remove ratings under **Your ratings**. Rated films are treated as watched and removed from subsequent picks. **Preferences** also offers an optional discovery pick. The demo uses a deterministic exploration rule on roughly one fifth of eligible requests, with a seed stable for each account, rating count and UTC day.

## Model and evaluation

- `watchlist/train.py` builds a temporal reference window, fits on the next window, and replays the final window. Reference-window ratings produce movie statistics and 16 genre-affinity clusters. Six features enter an L2-regularised logistic regression; a rating of at least four stars is the positive label.
- The app scores up to 200 cluster candidates for active users. Recent ratings receive more weight (180-day half-life). Onboarding genre preferences also have a small influence that decays as history grows.
- Training creates a versioned release under `runtime/registry/` with model, catalogue, cluster snapshot and evaluation metrics. `models/` contains the fitted coefficients and aggregate measurements from the documented run. Rebuild the local catalogue and snapshot from a dataset copy to serve the application.
- The documented run achieved 69.37% pair classification accuracy. Held-out top-three NDCG was 0.2601 for the app and 0.3161 for popularity. Ranking is evaluated on later observed positive ratings and is affected by missing exposure data and restricted retrieval.
- MovieLens demographics are used only by the offline aggregate audit. The app does not collect them.

## Deployment and maintenance

For a local container deployment, train first using the commands above, then run the following from the repository root.

```sh
docker build -t watchlist .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/runtime:/app/runtime" watchlist
```

Use a writable persistent directory for SQLite. `WATCHLIST_DB` and `WATCHLIST_REGISTRY` override the paths. For an HTTPS deployment, set `WATCHLIST_SECURE_COOKIE=1` and use a TLS reverse proxy in front of the WSGI server. The sample container uses a single worker with four threads. Keep one persistent local SQLite volume for this setup.

Check `/health` for SQLite access and the active model version. Application logs report route, status and latency. Training creates a complete release before swapping the `active` pointer. Compare the new report with the current metrics and pick a version before restarting the server. For rollback, put the previous version ID back in `runtime/registry/active` and restart. Back up the database with SQLite’s backup API, or copy it while the server is stopped. User ratings update personal profiles immediately and stay separate from offline training.

```sh
python -m unittest discover -s tests -v
node --check watchlist/static/app.js
```

CI runs the same checks on GitHub using a small synthetic fixture. Upload the contents of this directory to the GitHub repository you create. The ignore rules exclude the dataset, the local registry and the profile database.

## Data attribution

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872). See GroupLens’s [dataset page](https://grouplens.org/datasets/movielens/1m/) and the README in the original archive for the research-use terms. Download the data from GroupLens separately.
