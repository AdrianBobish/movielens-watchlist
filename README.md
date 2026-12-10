# Watchlist

Watchlist is a Streamlit app for finding films in MovieLens 1M. Browse the catalogue as a guest, or sign in to save favourite genres and film ratings. The app starts with popular or genre-based picks. Once you rate a film, it retrieves candidates from a cluster of similar viewers and ranks unseen titles with logistic regression.

## Run locally

Use Python 3.11 or 3.12. Download and extract [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) under `data/ml-1m/`, or pass the path to an existing extracted folder. Training is only needed when the local registry has no active release or you want to rebuild it.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m watchlist.train --data data/ml-1m
python -m watchlist.web
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Use `--port` to change the local port. Search by title, genre, or both. Sign in to rate films from one to five stars. Open the menu under your username to set preferences, revisit or edit films in **Your ratings**, or sign out. New accounts can skip preferences and start from popular picks. Your sign-in lasts for the Streamlit session. Saved ratings and preferences are available the next time you sign in.

## Architecture and evaluation

The four layers are the Streamlit presentation, shared application services, offline training and online ranking, and SQLite plus the model registry. The optional JSON API uses the same service as Streamlit.

The temporal reference window builds movie genre vectors, item statistics, and 16 user clusters. The middle window fits L2-regularised logistic regression. A rating of at least four stars is positive. The final window is held out for evaluation. At serving time the app ranks up to 200 unseen cluster candidates from the latest profile. Rating weights have a 180-day half-life, and favourite genres contribute less as the profile accumulates ratings.

Discovery is opt-in. The app occasionally reserves the third slot for a film outside the cluster shortlist. It gives films with an extra genre priority when available and uses an epsilon-greedy rule to sample films or rank them by model score and observed ratings from prior discovery picks.

The documented run achieved 69.37% classification accuracy. Held-out NDCG@3 was 0.2601 for Watchlist and 0.3161 for popularity. The replay uses later observed positive ratings and has no exposure logs. It evaluates default ranking with discovery disabled. MovieLens demographics are used only for the offline aggregate evaluation.

## Deployment and maintenance

To run the Streamlit app in Docker, train first and run the following from the repository root.

```sh
docker build -t watchlist .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/runtime:/app/runtime" watchlist
```

Use a writable persistent directory for SQLite and the model registry. `WATCHLIST_DB` and `WATCHLIST_REGISTRY` override their paths. Use a TLS reverse proxy with WebSocket support for a remote deployment. Check `/_stcore/health` for liveness. Watchlist logs the model version, recommendation path, cluster, genre diversity, and rank latency. Set `WATCHLIST_LOG_LEVEL=DEBUG` to include registry cache hits.

A MovieLens-only run promotes the release after checking that accuracy beats the majority class, rank p95 is at most 50 ms, and the historical F/M hit-rate gap is at most 10 percentage points with at least 20 users per cohort. These are engineering thresholds for this project. A passing release is written in full before the active pointer is swapped. Streamlit reloads the snapshot on the next request and retains its previous snapshot if the replacement cannot be loaded. A ranking output guard falls back to unseen popular movies if the ranker fails or the result is invalid.

Run the training command as an offline job. When enough current ratings are available, supply `--feedback-db runtime/watchlist.sqlite3` to train and stage a feedback candidate using chronological local windows. Review the later local classification result and the historical compatibility replay before activating that candidate. `--stage-only` stages a MovieLens-only release. To activate an approved release or roll back, run `python -m watchlist.registry VERSION`. Back up SQLite using its backup API or while the server is stopped.

## Development

```sh
python -m unittest discover -s tests -v
```

CI runs against synthetic fixtures. The versioned runtime, dataset, and profile database are excluded from Git. The repository includes the trained model coefficients and the aggregate evaluation.

## Data attribution

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872). See GroupLens’s [dataset page](https://grouplens.org/datasets/movielens/1m/) for the research-use terms.

