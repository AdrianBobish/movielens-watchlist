"""Load an immutable model, embedding, and cluster snapshot from the registry."""
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from .recommender import Catalog, FEATURES, Recommender

LOG = logging.getLogger("watchlist")


def load_release(registry, version=None):
    try:
        if version is None:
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
        model_size = len(FEATURES)
        parameters = model["parameters"]
        arrays = [np.asarray(parameters[name]) for name in ("mean", "scale", "coefficients")]
        n, g = catalog.vectors.shape
        k = len(snapshot["centers"])
        expected = {"centers": (k, g), "counts": (n,), "means": (n,),
                    "cluster_means": (k, n), "popularity": (n,), "cluster_order": (k, n)}
        if (not n or not k or any(snapshot[key].shape != shape or not np.isfinite(snapshot[key]).all()
                                  for key, shape in expected.items())
                or any(a.shape != (model_size,) or not np.isfinite(a).all() for a in arrays)
                or np.any(arrays[1] <= 0) or not np.isfinite(parameters["intercept"])):
            raise ValueError("Invalid snapshot dimensions or model parameters.")
        for order in [snapshot["popularity"], *snapshot["cluster_order"]]:
            if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n)):
                raise ValueError("Invalid catalogue order in snapshot.")
        if "embeddings" in snapshot and not np.array_equal(snapshot["embeddings"], catalog.vectors):
            raise ValueError("Movie embeddings do not match the catalogue.")
        return Recommender(catalog, snapshot, model)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("Cannot load the active MovieLens release. Run python -m watchlist.train.") from error



class Registry:
    def __init__(self, path):
        self.path = path
        self.cached = None
        self.rejected = None
        self.lock = Lock()

    def current(self):
        with self.lock:
            version = None
            try:
                version = (self.path / "active").read_text(encoding="utf-8").strip()
                if self.cached and version in (self.cached.version, self.rejected):
                    LOG.debug("model_cache_hit=%s version=%s", version == self.cached.version,
                              self.cached.version)
                    return self.cached
                self.cached = load_release(self.path, version)
            except (OSError, RuntimeError) as error:
                if self.cached is None:
                    raise RuntimeError("Run python -m watchlist.train to prepare MovieLens.") from error
                LOG.warning("Using last readable model version %s: %s", self.cached.version, error)
                self.rejected = version
            else:
                self.rejected = None
                LOG.info("model_cache_hit=false version=%s", self.cached.version)
            return self.cached


def activate(path, version):
    load_release(path, version)
    with TemporaryDirectory(dir=path) as temp:
        pointer = Path(temp) / "active"
        pointer.write_text(version + "\n", encoding="utf-8")
        pointer.replace(path / "active")


def main():
    from argparse import ArgumentParser

    from .application import registry_path

    parser = ArgumentParser(description="Activate a complete Watchlist release.")
    parser.add_argument("version")
    args = parser.parse_args()
    activate(registry_path(), args.version)
    print(f"Active model: {args.version}")


if __name__ == "__main__":
    main()
