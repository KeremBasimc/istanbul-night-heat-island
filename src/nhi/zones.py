"""Zone statistics for the final analyses: neighbourhoods, hottest-area hit rates, park rings.

The "hottest area" score asks the question a planner asks: if only a share `q` of the
city can get help (cooling centres, home visits), how many of the places that were
really the hottest does a map pick?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .downscale import block_mean


def rasterize_ids(gdf, fine) -> np.ndarray:
    """Row number of the polygon under each fine pixel centre; -1 outside all polygons."""
    from rasterio.features import rasterize

    shapes = ((g, i) for i, g in enumerate(gdf.to_crs(str(fine.crs)).geometry))
    return rasterize(shapes, out_shape=tuple(fine.shape.yx), transform=fine.transform,
                     fill=-1, dtype="int32")


def zone_means(arr: np.ndarray, ids: np.ndarray, n_zones: int, min_frac: float = 0.5,
               min_pixels: int = 10, denom: np.ndarray | None = None) -> np.ndarray:
    """Mean of the finite pixels per zone. NaN where fewer than `min_pixels` pixels or
    less than `min_frac` of the zone's pixels (those with `denom` true) are finite."""
    inside = ids >= 0 if denom is None else (ids >= 0) & denom
    size = np.bincount(ids[inside], minlength=n_zones)
    ok = inside & np.isfinite(arr)
    cnt = np.bincount(ids[ok], minlength=n_zones)
    tot = np.bincount(ids[ok], weights=arr[ok].astype("float64"), minlength=n_zones)
    good = (cnt >= min_pixels) & (cnt >= min_frac * np.maximum(size, 1))
    return np.where(good, tot / np.maximum(cnt, 1), np.nan)


def hottest_hit(pred: np.ndarray, ref: np.ndarray, q: float = 0.10, seed: int = 0) -> dict:
    """Share of the hottest `q` units in `ref` that are also among the hottest `q` in `pred`.

    Both maps pick the same number of units, so hit rate = precision = recall; a random
    map scores `q`. Ties in `pred` (repeated 980 m values) are broken at random.
    `picked_excess` is how much hotter (reference, degrees C) the picked units are than
    the mean of all units; `best_excess` is the value a perfect map would reach.
    """
    p, r = np.ravel(pred), np.ravel(ref)
    ok = np.isfinite(p) & np.isfinite(r)
    p, r = p[ok].astype("float64"), r[ok].astype("float64")
    k = int(round(q * p.size))
    if k < 3:
        return {"units": p.size, "hit": np.nan, "picked_excess": np.nan, "best_excess": np.nan}
    rng = np.random.default_rng(seed)
    top_p = np.lexsort((rng.random(p.size), p))[-k:]
    top_r = np.lexsort((rng.random(p.size), r))[-k:]
    return {"units": p.size, "hit": np.intersect1d(top_p, top_r).size / k,
            "picked_excess": float(r[top_p].mean() - r.mean()),
            "best_excess": float(r[top_r].mean() - r.mean())}


def rank_corr(pred: np.ndarray, ref: np.ndarray) -> float:
    """Spearman rank correlation over units finite in both."""
    ok = np.isfinite(pred) & np.isfinite(ref)
    if ok.sum() < 10:
        return np.nan
    return float(pd.Series(pred[ok]).corr(pd.Series(ref[ok]), method="spearman"))


def to_units(arr: np.ndarray, unit: str, ids: np.ndarray, n_zones: int, land: np.ndarray) -> np.ndarray:
    """A 70 m map as pixels, 490 m cells (at least half observed) or neighbourhood means."""
    if unit == "70 m pixel":
        return arr.ravel()
    if unit == "490 m cell":
        share = block_mean(np.isfinite(arr).astype("float32"), 7)
        return np.where(share >= 0.5, block_mean(arr, 7), np.nan).ravel()
    return zone_means(arr, ids, n_zones, denom=land)


UNITS = ("70 m pixel", "490 m cell", "neighbourhood")


def paired_bootstrap(diff, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean of paired per-night differences with a 95 % bootstrap interval over nights."""
    d = np.asarray(diff, dtype="float64")
    d = d[np.isfinite(d)]
    b = np.random.default_rng(seed).choice(d, (n_boot, d.size)).mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.percentile(b, 2.5)),
            "hi": float(np.percentile(b, 97.5)), "n": int(d.size),
            "positive": int((d > 0).sum())}


def edge_ratio(a: np.ndarray, factor: int = 14) -> float:
    """Mean jump across 980 m block edges over the mean jump between neighbours inside blocks (1 = no block pattern)."""
    dx, dy = np.abs(np.diff(a, axis=1)), np.abs(np.diff(a, axis=0))
    ex = np.arange(dx.shape[1]) % factor == factor - 1
    ey = np.arange(dy.shape[0]) % factor == factor - 1
    edge = np.concatenate([dx[:, ex].ravel(), dy[ey].ravel()])
    inner = np.concatenate([dx[:, ~ex].ravel(), dy[~ey].ravel()])
    return float(np.nanmean(edge) / np.nanmean(inner))
