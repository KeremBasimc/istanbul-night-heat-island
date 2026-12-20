"""Build the project's inputs: static layers, and the paired MODIS-ECOSTRESS nights."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import data, features as fe, model as M


def clear_nights(folder: Path, min_clear: float = 0.7) -> pd.DataFrame:
    """ECOSTRESS nights with at least `min_clear` cloud-free land (the table is cached in `folder`)."""
    path = Path(folder) / "ecostress_nights.csv"
    if path.exists():
        nights = pd.read_csv(path, parse_dates=["local"])
    else:
        g = data.search_ecostress("2018-07-01", "2025-09-30")
        g = data.add_clear_fraction(g[g.is_night], Path(folder) / "ecostress")
        nights = data.best_granule_per_night(g)
        nights.to_csv(path, index=False)
    return nights[nights.clear_frac >= min_clear].reset_index(drop=True)


def static_inputs(folder: Path, years=range(2018, 2026)) -> SimpleNamespace:
    """Grids, land mask and the 70 m predictor layers of every year (cached in `folder`)."""
    folder = Path(folder)
    coarse, fine = data.grids()
    wc = fe.worldcover_fractions(fine)
    sea_km, elev, land = fe.distance_to_sea(wc["water"]) / 1000, fe.elevation(fine), wc["water"] < 0.5
    bldg_h = fe.ghsl_building_height(fine, folder=folder / "ghsl")
    static = {}
    for year in years:
        path = folder / f"static_{year}.npz"
        if not path.exists():
            s2 = fe.sentinel2_indices(year, fine)
            np.savez_compressed(path, ndvi=s2["ndvi"], ndbi=s2["ndbi"], sea_dist_km=sea_km, elev=elev,
                                landsat_day=fe.landsat_day_lst(year, fine),
                                **{k: wc[k] for k in ("tree", "grass", "shrub", "crop", "built", "bare")})
        static[year] = dict(np.load(path)) | {"bldg_height": bldg_h}
    if 2018 in static and 2019 in static:      # one Landsat only in 2018: fill its few gaps from 2019
        day = static[2018]["landsat_day"]
        static[2018]["landsat_day"] = np.where(np.isfinite(day), day, static[2019]["landsat_day"])
    return SimpleNamespace(coarse=coarse, fine=fine, wc=wc, sea_km=sea_km, elev=elev, land=land, bldg_h=bldg_h,
                           STATIC=static, STATIC_DEV={y: M.static_with_deviations(s) for y, s in static.items()})


def paired_nights(folder: Path, clear: pd.DataFrame, inputs: SimpleNamespace):
    """Pair every clear ECOSTRESS night with its closest MODIS pass; returns (nights, dropped table)."""
    folder, land, nights, gone = Path(folder), inputs.land, [], []
    for r in clear.itertuples():
        paths = data.ecostress_paths(r.url_LST, r.url_cloud, r.url_water, folder / "ecostress")
        eco = np.where(land, data.ecostress_on_grid(*paths, inputs.fine).values, np.nan)
        when = pd.Timestamp(r.local)
        passes = data.load_modis_night_passes(pd.Timestamp(r.night_date).date(), inputs.coarse,
                                              hdf_folder=folder / "modis_hdf")
        pick = data.closest_modis_pass(passes, when)
        if pick is None:
            gone.append({"night_date": str(r.night_date), "why": "no MODIS pass with at least 20 % valid pixels"})
            continue
        platform, mp, gap = pick
        modis = mp["lst"].values.astype("float32")
        layers = M.night_layers(inputs.STATIC_DEV[pd.Timestamp(r.night_date).year], modis, when, gap)
        nights.append({"key": str(r.night_date), "layers": layers, "y": M.anomaly_target(eco), "eco": eco,
                       "modis_coarse": modis, "land": land, "platform": platform, "gap_h": gap, "local": r.local})
    nights, bad = M.screen_nights(nights, max_median_diff=5.0, min_r=0.0)
    gone += [{"night_date": d.night_date, "why": f"sensors disagree (median {d.median_eco_minus_modis}, r {d.r_980m})"}
             for d in bad.itertuples()]
    return nights, pd.DataFrame(gone)
