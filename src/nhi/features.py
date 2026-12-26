"""Predictor layers on the 70 m grid for the night-time downscaling model.

Every function returns numpy arrays with the fine grid's shape (see
`nhi.data.grids`). Static layers come from 10-30 m products aggregated to 70 m.
"""

from __future__ import annotations

import numpy as np

from .data import AOI_BBOX, FINE_RES, _stac_client
from .downscale import block_mean

WORLDCOVER_CLASSES = {
    "tree": 10, "shrub": 20, "grass": 30, "crop": 40,
    "built": 50, "bare": 60, "water": 80, "wetland": 90,
}
LANDSAT_ST_SCALE, LANDSAT_ST_OFFSET = 0.00341802, 149.0   # Collection 2 ST_B10 -> K
# QA_PIXEL bits: 1 dilated cloud, 3 cloud, 4 cloud shadow
LANDSAT_QA_BAD = (1 << 1) | (1 << 3) | (1 << 4)


def _sub_geobox(fine, resolution: float):
    """A finer GeoBox that nests inside `fine` (resolution must divide 70 m)."""
    from odc.geo.geobox import GeoBox

    return GeoBox.from_bbox(fine.boundingbox, resolution=resolution)


def worldcover_fractions(fine, bbox=AOI_BBOX) -> dict:
    """Share of each ESA WorldCover 2021 class inside every 70 m pixel."""
    import odc.stac

    gb10 = _sub_geobox(fine, 10.0)
    items = [it for it in _stac_client().search(collections=["esa-worldcover"], bbox=bbox).items()
             if "2021" in it.id]
    ds = odc.stac.load(items, bands=["map"], geobox=gb10, resampling="nearest")
    classes = ds["map"].max("time").values
    factor = int(FINE_RES // 10)
    return {name: block_mean((classes == code).astype("float32"), factor)
            for name, code in WORLDCOVER_CLASSES.items()}


def distance_to_sea(water_frac: np.ndarray, resolution: float = FINE_RES) -> np.ndarray:
    """Distance (m) from each pixel to the sea.

    The sea is the largest connected water body (Marmara Sea, Bosphorus and
    Golden Horn); lakes and reservoirs are ignored.
    """
    from scipy import ndimage

    water = water_frac > 0.5
    labels, n = ndimage.label(water)
    if n == 0:
        return np.full(water.shape, np.nan, dtype="float32")
    sizes = ndimage.sum(water, labels, index=range(1, n + 1))
    sea = labels == (int(np.argmax(sizes)) + 1)
    return (ndimage.distance_transform_edt(~sea) * resolution).astype("float32")


def elevation(fine, bbox=AOI_BBOX) -> np.ndarray:
    """Copernicus DEM GLO-30 elevation (m), averaged onto the 70 m grid."""
    import odc.stac

    items = list(_stac_client().search(collections=["cop-dem-glo-30"], bbox=bbox).items())
    ds = odc.stac.load(items, bands=["data"], geobox=fine, resampling="average")
    return ds["data"].max("time").values.astype("float32")


def sentinel2_indices(year: int, fine, bbox=AOI_BBOX, months=("06-01", "08-31"),
                      max_cloud: float = 20.0) -> dict:
    """Median summer NDVI and NDBI from Sentinel-2 L2A (cloud-masked with SCL)."""
    import odc.stac
    import pandas as pd

    from .data import S2_CLEAR_SCL, xr_offsets

    items = _stac_client().search(
        collections=["sentinel-2-l2a"], bbox=bbox,
        datetime=f"{year}-{months[0]}/{year}-{months[1]}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).item_collection()
    ds = odc.stac.load(items, bands=["B04", "B08", "B11", "SCL"], geobox=fine,
                       groupby="solar_day", resampling={"*": "average", "SCL": "mode"})
    offset = {pd.Timestamp(it.datetime).tz_convert(None).normalize():
              1000.0 if float(it.properties.get("s2:processing_baseline", "0")) >= 4 else 0.0
              for it in items}
    off = xr_offsets(ds.time.values, offset)
    red, nir, swir = [(ds[b].astype("float32") - off) / 10000 for b in ("B04", "B08", "B11")]
    ok = ds["SCL"].isin(list(S2_CLEAR_SCL)) & (red > 0) & (nir > 0) & (swir > 0)
    ndvi = ((nir - red) / (nir + red)).where(ok).median("time")
    ndbi = ((swir - nir) / (swir + nir)).where(ok).median("time")
    return {"ndvi": ndvi.values.astype("float32"), "ndbi": ndbi.values.astype("float32")}


GHSL_HEIGHT_URL = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/"
    "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/"
    "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_{tile}.zip"
)
GHSL_TILE = "R5_C21"   # 1000 km Mollweide tile that covers Istanbul


def ghsl_building_height(fine, folder="data/ghsl", tile: str = GHSL_TILE) -> np.ndarray:
    """Average building height (m) from GHS-BUILT-H 2018 (100 m), on the 70 m grid.

    The tile is downloaded once into `folder`. Pixels without buildings are 0.
    """
    import urllib.request
    import zipfile
    from pathlib import Path

    import rioxarray
    from rasterio.enums import Resampling

    from .data import with_retry

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    zpath = folder / f"ghsl_height_{tile}.zip"

    def fetch():
        urllib.request.urlretrieve(GHSL_HEIGHT_URL.format(tile=tile), zpath)
        if not zipfile.is_zipfile(zpath):       # the server sometimes answers with an error page
            raise OSError("the GHSL server did not send a zip file")

    if not (zpath.exists() and zipfile.is_zipfile(zpath)):
        try:
            with_retry(fetch, tries=2, wait_s=5)
        except OSError as err:                  # server down: use the copy of this layer kept in the repository
            saved = np.load(Path(__file__).resolve().parents[2] / "data" / "inputs" / "building_height_70m.npz")
            if saved["bldg_height"].shape != tuple(fine.shape.yx):
                raise
            print(f"GHSL download failed ({err}); using data/inputs/building_height_70m.npz")
            return saved["bldg_height"]
    tifs = list(folder.glob(f"*{tile}.tif"))
    if not tifs:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(folder)
        tifs = list(folder.glob(f"*{tile}.tif"))
    da = rioxarray.open_rasterio(tifs[0], masked=True).squeeze("band", drop=True)
    out = da.astype("float32").rio.reproject(
        fine.crs.to_wkt(), shape=fine.shape.yx, transform=fine.transform,
        resampling=Resampling.bilinear,
    )
    return np.nan_to_num(out.values, nan=0.0).astype("float32")


def landsat_day_lst(year: int, fine, bbox=AOI_BBOX, months=("06-01", "08-31"),
                    max_cloud: float = 30.0) -> np.ndarray:
    """Median summer daytime LST (degrees C) from Landsat 8/9, a heat-storage proxy."""
    import odc.stac

    items = [it for it in _stac_client().search(
        collections=["landsat-c2-l2"], bbox=bbox,
        datetime=f"{year}-{months[0]}/{year}-{months[1]}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).items() if it.properties.get("platform") in ("landsat-8", "landsat-9")]
    ds = odc.stac.load(items, bands=["lwir11", "qa_pixel"], geobox=fine, groupby="solar_day",
                       resampling={"lwir11": "average", "qa_pixel": "nearest"})
    dn = ds["lwir11"].astype("float32")
    bad = (ds["qa_pixel"].astype("uint16") & LANDSAT_QA_BAD) != 0
    lst = (dn * LANDSAT_ST_SCALE + LANDSAT_ST_OFFSET - 273.15).where((dn > 0) & ~bad)
    return lst.median("time").values.astype("float32")
