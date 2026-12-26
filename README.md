# Istanbul Nighttime Heat Island at Block Scale

Daily 1 km MODIS nighttime land surface temperature (LST) is downscaled to 70 m for Istanbul. The model is trained on sparse ECOSTRESS night observations, which also serve as the independent reference.

Term project for **EHB 466E Remote Sensing**, Istanbul Technical University, Fall 2026.

## Why

Heat waves in Istanbul were linked to 4,281 excess deaths in 2004–2017 (Çulpan et al., 2022), and warm nights shorten sleep (Minor et al., 2022). The health risk depends on where the city stays hot at night. Existing Istanbul heat maps are either daytime (Landsat) or coarse at night (MODIS, 1 km). Satellites with block-scale thermal detail (ECOSTRESS, ASTER) see the city at night only now and then.

## Research questions

1. Can daily 1 km MODIS night LST be downscaled to 70 m with a model trained on sparse ECOSTRESS nights, and do night-specific predictors beat the NDVI-based standard method (TsHARP)?
2. Which surface properties explain night LST at block scale (built density, imperviousness, tree vs. grass cover, distance to the sea)?
3. Which neighbourhoods stayed hottest at night during the 2018–2025 heat waves, and how much do night and day hotspots overlap?

## Team and task distribution

| Member | Responsibility |
|---|---|
| Kerem Basım | All parts of the project |
| Murad Ahmadli | All parts of the project |

Both members work on all parts: data pipeline, predictor layers, benchmark, model, validation, figures and the paper. Each member commits under their own GitHub account.

## Data

All inputs are open and accessed from code. Licences and access dates are recorded in [DATA_MANIFEST.md](DATA_MANIFEST.md).

| Role | Dataset | Resolution |
|---|---|---|
| Coarse input | MODIS MOD11A1 / MYD11A1 night LST | 1 km, daily |
| Fine target and reference | ECOSTRESS ECO_L2T_LSTE v002 | 70 m, irregular |
| Predictors | Sentinel-2, ESA WorldCover, GHSL building height, Copernicus DEM, Landsat daytime LST | 10–100 m |
| Independent check | ASTER AST_08 v004 night surface temperature | 90 m, irregular |
| Analysis | OpenStreetMap neighbourhoods and parks, GHS-POP, ERA5 daily maximum, NOAA ISD-Lite stations | – |

## Method

- **ECOSTRESS quality:** only best-quality pixels (QC bits 0-1 = 00) are used; the others include warm scan stripes.
- **Pairing:** each cloud-free ECOSTRESS night is matched with the closest MODIS night overpass (Terra about 23:00, Aqua about 02:00–04:00 local time). Days missing from Planetary Computer are read from NASA's HDF files.
- **Cloud screen:** nights where the two sensors disagree grossly at 980 m (median difference above 5 K or negative correlation) are dropped for every method.
- **Proposed two-step fusion:**
  1. *Block correction (980 m):* a random forest learns where the MODIS night pattern differs from the ECOSTRESS block means (MODIS neighbourhood pattern, coast, elevation, time gap) and corrects the MODIS block values.
  2. *70 m anomaly:* a second random forest predicts each 70 m pixel's deviation from its block mean from vegetation, built-up, building height, elevation, distance to the sea and daytime heat storage; the re-centred anomaly is added to the corrected block value.
  3. *Smoothing:* the corrected block values are spread with mass-preserving (pycnophylactic) smoothing (Tobler, 1979), and a 2-pixel blur removes the faint block edges that remain.
- **Final method (fusion + past nights):** the fusion is averaged, half and half, with the typical (median) pattern of earlier ECOSTRESS nights of the same season. The weight was fixed, not tuned.
- **Benchmarks:** plain upsampling of MODIS, fixed spatial filters of MODIS (bilinear, 3×3 and 5×5 mean, Gaussian), TsHARP (Agam et al., 2007) and a Sentinel-2-only random forest.
- **Validation:** 6-fold leave-nights-out against held-out ECOSTRESS nights, with the same folds for every method. Bias-removed RMSE, RMSE, MAE, bias (°C) and r, a paired bootstrap over nights, an ablation of predictor groups and the within-block skill at 70, 140 and 490 m.

### Results against held-out ECOSTRESS nights (47 nights, 2019–2025)

| Method                            | Bias-removed RMSE (°C) | r     | Hottest 10 % of neighbourhoods found |
|-----------------------------------|------------------------|-------|--------------------------------------|
| TsHARP                            | 1.188                  | 0.600 | 28 %                                 |
| MODIS upsampled                   | 1.123                  | 0.624 | 28 %                                 |
| Past-night pattern only           | 1.039                  | 0.670 | 47 %                                 |
| Fusion                            | 1.006                  | 0.668 | 43 %                                 |
| MODIS + past nights               | 0.990                  | 0.688 | 40 %                                 |
| **Fusion + past nights (final)**  | **0.973**              | 0.698 | **47 %**                             |

![Comparison of the methods](figures/09_final_comparison.png)

The final method lowers the error by 13 % against MODIS and 18 % against TsHARP, and is better on 44 of 47 nights in both cases (95 % bootstrap intervals exclude zero). For finding the hottest neighbourhoods it is no better than the past-night pattern alone.

**Corrections since the interim version.** Four nights had been paired with the MODIS image of the wrong day, and ECOSTRESS quality flags were not used. Both are fixed, so the numbers differ from the interim slides.

**Method checks** (on the fusion without past nights):

- Most of the block correction comes from the neighbouring MODIS blocks: without them the error rises by 0.121 °C. Location adds 0.012 °C; leaving out any other group changes it by 0.004 °C or less, which is not significant.
- A plain 5×5 mean of MODIS gives 1.084 °C, so smoothing alone explains about a third of the fusion's gain.
- Trained on one half of the city and tested on the other half, the fusion still beats MODIS (1.002 against 1.073 °C, better on 40 of 47 nights).
- TsHARP is weak at night because vegetation explains little of the temperature then: median R² is 0.29 at night and 0.90 by day.

![Method checks](figures/10_method_checks.png)

The `03_*` figures are from the interim version and show the older numbers.

### Independent check with ASTER (11 nights, never used in training)

| Method               | Bias-removed RMSE (°C) | Hottest 10 % of neighbourhoods found |
|----------------------|------------------------|--------------------------------------|
| TsHARP               | 1.004                  | 46 %                                 |
| MODIS upsampled      | 0.983                  | 50 %                                 |
| Fusion               | 0.946                  | 60 %                                 |
| Fusion + past nights | 0.990                  | 57 %                                 |

With so few nights the differences in RMSE are not significant. The fusion finds significantly more of the hottest neighbourhoods than MODIS and TsHARP. Adding past nights did not help against ASTER.

**Would training on ASTER help?** A side experiment with rules fixed beforehand, leaving out one ASTER night at a time. The main model stays ECOSTRESS-only, so the table above remains an independent test.

| Training data for the fusion  | RMSE on 11 ASTER nights (°C) | RMSE on 47 ECOSTRESS nights (°C) |
|-------------------------------|------------------------------|----------------------------------|
| ECOSTRESS only (main model)   | 0.947                        | 1.007                            |
| ECOSTRESS + ASTER             | 0.889                        | 1.006                            |
| Same number of nights, mixed  | 0.889                        | not run                          |
| ASTER only (10 nights)        | 0.868                        | not run                          |

Adding ASTER lowers the error on unseen ASTER nights by 6 % (95 % interval 0.032–0.082 °C, 10 of 11 nights) but changes nothing on ECOSTRESS nights. The model probably learns what is specific to ASTER rather than a better map in general. Trained on ten ASTER nights alone, the method beats MODIS on all 11 nights (−12 %), so it also works with a second sensor.

## Findings (summers 2018–2025)

- **Nights covered:** MODIS saw at least 70 % of the land on 738 of 976 summer nights, ECOSTRESS on 26. The project has 729 night maps at 70 m, 84 of them in heat waves.
- **Day and night hot spots do not overlap.** None of the 70 hottest neighbourhoods at night (ECOSTRESS) is among the 70 hottest by day (Landsat); about 7 would be expected by chance. By day it is hottest inland (Esenyurt, Esenler, Gaziosmanpaşa), at night near the Marmara coast (Kadıköy, Bakırköy, Zeytinburnu). ASTER nights give the same result.
- **Heat-wave nights:** the hottest neighbourhoods are in Bakırköy (Ataköy, Yeşilköy, Yeşilyurt) and Kadıköy (Bostancı, Suadiye), 2.2–2.5 °C above the city mean. The same places are hottest on other summer nights.
- **Green areas:** forest is 10.0 °C cooler than built-up land by day and 1.9 °C cooler at night. City parks are 3.1 °C cooler than the streets around them by day, with no measurable difference at night (96 parks).
- **Sea:** built-up land within 500 m of the sea is 1.9 °C cooler than average by day and 0.3 °C warmer at night.

![Day and night hot spots](figures/05_day_vs_night_hot_spots.png)

![Heat-wave nights](figures/06_heatwave_nights.png)

These are surface temperatures, not air temperatures. Day and night hot spots, green areas and the sea use observed temperatures only, not the model's maps.

## Repository structure

```
notebooks/   Colab notebooks, numbered in run order
src/nhi/     reusable Python code
data/        local cache, not tracked by git, except data/inputs/ (neighbourhoods, parks, heat-wave days, stations, building height)
figures/     figures for slides and the paper
docs/        project documents
```

## Live demo

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KeremBasimc/istanbul-night-heat-island/blob/main/notebooks/04_demo.ipynb)

`notebooks/04_demo.ipynb` downloads the trained final method (release `final-v1`), fetches a MODIS night from Planetary Computer, makes the 70 m map in about ten seconds and lists the hottest neighbourhoods. It shows one night with ECOSTRESS for comparison (26 July 2021, not used in training) and one heat-wave night without it (3 August 2021). No NASA or Microsoft account is needed; running it in Colab needs a Google account.

![Demo: heat-wave night](figures/04_demo_heatwave_night.png)

## Getting started (Google Colab)

1. Open a notebook from `notebooks/` in Colab.
2. Install the requirements: `pip install -r requirements.txt`
3. ECOSTRESS needs a free NASA Earthdata account. Log in with `earthaccess.login()`. **Never commit credentials** (`.netrc` is ignored by git).
4. MODIS, Sentinel-2 and the other layers are read from Microsoft Planetary Computer without an account.

## Timeline

- [x] Topic approved by the instructor
- [x] Interim presentation and first demo: 7 December 2026
- [ ] Final presentation: 28 December 2026
- [ ] IEEE conference paper: 4 January 2027

## Key references

- N. Agam et al., "A vegetation index based technique for spatial sharpening of thermal imagery," *Remote Sens. Environ.*, 107(4), 545–558, 2007. doi:10.1016/j.rse.2006.10.006
- W. R. Tobler, "Smooth pycnophylactic interpolation for geographical regions," *J. Am. Stat. Assoc.*, 74(367), 519–530, 1979. doi:10.1080/01621459.1979.10481647
- G. C. Hulley et al., "Validation and quality assessment of the ECOSTRESS level-2 land surface temperature and emissivity product," *IEEE TGRS*, 60, 2022. doi:10.1109/TGRS.2021.3079879
- Z. Wan, "New refinements and validation of the collection-6 MODIS land-surface temperature/emissivity product," *Remote Sens. Environ.*, 140, 36–45, 2014. doi:10.1016/j.rse.2013.08.027
- H. Çulpan, Ü. Şahin and G. Can, "A step to develop heat-health action plan: Assessing heat waves' impacts on mortality," *Atmosphere*, 13, 2126, 2022. doi:10.3390/atmos13122126
- T. Knight et al., "How effective is 'greening' of urban areas in reducing human exposure to ground-level ozone concentrations, UV exposure and the 'urban heat island effect'? An updated systematic review," *Environ. Evid.*, 10, 12, 2021. doi:10.1186/s13750-021-00226-y

## License

Code: MIT (see [LICENSE](LICENSE)). Data remain under their own licences, listed in [DATA_MANIFEST.md](DATA_MANIFEST.md).
