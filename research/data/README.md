# Data sources

| File | Columns | Source |
|---|---|---|
| `dataset.csv` | event, place, date | NASA Global Landslide Catalog: Kirschbaum et al. (2010), *Natural Hazards* 52, 561–575; Kirschbaum, Stanley & Zhou (2015), *Geomorphology* 249, 4–15 |
| `dataset.csv` | `elev`, `slope*`, `relief_2km` | [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) |
| `dataset.csv`, `precip_30d.csv` | `r1` to `ante`, daily rain | ERA5 via [Open-Meteo](https://open-meteo.com) (CC BY 4.0): Hersbach et al. (2020), *QJRMS* 146, 1999–2049 |
| `faults.csv` | `fault_km`, `fault_len_25km`, `fault_len_50km` | Calculated from the GEM Global Active Faults Database, commit 5681650: Styron & Pagani (2020), *Earthquake Spectra* 36(1_suppl), 160–180, [doi:10.1177/8755293020944182](https://doi.org/10.1177/8755293020944182) |

**Licence of `faults.csv`:** CC BY-SA 4.0, as for the GEM database.

**Corrupt terrain:** `dataset.csv` still contains 12 landslides with impossible terrain values. `load_dataset()` in `train.py` leaves them out,
and they are not in `faults.csv`.

**Units and gaps in `faults.csv`:** all columns are in km, and distances are capped at 500 km. The GEM database does not cover the Malay
Archipelago, Madagascar, Canada and a few other regions, so distances there are too large.

## `earth_engine.csv`

Extracted on 24 December 2026 with `earth_engine_features.py`. All values are modelled averages within 5 km of the case, not measurements.

| Columns | Source |
|---|---|
| `wtd_m` | Long-term water-table depth in metres. GLOBGM v1.0: Verkaik et al. (2024), *Geoscientific Model Development* 17, 275–300, [doi:10.5194/gmd-17-275-2024](https://doi.org/10.5194/gmd-17-275-2024). GNU GPL v3 or later. Accessed through the [Awesome GEE Community Catalog](https://gee-community-catalog.org/projects/globgm/) |
| `sm_0_28cm`, `sm_28_100cm`, `sm_100_289cm` | Soil moisture (m³/m³) on the day before the case. ERA5-Land: Muñoz-Sabater et al. (2021), *Earth System Science Data* 13, 4349–4383, [doi:10.5194/essd-13-4349-2021](https://doi.org/10.5194/essd-13-4349-2021). Contains modified Copernicus Climate Change Service information |

About 1% of cases have no value, mostly in Hawaii and on other islands and coasts.
