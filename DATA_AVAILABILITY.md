# Data sources and scope

## Observations and projections

- [Australian Institute of Marine Science](https://www.aims.gov.au/research-topics/monitoring-and-discovery/monitoring-great-barrier-reef/long-term-monitoring-program) — reef monitoring on the Great Barrier Reef. Photo transects and manta tows were analysed separately. The two sets overlap and together cover 144 distinct reefs.
- [NOAA Coral Reef Watch](https://coralreefwatch.noaa.gov/product/5km/index_5km_dhw.php) — 5 km degree heating weeks. The retrieval script uses the [CoastWatch ERDDAP dataset](https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW_Lon0360.html).
- [Australian Bureau of Meteorology](https://www.bom.gov.au/cyclone/tropical-cyclone-knowledge-centre/databases/) — tropical cyclone tracks.
- [Walker et al. (2024)](https://zenodo.org/records/13225549) — global coral cover observations and recovery coefficients. The validation analysis uses 1,931 sites outside the Great Barrier Reef.
- [McWhorter et al. (2022)](https://zenodo.org/records/5534875) — downscaled heat stress projections for the Great Barrier Reef.
- CMIP6 — historical and scenario sea surface temperatures. [Data retrieval](scripts/fetch_global_and_cmip6.py) specifies the models, experiments and storage locations. [Table S10](output/tables/table_S10.csv) reports calibration results and projected thresholds.

## Inputs for the full analysis

The [source manifest](data/source_manifest.csv) provides relative paths and checksums for the source files. Keep the original source data and their usage terms with the corresponding provider records. The public files contain selected processed inputs and summaries. Original AIMS backups, raw climate archives and optional spatial layers are excluded.

To run the full pipeline, set `GBR_AIMS_BACKUP_ROOT` to the AIMS backup directory containing its source manifest and relative file tree. The site table defaults to `data/processed/reef_sites.csv` and can be set with `GBR_REEF_SITES_STOCK`. Supply the cyclone track file `data/raw/IDCKMSTM0S.csv` and the climate and global observation inputs required by [fetch_noaa_dhw.py](scripts/fetch_noaa_dhw.py) and [fetch_global_and_cmip6.py](scripts/fetch_global_and_cmip6.py). The pipeline uses existing caches by default. The flags `--fetch-noaa` and `--fetch-global` request upstream downloads.

The plotting workflow can run without these raw inputs. [The map script](scripts/07_generate_map_figure.py) lists paths for the optional Great Barrier Reef feature and regional boundary layers. Without these layers, the study sites retain their coordinates and the map uses the default land outline.
