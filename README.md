# Recurrent heat stress outpaces coral cover recovery worldwide by the 2030s

Data and Python code for comparing disturbance intervals with the time required for coral cover to recover. The analyses combine Great Barrier Reef monitoring, observations from other reef regions and projections from eight CMIP6 models.

## Find a result

| Material | Location |
| --- | --- |
| Tables S1–S10 | [Statistical tables](output/tables) · `table_S1.csv` through `table_S10.csv` |
| Figures 1–5 and S1–S5 | [Figure source data](output/tables) · `figure_01_source.csv` through `figure_05_source.csv` and the corresponding `si_figure_*` files |
| Processed survey records, exposures and projection summaries | [Processed data](data/processed) |
| Intermediate results for the plots | [Analysis outputs](analysis) |
| Variable definitions and source file checksums | [Data dictionary](data/data_dictionary.csv) and [source manifest](data/source_manifest.csv) |
| Model fitting, data preparation and plotting | [Python scripts](scripts) |

For the global estimate, open [Table S10](output/tables/table_S10.csv) and select the global SSP2-4.5 rows for the 4.09-year benchmark. The median crossing year across eight models is 2034. The median lead over near-annual severe heat exposure is a lower bound because one model had not reached the latter threshold by 2100.

## Regenerate the figures

Download the repository, extract the archive and run these commands from its root in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python scripts/06_generate_figures.py
```

The script writes graphics to `output/figures/` and refreshes the figure source CSVs in `output/tables/`. To regenerate one main figure, append its number, for example `python scripts/06_generate_figures.py 3`. Use `si` to regenerate all supplementary figures. Cartopy may download Natural Earth features on first use. Font availability can affect layout.

All ten figures were regenerated from the files in this repository. Figure 1 uses a fallback basemap when the optional regional boundary and reef polygon layers are absent. The numerical source data are unchanged. The Figure S2 CSV includes all 86 rows exported from Table S4, including the period-boundary sensitivity analysis. The additional row does not change the plotted panels.

## Rebuild from raw observations

The full workflow starts in [run_pipeline.py](scripts/run_pipeline.py). Rebuilding the processed datasets requires separate upstream inputs and local caches. See [Data sources and scope](DATA_AVAILABILITY.md) before running it. The inputs supplied here support figure generation and inspection of the reported results.

To cite a fixed version, use the link to the specific Git commit. Please also cite the original data providers when using their data.
