# Data

The experiments use **PMData: A Sports Logging Dataset** (Thambawita et al., MMSys 2020,
[doi:10.1145/3339825.3394926](https://doi.org/10.1145/3339825.3394926)), published by Simula Research
Laboratory under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw files are not
redistributed in this repository.

1. Download `pmdata.zip` (1.4 GB) from <https://datasets.simula.no/pmdata/> or <https://osf.io/vx4bk/>.
2. Extract it so that the participant folders are directly under `data/raw/`:

```text
data/raw/
  p01/
    fitbit/   steps.json, very_active_minutes.json, sedentary_minutes.json,
              resting_heart_rate.json (absent for p12 and p13), sleep.json
    pmsys/    wellness.csv, srpe.csv
  ...
  p16/
```

Other files in the archive are not read.

3. Build the two tables used by every later step:

```bash
python run.py ingest
```

This writes `data/processed/pmdata_daily.parquet` (2,178 participant-days) and
`data/processed/pmdata_hourly.parquet` (hourly step counts).
