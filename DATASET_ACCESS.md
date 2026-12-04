# NYC TLC dataset access

This project uses 24 monthly **Yellow Taxi Trip Records** Parquet files from January 2024 through December 2025.

- Official data portal: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Official taxi-zone lookup: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
- Data dictionary: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf

The original source contains **89,892,322** trips; the documented preprocessing retains **88,455,411**. The raw and derived full-scale Parquet files are not uploaded to GitHub due to their size.

## Reproduce the source downloads

Install Python 3.12 and packages from `requirements.txt`. Run from the repository root:

```python
from pathlib import Path
from urllib.request import urlretrieve

raw = Path("data/raw")
raw.mkdir(parents=True, exist_ok=True)
for year in (2024, 2025):
    for month in range(1, 13):
        name = f"yellow_tripdata_{year}-{month:02d}.parquet"
        target = raw / name
        if not target.exists():
            urlretrieve("https://d37ci6vzurychx.cloudfront.net/trip-data/" + name, target)

reference = Path("data/reference")
reference.mkdir(parents=True, exist_ok=True)
lookup = reference / "taxi_zone_lookup.csv"
if not lookup.exists():
    urlretrieve("https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv", lookup)
```

Run notebooks 01–03 to regenerate cleaned records and time-based partitions. Continue with modeling notebooks 04–08. Original final-test metrics and the frozen model-selection record are archived in `results/final_model/`.

The final test should not be reused to tune models. Source downloads require substantial disk space and a working network connection. Validation and test rows are full eligible partitions, not the month-balanced training samples.
