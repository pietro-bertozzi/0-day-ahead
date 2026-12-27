# Data preparation

Run the complete pipeline from this directory with:

```powershell
python prepare_data.py
```

The pipeline reads `challenge-data/train.csv`, validates the chronological
hourly grid, updates the append-only feature manifests in `preprocessed/`, and
writes every manifest-defined subset to `preprocessed/features/`.

## Forecast-time feature convention

Rows are aligned into consecutive 48-hour forecast blocks from the start of the
dataset. If a block begins at row `b`, its issuance hour (forecast origin) is
row `b - 1`. A final block may contain fewer than 48 rows. Origin-based values
are repeated across every target row in their block; the first block is missing
them because the dataset contains no earlier origin.

The engineered registry columns are:

| Column | Construction |
|---|---|
| `residual_load_local_candidate` | Target-hour `load_local - solar_local`. |
| `lmp_lag_48` | LMP 48 hours before each target row. |
| `fuel_price_last` | Fuel price at the forecast origin, repeated across the block. |
| `lmp_mean_last_24` | Mean LMP over the 24 hours ending at the forecast origin, repeated across the block. |
| `lmp_std_last_24` | Sample standard deviation (`ddof=1`) of the same 24 LMP values, repeated across the block. |

The competition describes `load_local` and `solar_local` only as transformed
inputs. It does not confirm that load is gross (rather than net) or that both
columns share a physical scale. Consequently,
`residual_load_local_candidate` is an experimental arithmetic feature, not a
verified physical residual-load measurement; its usefulness must be established
by chronological backtesting.

The lag and origin-based features contain missing values where the required
history does not exist. Downstream training must drop or otherwise handle those
warm-up rows without backfilling from future observations.

`feature_available.csv` records forecast-time availability. Feature definitions
and their order are append-only so existing subset identifiers retain their
meaning.
