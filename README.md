# Electric Power Consumption Forecasting with Classical ML

An early learning project that fits five regression models to a daily power
consumption series and plots a 30-day forecast from each.

> **The included data is randomly generated.** `power_data.csv` holds 100 days of
> random sample values, so the plots show how the code works, not how well the
> models forecast. For a properly tested version of this idea, see
> [gru_based_power_forecasting](https://github.com/Khurram32/gru_based_power_forecasting).

## Models

- Linear regression
- Decision tree
- Random forest
- k-nearest neighbours
- Support vector machine (RBF kernel)

## Run it

```bash
git clone https://github.com/Khurram32/Electric-power-consumption-forcasting.git
cd Electric-power-consumption-forcasting
pip install -r requirements.txt
python power_forecast.py
```

The script trains on the first 80% of the days and shows three plots: actual
against predicted values, the 30-day forecasts, and the residuals. It then
prints the forecast table.

To use your own data, replace `power_data.csv` with a file that has the columns
`Date` and `Power_Consumption`.

## Limitations

- The only input is the day number. There are no lag, weekday or season features.
- The script does not calculate accuracy metrics.
- Tree and k-NN models cannot continue a trend past the training dates, so their
  forecasts are flat.

## Files

| File | What it is |
|---|---|
| `power_forecast.py` | The whole project |
| `power_data.csv` | 100 days of random sample data |
| `info.md` | Notes from an earlier run on a Kaggle dataset of 52,000+ records, which is not included here |

Released under the [MIT License](LICENSE).
