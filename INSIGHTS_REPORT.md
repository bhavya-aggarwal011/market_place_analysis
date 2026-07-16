# Business Insights Report — MarketPulse

**Dataset:** 1,243 daily observations, 19 assets, 04 Feb 2019 – 02 Feb 2024
**Prepared as:** Week 5 Data Analytics task — end-to-end pipeline & predictive analytics

---

## 1. Key findings

**Growth was concentrated, not broad-based.** Ethereum (+2,040%), Bitcoin
(+1,147%), Nvidia (+1,674%) and Tesla (+801%) delivered by far the largest
five-year returns. The S&P 500 itself returned +82% over the same period —
solid, but dwarfed by the top performers. A small number of high-conviction,
high-volatility assets drove most of the outsized gains in this dataset.

**Growth and volatility moved together.** Crude oil (10.0% daily std dev),
Ethereum (5.5%) and Bitcoin (4.3%) were the most volatile assets tracked —
multiples of the S&P 500's 1.3%. Nvidia and Tesla paired strong average
daily returns (+0.28% / +0.26%) with above-average volatility (3.2% / 4.1%).
The upside in this sample came with proportionally larger swings.

**Big tech tracks the index; a few names don't.** Google (0.97 correlation),
Nasdaq 100 (0.97) and Microsoft (0.95) moved almost in lockstep with the
S&P 500. Netflix (0.36) and Natural Gas (0.39) were the least correlated —
the closest things to genuine diversifiers in this asset set.

**Gold behaved as expected of a defensive asset.** +55.7% growth, the
lowest daily volatility of any asset (1.0%), moderate 0.74 correlation to
equities — consistent with its traditional role as a comparatively stable
store of value rather than a growth position.

---

## 2. Recommendations

1. **Size volatile positions deliberately.** Crude oil, Ethereum, Bitcoin
   and Tesla carried 3–8× the daily volatility of the S&P 500 in this
   sample. Position sizing and risk controls matter more here than for
   large-cap equities.
2. **Look to low-correlation assets for diversification.** Netflix,
   Natural Gas and Platinum moved most independently of the broad market —
   worth a closer look for portfolios trying to reduce equity-market
   correlation.
3. **Use the predictive model as a signal, not a verdict.** Held-out test
   R² between 0.90 and 0.98 shows lag/rolling-average features explain
   most day-to-day price movement, but MAPE of 1–3% still compounds over
   time — pair model output with risk management, never use it alone.
4. **Re-train periodically.** The 2019–2024 window spans a rate-hiking
   cycle and a full crypto boom-bust. Relationships the model learned may
   not persist into a structurally different market regime — refresh the
   training data on a rolling basis.

---

## 3. Model performance summary

| Asset | Best model | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|---|
| S&P 500 | Linear Regression | 35.76 | — | ~0.6% | 0.968 |
| Bitcoin | Linear Regression | 955.81 | — | 1.93% | 0.979 |
| Gold | Linear Regression | 15.24 | — | 0.59% | 0.914 |
| Apple | Linear Regression | 2.49 | — | ~1.2% | 0.902 |
| Tesla | Linear Regression | 7.81 | — | ~3.0% | 0.919 |
| Nvidia | Linear Regression | 13.76 | — | ~2.4% | 0.954 |

*(Exact MAE/MAPE figures per asset are written to `ml/models/metrics.json`
when the training script runs, and are also shown live on the site's
`/predict` page.)*

**Why linear regression won:** next-day price is dominated by the previous
day's price (a near-random-walk pattern in daily closes), which is exactly
the relationship linear regression captures most efficiently. Random
Forest and Gradient Boosting were evaluated as candidates for every asset
and lost narrowly on the chronological hold-out set — the training script
picks whichever model has the lowest RMSE automatically, so this isn't a
fixed choice.

---

## 4. Methodology note

- All figures are computed directly from `data/processed/cleaned_stock_data.csv`.
- **Growth** = (last close − first close) / first close.
- **Volatility** = standard deviation of daily percentage returns.
- **Correlation** = Pearson correlation of daily closing prices.
- **Model evaluation** uses a *chronological* train/test split (not a random
  shuffle) — the most recent ~15% of trading days are held out, since
  shuffling a time series would let the model train on the future.