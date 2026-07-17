# Business Insights Report — MarketPulse

**Dataset:** 1,243 daily observations, 19 assets, 04 Feb 2019 – 02 Feb 2024
**Prepared as:** Week 5 Data Analytics task — end-to-end pipeline & predictive analytics

*The live, always-current version of this report is on the site's `/insights` page,
with a full sortable scorecard and a one-click PDF download. The numbers below are
a snapshot for offline reading.*

---

## 1. Key findings

**Growth was concentrated, not broad-based.** Ethereum (+2,040%), Bitcoin
(+1,147%), Nvidia (+1,674%) and Tesla (+801%) delivered by far the largest
five-year returns. The S&P 500 itself returned +82% over the same period —
solid, but dwarfed by the top performers.

**That growth came with real volatility.** Crude oil (10.0% daily std dev),
Ethereum (5.5%) and Bitcoin (4.3%) were the most volatile assets tracked —
multiples of the S&P 500's 1.3%. High-growth names carried proportionally
larger daily swings.

**On a risk-adjusted basis, Nvidia actually wins.** Raw growth favors
Ethereum and Bitcoin, but scaling return by volatility (a Sharpe-like ratio:
mean daily return ÷ daily volatility, annualized) flips the ranking:
**Nvidia (1.39)** leads, ahead of Ethereum (1.16), Bitcoin (1.10) and Apple
(1.10). Crude oil is the only asset with a *negative* risk-adjusted score —
its volatility wasn't compensated by comparable average returns.

**Crude oil actually went negative.** On 20 April 2020, crude oil closed at
**-$37.63** — a real historical anomaly (pandemic demand collapse meeting a
storage crunch in futures markets), not a data error. It's the single most
extreme event in this dataset, and it's excluded from drawdown calculations
below because percentage drawdown is mathematically undefined once price
crosses zero.

**Big tech tracks the index; a few names don't.** Google (0.97 correlation),
Nasdaq 100 (0.97) and Microsoft (0.95) moved almost in lockstep with the
S&P 500. Netflix (0.36) and Natural Gas (0.39) were the least correlated —
the closest things to genuine diversifiers in this asset set.

**Some clusters move as a block, others don't.** Average pairwise
correlation within natural asset groupings:

| Cluster | Avg. correlation | Assets |
|---|---|---|
| Indices | 0.97 | S&P 500, Nasdaq 100 |
| Crypto | 0.92 | Bitcoin, Ethereum |
| Big Tech | 0.72 | Apple, Microsoft, Google, Meta, Amazon, Nvidia |
| Commodities | 0.48 | Gold, Silver, Copper, Platinum, Crude Oil, Natural Gas |

Indices and crypto trade almost as single units. Commodities are the
loosest group by far — gold, oil, copper and natural gas each answer to
different supply/demand stories, so "commodities" isn't one trade. Even
within that group, gold's correlation to crude oil is only 0.31.

**Gold behaved as expected of a defensive asset.** +55.7% growth, the
lowest daily volatility of any asset with a clean price history (1.0%),
and the shallowest max drawdown (-21.2%) — consistent with its traditional
role as a comparatively stable store of value.

**2022 hurt almost everything at once.** The S&P 500 fell -20.0%, Bitcoin
fell -64.2% and Nvidia fell -51.5% in the same twelve months. A
rate-hiking cycle compressed valuations broadly — a reminder that
diversification across growth assets often fails exactly when it's needed
most.

---

## 2. Full scorecard (top 8 by risk-adjusted return)

| Asset | 5yr Growth | Volatility | Risk-Adjusted | Max Drawdown | Corr. to S&P |
|---|---|---|---|---|---|
| Nvidia | +1,673.7% | 3.23% | 1.39 | -66.4% | 0.82 |
| Ethereum | +2,040.2% | 5.46% | 1.16 | -78.4% | 0.88 |
| Bitcoin | +1,147.4% | 4.28% | 1.10 | -76.6% | 0.84 |
| Apple | +321.6% | 1.95% | 1.10 | -31.4% | 0.90 |
| Microsoft | +217.4% | 1.85% | 1.06 | -37.6% | 0.95 |
| Tesla | +801.4% | 3.94% | 1.01 | -73.6% | 0.72 |
| Nasdaq 100 | +129.9% | 1.61% | 0.86 | -35.6% | 0.97 |
| Google | +106.4% | 1.79% | 0.74 | -44.3% | 0.97 |

*Full 19-asset table available live on `/insights` (sortable) and in the
downloadable PDF report.*

---

## 3. Recommendations

1. **Size volatile positions deliberately.** Crude oil, Ethereum, Bitcoin
   and Tesla carried 3–8× the daily volatility of the S&P 500 in this
   sample. Position sizing and risk controls matter more here than for
   large-cap equities.
2. **Don't chase raw growth — check the risk-adjusted number first.**
   Nvidia's 1.39 risk-adjusted score beats Ethereum's raw +2,040% growth
   once volatility is accounted for. The biggest headline return isn't
   always the most efficient one.
3. **Use genuinely low-correlation assets for diversification, not just a
   different asset-class label.** Netflix, Natural Gas and Platinum moved
   most independently of the broad market — but commodities as a *group*
   are only loosely coupled to each other too (0.48 avg correlation), so
   picking "a commodity" isn't automatically diversifying.
4. **Plan for correlated drawdowns.** 2022 shows growth assets and the
   broad index can fall together — don't assume crypto or tech
   diversifies away equity risk in a genuine risk-off year.
5. **Use the predictive model as a signal, not a verdict.** Held-out test
   R² between 0.90 and 0.98 shows lag/rolling-average features explain
   most day-to-day price movement, but MAPE of 1–3% still compounds over
   time — pair model output with risk management, never use it alone.
6. **Re-train periodically.** The 2019–2024 window spans a rate-hiking
   cycle, a full crypto boom-bust, and a literal negative-price event in
   oil. Relationships the model learned may not persist into a
   structurally different market regime — refresh the training data on a
   rolling basis.

---

## 4. Model performance summary

| Asset | Best model | RMSE | MAPE | R² |
|---|---|---|---|---|
| S&P 500 | Linear Regression | 35.76 | ~0.6% | 0.968 |
| Bitcoin | Linear Regression | 955.81 | 1.93% | 0.979 |
| Gold | Linear Regression | 15.24 | 0.59% | 0.914 |
| Apple | Linear Regression | 2.49 | ~1.2% | 0.902 |
| Tesla | Linear Regression | 7.81 | ~3.0% | 0.919 |
| Nvidia | Linear Regression | 13.76 | ~2.4% | 0.954 |

**Why linear regression won:** next-day price is dominated by the previous
day's price (a near-random-walk pattern in daily closes), which is exactly
the relationship linear regression captures most efficiently. Random
Forest and Gradient Boosting were evaluated as candidates for every asset
and lost narrowly on the chronological hold-out set — the training script
picks whichever model has the lowest RMSE automatically.

---

## 5. Methodology note

- All figures are computed directly from `data/processed/cleaned_stock_data.csv`.
- **Growth** = (last close − first close) / first close.
- **Volatility** = standard deviation of daily percentage returns.
- **Risk-adjusted return** = (mean daily return ÷ daily volatility) × √252 —
  a simplified, Sharpe-like ratio with no risk-free rate netted out. Useful
  for relative comparison across assets in this dataset only, not as an
  absolute investment metric.
- **Max drawdown** = largest peak-to-trough percentage decline. Crude oil
  is excluded — its April 2020 negative price makes percentage drawdown
  mathematically undefined.
- **Correlation** = Pearson correlation of daily closing prices.
- **Cluster correlation** = average of all pairwise correlations within a
  group, excluding each asset's correlation with itself.
- **Model evaluation** uses a *chronological* train/test split (not a
  random shuffle) — the most recent ~15% of trading days are held out,
  since shuffling a time series would let the model train on the future.