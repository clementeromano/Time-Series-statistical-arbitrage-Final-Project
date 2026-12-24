# Intraday momentum after 2013

Clemente Romano | Time Series and Statistical Arbitrage | Fall 2026

## Check the results without WRDS

Extract this folder first. From a terminal in the extracted folder, run the following with Python 3.12.

```
python check.py
```

The check uses only Python's standard library. It recomputes the main SPY results from the daily series, including the slope, its five-lag Newey-West t-statistic, portfolio returns, Sharpe ratio, beta, 144 month exclusions and both delayed strategies. It also checks the saved historical slope. The reference results contain calculated returns, positions and statistics. The original TAQ files, prices and quotes are excluded.

## Reproduce the figures

Run `python -m pip install -r requirements.txt` and then `python figures.py`. This reads the included daily series and writes three charts in PDF and PNG format plus the histogram counts to the figures directory. To use a new analysis run, specify its directory, for example `python figures.py rebuilt`.

The histogram holds the position size fixed at $10,000 per session. One basis point then corresponds to one dollar. Each central bar covers a five-dollar interval including the lower endpoint. The detached bars count all outcomes below −100 and at or above 100 dollars. The scatter plot uses the return on SPY itself in the closing half hour, before multiplying by the trading signal. The final chart reinvests gains and losses starting from $100.

## Rebuild from one-second archives

I originally obtained the NYSE TAQ data through WRDS for a research project with my advisor, Professor Petter Kolm. The archive contains SPY and 15 stocks. The common-period basket uses AAPL, BAC, CAT, FCX, HD, JNJ, JPM, MSFT, PG, SO, SPG, VZ, WMT and XOM. The available CVX files end in 2022.

The scripts expect the 2014–2025 annual gzip archives in the same layout as the original download. SPY files are directly under the data root. Each stock has a ticker subfolder. Each folder has a hidden .wrds_taq_tq_metadata directory with a matching JSON file of row counts for each annual archive. For example, a stock file is AAPL/AAPL_trades_quotes_1s_2014.csv.gz. The extraction checks timestamps and counts, then saves intermediate CSVs locally. A cached year is reused on later runs. Choose a new output folder if the raw files change.

Run these commands from the extracted folder. Substitute the location of the data root if needed.

```
python -m pip install -r requirements.txt
python extract.py "D:\PHD\datasets\taq_1s_trades_quotes" --jobs 4
python prepare.py
python analysis.py --out rebuilt
python check.py rebuilt
```

The included historical_returns.csv contains the two calculated historical return series. To regenerate it, run `python history.py` before analysis.py. This fetches the public file linked in [Eran Raviv's research note](https://eranraviv.com/market-intraday-momentum/) if it is not present, checks the file fingerprint and reads the numeric array directly. Alternatively, provide the downloaded file with `python history.py --input prlev2.RData`. The historical check reproduces the note's separate omission of missing observations only in the two rows marked separate. Paired deletion is used for the historical strategy.

## Reading the results

Daily returns and regression coefficients are in decimal units. Fields ending in _bp use basis points and those ending in _pct use percentage points. The portfolio takes a unit position on each active date. Mean returns are multiplied by 252 for annualization. Compounded returns use the actual sequence of observations.

| Report item | File in results |
| --- | --- |
| Cumulative wealth and timed returns | daily.csv |
| Historical reproduction | historical_check.csv |
| Gross results and regression | strategies.csv and predictability.csv |
| Calendar years and influence | yearly.csv and omissions.csv |
| Individual stocks, alpha and beta | stocks.csv and exposures.csv |
| Execution costs | costs.csv and spreads.csv |
| Confirmation and volatility filters | variants.csv |

In daily.csv, r1 runs from the prior close to 10:00, r12 from 15:00 to 15:30 and r13 from 15:30 to 16:00. The value of delayed_return is the unsigned 15:31–15:59 return. Multiply it by agreement_position or high_rv_position to reconstruct the respective timed returns. The first 252 volatility thresholds are blank by design. The reference strategy holds from 15:30 to 16:00. The instantaneous twelfth and joint rows are mechanical comparisons that use the same mark for signal determination and entry. The delayed tests avoid this convention.

In the regression files, b0 is the intercept. For the joint forecast, b1 multiplies r1 and b2 multiplies r12. In exposures.csv, b1 is the slope against SPY. The expanding forecast uses 2014–2018 for initialization and incorporates each later observation only after its forecast. In variants.csv, sec_bp uses 15:30:01 and 15:59:59, while med_bp uses median midpoints over the two 31-second windows. A negative breakeven_side_bp means the rule already loses money before costs.

The original SPY study is [Gao, Han, Li and Zhou (2018)](https://doi.org/10.1016/j.jfineco.2018.05.009). Its 1993–2013 table entries are published benchmarks. The WRDS tests cover a later period.

