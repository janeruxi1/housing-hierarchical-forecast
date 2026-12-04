# Where Are US Home Values Heading, and What Would a Rate Shock Do?

[![CI](https://github.com/janeruxi1/housing-hierarchical-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/janeruxi1/housing-hierarchical-forecast/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Live demo](https://img.shields.io/badge/Streamlit-Live%20demo-FF4B4B?logo=streamlit)](https://janeruxi1-housing-hierarchical-forecast.streamlit.app/)

**[Decision memo](reports/decision_memo.md)** · **[Live demo](https://janeruxi1-housing-hierarchical-forecast.streamlit.app/)** · **[Full results](docs/results.md)** · **[Model card](MODEL_CARD.md)** · **[Phase by phase](docs/PHASES.md)**

> **Question:** Where are US home values heading over the next year, and how hard would a rate rise hit each metro?<br>
> **Answer:** Use this model for 1-month forecasts, ranking metros and rate stress (a 1-point rise: −0.8 to −2.1 pp nationally); a year out, budget on Zillow's level.<br>
> **Why trust it:** A 47-date rolling backtest, a final test with its rules written first and reported although it failed, and a rebuild on Zillow's raw index.

A mortgage lender, mortgage insurer or home-buying investor sets limits by state and by metro, and needs
to know where home values are heading over the next year and how hard a rise in mortgage rates would hit
each place. This project forecasts home values 1 to 12 months ahead for the nation, 49 states and 605 metro
groups, built up from 1,371 counties (84% of US homes) so that every level adds up, then stress-tests the
forecast. Data: Zillow's home value index through September 2026, Census housing units, FRED rates. CI
checks every number below against the recorded results.

## Key results

- **A real edge at 1 month.** "The last 12 months' growth continues" (momentum) is the usual
  shortcut. Over 47 quarterly forecast dates, 2014-2025, the chosen forecast's metro error is 60% below
  momentum at 1 month and 35% at 3 months (95% intervals 52 to 67% and 23 to 45%), and both gains hold on
  2023-2025 alone.
- **On real prices, only the 1-month edge survives.** Zillow's headline index is smoothed and seasonally
  adjusted, which flatters short horizons. Rebuilt from the raw index and refitted, the forecast's metro
  error is still 32% below the best simple rule at 1 month (95% interval 25 to 39%), but at 3 months it is
  only 10% below a seasonal rule (-5% to +21%): most of that gain came from the smoothing.
- **Same ranking as Zillow, higher level.** This model expects 3.2% national growth against Zillow's 1.1%.
  The two rank metros alike (correlation 0.79 across 439 metros), so the memo budgets on Zillow's level and
  uses this model for ranking and stress: with a 2-point rise, 45 of the 50 largest metros lose value.
- **A rate rise is the main 12-month risk, and it is quoted as a range.** A sudden 1-point rise lowers
  national growth by 0.8 to 2.1 pp ($0.45 to $1.2 trillion of housing value). High-beta Sun Belt metros take
  about four times the hit of Rust Belt ones (Las Vegas -4.2 pp, Pittsburgh -1.0 pp).
- **A year out, no better than simple rules.** At 12 months the error is 14% below momentum, and in the
  2022-23 rate shock it falls from 10.6 to 6.0 pp, 44% lower, but the 12-month interval runs from -4% to +33%:
  it could be chance. A final test with its rules written down first (choose on 2014-2021, score once on
  2023-2025) fails: the method the early years pick scores 7.6 pp against momentum's 4.5 pp, and no candidate
  beats the no-change forecast (4.3 pp) a year out.
- **Prophet, ETS and ARIMA as challengers.** On the 50 largest metros in 2023-25, a damped-trend AutoETS has
  the lowest 12-month error (3.4 pp, better than momentum on 10 of 11 dates). AutoARIMA scores 5.1 pp, and
  Prophet 6.3 pp even after tuning on 2014-2021. Damped ETS joins the candidates, and forecasts frozen in
  September 2026 are the next real test.
- **For a risk committee:** tighten limits in the ten most rate-sensitive large metros, plan on the 95%
  range (the 80% range covered only 73% of metro outcomes), and do not use the model for a recession.

![Under a 2-point rate rise, 45 of the 50 largest metros lose value](reports/figures/00_readme_hero.png)

*Grey: Zillow's own 12-month forecast for each of the 50 largest metros. Orange or green: the same forecast
after this model's 2-point rate shock for that metro, scaled by how hard it swings with the national cycle.
Drawn from the recorded results by `scripts/make_readme_figure.py`.*

## How it works

| Step | Method | Where |
|---|---|---|
| Make it add up | County panel balanced from 2008; housing-stock value (index x Census housing units) summed to metros, states and the nation; rebuilt series checked against Zillow's published ones | [01](notebooks/01_data_audit.ipynb) |
| Bar to beat | Rolling-origin backtest harness at 1/3/6/12 months; four no-model rules (no change, drift, momentum, long-run) | [02](notebooks/02_baselines_backtest.ipynb) |
| Models and reconciliation | Per-place ARIMA(2,1,0), a direct panel regression that reads mortgage rates and unemployment, a Zillow-style model and their combination; bottom-up vs three MinTrace variants; time-safe conformal ranges | [03](notebooks/03_models_reconciliation.ipynb) |
| Forecast and stress | Forecast from September 2026; comparison with Zillow's published forecast; rate and unemployment scenarios x each county's beta, added up | [04](notebooks/04_scenarios.ipynb) |
| Final test | Rules written first ([plan](docs/final_test_plan.md)): choose on 2014-2021, score once on 2023-2025; Diebold-Mariano tests and block-bootstrap intervals by forecast date; Prophet (tuned on 2014-2021 only), AutoETS and AutoARIMA as challengers; today's forecasts frozen for a forward test | [05](notebooks/05_final_test.ipynb) |
| Robustness | The same counties and hierarchy rebuilt from Zillow's raw index (not smoothed, not seasonally adjusted), every model refitted, scored against a seasonal-naive rule too | [06](notebooks/06_raw_index.ipynb) |
| Demo | Any state, metro or county, and the rate-shock sliders, on a derived extract that CI checks against the records | [`app/`](app/streamlit_app.py) |

![Key results at a glance](reports/figures/00_readme_summary.png)

*Left: metro 12-month error by period; the gain is at the 2022-23 turn, and no model saw the 2020-22 boom.
Middle: this model against Zillow's forecast for 439 metros. Right: the US rate shock with and without the
pandemic years in training, the range the memo quotes.*

## Live demo

[![The live demo](reports/figures/00_demo_screenshot.png)](https://janeruxi1-housing-hierarchical-forecast.streamlit.app/)

*A still of the [live demo](https://janeruxi1-housing-hierarchical-forecast.streamlit.app/). The app sleeps after a few idle days; if it does, click "Yes, get this app back up" and it is ready in about a minute.*

## Data

[Zillow Research](https://www.zillow.com/research/data/) home value index (ZHVI, middle tier, smoothed and
seasonally adjusted) by county, metro, state and nation, and Zillow's forecast (ZHVF), used with
attribution; Census Population Estimates (Vintage 2025) for housing units; FRED for the 30-year mortgage rate,
unemployment and CPI. Raw files are not committed: `scripts/download_data.py` fetches them and records each
file's URL, date and SHA-256. The demo reads only derived results (growth rates, forecasts, scenario
responses), never Zillow's county series.

## Limits

- **The 12-month edge is not proven out of sample.** It comes from the 2022 shock; on 2023-2025 nothing
  beats "no change" a year out ([notebook 05](notebooks/05_final_test.ipynb)). The memo already budgets on
  Zillow's level and uses this model for ranking and stress.
- **The rate response leans on one episode.** Refitted without 2020-21 the 1-point shock falls from -2.1
  to -0.8 pp, so the memo quotes the range. A 2008-style recession is outside what the model can represent.
- **Ranges run narrow at turning points**, and Zillow restates its history, so the backtest uses today's
  series rather than what was known at each date.
- **The level is optimistic** against Zillow, which also sees listings, inventory and demand data.

## Decisions I made

- **Forecast housing-stock value, not the index.** Zillow's index is an average, so county values do not
  add up; index times housing units does, which makes counties sum exactly to metros, states and the nation.
- **Make momentum the bar to beat, not "no change".** "Last year's growth continues" is the shortcut a
  planner actually uses, and it is harder to beat.
- **Write the final test's rules first, and keep the result when it failed.** I chose on 2014-2021 and
  scored once on 2023-2025. The chosen method lost a year out, so I narrowed the claim to short horizons,
  ranking and rate stress rather than switch to the challenger that won afterwards (damped ETS joins the
  candidates but is not declared the winner).
- **Take the level from Zillow, the ranking and stress from my model.** The two rank metros alike but my
  level runs higher, so the memo budgets on the more conservative number.
- **What I would do differently:** weight the selection rule toward the 12-month horizon the decision uses
  and check each period, not only the average (which favoured trend-followers), and backtest on the data
  as it was known at each date.

<details>
<summary><b>Run it</b></summary>

```bash
pip install -r requirements.txt
pytest -q                                    # synthetic data, as CI does
python scripts/download_data.py              # real data: about 60 files, a few minutes
python scripts/build_data.py                 # data/processed/ and reports/metrics/data_audit.json
python scripts/run_models.py                 # model + reconciliation backtest, about 2 minutes
python scripts/run_challengers.py           # Prophet, ETS, ARIMA challengers, about 25 minutes (resumable)
python scripts/run_robustness.py            # the raw-index panel and backtest, about 4 minutes
python scripts/build_notebooks.py --execute  # notebooks 01-06 on the real data
python scripts/download_data.py --latest     # each month: Zillow's newest release, beside the recorded one
python scripts/score_forward.py              # score the forecasts frozen in September 2026
python scripts/build_app_data.py             # the demo's extract (app/data/)
pip install -r app/requirements.txt && streamlit run app/streamlit_app.py
```

</details>

<details>
<summary><b>Repository layout</b></summary>

```
reports/decision_memo.md, MODEL_CARD.md   the recommendation; what the model is and where it fails
reports/metrics/, reports/figures/        every number and figure, written by the notebooks
docs/results.md, docs/PHASES.md           full results; the project phase by phase
docs/final_test_plan.md                   the final test's rules, written before it was scored
notebooks/01-06                           .py sources (run in CI) + executed .ipynb
src/housing/                              ingest, hierarchy, panel, backtest, models, reconcile, scenarios
app/                                      the demo and its derived extract (app/data/)
scripts/, tests/                          download, build, figures; pytest on synthetic data + record checks
data/                                     raw/ and processed/ (not committed); READMEs describe each file
```

</details>

**Related:** [NYC congestion toll](https://github.com/janeruxi1/nyc-congestion-toll-causal-impact) (another
forecast counterfactual) · [Driver pay pricing](https://github.com/janeruxi1/ridehail-driver-pay-optimization) ·
[All projects](https://github.com/janeruxi1)
