# 1. Business understanding

## 1. The challenge

The [INFORMS ENRE Energy Analytics Challenge 2026-2027](https://connect.informs.org/discussion/introducing-the-2026-2027-informs-enre-energy-analytics-challenge-sponsored-by-pg-e-amperon) is organized by the INFORMS Section on Energy, Natural Resources, and the Environment (ENRE) and sponsored by PG&E and Amperon [1, 2].

The three organizations bring complementary perspectives. ENRE promotes the application of operations research and management science to energy problems and connects researchers with practitioners [14]. PG&E contributes the perspective of a combined electric and natural-gas utility operating in Northern and Central California [15]. Amperon develops demand, renewable-generation, and electricity-price forecasts for power-market participants [16]. Together, they frame the challenge as an applied analytics problem with both research and operational relevance.

- **Model building:** through January 11, 2027 [3].
- **Testing:** four weekly tasks from January 12 to February 8, 2027. New data arrive every Tuesday morning (ET); forecasts are due by the following Monday at 11:59 p.m. ET [3].
- **Final submission:** February 15, 2027, at 11:59 p.m. ET [3].
- **Final deliverables:** a methods report of up to 10 pages, including the title page, and executable final-model code with implementation comments and a detailed README [2, 3].

For each task, the model must forecast the 48 hourly `lmp` values covering the next two days. Every hour requires a point forecast and lower and upper bounds for a 90% prediction interval. The forecast horizon includes `week`, `weekday`, `hour`, `load_local`, `load_system`, `solar_local`, and `solar_system`; it excludes the target `lmp` and `fuel_price` [2, 3].

## 2. The energy-market domain

An LMP is the marginal cost of delivering one additional MWh of electricity at a particular grid location. It comprises marginal energy, transmission-congestion, and transmission-loss components [4]. The challenge location is undisclosed and all price and input values are transformed, so this project treats the data as a generic LMP market and does not infer a market, node, or physical price level [2, 3].

In organized U.S. wholesale markets, the day-ahead market schedules and financially clears energy for the next operating day. The real-time market repeatedly adjusts dispatch and settles deviations between actual conditions and the day-ahead schedule [4]. A two-day-ahead price forecast can therefore support advance bidding, generation and load scheduling, and hedging decisions, even though final market actions remain subject to the relevant operator's rules [5].

Important price drivers include:

- **Demand:** as load rises, the market may need higher-cost generation [4, 6].
- **Generation mix and solar:** solar has near-zero marginal fuel cost; when available, it can displace higher-cost generation and put downward pressure on wholesale prices, especially in solar-rich hours [6, 7].
- **Fuel cost:** fuel prices affect thermal generators' marginal costs. Natural gas often sets the marginal wholesale price in U.S. regional markets, so gas-price changes can strongly affect power prices [6].
- **Scarcity and congestion:** tight supply or reserves can produce high prices, while transmission limits can require more expensive local generation and separate nodal prices [4, 5, 8].

Electricity-price forecasting is difficult because prices can be highly volatile, exhibit abrupt spikes and heavy-tailed behavior, and sometimes be negative [9, 10, 13]. Hourly prices also reflect intraday, weekly, and seasonal patterns; winter demand and price behavior can differ from shoulder seasons because heating needs and weather affect load and supply conditions [9, 11]. These characteristics make both the expected price and the uncertainty around it time-dependent.

Generators, load-serving entities, traders, and risk managers can use price forecasts for offers, schedules, procurement, and hedging [5]. Errors can have asymmetric economic consequences: for an exposed participant, missing a rare spike may matter much more than a similar error in a calm hour. A calibrated prediction interval makes this risk visible by reporting a plausible range rather than only a central estimate [9, 12].

The domain interpretations below follow the general market relationships described in [4, 6, 7].

| Variable | Domain meaning |
| --- | --- |
| `load_local`, `load_system` | Local and system-wide electricity demand |
| `solar_local`, `solar_system` | Local and system-wide near-zero-marginal-fuel-cost supply |
| `fuel_price` | Fuel-cost input and marginal-cost driver; unavailable in the forecast horizon |
| `lmp` | Transformed locational marginal price; forecast target |
| `week`, `weekday`, `hour` | Calendar information. `week` is a running counter from 1 to 105; each week runs Sunday through Saturday |

## 3. Success criteria

The rules list four evaluation measures [2]:

- **Mean Absolute Error (MAE), point forecast:** under its standard definition, lower values reward smaller absolute hourly errors. The rules do not give a formula or state the exact aggregation procedure; **to be confirmed**.
- **Root Mean Squared Error (RMSE), point forecast:** under its standard definition, lower values reward accuracy while penalizing large errors more strongly than MAE. The rules do not give a formula or state the exact aggregation procedure; **to be confirmed**.
- **F1 score for extreme-price hours:** an hour is extreme when its price is above the 95th percentile or below the 5th percentile of prices in the preceding week. Under the standard definition, higher F1 rewards a balance between precision and recall. The rules do not define how submitted point forecasts become extreme-hour classifications or give a formula; **to be confirmed**.
- **Winkler score for the 90% prediction interval:** under the standard interval-score definition, lower values reward narrow intervals while penalizing observations outside the interval [12]. The rules do not give the formula or confirm the exact implementation; **to be confirmed**.

The rules also consider model simplicity, novelty, methodology description, and strategic variable selection. They do not specify metric weights, a tie-break rule, or how the four weekly tasks are combined into the final ranking; **to be confirmed** [2].

Our internal quantitative criterion is to beat a seasonal-naive forecast on the official point-forecast metric or metrics under the same chronological validation windows. Because all four test tasks fall between January 12 and February 8, winter performance is the decision criterion for model selection.

## 4. Situation assessment

**Available data.** For each task, `train.csv` contains hourly observations covering the two years immediately before that task's test period. Its columns are `week`, `weekday`, `hour`, `lmp`, `load_local`, `load_system`, `solar_local`, `solar_system`, and `fuel_price` [3].

**Constraints.**

- Values are transformed and anonymized; the location and calendar dates are undisclosed [2, 3].
- Future `fuel_price` is unavailable when the 48-hour forecast is made [3].
- Only organizer-provided data may be used; outside datasets are prohibited. Tools and references used in preparing the submission must be cited [2].
- The team must complete the development, four weekly submissions, and the final documentation within the stated deadlines [1-3].

**Assumption.** We treat training `week` 1 as the first week of a calendar year and define the winter window as weeks 48-8. This is a team assumption, not an organizer-provided fact, motivated by the January 12-February 8 test period and the absence of dates.

**Main risks.**

- The missing future fuel price creates an unknown exogenous driver.
- Appended weekly data may reveal distribution shift between the initial training set and later tasks.
- Rare price spikes and heavy tails can dominate RMSE, extreme-hour classification, and interval quality.

## 5. Goals and plan

The business goal is reliable information for two-day-ahead price decisions. The corresponding data-mining goal is a probabilistic forecast of 48 hourly `lmp` values, comprising point forecasts and calibrated 90% prediction intervals, evaluated with rolling-origin backtests that reproduce the information timing and four weekly task structure.

| CRISP-DM phase | Owner | Key readiness date |
| --- | --- | --- |
| [1. Business understanding](./) | Andrea Matulli (data) | Before model freeze on January 11, 2027 |
| [2. Data understanding](../2-data-understanding/) | Andrea Matulli (data) | Before model freeze on January 11, 2027 |
| [3. Data preparation](../3-data-preparation/) | Andrea Matulli (data) | Initial pipeline by January 11; refreshed each Tuesday during testing |
| [4. Modeling](../../machine-learning/4-modeling/) | Pietro Bertozzi (machine learning) | Candidate model frozen by January 11; updated for each weekly task |
| [5. Evaluation](../../machine-learning/5-evaluation/) | Pietro Bertozzi (machine learning) | Backtest complete by January 11; repeated before each weekly submission |
| [6. Deployment](../../machine-learning/6-deployment/) | Pietro Bertozzi (machine learning) | Weekly submissions due January 18 and 25, February 1 and 8; final package due February 15 |

## 6. References

1. [0-day-ahead project README](../../README.md).
2. [INFORMS ENRE Energy Analytics Challenge 2026-2027 rules](../../challenge-rules/rules.pdf).
3. [Challenge data description](../../challenge-data/description.txt).
4. Federal Energy Regulatory Commission, [Energy Markets](https://www.ferc.gov/sites/default/files/2026-06/Energy%20Markets_0.pdf).
5. Federal Energy Regulatory Commission, [Energy Primer: A Handbook of Energy Market Basics](https://www.ferc.gov/sites/default/files/2020-04/energy-primer_0.pdf).
6. U.S. Energy Information Administration, [U.S. wholesale day-ahead electricity prices rose in 2025 with higher natural gas prices](https://www.eia.gov/todayinenergy/detail.php?id=67106).
7. U.S. Energy Information Administration, [Alternative Policies in Power Generation and Energy Demand Markets](https://www.eia.gov/outlooks/aeo/IIF_battery/).
8. PJM Interconnection, [Locational Marginal Pricing](https://learn.pjm.com/three-priorities/buying-and-selling-energy/lmp).
9. Kostrzewski, M. and Kostrzewska, J., [The Impact of Forecasting Jumps on Forecasting Electricity Prices](https://doi.org/10.3390/en14020336), *Energies*, 2021.
10. U.S. Energy Information Administration, [Negative wholesale electricity prices occur in RTOs](https://www.eia.gov/todayinenergy/detail.php?id=6730).
11. U.S. Energy Information Administration, [Electricity demand changes in predictable patterns](https://www.eia.gov/todayinenergy/detail.php?id=4190).
12. Hyndman, R. J. and Athanasopoulos, G., [Forecasting: Principles and Practice - Evaluating the distributional forecast](https://otexts.com/fpp3/distaccuracy.html).
13. Weron, R., [Heavy-tails and regime-switching in electricity prices](https://doi.org/10.1007/s00186-008-0247-4), *Mathematical Methods of Operations Research*, 2009.
14. INFORMS ENRE, [About the Section on Energy, Natural Resources, and the Environment](https://connect.informs.org/energy-natural-resources-and-the-environment/about-us/about-enre).
15. PG&E, [Company profile](https://www.pge.com/en/about/company-information/company-profile.html).
16. Amperon, [About Amperon](https://www.amperon.co/about-us).
