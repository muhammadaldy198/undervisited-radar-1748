# Undervisited Radar Forecaster

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=badge)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1748/rank.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=badge)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/muhammadaldy198/undervisited-radar-1748/reward.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=badge)

A Python 3.13 (standard library only) program that reads one snapshot of game
records and ranks the eligible games (under 25,000 visits) most likely to pass
100,000 visits within the following 30 days.

## How it works

Each eligible game is scored by a ridge regression fitted on the public
practice snapshots. The model predicts `asinh(future_visits / 10000)` from 43
features: recent visit levels, log-growth slopes over several horizons,
momentum, spike and fade shape, favorites share, average session length, age,
and mechanistic 30-day projections that extrapolate the current growth rate
with geometric decay toward the platform drift. A game's margin is its
predicted future visits measured against the visits it still needs.

The platform drift — the median daily log growth of established games — also
identifies the kind of week: a strongly negative drift returns an empty list,
while quiet, normal and viral weeks cap the answer at 3, 6 and 10 picks, with
a margin threshold trimming weak tail picks outside confident viral weeks.

## Usage

The program reads `/input/<id>.in` and writes `/output/<id>.out`. It also
accepts explicit input and output paths as its two arguments:

```sh
python3 main.py input.in output.out
```

The answer is JSON of the form `{"ranked": ["g123", ...]}` with at most ten
eligible game ids, likeliest breakout first.

## License

MIT — see [LICENSE](LICENSE).
