#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads one snapshot JSON and ranks eligible games (visits < 25000) by their
chance of reaching 100000 visits within 30 days. The score is a ridge
regression (fitted offline on the public practice snapshots, weights below)
predicting asinh(future_visits / 10000); a game's margin is that prediction
minus asinh(visits_still_needed / 10000). Features capture the recent level,
log-growth slopes at several horizons, momentum, spike/fade shape, favorites
share and session length (staying power), age, mechanistic 30-day projections
under decaying growth, and the platform drift estimated from established
games. The drift also gates how many picks are made: a strongly negative
drift means an empty week, then caps of 3, 6 and 10 picks for quiet, normal
and viral weeks, with a margin threshold trimming weak picks.
"""

import json
import math
import os
import statistics
import sys

# Ridge intercept and coefficients, in the feature order built by features().
INTERCEPT = -30.088997
COEF = [-0.004503, 1.970522, 0.360634, 0.159544, 4.601475, -5.164788,
        -5.742789, 0.240047, -0.216615, 0.036940, 0.494790, 1.072981,
        1.376036, -4.027243, 0.045919, 0.537835, 0.024089, 0.009971,
        -0.315876, 0.610776, -1.521119, 3.136699, -0.717212, 0.250773,
        0.950690, 0.810046, 0.102592, -0.041687, -0.580319, -1.521119,
        0.992085, 0.574339, 1.131040, 1.165520, -0.031343, 2.013369,
        -0.181828, 0.242334, 0.648365, 0.105288, 0.118678, 0.287853,
        -0.357376]
MARGIN_THRESHOLD = -1.0


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def slope(ys, weights=None):
    """Least-squares slope of ys against 0..len(ys)-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    ws = weights if weights is not None else [1.0] * n
    sw = sum(ws)
    mx = sum(w * i for w, i in zip(ws, range(n))) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (i - mx) ** 2 for w, i in zip(ws, range(n)))
    if den <= 0:
        return 0.0
    return sum(w * (i - mx) * (y - my) for w, i, y in zip(ws, range(n), ys)) / den


def platform_drift(games):
    """Median daily log growth of established games, week two vs week one."""
    vals = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        if len(d) < 14:
            continue
        first = mean(d[:7])
        if first > 20:
            vals.append(math.log((mean(d[7:]) + 1) / (first + 1)) / 7)
    return statistics.median(vals) if vals else 0.0


def features(g, drift):
    daily = list(g["daily_visits"])
    d = [0] * (14 - len(daily)) + daily if len(daily) < 14 else daily[-14:]
    age = g["days_since_release"]
    visits = g["visits"]
    active = min(age, len(daily)) if len(daily) < 14 else min(age, 14)
    ad = daily[-active:] if active > 0 else daily[-1:]
    logs = [math.log(x + 1) for x in ad]
    sl = slope(logs)
    wsl = slope(logs, [1.6 ** i for i in range(len(logs))])
    sl7 = slope([math.log(x + 1) for x in ad[-7:]])
    half = max(1, len(ad) // 2)
    momentum = slope(logs[half:]) - slope(logs[:half])
    last3 = mean(d[-3:])
    last7 = mean(d[-7:])
    prev4 = mean(d[-7:-3])
    first7 = mean(d[:7])
    first3 = mean(ad[:3])
    last = d[-1]
    peak = max(ad) if ad else 0
    fav = clip(g["favorites"] / max(1, visits), 0, 0.25)
    sess = g["avg_session_min"]
    log_sess = math.log(max(sess, 0.1))
    need = max(1, 100000 - visits)
    level = max(last3, 1.0)
    level_need = math.log(level / (need / 30))

    def proj(g0, decay):
        total = 0.0
        cur = level
        growth = g0
        for _ in range(30):
            growth = drift + (growth - drift) * decay
            cur *= math.exp(clip(growth, -0.08, 0.30))
            total += cur
        return math.log(total + 1) - math.log(need)

    def proj_cap(g0, days):
        total = 0.0
        cur = level
        for t in range(30):
            if t < days:
                cur *= math.exp(clip(g0, -0.08, 0.30))
            total += cur
        return math.log(total + 1) - math.log(need)

    g0 = clip(wsl, -0.05, 0.25)
    diffs = [logs[i + 1] - logs[i] for i in range(len(logs) - 1)]
    vol = statistics.pstdev(diffs) if len(diffs) > 1 else 0.0
    up = mean([1.0 if x > 0 else 0.0 for x in diffs]) if diffs else 0.0
    if age >= 14:
        r7first = clip(math.log((last7 + 1) / (first7 + 1)), -2.5, 2.5)
    else:
        r7first = clip(math.log((last3 + 1) / (first3 + 1)), -2.5, 2.5)
    return [
        math.log1p(visits),
        math.log1p(last3),
        math.log1p(last7),
        math.log1p(last),
        clip(sl, -0.2, 0.4),
        clip(wsl, -0.2, 0.4),
        clip(sl7, -0.2, 0.4),
        clip(momentum, -0.3, 0.3),
        clip(math.log((last3 + 1) / (prev4 + 1)), -2, 2),
        r7first,
        clip(math.log((last + 1) / (last7 + 1)), -2, 2),
        clip(math.log((peak + 1) / (last7 + 1)), 0, 2.5),
        clip(math.log((last3 + 1) / (peak + 1)), -2.5, 0),
        fav,
        log_sess,
        fav * log_sess,
        math.log(age),
        1.0 if age < 14 else 0.0,
        1.0 if age <= 3 else 0.0,
        1.0 if age == 1 else 0.0,
        level_need,
        visits / 100000.0,
        clip(vol, 0, 1.5),
        up,
        clip(sl, -0.2, 0.4) * fav * 10,
        clip(sl, -0.2, 0.4) * log_sess,
        proj(g0, 0.97),
        proj(g0, 0.90),
        proj(g0, 0.80),
        math.log(30 * level / need),
        drift * 10,
        drift * clip(sl, -0.2, 0.4) * 100,
        math.log1p(first3),
        clip(math.log((last3 + 1) / (first3 + 1)), -2.5, 2.5),
        sess / 10.0,
        math.sqrt(fav),
        1.0 if age <= 7 else 0.0,
        math.log1p(sum(d)),
        clip(sl7, -0.2, 0.4) * math.log1p(last3),
        proj_cap(g0, 10),
        proj_cap(g0, 20),
        proj(clip(sl7, -0.05, 0.25), 0.90),
        proj(clip(sl, -0.05, 0.25), 0.90),
    ]


def margin(g, drift):
    pred = INTERCEPT + sum(c * x for c, x in zip(COEF, features(g, drift)))
    return pred - math.asinh(max(1, 100000 - g["visits"]) / 10000)


def ranked(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    scored = [(margin(g, drift), g["id"]) for g in games if g["visits"] < 25000]
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    top = scored[0][0]
    if drift < -0.016 and top < -0.65:
        return []
    if drift < -0.002:
        cap = 3
    elif drift < 0.012:
        cap = 6
    else:
        cap = 10
    confident_viral = drift > 0.018
    # In a confident viral week more than ten games break out, so filling
    # all ten slots can only help; elsewhere the margin threshold trims
    # weak tail picks whose denominator cost outweighs their hit chance.
    picks = []
    for score, gid in scored[:cap]:
        if picks and not confident_viral and score < MARGIN_THRESHOLD:
            continue
        picks.append(gid)
    return picks


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": ranked(snapshot)}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def main(argv):
    if len(argv) >= 3:
        solve_file(argv[1], argv[2])
        return 0
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                solve_file(os.path.join("/input", name),
                           os.path.join("/output", name[:-3] + ".out"))
            return 0
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": ranked(snapshot)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
