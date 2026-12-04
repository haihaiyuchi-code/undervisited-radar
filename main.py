#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (one JSON object per file) from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out.

How it works, in plain terms:
  * A game can only break out if it has under 25,000 visits and can still
    reach 100,000 within 30 days, so it needs roughly (100000 - visits) / 30
    new visits a day. Very few games are anywhere near that pace today, so
    the question is which ones are *accelerating* into it.
  * Each eligible game gets a breakout probability from a small logistic
    model fitted on the twelve public practice snapshots. Its inputs are
    things a human scout would look at: how high daily visits already are,
    whether the second half of the last two weeks is stronger than the
    first, the slope of log daily visits, how often days grow versus fall,
    the favorites share and session length (staying power), how old the
    game is, and whether the recent days look like one spike or a steady
    climb. A lone spike is discounted; a steady climb with good retention
    is rewarded.
  * Separately, the whole week is sized up from platform-wide signals: how
    much total daily visits drifted up over the snapshot, what share of
    games are growing, and the median growth slope. A ridge model turns
    those four numbers into an expected breakout count for the week. That
    count drives two decisions: how long the shortlist should be (a quiet
    week with two expected breakouts gets a short list, a viral week gets
    ten), and whether to answer with an empty list at all. When the week
    looks too weak for anything to break out, an empty list is the answer
    that scores on a no-breakout week.
  * The shortlist length is picked by maximising the expected DCG score
    under the model's own probabilities, so extra guesses are only added
    while they are expected to help.

Everything is deterministic: fixed fitted weights, no randomness, no
network, pure standard library. The same input always yields the same
output bytes.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted weights.
#
# The game model is a logistic regression fitted (plain gradient descent,
# class weight 10 on breakouts, L2 3.0) on the 2,325 eligible games of the
# twelve public practice snapshots (68 breakouts). The week model is a
# ridge regression (L2 5.0) of log1p(breakout count) on four week-level
# signals, fitted on the same twelve weeks. Platt scaling calibrates the
# game logits into probabilities on the same training data.
# --------------------------------------------------------------------------

FEATURES = [
    "logr3", "logr7", "growth", "halfratio", "lslope", "logfav", "sess",
    "logvis", "logage", "spike", "lvar", "mono", "last_ratio",
    "r3_over_need", "logr3need", "fav_sess", "young", "old", "accel",
]

GAME_W = [
    0.571212, 0.450179, -0.707986, 0.55171, 0.750809, 0.606285, 0.210196,
    0.236688, -0.181635, -0.940077, -0.410462, 0.003972, 0.100642,
    -0.325181, 0.536072, -0.035979, 0.15796, -0.680292, 0.694648,
]
GAME_B = -3.483029
GAME_MU = [
    4.750243, 4.767969, 0.044599, 0.170811, 0.014945, -3.112624,
    13.718151, 8.060291, 3.572775, 1.766676, 0.17694, 0.502229, 1.009326,
    0.103962, -3.295542, -3.986687, 0.127312, 0.32, -0.017051,
]
GAME_SD = [
    1.56017, 1.549517, 0.589682, 0.636419, 0.085962, 0.591373, 7.252476,
    1.31499, 1.581743, 2.323061, 0.325371, 0.200347, 0.291322, 0.170338,
    1.59132, 1.820253, 0.333322, 0.466476, 0.292231,
]
PLATT_A = 1.288136297497028
PLATT_B = -2.1819318762775293

# Week model: coefficients for [drift, frac_growth, frac_half, med_lslope,
# intercept], with the four signals standardised by WEEK_MU / WEEK_SD.
WEEK_COEF = [0.089795, 0.283422, 0.287995, 0.219366, 1.448168]
WEEK_MU = [1.23734, 0.135156, 0.238783, 0.003138]
WEEK_SD = [0.209657, 0.066025, 0.088041, 0.016389]

DCG_W = [1.0 / math.log2(i + 2) for i in range(10)]


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 700 else 1.0
    ex = math.exp(x) if x > -700 else 0.0
    return ex / (1.0 + ex)


def game_features(g):
    """Per-game signals. Tolerant of short daily histories and missing fields."""
    daily = g.get("daily_visits") or []
    daily = [float(v) for v in daily]
    age = int(g.get("days_since_release") or 1)
    if age < 1:
        age = 1
    visits = float(g.get("visits") or 0)
    fav_raw = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0.0)
    if sess > 30.0:
        sess = 30.0
    if sess < 0.0:
        sess = 0.0

    n = len(daily)
    act = age if age < n else n
    rec = daily[len(daily) - act:] if act > 0 else daily

    def mean_last(k):
        w = rec[len(rec) - k:] if len(rec) >= k else rec
        return sum(w) / len(w) if w else 0.0

    r3 = mean_last(3)
    r7 = mean_last(7)

    half = len(rec) // 2
    if half > 0 and len(rec) - half > 0:
        fh = sum(rec[:half]) / half
        sh = sum(rec[half:]) / (len(rec) - half)
    else:
        fh = r7
        sh = r7
    halfratio = math.log((sh + 5.0) / (fh + 5.0))

    if len(rec) >= 6:
        prev = sum(rec[-6:-3]) / 3.0
        growth = math.log((r3 + 5.0) / (prev + 5.0))
    elif len(rec) >= 4:
        prev = sum(rec[:-3]) / max(1, len(rec) - 3)
        growth = math.log((r3 + 5.0) / (prev + 5.0))
    else:
        growth = 0.0

    pts = [(i, math.log(v + 1.0)) for i, v in enumerate(rec) if v > 0]
    if len(pts) >= 3:
        m = len(pts)
        mx = sum(p[0] for p in pts) / m
        my = sum(p[1] for p in pts) / m
        den = sum((p[0] - mx) ** 2 for p in pts)
        lslope = (
            sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
        )
        logs = [p[1] for p in pts]
        lmean = sum(logs) / len(logs)
        lvar = sum((v - lmean) ** 2 for v in logs) / len(logs)
    else:
        lslope = 0.0
        lvar = 0.0

    inc = 0
    tot = 0
    for a, b in zip(rec, rec[1:]):
        if a > 0 and b > 0:
            tot += 1
            if b >= a:
                inc += 1
    mono = inc / tot if tot else 0.0

    mx7 = max(rec[-7:]) if rec else 0.0
    spike = mx7 / r3 if r3 > 1.0 else 0.0

    fav = fav_raw / visits if visits > 0 else 0.0
    favc = fav
    if favc < 0.01:
        favc = 0.01
    if favc > 0.15:
        favc = 0.15
    logfav = math.log(favc)

    need = (100000.0 - visits) / 30.0
    if need < 1.0:
        need = 1.0

    return {
        "logr3": math.log1p(r3),
        "logr7": math.log1p(r7),
        "growth": growth,
        "halfratio": halfratio,
        "lslope": lslope,
        "logfav": logfav,
        "sess": sess,
        "logvis": math.log1p(visits),
        "logage": math.log(age),
        "spike": spike,
        "lvar": lvar,
        "mono": mono,
        "last_ratio": (rec[-1] / r3) if rec and r3 > 1.0 else 0.0,
        "r3_over_need": r3 / need,
        "logr3need": math.log1p(r3) - math.log(need),
        "fav_sess": logfav * sess / 10.0,
        "young": 1.0 if age <= 4 else 0.0,
        "old": 1.0 if age > 90 else 0.0,
        "accel": math.log((r3 + 5.0) / (r7 + 5.0)),
    }


def game_probability(feat):
    logit = GAME_B
    for i, name in enumerate(FEATURES):
        sd = GAME_SD[i]
        logit += GAME_W[i] * (feat[name] - GAME_MU[i]) / sd
    return _sigmoid(PLATT_A * logit + PLATT_B)


def week_signals(games):
    """Platform-wide signals: drift, share of growers, median log slope."""
    if not games:
        return [1.0, 0.0, 0.0, 0.0]
    width = 0
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) > width:
            width = len(d)
    if width == 0:
        return [1.0, 0.0, 0.0, 0.0]
    tot = [0.0] * width
    for g in games:
        d = g.get("daily_visits") or []
        for i, v in enumerate(d):
            tot[i] += float(v)
    half = width // 2
    first = sum(tot[:half])
    second = sum(tot[half:])
    drift = second / first if first > 0 else 1.0

    elig = [g for g in games if float(g.get("visits") or 0) < 25000]
    if not elig:
        return [drift, 0.0, 0.0, 0.0]
    grows = 0
    halves = 0
    slopes = []
    for g in elig:
        f = game_features(g)
        if f["growth"] > 0.3:
            grows += 1
        if f["halfratio"] > 0.3:
            halves += 1
        slopes.append(f["lslope"])
    slopes.sort()
    med = slopes[len(slopes) // 2]
    return [drift, grows / len(elig), halves / len(elig), med]


def expected_breakouts(signals):
    z = [(signals[i] - WEEK_MU[i]) / WEEK_SD[i] for i in range(4)]
    pred = WEEK_COEF[4]
    for i in range(4):
        pred += WEEK_COEF[i] * z[i]
    # log1p scale; keep the count inside a sane range so an odd week
    # (for example the tiny 2-game example) cannot explode the estimate.
    if pred < 0.0:
        pred = 0.0
    if pred > math.log1p(20.0):
        pred = math.log1p(20.0)
    return math.expm1(pred)


def choose_k(probs, exp_nbo):
    """Pick the shortlist length (0..10) maximising expected DCG.

    probs are the top candidates' breakout probabilities, best first.
    k = 0 scores 1 only when nothing breaks out, which happens with
    probability exp(-exp_nbo) under a Poisson view of the week.
    """
    p0 = math.exp(-exp_nbo) if exp_nbo > 0 else 1.0
    best_k = 0
    best_v = p0
    n_den = max(0, min(int(round(exp_nbo)), 10))
    for k in range(1, min(10, len(probs)) + 1):
        gain = 0.0
        for i in range(k):
            gain += probs[i] * DCG_W[i]
        n = k if k > n_den else n_den
        den = sum(DCG_W[:n]) if n > 0 else 1.0
        val = (1.0 - p0) * gain / den
        if val > best_v:
            best_v = val
            best_k = k
    return best_k


def rank_snapshot(data):
    games = data.get("games") or []
    scored = []
    seen = set()
    for g in games:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        try:
            visits = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        feat = game_features(g)
        scored.append((game_probability(feat), gid))
    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    exp_nbo = expected_breakouts(week_signals(games))
    probs = [p for p, _ in scored[:10]]
    k = choose_k(probs, exp_nbo)
    return [gid for _, gid in scored[:k]]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ranked = rank_snapshot(data if isinstance(data, dict) else {})
    except Exception:
        ranked = []
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main(argv):
    # The grader mounts the case at /input and collects /output; under the
    # local process driver those mounts are stand-in directories named by
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR. Explicit arguments win.
    if len(argv) >= 3:
        in_dir, out_dir = argv[1], argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        if not os.path.isdir(in_dir) and os.path.isdir("input"):
            in_dir, out_dir = "input", "output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
