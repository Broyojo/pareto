"""Pace of progress: the record capability over time, and where it goes if the last two years' pace holds.

The rule was the best of five simple ones when each was asked to forecast from past dates (see backtest). The range is
its own past error plus how unsure we are of today's record, so it is only as good as three years of history."""
import datetime as dt
import numpy as np

YEAR = 365.2425
day = lambda s: dt.date.fromisoformat((s + "-01")[:10]).toordinal() / YEAR
iso = lambda y: dt.date.fromordinal(round(y * YEAR)).isoformat()

def records(d, skip=(), view="overall", only_open=False):
    out, hi = [], -np.inf
    for t, c in sorted(((t, c) for t, c in zip(d["timeline"], d["views"][view]["time"]) if c and t.get("line", 1) and t["ind"] >= 5 and not t["crowd"] and t["name"] not in skip and (t["open"] or not only_open)), key=lambda x: x[0]["date"]):
        if c[1] > hi:
            hi = c[1]
            out.append((day(t["date"]), c, t["name"]))
    return out

def level(R, y):
    return next((c[1] for x, c, _ in reversed(R) if x <= y), np.nan)

rate = lambda R, now, back=2: (level(R, now) - level(R, now - back)) / back

def backtest(R, now, h):
    """Forecast h years ahead from every second month since 2024: actual minus forecast."""
    cuts = [day(f"{y}-{m:02d}-01") for y in range(2024, 2030) for m in range(1, 13, 2)]
    e = np.array([level(R, c + h) - level(R, c) - h * rate(R, c) for c in cuts if c + h <= now])
    return e[np.isfinite(e)]   # some fields have no models two years before the first dates

def run(d, today, view="overall", only_open=False):
    now, R = day(today), records(d, (), view, only_open)
    r, (_, top, name) = rate(R, now), R[-1]
    own = (top[2] - top[0]) / 2.56
    err = {h: backtest(R, now, h) for h in (.5, 1.)}
    sd = {h: np.sqrt((e ** 2).mean()) for h, e in err.items()}
    # error grows from nothing today to the measured half-year and one-year misses
    pts = [(iso(now + h), level(R, now) + r * h, 1.28 * np.hypot(own, np.interp(h, [0, .5, 1], [0, sd[.5], sd[1.]]))) for h in np.linspace(0, 1, 13)]
    R0 = records(d, {name}, view, only_open)
    years = [str(y) for y in range(2023, int(today[:4]) + 1)]
    gain = lambda Q: {y: round(level(Q, min(now, day(f"{int(y)+1}-01-01"))) - level(Q, day(f"{y}-01-01")), 1) for y in years}
    return dict(points=[[a, round(m - w, 1), round(m, 1), round(m + w, 1)] for a, m, w in pts], rate=round(r, 1), record=name,
                without=round(level(R0, now) + rate(R0, now), 1), gains=gain(R), gains_without=gain(R0),
                miss=round(float(abs(err[1.]).mean()), 1), worst=round(float(abs(err[1.]).max()), 1), tests=len(err[1.]))

def people(d, today):
    """The typical human level, overall and by field, and when the best model passed it. Each comparison is the capability a model
    needs to match some people on one test. Kinds of people are pooled: who they were moves the middle far less than the kind of test."""
    now, start, rng, f = day(today), day(f"{today[:4]}-01-01"), np.random.default_rng(0), run(d, today)
    newest = f["record"]
    out = []
    for view in d["views"]:
        G = [h for h in d["humans"] if (not h.get("only") if view == "overall" else h["field"] == view)]
        if not G: continue
        by = {}
        for h in G: by.setdefault(h["url"], []).append(h["cap"][1])
        S, a, R = list(by.values()), np.array([h["cap"][1] for h in G]), records(d, view=view)
        boot = [np.median(np.concatenate([S[i] for i in rng.integers(len(S), size=len(S))])) for _ in range(1000)]
        mid = float(np.median(a))
        hit = next(((iso(x), n) for x, c, n in R if c[1] >= mid), None)
        pace = rate(R, now)
        won = lambda R, x: round(float((a < level(R, x)).mean()), 3)
        out.append(dict(view=view, tests=len(G), level=round(mid, 1), lo=round(float(np.quantile(boot, .1)), 1), hi=round(float(np.quantile(boot, .9)), 1),
                        date=hit and hit[0], model=hit and hit[1], expected=None if hit else iso(now + (mid - level(R, now)) / pace),
                        series=[[iso(x), won(R, x)] for x in [day(f'{y}-{m:02d}-01') for y in range(2023, int(today[:4]) + 1) for m in range(1, 13)] + [now] if x <= now],
                        before=won(R, start), won=won(R, now), without=won(records(d, {newest}, view), now), best=round(float(level(R, now)), 1)))
    e = np.array([h["cap"][1] for h in d["humans"] if h["tier"] == "expert" and h["kind"] == "knowledge" and not h.get("only")])
    R0 = records(d, {newest})
    return dict(rows=out, expert=dict(tests=len(e), before=round(float((e < level(R0, start)).mean()), 3), without=round(float((e < level(R0, now)).mean()), 3)))

def progress(d, today):
    """What changed: pace of the ten best models, gains by field, how far open models trail, and the price of a fixed capability."""
    now, year = day(today), int(today[:4])
    T, V = d["timeline"], d["views"]
    ok = lambda t, c: c and t["date"] and t["ind"] >= 5 and not t["crowd"]
    end = lambda y: min(now, day(f"{y+1}-01-01"))
    def top(x, k=10):
        a = sorted((c[1] for t, c in zip(T, V["overall"]["time"]) if ok(t, c) and day(t["date"]) <= x), reverse=True)[:k]
        return float(np.mean(a))
    def rec(view, keep=lambda t: True):
        return records(dict(timeline=[t for t in T if keep(t)], views=dict(overall=dict(time=[c for t, c in zip(T, V[view]["time"]) if keep(t)]))))
    gain = lambda R, y: round(float(level(R, end(y)) - level(R, day(f"{y}-01-01"))), 1)
    opened, closed = rec("overall", lambda t: t["open"]), rec("overall", lambda t: not t["open"])
    months = [f"{y}-{m:02d}-01" for y in range(year - 1, year + 1) for m in range(1, 13) if f"{y}-{m:02d}-01" <= today] + [today]
    lag = []
    for m in months:
        first = next((x for x, c, _ in closed if c[1] >= level(opened, day(m))), None)
        lag.append([m, 0 if first is None or first > day(m) else round((day(m) - first) * 12, 1)])
    # cheapest measured way to get a capability, as each model came out, at the costs we estimate today
    C = sorted((c["date"], c["cost"][1], v[1], c["name"]) for c, v in zip(d["configs"], V["overall"]["cap"]) if v and c["date"] and not c["thin"] and not c["est"] and c["n_costs"] >= 2)
    price = {}
    for want in (100, 105, 110, 115):
        price[want], best = [], np.inf
        for when, usd, cap, name in C:
            if cap >= want and usd < best:
                best = usd
                if price[want] and price[want][-1][0] == when: price[want].pop()
                price[want].append([when, float(f"{usd:.3g}"), name])
    led, R = {}, records(d)
    org = {t["name"]: t["org"] for t in T}
    for i, (x, _, n) in enumerate(R):
        e = R[i + 1][0] if i + 1 < len(R) else now
        led[org[n]] = led.get(org[n], 0) + max(0, e - max(x, day(f"{year}-01-01"))) * YEAR
    return dict(year=year, top10={y: round(top(end(y)) - top(day(f"{y}-01-01")), 1) for y in range(2023, year + 1)},
                fields=sorted(([v, gain(rec(v), year), gain(rec(v), year - 1)] for v in V if v != "overall"), key=lambda r: -r[1]),
                lag=lag, price=price, led={k: round(v) for k, v in led.items() if v >= 1 and k})
