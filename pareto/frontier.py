"""Fit, then compute the frontier with uncertainty -> out/frontier.json.

usage: frontier          everything we have (needs a GPU, or patience)
       frontier small    the vetted sources only
       frontier reuse    redo the output from the last fit (out/fit.pkl)
       frontier nomakers a check: without what companies report about their own models -> out/frontier_nomakers.json
"""
import re, collections, json, pickle, sys, numpy as np
from . import collected, data, explore, extra, fetch, model, wide

NEAR = 1.5   # "close enough": nothing as capable costs less than 1/1.5 as much
LEVEL_ORDER = {l: i for i, l in enumerate(model.LEVELS)}


def on_frontier(cap, cost):
    """draws x configs -> bool: nothing cheaper is at least as capable in that draw."""
    o = np.argsort(cost, 1)
    c = np.take_along_axis(cap, o, 1)
    best_before = np.concatenate([np.full((len(c), 1), -np.inf), np.maximum.accumulate(c, 1)[:, :-1]], 1)
    out = np.empty_like(c, bool)
    np.put_along_axis(out, o, c > best_before, 1)
    return out


def overpay(cap, cost):
    """cost (log) minus the cheapest cost among configs at least as capable."""
    o = np.argsort(-cap, 1)
    cheapest = np.minimum.accumulate(np.take_along_axis(cost, o, 1), 1)
    out = np.empty_like(cost)
    np.put_along_axis(out, o, cheapest, 1)
    return cost - out


# families whose models read text (or sound) only, unless the name says otherwise
TEXT_ONLY = re.compile(r"^(deepseek(?!.*(vl|v4\.1))|vicuna|glm-4(-plus|-9b|-32b|\.[567])(?!.*v\b)|chatglm|qwen(-|1|2|2\.5|3)?-?(max|plus|turbo|\d+(\.\d+)?b|coder|math|audio|next)|codeqwen|codellama|"
                       r"internlm(?!.*(xcomposer|vl))|(meta-)?llama-?(2|3|3\.1|3\.3|7b|13b|33b|65b)(-|$)|olmo|apertus-(8|70)b|hermes|mixtral|mistral-(7b|nemo)|phi-(2|3(\.5)?-(mini|small|medium)|4(-mini|-reasoning.*)?$)|"
                       r"(gpt-)?o3-mini|o1-mini|gpt-3\.5|gpt-4-(0613|1106|0314)|grok-(2-1212|3)|.*audio)", re.I)
IMAGE_NAME = re.compile(r"vl|visi|omni|llava|[\d.]v\b", re.I)


def sees(P, d):
    """Models that take images: as OpenRouter lists them, or else those with 1 in 25 of their benchmarks about vision
    (1 in 3 for a text-only family, whose vision offshoots do not always say so in the name)."""
    norm = lambda x: re.sub(r"[^a-z0-9]", "", re.sub(r"-(20\d\d-?\d\d-?\d\d|[01]\d[0-3]\d)$", "", x.lower().split("/")[-1].split(":")[0]))
    listed = {norm(r["id"]): "image" in r["architecture"]["input_modalities"] for r in json.loads((extra.latest() / "openrouter_models.json").read_text())["data"]}
    n, k = np.zeros(len(P["bases"])), np.zeros(len(P["bases"]))
    for b, _, v in {(P["base"][i], data.family(P["benches"][j]), P["bdom"][j] == d) for i, j in zip(P["si"], P["sj"])}:
        n[b] += 1
        k[b] += v
    plain = lambda x: bool(TEXT_ONLY.search(x.replace(" ", "-")) and not IMAGE_NAME.search(x))
    return {b for b, name in enumerate(P["bases"]) if listed.get(norm(name), k[b] >= (.35 if plain(name) else .04) * n[b])}

STATED = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

def called(config, r):
    """A name for people, always with the thinking level when one was stated."""
    name, level = data.split(config)
    name = r.get("display_name") or (config if level not in STATED + ("unknown",) else name)
    if level == "unknown":
        return re.sub(r" \([a-z]+\)$", "", name)
    if level not in STATED or re.search(rf"[(, ]{level}\)$", name) or level == "none" and name.endswith("(no thinking)"):
        return name
    return re.sub(rf" \(({'|'.join(STATED)}|unknown|unknown thinking|default)\)$", "", name) + f" ({level})"

def main():
    root = fetch.latest()
    extra_name = "_nomakers" if collected.NO_MAKERS else ""
    saved = fetch.DATA.parent / f"out/fit{extra_name}.pkl"
    if sys.argv[1:] == ["reuse"]:
        S, diag, P, scores, costs, meta, basket, side = pickle.loads(saved.read_bytes())
    else:
        if sys.argv[1:] == ["small"]:
            scores, costs, meta, basket, _ = extra.merge(*data.load(root), epoch_root=root)
            side, P = {}, model.prepare(scores, costs, weights=extra.WEIGHTS)
        else:
            scores, costs, meta, basket = wide.everything(root)
            scores, side = wide.split(scores)
            P = model.prepare(scores, costs)   # all sources count the same: hand-picked weights predicted no better (validate.py)
        for seed in range(3):   # a chain occasionally gets stuck; never use such a fit
            S, diag = model.fit(P, 1000, 800, seed=seed)
            if diag["ok"]:
                break
            print("not converged, again", {k: v for k, v in diag.items()}, file=sys.stderr, flush=True)
        else:
            raise SystemExit("did not converge")
        saved.write_bytes(pickle.dumps((S, diag, P, scores, costs, meta, basket, side)))
    meta = wide.sure_open(wide.looked_up(meta))   # here, so new dates need no new fit
    print(diag, file=sys.stderr)
    nb = len(P["bases"])
    first = np.array([np.flatnonzero(P["base"] == b)[0] for b in range(nb)])
    # Pin the scale to the vetted fit (100 = its average model, 10 = one SD): the models in caps.json keep the same
    # average and spread, so adding many small models doesn't move everyone else.
    caps = json.loads((fetch.DATA / "caps.json").read_text())
    g = S["cap"][:, first[[b in caps for b in P["bases"]]]]
    old = np.array([caps[b] for b in P["bases"] if b in caps])
    sd = g.std(1, keepdims=True) * 10 / old.std()
    m = g.mean(1, keepdims=True) - sd * (old.mean() - 100) / 10
    cutoff = f"{int(root.name[6:10]) - 1}{root.name[10:]}"
    # Typical task = geometric mean over kinds of task that recent models are still run on. Versions of one
    # benchmark count once.
    fams, seen = {}, {}
    for b in basket:
        if b in P["sources"]:
            fams.setdefault(data.family(b), []).append(P["sources"].index(b))
    for i, j in zip(P["ci"], P["cj"]):
        if (meta.get(P["configs"][i], {}).get("date") or "") >= cutoff:
            seen.setdefault(data.family(P["sources"][j]), set()).add(P["base"][i])
    fams = {f: js for f, js in fams.items() if len(seen.get(f, ())) >= 10}
    over = lambda x: np.mean([x[:, js].mean(1) for js in fams.values()], 0)[:, None]
    level = over(S["exp"])
    cost_all = S["spend"] + level + (over(S["csens"]) - 1) * S["ceff"][:, P["lvl"]]
    # scores not reported by the model's own maker, counting each benchmark family once
    others = wide.independent(root)
    seen_on = [set() for _ in P["bases"]]
    for i, j in zip(P["si"], P["sj"]):
        if not P["benches"][j].startswith(("Vendor", "PwC")):
            seen_on[P["base"][i]].add(data.family(P["benches"][j]))
    indep = np.array([len(f) if others(b) is None else min(others(b), len(f)) for b, f in zip(P["bases"], seen_on)])
    ncost = np.bincount(P["ci"][~P["price"]], minlength=len(P["configs"]))
    measured = np.isin(P["base"], P["base"][ncost > 0])
    priced = np.bincount(P["ci"][P["price"]], minlength=len(P["configs"])) > 0
    settled = ~np.isin(P["configs"], diag["unsettled"])
    # Sold cheaply because the buyer pays with training data (wide.SPELLED counts its scores as Muse Spark 1.3)
    settled &= ~np.char.endswith(np.char.lower(np.array(P["bases"], str)[P["base"]]), "-contributor")
    est = priced & ~measured   # cost estimated from list price alone
    nscore = np.array([P["n_scores"][c] for c in P["configs"]])
    lvl = np.array([data.split(c)[1] for c in P["configs"]])
    # Unknown effort can mix settings, so a model's stated levels stand for it. With none usable, unknown is all there is.
    usable = settled & (nscore >= 3) & ((ncost >= 1) | est)
    unknown = np.char.endswith(lvl.astype(str), "unknown")
    stated = np.isin(P["base"], P["base"][usable & ~unknown])
    cand = np.flatnonzero(usable & (~unknown | est | ~stated))
    info = [meta.get(P["configs"][i], {}) for i in cand]
    is_open = np.array([r.get("accessibility", "").startswith("Open") for r in info])
    recent = np.array([(r.get("date") or "") >= cutoff for r in info])
    cost = cost_all[:, cand]
    solid = indep[P["base"][cand]] >= 3   # only these can set the frontier; the rest are still shown
    q = lambda x, a: np.quantile(x, a, 0)
    grid = np.linspace(np.median(cost, 0).min(), np.quantile(cost, .998), 80)
    # The best-so-far lines need an exact date, and 20 benchmarks from a model whose date was looked up: many of those are
    # odd spellings with few scores, and the best of many noisy numbers is noise.
    dates = np.array([meta.get(c, {}).get("date") or "" for c in P["configs"]])
    tests = np.bincount([b for b, _ in {(P["base"][i], j) for i, j in zip(P["si"], P["sj"])}], minlength=nb)
    line = np.array([len(d) == 10 and (not meta.get(c, {}).get("looked") or tests[b] >= 20) for c, d, b in zip(P["configs"], dates, P["base"])])
    out = dict(snapshot=root.name[6:], diagnostics=diag, basket=list(fams), near=NEAR, grid=np.exp(grid).tolist(), views={},
               counts=dict(configs=len(P["configs"]), candidates=len(cand), scores=len(P["y"]), costs=len(P["z"]),
                           benchmarks=len(P["benches"]), cost_sources=len(P["sources"])),
               expense={s: float(np.exp(np.median(S["exp"][:, j] - level[:, 0]))) for j, s in enumerate(P["sources"])},
               configs=[dict(id=P["configs"][i], base=P["bases"][P["base"][i]], effort=lvl[i], rank=LEVEL_ORDER[lvl[i]],
                             name=called(P["configs"][i], r), org=r.get("organization", ""), date=r.get("date", ""),
                             open=bool(o), est=bool(est[i]), thin=bool(indep[P["base"][i]] < 3), n_scores=int(nscore[i]), n_costs=int(ncost[i]),
                             cost=np.exp(q(cost[:, k], [.1, .5, .9])).tolist(), line=int(line[i]))
                        for k, (i, r, o) in enumerate(zip(cand, info, is_open))])
    # capability over time: each model at its best effort level
    med, best = np.median(S["cap"], 0), {}
    for i in np.flatnonzero(settled & (nscore >= 3) & (dates > "")):
        if P["base"][i] not in best or med[i] > med[best[P["base"][i]]]:
            best[P["base"][i]] = i
    T = np.array(sorted(best.values(), key=lambda i: dates[i]))
    total = np.bincount(P["base"], nscore, len(P["bases"]))
    row = lambda c, n, crowd: dict(name=called(c, meta[c]), base=data.split(c)[0], org=meta[c].get("organization", ""), date=str(meta[c]["date"])[:10], ind=0 if crowd else int(indep[P["base"][P["configs"].index(c)]]),
                                   open=crowd or meta[c].get("accessibility", "").startswith("Open"), crowd=crowd, n=int(n))
    out["timeline"] = [row(P["configs"][i], total[P["base"][i]], False) | dict(line=int(line[i])) for i in T]
    # its cost at that level, if anything is known about the model's cost; guess: no one reported a cost at that very level
    known = np.isin(P["base"], P["base"][(ncost > 0) | priced])
    for t, i in zip(out["timeline"], T):
        if known[i]:
            t |= dict(cost=np.exp(q(cost_all[:, i], [.1, .5, .9])).round(5).tolist(), guess=bool(ncost[i] == 0))
    # People are fitted like models, but no single number describes them: a tier can be far behind models on one test and
    # far ahead on another. So show, for each test, the capability a model needs to match them.
    title = {s["source"]: s for s in collected.rows("sources.csv")}
    out["humans"] = []
    # humans_research.csv: looser comparisons (authors, best of three, best published methods), used for the AI research line only
    for r, only in [(r, None) for r in collected.rows("humans.csv")] + [(r, "research") for r in collected.rows("humans_research.csv")]:
        key = (collected.HUMANS[r["tier"]][0], r["board"])
        if r["board"] in P["benches"]:   # a score added since the fit is read off the same curve
            j, y = P["benches"].index(r["board"]), min(max(scores.get(key, float(r["score"])), .02), .98)   # at 98%+ the match is only a lower bound
            x = 100 + 10 * (S["diff"][:, j] + np.log(y / (1 - y)) / S["slope"][:, j] - m[:, 0]) / sd[:, 0]
            out["humans"].append(dict(tier=r["tier"], kind=r["kind"], field=only or data.domain(r["board"]), only=only, cap=np.quantile(x, [.1, .5, .9]).round(1).tolist(), top=y == .98,
                                      score=float(r["score"]), test=title[r["source"]]["title"], who=r["who"], n=r["n"], url=title[r["source"]]["url"]))
    # What people would cost on the typical task: their cost on a benchmark, divided by how expensive that benchmark is for models.
    out["human_cost"] = [dict(tier=t, source=s, usd=round(u, 2), minutes=round(x, 1),
                              typical=np.exp(q(np.log(u) - S["exp"][:, P["sources"].index(s)] + level[:, 0], [.1, .5, .9])).round(3).tolist())
                         for t, d in collected.human_costs().items() for s, (u, x) in d.items() if s in P["sources"]]
    # how hard each benchmark is: the capability at which the expected score is 50%
    taken = collections.Counter(j for _, j in {(P["base"][i], j) for i, j in zip(P["si"], P["sj"])})
    out["hard"] = {P["benches"][j]: [k, *np.quantile(100 + 10 * (S["diff"][:, j] - m[:, 0]) / sd[:, 0], [.1, .5, .9]).round(1).tolist()] for j, k in taken.items() if k >= 25}
    out["versus"] = collected.versus(scores, costs, meta)
    out["sources"] = [{k: s[k] for k in ("title", "url", "licence")} for s in collected.rows("sources.csv")]
    # fine-tunes: placed on the finished scale, overall view only
    placed, pick = model.place(P, S, side, {}) if side else ({}, [0])
    small = {c: 100 + 10 * (x - m[pick, 0]) / sd[pick, 0] for c, x in placed.items()}
    n_side = collections.Counter(c for c, _ in side)
    dated = [c for c in small if meta.get(c, {}).get("date")]
    out["timeline"] += [row(c, n_side[c], True) for c in dated]
    out["counts"] |= dict(models=len(P["bases"]), finetunes=len(small), dated=len(T) + len(dated), est=int(est[cand].sum()), side=len(side))
    ends = [f"{y}-12-31" for y in range(2023, int(root.name[6:10]))]
    images = sees(P, model.DOMS.index("vision"))
    for v in ["overall", *data.TABS]:
        c = S["cap"][:, cand]
        # a skill view only shows models with at least one real score in that skill
        d = model.DOMS.index(v) if v != "overall" else None
        tested = {P["base"][i] for i, j in zip(P["si"], P["sj"]) if d is None or P["bdom"][j] == d}
        if v == "vision":   # text-only models have results there too, on images turned into text
            tested &= images
        ok = np.array([P["base"][i] in tested for i in cand])
        if v != "overall":
            c = c + S["dev"][:, P["base"][cand], model.DOMS.index(v)]
        c = 100 + 10 * (c - m) / sd
        view = {"cap": q(c, [.1, .5, .9]).T.round(2).tolist()}
        ct = S["cap"][:, T] + (S["dev"][:, P["base"][T], d] if d is not None else 0)
        ct = 100 + 10 * (ct - m) / sd
        view["time"] = [r if P["base"][i] in tested else None for i, r in zip(T, q(ct, [.1, .5, .9]).T.round(1).tolist())]
        view["time"] += [np.quantile(small[c], [.1, .5, .9]).round(1).tolist() if v == "overall" else None for c in dated]
        day = np.array([r.get("date") or "" for r in info])
        for key, kind in (("past", ok & solid), ("past_open", ok & solid & is_open)):
            view[key] = {}
            for e in ends:   # the frontier as it stood at the end of each year
                k = kind & line[cand] & (day <= e)
                if k.sum() >= 5:
                    cc, kk = c[:, k], cost[:, k]
                    mid = np.median(np.stack([np.where(kk <= x, cc, -np.inf).max(1) for x in grid], 1), 0)
                    view[key][e[:4]] = [round(float(x), 2) if np.isfinite(x) else None for x in mid]
        for name, mask in (("all_any", ok), ("open_any", ok & is_open), ("all_recent", ok & recent), ("open_recent", ok & is_open & recent)):
            shown, mask = mask, mask & solid
            cc, kk = c[:, mask], cost[:, mask]
            env = np.stack([np.where(kk <= x, cc, -np.inf).max(1) for x in grid], 1)
            full = lambda x: (lambda a: (a.__setitem__(shown, 0.), a.__setitem__(mask, x), a.tolist())[2])(np.full(len(cand), None, object))
            view[name] = dict(p=full(on_frontier(cc, kk).mean(0).round(3)),
                              near=full((overpay(cc, kk) < np.log(NEAR)).mean(0).round(3)),
                              over=full(np.exp(np.median(overpay(cc, kk), 0)).round(2)),
                              env=[[None if not np.isfinite(e) else round(float(e), 2) for e in row]
                                   for row in np.quantile(env, [.1, .5, .9], 0, method="nearest").T])
        out["views"][v] = view
    (fetch.DATA.parent / f"out/frontier{extra_name}.json").write_text(json.dumps(out))
    if not extra_name:
        explore.dump(S, P, costs, meta, m, sd, cost_all, called, data.TABS, model.DOMS, images)
    for v in out["views"]:
        V = out["views"][v]
        print(f"\n== {v}: near >= .5")
        for k in sorted(range(len(cand)), key=lambda k: out["configs"][k]["cost"][1]):
            if (V["all_any"]["near"][k] or 0) >= .5:
                x = out["configs"][k]
                print(f"{x['id']:44s} cap {V['cap'][k][1]:6.1f} [{V['cap'][k][0]:.1f},{V['cap'][k][2]:.1f}]  "
                      f"${x['cost'][1]:8.3f} [{x['cost'][0]:.3f},{x['cost'][2]:.3f}]  near={V['all_any']['near'][k]:.2f} p={V['all_any']['p'][k]:.2f} {x['date']}{' EST' if x['est'] else ''} scores={x['n_scores']} costs={x['n_costs']}")


if __name__ == "__main__":
    main()
