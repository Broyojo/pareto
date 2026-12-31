"""List catalog models matched to an Epoch model from a different maker. Run after adding any source."""
import collections, re
import duckdb
from . import boards, data, extra, fetch, vals

SAME = [{"meta", "metaai"}, {"google", "googledeepmind", "deepmind"}, {"alibaba", "qwen"}, {"zai", "zaiorg", "zhipuai", "zhipu", "zaizhipuai"}, {"moonshot", "moonshotai"}, {"xai", "spacexai"},
        {"mistral", "mistralai"}, {"ai21", "ai21labs"}, {"zyphra"}]
key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    s, c, meta, _ = data.load(fetch.latest())
    find = extra.resolver(meta)
    org = {data.split(k)[0]: r.get("organization", "") for k, r in meta.items()}
    dev = collections.defaultdict(set)
    for m, i in duckdb.sql(f"select distinct model, model_id from '{fetch.DATA / 'catalog.parquet'}' where contains(model_id, '/')").fetchall():
        dev[m].add(i.split("/")[0])
    names = {(m, vals.ALIASES.get(m, m)) for _, m, *_ in vals.rows()} | {(m, m) for _, m, *_ in boards.rows()}
    bad = 0
    for raw, m in sorted(names):
        b = data.split(find(m, None))[0]
        for d in dev.get(raw, ()):
            o = [key(x) for x in org.get(b, "").split(",") if x]
            if o and not any(key(d) in x or x in key(d) or any({key(d), x} <= g for g in SAME) for x in o):
                bad += 1; print(f"{raw} [{d}] -> {b} [{org[b]}]")
    print(len(names), "names checked,", bad, "to look at")


if __name__ == "__main__":
    main()
