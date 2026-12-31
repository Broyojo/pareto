"""Smaller leaderboards from the catalog, one line each. None report costs.

Kaggle      Kaggle ran every model itself with one setup. Effort is not stated.
Left out: Kaggle's APEX-Agents, Agents' Last Exam and AutomationBench and vendors' GDP.pdf, which mix score scales.
LLM Stats   scores companies report for their own models: broad and recent, but self-chosen setups, so low weight.
"""
import collections, re
import duckdb
from .fetch import DATA

# catalog name -> (our name, skill, which tasks count: regex)
KAGGLE = {
    "terminal-bench.terminal-bench-v4": ("Terminal-Bench 4", "coding", "."),
    "scale-ai.swebenchpro-v2-leaderboard": ("SWE-bench Pro", "coding", "."),
    "frontiercs.frontiercs-2": ("FrontierCS 2", "coding", "."),
    "swe-bench.swe-bench-multilingual": ("SWE-bench Multilingual", "coding", "."),
    "kaggle.program-benchmark-score": ("ProgramBench", "coding", "."),
    "kaggle.autopatchbench-lite": ("AutoPatchBench", "coding", "."),
    "aisa-group.kaggle-posttrainbench-v1-2": ("PostTrainBench 1.2", "coding", "."),
    "jobbench.jobbench-v1": ("JobBench", "work", "."),
    "kaggle.tau3-banking": ("tau3 banking", "work", "."),
    "openai.healthbench-professional": ("HealthBench Pro", "work", "^openai-healthbench"),
    "surge-ai.gdp-pdf": ("GDP.pdf", "work", "held-out-task"),
    "surge-ai.dayjob": ("DayJob", "work", "held-out-task"),
    "spreadsheet-bench-team.spreadsheetbench-v2": ("SpreadsheetBench 2", "work", "."),
    "kaggle.osworld-2-1-binary-accuracy": ("OSWorld 2.1", "other", "."),
    "scale-ai.mcp-atlas": ("MCP Atlas", "other", "."),
    "google.facts": ("FACTS", "other", "^average$"),
    "llamaindex-org.parsebench": ("ParseBench", "other", "."),
    "llamaindex-org.extractbench": ("ExtractBench", "other", "leaderboard"),
    "deepmind.mrcr-v2": ("MRCR 128k", "other", "128k"),
    "charxiv.charxiv-reasoning-no-tool": ("CharXiv", "other", "."),
}
VENDOR = {
    "deepswe-1.1": ("DeepSWE", "coding"), "swe-bench-pro": ("SWE-bench Pro", "coding"), "nl2repo": ("NL2Repo", "coding"),
    "terminal-bench-4.0": ("Terminal-Bench 4", "coding"), "program-bench": ("ProgramBench", "coding"), "ramp-swe-bench-v2-bash": ("Ramp SWE", "coding"),
    "swe-bench-multilingual": ("SWE-bench Multilingual", "coding"), "frontiercode-1.1": ("FrontierCode", "coding"),
    "agents-last-exam": ("Agents' Last Exam", "work"), "automationbench": ("AutomationBench", "work"), "healthbench-professional": ("HealthBench Pro", "work"),
    "toolathlon": ("Toolathlon", "other"), "mcp-atlas": ("MCP Atlas", "other"), "osworld-verified": ("OSWorld Verified", "other"),
}
SKILL = {name: skill for name, skill, *_ in [*KAGGLE.values(), *VENDOR.values()]} | {"LiveBench": "other", "AutoRLBench": "coding"}
SAME = {"Terminal-Bench 4": "Terminal-Bench 4.1", "PostTrainBench 1.2": "PostTrainBench", "APEX-Agents 1.1": "APEX-Agents",
        "ProgramBench": "programbench", "tau3 banking": "tau banking"}   # near-copies of something we already have
WEIGHTS = {"Kaggle": .5, "Vendor": .25, "Board": .5}


def family(b):
    name = b.split(": ", 1)[1]
    return SAME.get(name, name)


def skill(b):
    return SKILL[b.split(": ", 1)[1]]


def rows(min_models=12):
    """Yield (benchmark, model name, effort or None, score 0-1). A model must have been run on 80% of a board's tasks."""
    T = f"'{DATA / 'catalog.parquet'}'"
    got = collections.defaultdict(dict)
    for key, (name, _, tasks) in KAGGLE.items():
        by = collections.defaultdict(dict)
        pre = f"kaggle.{key}"
        for b, m, s in duckdb.execute(f"select benchmark, model, score from {T} where collection = 'kaggle' and (benchmark = ? or starts_with(benchmark, ?)) order by retrieved", [pre, pre + "."]).fetchall():
            if re.search(tasks, b[len(pre) + 1:] or "."):
                by[m][b] = s
        most = max((len(v) for v in by.values()), default=0)
        got[f"Kaggle: {name}"] = {m: sum(v.values()) / len(v) for m, v in by.items() if len(v) >= .8 * most}
    for key, (name, _) in VENDOR.items():
        for m, s in duckdb.execute(f"select model, score from {T} where benchmark = ? order by length(model)", [f"llm_stats.{key}"]).fetchall():
            got[f"Vendor: {name}"][m] = s
    for key, name in (("livebench/overall", "LiveBench"), ("autorlbench.overall", "AutoRLBench")):
        for m, s in duckdb.execute(f"select model, score from {T} where benchmark = ? order by retrieved", [key]).fetchall():
            got[f"Board: {name}"][m] = s
    for b, v in got.items():
        if len(v) >= min_models:
            top = 100 if max(v.values()) > 1.5 else 1
            for m, s in v.items():
                e = re.search(r"-(low|medium|high|xhigh|max)-effort$|(?<=^deepseek-v4-pro)-(max)$|(?<=^deepseek-v4-flash)-(max)$", m.lower())
                yield b, re.sub(r"-thinking(-auto|-\d+k)?$", "", m[:e.start()]) if e else m, e and next(filter(None, e.groups())), min(max(s / top, 0), 1)
