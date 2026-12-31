"""Everything else in the catalog: ~all public boards, community Kaggle benchmarks, old open-model leaderboards.

Each board becomes one score per model. Everything goes in unless it can't be used: boards where more capable
models score worse (rank correlation below MIN_R over 8+ shared models), and non-language models. The fit learns how
informative each board is. Safety, bias and privacy boards measure behaviour more than ability, so they get a low weight.
"""
import collections, csv, functools, json, math, re, statistics
import duckdb
from . import data, boards, collected, community, measured
from .fetch import DATA

MIN_R, MIN_MODELS = 0, 5
WEIGHTS = {"Wide": .5, "Community": .15, "Behaviour": .1, "PwC": .25, "Price": 1}
SKIP = re.compile(r"^(vals-ai|matharena|weatherbench2|artificial.*)$")   # the first two are already in
SKIP_BENCH = re.compile(r"[-_.]aa([-_.]|$)|text_to_image|image_edit|to_video|latency|interrupt|yield|cost|_rank$|time_seconds|length|swe-bench-verified-leaderboard", re.I)
BEHAVIOUR = re.compile(r"^(helm_air_bench|helm_safety|aixamine_(safety|over|fairness|jailbreak|model_data).*|euaio.*|agentharm|suicide.*|self-recog.*)$")
BEHAVE_BENCH = re.compile(r"refus|harm|toxic|bias|sorry|advbench|safety|do-not-answer|or-bench|orsc|civil|jailbreak|sycophan|truthful", re.I)
# each row of these collections is its own benchmark, down to this many name parts
SPLIT = {"hfopenllm_v2": 9, "helm_lite": 9, "helm_classic": 9, "helm_capabilities": 9, "lm-harmony": 2, "open-medical-llm": 2, "llm-stats": 9,
         "openeval": 2, "wild": 2, "swissai_apertus_evals": 1, "aixamine_hallucination": 1, "aixamine_adversarial_robustness": 1,
         "aixamine_code_security": 1, "aixamine_ood_robustness": 1, "aixamine_cybersecurity_knowledge": 1, "bfcl": 9, "helm_safety": 9, "aixamine_safety_alignment": 1, "aixamine_over_refusal": 1, "aixamine_fairness_bias": 1, "aixamine_jailbreak": 1, "aixamine_model_data_privacy": 1, "reward-bench": 9, "reward-bench-2": 9, "judgebench": 9, "arena": 9, "livebench": 2, "tau-bench": 3}
# the same benchmark under different names shares one benchmark's weight
SAME = [(r"^ugi ", "UGI"), (r"swe.?rebench", "swe-rebench"), (r"kotlin.?bench", "kotlinbench"), (r"video.?index", "videoindex"), (r"autoscibench", "autoscibench"), (r"gamexpert", "gamexpert"), (r"finrisk", "finrisk"), (r"soohak", "soohak"), (r"polaris.?bench", "polarisbench"), (r"benchharness", "benchharness"), (r"omnistep", "omnistep"), (r"paper able", "able"), (r"egopath", "egopath"), (r"^paper latam|^latam", "latam"), (r"deep.?swe", "DeepSWE"), (r"frontier.?math.*tier.?4", "fm4"), (r"anli|adversarial.?nli", "ANLI"), (r"\.arc$| arc$|arc.?ai2|ai2.?arc", "oldqa"), (r"aider", "Aider polyglot"), (r"critpt", "CritPt v2"),
        (r"exploit.?bench", "ExploitBench"), (r"frontier.?swe", "FrontierSWE"), (r"frontier.?code", "FrontierCode"), (r"lambada", "LAMBADA"), (r"trivia.?qa", "TriviaQA"),
        (r"matharena|arxiv.?math", "MathArena arxivmath"), (r"proof.?bench", "ProofBench"), (r"deep.?research.?bench", "DeepResearch Bench"), (r"cursor.?bench", "CursorBench"),
        (r"weird.?ml", "weird"), (r"simple.?bench", "SimpleBench"), (r"remote.?labor|\brli\b", "Remote Labor Index"), (r"metr.?time|time.?horizon", "METR Time Horizons"),
        (r"agent.?company", "The Agent Company"), (r"balrog", "Balrog"), (r"mirror.?code", "MirrorCode"), (r"super.?glue", "SuperGLUE"), (r"geo.?bench", "GeoBench"), (r"fiction.?live", "Fiction.LiveBench"),
        (r"gso", "GSO-Bench"), (r"vpct", "VPCT"), (r"cad.?eval", "CadEval"), (r"cl.?bench", "cl"), (r"terminal.?bench.?science", "terminal-bench-science"), (r"gpqa", "GPQA diamond"), (r"mmlu.?pro", "mmlu-pro"), (r"global.?mmlu|mmlu.*(_[a-z]{2,3}$)|multiloko|mgsm", "multilingual"), (r"mmlu", "MMLU"),
        (r"ifeval", "ifeval"), (r"gsm", "GSM8K"), (r"livecodebench|\blcb", "lcb"), (r"swe-?bench.?pro(?!max)", "SWE-bench Pro"), (r"swe-?bench.?verified", "swebench"),
        (r"humanity|^hle", "hle"), (r"simpleqa", "SimpleQA Verified"), (r"hellaswag|winogrande|piqa|openbook|arc.?(c|e|challenge|easy)\b|boolq|commonsense", "oldqa"),
        (r"math.?(500|level|mc)|^math$|hendrycks.?math", "MATH level 5"), (r"omni.?math", "omnimath"), (r"aime", "OTIS Mock AIME 2024-2025"), (r"bbh|big(?!o).?bench", "BBH"), (r"bbeh", "bbeh"), (r"musr", "musr"),
        (r"scicode", "SciCode"), (r"browsecomp", "browsecomp"), (r"charxiv", "CharXiv"), (r"mrcr", "MRCR 128k"), (r"facts", "FACTS"), (r"livebench", "LiveBench"),
        (r"terminal.?bench.?(v?4)", "Terminal-Bench 4.1"), (r"terminal.?bench", "Terminal Bench"), (r"healthbench", "HealthBench Pro"), (r"med(qa|mcqa)|medical", "medqa"),
        (r"alpaca", "alpacaeval"), (r"humaneval|mbpp", "humaneval"), (r"osworld", "osw"), (r"tau.?(bench|2|3)", "tau banking"), (r"frontier.?math", "fm"), (r"arc.?agi", "arc"),
        (r"mcp.?atlas", "MCP Atlas"), (r"cybench", "Cybench"), (r"apex.?agents", "APEX-Agents"), (r"posttrain", "PostTrainBench"), (r"program.?bench", "programbench"), (r"gdpval", "GDPval")]
SKILLS = [("coding", r"cod(e|ing)|swe|terminal|program|humaneval|mbpp|debug|backend|sql|cyber|cwe|usaco|core.?bench|livecode|lcb|brainf|software"),
          ("math", r"math|gsm|aime|gpqa|arithmetic|physics|theorem|proof|olymp"),
          ("work", r"legal|law|lexam|med(qa|mcqa|ical|icine)|clinical|financ|account|health|tax|consult|banking|office|spreadsheet|equity|workbench|cowork|\bcrm")]


def _alternatives(p):
    """A pattern's top-level alternatives: 'a|b(c|d)' -> 'a', 'b(c|d)'."""
    out, depth = [""], 0
    for ch in p:
        depth += (ch == "(") - (ch == ")")
        if ch == "|" and not depth:
            out.append("")
        else:
            out[-1] += ch
    return out


# Matches start at a word, so AgencyBench is not Cybench; translations with a letter in front are the exceptions.
SAME = [(r"\b(j|m|a|afri)mmlu\b|\bafrimmlu", "MMLU"), (r"jhumaneval", "humaneval"), (r"jcommonsenseqa", "oldqa"), (r"theagentcompany", "The Agent Company")] + [
    ("|".join(q if q[0] in "^\\ " else r"(?<![a-z])" + q for q in _alternatives(p)), f) for p, f in SAME]


def family(b):
    name = re.sub(r"^((?:paper )?)direct-answer-", r"\1", b.split(": ", 1)[1].lower() if not b.startswith("Community") else b.split(": ", 1)[1])
    if b.startswith("Community"):
        return next((f for p, f in SAME if re.search(p, name.lower().split(".")[-1])), name)
    # otherwise the last part of the name: 'llm_stats.ifbench' and 'instruction_following.ifbench' are one benchmark,
    # and so are versions ('mmbench-v1.1')
    last = re.split(r"[ /]|\.(?!\d)", re.sub(r"(?<=.)[-_ ]?v?\d+(\.\d+)+$", "", name))[-1]
    return next((f for p, f in SAME if re.search(p, name)), re.sub(r"[^a-z0-9]", "", last))


def skill(b):
    f, name = family(b), b.lower()
    known = next((d for d, bs in data.DOMAINS.items() if f in bs), None) or boards.SKILL.get(f)
    return known or next((s for s, p in SKILLS if re.search(p, name)), "other")


# ---- model names

ORDER = {"it": "instruct", "inst": "instruct", "nvidia": "", "moonshotai": "", "microsoft": "", "tencent": "", "ibm": "", "cohere": "", "bytedance": "", "nvfp": "",
         "preview": "", "latest": "", "hf": "", "fp8": "", "turbo.": "turbo", "fc": "", "prompt": "", "cloud": "", "default": "",
         "claude": "", "meta": "", "google": "", "openai": "", "mistralai": "", "the": "", "v": ""}


@functools.cache
def key(name, date=False):
    """Order-free key: 'claude-4-1-opus-20250805' and 'Claude Opus 4.1' agree."""
    n = name.split("/")[-1].lower()
    n = re.sub(r"[-_ ](fp8|fp16|bf16|nvfp4|int[48]|awq|gptq|nf4|4bit|8bit|hf|basic|original)\b", "", n)   # same weights, different packaging
    n = re.sub(r"(?<=\d)p(?=\d)", ".", n)   # "glm-4p7"
    n = re.sub(r"(?<=[a-z])\+(?![a-z0-9])", " plus ", n)   # Command A+ is not Command A
    n = re.sub(r"\bllava[-_ ]?video", "llavavideo", re.sub(r"video[-_ ]?llava", "videollava", n))   # two different models
    n = re.sub(r"(?<=\d)v(?![a-z\d])", " vision", n)   # GLM-4.6V is not GLM-4.6
    n = re.sub(r"(instruct)[-_ ]turbo|turbo[-_ ](?=\d+b)", r"\1 ", n)
    d = re.search(r"20\d\d-?\d\d-?\d\d", n)
    n = re.sub(r"20\d\d-?\d\d-?\d\d", " ", n)
    n = re.sub(r"(?<![\d.])(\d{1,2})[-_](\d)(?![\d.]|b\b)", r"\1.\2", n)
    n = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", n)
    t = [re.sub(r"\.0$", "", ORDER.get(t, t)) for t in re.split(r"[^a-z0-9.]+", n)]
    return " ".join(sorted(x for x in t if x)) + (" @" + d[0].replace("-", "") if d and date else "")


# same model, different spelling (left: as it appears on some board)
def nemotron(name):
    """Nvidia's report describes Nemotron 3.5 Super as a vision-language model, so 'Super' and 'Super VL' are one model."""
    if re.fullmatch(r"(?i)(nvidia[- ])?nemotron[- ]3\.5[- ](super([- ]vl)?|vl(?=[- ]120b))([- ]120b)?([- ]a(12|20)b)?([- ]bf16)?", name): return "nemotron-3.5-super-vl"
    if re.fullmatch(r"(?i)(nvidia[- ])?nemotron[- ]3\.5[- ]lightning([- ]30b)?([- ]a3b)?([- ]bf16)?", name): return "nemotron-3.5-lightning"
    return name
SPELLED = {"Minimax-2.7": "MiniMax-M2.7", "Muse-Spark-1.3-Contributor": "muse-spark-1.3", "Hunyuan hy4": "hy4-preview", "DeepSeek-V3.2-Reasoner": "deepseek-v3.2", "Nemotron Super 3 120B": "nemotron-3-super", "nemotron-3-super-120b-a12b": "nemotron-3-super",
           "Qwen3-Coder-480B": "Qwen3-Coder-480B-A35B-Instruct", "Nemotron-3-Nano": "nemotron-3-nano-30b-a3b", "Mixtral Instruct 8x22B": "Mixtral-8x22B-Instruct-v0.1", "Mixtral Instruct 8x7B": "Mixtral-8x7B-Instruct-v0.1", "Mixtral 8x22B": "Mixtral-8x22B-v0.1",
           "Mistral 7B Instruct": "Mistral-7B-Instruct-v0.3", "Snowflake Arctic Instruct": "Arctic Instruct", "deepseek-v3p2": "DeepSeek-V3.2", "claude-instant-v1": "claude-instant-1",
           "perplexity-sonar-pro": "sonar-pro", "open-mistral-nemo": "Mistral-Nemo-Instruct-2407", "Mistral NeMo 2402": "Mistral-Nemo-Instruct-2407", "davinci 175B": "davinci", "curie 6.7B": "curie",
           "babbage 1.3B": "babbage", "ada 350M": "ada", "Amazon Nova Micro": "nova-micro", "Amazon Nova Lite": "nova-lite", "Amazon Nova Pro": "nova-pro", "nova-micro-v1:0": "nova-micro",
           "nova-lite-v1:0": "nova-lite", "nova-pro-v1:0": "nova-pro", "BLOOM 176B": "bloom", "Granite 3.3 8B Instruct": "granite-3.3-8b-instruct", "IBM Granite 3.3 8B Instruct": "granite-3.3-8b-instruct",
           "Granite-4.0-H-Small": "IBM Granite 4.0 Small", "Llama 4 Maverick 17Bx128E Instruct FP8": "Llama-4-Maverick-17B-128E-Instruct", "Llama 4 Scout 17Bx16E Instruct": "Llama-4-Scout-17B-16E-Instruct",
           "llama4-maverick-instruct-basic": "Llama-4-Maverick-17B-128E-Instruct", "nemotron-lightning-3p5-30b-a3b": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B", "Grok 4.20 Reasoning": "Grok 4.20",
           "grok-code-fast-1-0825": "grok-code-fast-1", "c4ai-command-r-plus-08-2024": "command-r-plus-08-2024", "c4ai-command-r-08-2024": "command-r-08-2024", "Ergo": "ergo-1.0", "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": "nemotron-3.5-super-vl", "GPT-4 Turbo 1106 preview": "gpt-4-1106-preview", "Mixtral 8x7B 32K seqlen": "Mixtral-8x7B-v0.1"}
# public announcement dates for models no source dates
KNOWN = {"J1-Jumbo v1 178B": "2021-08-11", "J1-Grande v1 17B": "2021-08-11", "J1-Large v1 7.5B": "2021-08-11", "J1-Grande v2 beta 17B": "2022-10-01", "Jurassic-2 Jumbo 178B": "2023-03-09",
         "Jurassic-2 Grande 17B": "2023-03-09", "Jurassic-2 Large 7.5B": "2023-03-09", "Luminous Base 13B": "2022-04-14", "Luminous Extended 30B": "2022-04-14", "Luminous Supreme 70B": "2022-08-15",
         "TNLG v2 530B": "2021-10-11", "TNLG v2 6.7B": "2021-10-11", "Anthropic-LM v4-s3 52B": "2021-12-01", "GLM 130B": "2022-08-04", "YaLM 100B": "2022-06-23", "UL2 20B": "2022-05-10", "T0pp 11B": "2021-10-15",
         "Alpaca 7B": "2023-03-13", "LLaMA 30B": "2023-02-24", "PaLM-2 Bison": "2023-05-10", "PaLM-2 Unicorn": "2023-05-10", "Codestral": "2024-05-29", "Mistral Medium": "2023-12-11", "Mistral Medium 3": "2025-05-07",
         "Arctic Instruct": "2024-04-24", "command-r-plus": "2024-04-04", "command-a-03-2025": "2025-03-13", "command-a-reasoning-08-2025": "2025-08-21", "gemini-1.0-pro-002": "2024-02-15", "kimi-k2": "2025-07-11",
         "GLM-4-32B-0414": "2025-04-14", "GLM-4-9B-0414": "2025-04-14", "cogito-v1-preview-llama-3B": "2025-04-08", "cogito-v1-preview-llama-8B": "2025-04-08", "cogito-v1-preview-qwen-14B": "2025-04-08",
         "cogito-v1-preview-qwen-32B": "2025-04-08", "SmolLM3-3B": "2025-07-08", "EuroLLM-9B-Instruct": "2024-12-02", "OLMo-2-0325-32B-Instruct": "2025-03-13", "olmo-2-1124-13b-instruct": "2024-11-26",
         "Falcon-H1-7B-Instruct": "2025-05-21", "Falcon-H1-1.5B-Instruct": "2025-05-21", "jamba-mini-1.6": "2025-03-06", "jamba-large-1.6": "2025-03-06", "Jamba Instruct": "2024-05-02", "Qwen1.5 72B": "2024-02-04",
         "gpt2-medium": "2019-05-03", "gpt2-large": "2019-08-20", "gpt2": "2019-02-14", "nova-micro": "2024-12-03", "nova-lite": "2024-12-03", "nova-pro": "2024-12-03", "claude-instant-1": "2023-03-14",
         "Gemini 2.0 Flash Experimental": "2024-12-11", "grok-code-fast-1": "2025-08-28", "Phi-3 14B": "2024-05-21", "IBM Granite 4.0 Small": "2025-10-02", "IBM Granite 4.0 Micro": "2025-10-02"}


# "-32k" is a thinking budget on these models and a context length on others
CLAUDE, LABEL = re.compile(r"claude|gemini", re.I), {"budget": "context variant"}


def aliases():
    """Models sold under one name and released under another ("Mistral 5 Nano" is NemoChonk-Nano-95B-A7B): {key of the
    Hugging Face name: selling name}, from the links in OpenRouter's list."""
    from . import extra
    out = {}
    for r in json.loads((extra.latest() / "openrouter_models.json").read_text())["data"]:
        h, sold = r.get("hugging_face_id"), r["id"].split(":")[0]
        if h and key(h) != key(sold):
            out.setdefault(key(h), sold.split("/")[-1])
    return out


MOVING = {"deepseek-chat", "deepseek-reasoner"}   # names that have meant different versions over time


JOINED = {}   # {other spelling: the name kept}, filled by join()


@functools.cache
def sizes(name):
    """('nemotron-3-super-120b-a12b') -> (key without sizes, '120', '12'): total and active billions of weights."""
    n = re.sub(r"(?<=\d)p(?=\d)", ".", name.split("/")[-1].lower())
    a = re.search(r"(?<![a-z])a(\d+(?:\.\d+)?)b(?![a-z])", n)
    n = n.replace(a[0], " ") if a else n
    m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)([bt])(?![a-z])", n)
    n = n.replace(m[0], " ") if m else n
    return key(n), m and f"{float(m[1]) * (1000 if m[2] == 't' else 1):g}", a and a[1]


def tuned(name, others=()):
    """Papers write 'Llama-3.1-8B' for the chat version, unless they also list that one next to it."""
    if not re.search(r"(?<![\w.])\d+(\.\d+)?b(?![a-z])", name, re.I) or re.search(r"base|instruct|inst\b|chat|(?<![a-z])(it|pt|sft|dpo|rl|think\w*)(?![a-z])", name, re.I):
        return []
    alt = [f"{name} {w}" for w in ("instruct", "chat")]
    return [] if {key(a) for a in alt} & {key(o) for o in others} else alt


SIZE = r"\d+(?:\.\d+)? ?[bB](?![a-zA-Z])"


def unbracket(name):
    """'Llama 3.1 (405B, Instruct)' -> 'Llama 3.1 405B Instruct'; 'DeepSeek-R1 (Qwen 14B)' is the distilled model. Only
    when the size is nowhere else in the name: brackets are otherwise notes."""
    m = re.search(rf"\(([^()]*(?<![\w.]){SIZE}[^()]*)\)", name)
    if not m or re.search(rf"(?<![\w.]){SIZE}", name.replace(m[0], "")):
        return name
    if re.match(r"deepseek-?r1 *$", name[:m.start()].strip(), re.I) and re.search(r"qwen|llama", m[1], re.I):
        return re.sub(r"[ -]+", "-", f"DeepSeek-R1-Distill-{re.sub('(?i)distill(ed)?', '', m[1]).strip(' -,')}") + name[m.end():]
    if re.search(r"active|example|token|data|total|resident|MoE|shot", m[1], re.I):
        return name
    if not re.match(SIZE, m[1]) and re.match(r"(?i)deepseek|qwen|llama|gemma|gpt|claude|gemini", name):
        return name   # 'Qwen3-VL (thinking, 8B judge)': a note
    return re.sub(r" +", " ", name.replace(m[0], " " + re.sub(r"[,/]", " ", m[1]) + " ")).strip()


@functools.cache
def family_sizes():
    """({name without its size: every size papers list it with}, {names papers write with the size outside brackets})"""
    many, written = collections.defaultdict(set), set()
    with open(DATA / "collected" / "results.csv") as f:
        names = {r["model"] for r in csv.DictReader(f)}
    for name in names:
        plain = unbracket(name)
        bare = re.sub(r"\(.*?\)", "", plain).strip()
        rest, total, _ = sizes(bare)
        if total:
            many[rest].add(total)
            if plain == name:
                written.add(key(bare))
    return many, written


class Names:
    def __init__(self, meta, counts):
        self.full, self.bare, self.new, self.alias = {}, {}, {}, aliases()
        self.sized = collections.defaultdict(set)
        self.sold = {key(s): h for h, s in self.alias.items() if s not in MOVING}
        self.levels = {data.split(v)[0] for v in meta if data.split(v)[1] in data.EFFORTS[1:]}   # models sold with effort levels
        self.levels -= {v for v in meta if re.search(r"no thinking", meta[v]["display_name"] or "")}   # their plain entry already means reasoning off
        for v in sorted(meta, key=lambda v: -counts.get(data.split(v)[0], 0)):   # most-tested version wins an ambiguous name
            b = data.split(v)[0]
            for n in (b, re.sub(r"\(.*?\)", "", meta[v]["display_name"])):
                if key(n) not in ("", "o"):   # Epoch lists a stray model called "o", and some with no name
                    self.full.setdefault(key(n, True), b)
                    self.bare.setdefault(key(n), b)
            rest, total, active = sizes(b)
            if active:
                self.sized[rest, total].add(b)
        for b in ("gemma-7b-it", "gemma-2b-it", "falcon-7b-instruct", "falcon-40b-instruct"):   # chat versions the tables list only as raw models
            self.full.setdefault(key(b, True), b)
            self.bare.setdefault(key(b), b)
        for old, b in JOINED.items():
            self.full[key(old, True)] = self.bare[key(old)] = b

    def base(self, name, strict):
        for t, k in ((self.full, key(name, True)), (self.bare, key(name))):
            if k in t:
                return t[k]
        rest, total, active = sizes(name)
        if total:   # "Qwen3.5 122B" is Qwen3.5-122B-A10B; "GLM-4.7-Flash-30B-A3B" is GLM-4.7-Flash
            hit = self.sized.get((rest, total), set())
            if len(hit) == 1:
                return next(iter(hit))
            if active and rest in self.bare:
                return self.bare[rest]
        k = key(name)
        alt = k.replace("instruct", "").replace("  ", " ").strip() if "instruct" in k else " ".join(sorted(k.split() + ["instruct"]))
        if not strict or "instruct" in k:   # on open-model boards a name without 'instruct' is the raw base model
            if alt in self.bare:
                return self.bare[alt]
        return None

    def find(self, name, strict=False, paper=None):
        """-> (model, effort or None, is it new). Reasoning switched off counts as a level only on models that have levels."""
        plain = unbracket(name)
        if plain != name:   # "Mistral Large (123B)" comes in one size, and nobody writes "Mistral-Large-123B": the size is a note
            bare, (many, written) = re.sub(r"\(.*?\)", "", plain).strip(), family_sizes()
            note = re.search(rf"\({SIZE}(-?A\d+B)?\)( *\([^()]*\))*$", name) and not re.match(r"(?i)phi", name)
            name = name if note and len(many.get(sizes(bare)[0], ())) < 2 and key(bare) not in written and not self.base(bare, strict) else plain
        for alt in tuned(name, paper) if paper is not None else ():
            if key(re.sub(r"\(.*?\)", "", alt)) in self.bare:
                name = alt
                break
        b, e, new = self.parse(name, strict)
        return b, None if e == "none" and b not in self.levels else e, new

    def parse(self, name, strict):
        name = re.sub(r"(?<![^\s(])w/o[-_ ]*", "no", name, flags=re.I)   # a slash in "w/o thinking" is not a folder
        name = re.sub(r"(?<![^\s(])w/[-_ ]*", "", name, flags=re.I)
        name = re.sub(r"(?<![a-z])no[-_ ]?think(?:ing)?(?![a-z])", "nothinking", name, flags=re.I)
        par = [p.strip().lower() for p in ",".join(re.findall(r"\((.*?)\)", name)).split(",")]
        name = re.sub(r"[-_ ]\d+B[-_ ][\d.]+[BT]$", "", name)   # "GLM-5-40B-744B" gives active and total weights
        eff = next((p for p in par if p in data.EFFORTS), None) or ("none" if {"nothinking", "no reasoning", "non-reasoning", "non-thinking"} & set(par) else None) or ("thinking" if {"thinking", "think", "reasoning"} & set(par) else None)
        dated = re.sub(r"\(.*?\)", "", re.sub(r"[-_ ]*\((\d{4})\)", r"-\1", name)).strip()   # "V4 Pro (0813)" is V4 Pro 0813, if there is one
        if re.search(r"\(\d{4}\)", name) and self.base(dated, True):
            name = dated
        name = re.sub(r"\((?!.*20\d{6}).*?\)", "", name).strip()   # drops "(May 2025)" and the like
        name = SPELLED.get(name.split("/")[-1], name)
        name = nemotron(name.split("/")[-1]) if "emotron" in name else name
        if (h := self.sold.get(key(name))) in self.bare:   # both names are in use: settle on the released one
            return self.bare[h], eff, False
        if (b := self.base(name, strict)):
            return b, eff, False
        if key(name) in self.alias:
            name = self.alias[key(name)]
            if (b := self.base(name, strict)):
                return b, eff, False
        m = re.search(r"^(.*?)[-_ ](minimal|low|medium|high|xhigh|max|nothinking|no-?think|non-reasoning|thinking(?:-\d+k)?(?:-(?:low|medium|high|max)-effort)?|\d+k)(?:-effort)?(?:[-_ ](20[\d-]{6,8}))?$", name, re.I)
        if m and (b := self.base(m[1] + ("-" + m[3] if m[3] else ""), strict)):
            e = m[2].lower()
            lv = re.search(r"low|medium|high|max", e)
            return b, eff or (e if e in data.EFFORTS else lv[0] if lv and "thinking" in e else "thinking" if "thinking" in e and not e.startswith("no") else "budget" if e[-1] == "k" else "none"), False
        k = key(name, True)
        return self.new.setdefault(k, name.split("/")[-1].replace("_", "-")), eff, True


# ---- boards

def group(col, b):
    if col == "kaggle":
        r = b.removeprefix("kaggle.") if b.count(".") > 1 else b
        root = ".".join(r.split(".")[:2])
        return re.sub(r"^(metaresearch\.multiloko|open-benchmarks\.(?:mgsm|livecodebench|gpqa|mathvista|scicode|mmlu(?!-pro)))-.*", r"\1", root)
    if col in SPLIT:
        return f"{col} {'.'.join(re.split(r'[./]', b)[:SPLIT[col]])}" if SPLIT[col] < 9 else f"{col} {b}"
    return col


def to01(v, low):
    xs = sorted(v.values())
    if low is False and xs[0] >= -.02 and xs[-1] <= 1.001:
        return {m: min(max(x, 0), 1) for m, x in v.items()}
    if low is False and xs[0] >= 0 and 1.5 < xs[-1] <= 100.5:
        return {m: x / 100 for m, x in v.items()}
    q = statistics.quantiles(xs, n=4)
    mid, s = q[1], (q[2] - q[0]) / 2.2 or statistics.pstdev(xs) or 1
    return {m: 1 / (1 + math.exp(max(-30, min(30, (x - mid) / s * (1 if low else -1))))) for m, x in v.items()}


@functools.cache
def rows():
    """{board: ({model name: score 0-1}, collection)}"""
    T = f"'{DATA / 'catalog.parquet'}'"
    metric = {}   # some boards list several measures under one name: keep the most ability-like, then the most complete
    for c, b, me, n, low in duckdb.sql(f"select collection, benchmark, metric, count(distinct model), bool_or(lower_better) from {T} group by 1,2,3").fetchall():
        good = bool(re.search(r"acc|score|pass|exact|elo|f1|em\b|solved|resolved|correct|win", me or "", re.I))
        metric[c, b] = max(metric.get((c, b), ((False, 0), "", False)), ((good, n), me or "", bool(low)))
    got = collections.defaultdict(lambda: collections.defaultdict(dict))
    lows, cols = {}, {}
    taken = tuple(f"kaggle.{k}" for k in boards.KAGGLE)
    for c, b, me, m, s in duckdb.sql(f"select collection, benchmark, metric, model, score from {T} where score is not null order by retrieved").fetchall():
        _, use, low = metric[c, b]
        if c.startswith("reward-bench") and re.search(r"\brm\b|reward|[-_]rm|rm[-_]|judge|critic|cost$|deberta|jsonl|open_instruct", m or "", re.I):
            continue   # these only score other models' answers
        if not m or SKIP.match(c) or (me or "") != use or b.startswith(taken) or (c == "kaggle" and ("kaggle." + b).startswith(taken)):
            continue
        if SKIP_BENCH.search(b) or (c.startswith("helm") and s < 0) or (c == "llm-stats" and b.removeprefix("llm_stats.") in boards.VENDOR):
            continue
        if c.startswith("helm") and b in ("Mean score", "Mean win rate"):   # averages of boards we already have
            continue
        if c == "bfcl" and b in ("overall", "format_sensitivity") or c == "livebench" and b == "livebench/overall" or c == "arena" and b not in ("lmarena_text_style_control", "lmarena_vision_style_control"):
            continue
        g = f"{'Behaviour' if BEHAVIOUR.match(c) or BEHAVE_BENCH.search(b) else 'Community' if c == 'kaggle' and not re.match(r'(kaggle.)?(open-benchmarks|openai|deepmind|google|metaresearch|swe-bench|ibm-research|llamaindex|charxiv|scale|mercor|terminal)', b) else 'Vendor' if c == 'llm-stats' else 'Wide'}: {group(c, b)}"
        got[g][m][b], cols[g] = s, c
        lows[g, b] = low
    out = {}
    for g, by in got.items():
        subs = collections.Counter(b for v in by.values() for b in v)
        whole = [b for b in subs if re.search(r"overall|average$|mean score|all subjects|leaderboard$", b, re.I) or group(cols[g], b).endswith(b)]
        if whole:
            b = max(whole, key=lambda b: subs[b])
            v = {m: x[b] for m, x in by.items() if b in x}
            low = lows[g, b]
        else:
            top = max(subs.values())
            use = [b for b, n in subs.items() if n >= .5 * top and not lows[g, b]]
            sc = {b: to01({m: x[b] for m, x in by.items() if b in x}, False) for b in use if subs[b] >= 2}
            v = {m: statistics.fmean(sc[b][m] for b in x if b in sc) for m, x in by.items() if sum(b in sc for b in x) >= max(1, .8 * len(sc))}
            low = False
        if len(v) >= MIN_MODELS and len(set(v.values())) >= 4:
            out[g] = (to01(v, low), cols[g])
    return out


PWC_SKIP = re.compile(r"speech|image_gen|video_gen|retriev|rerank|embedding|classification|detection|segment|tracking|depth|robot|audio|music|3d_|forecast|protein|molec|super_res|pose", re.I)


@functools.cache
def pwc():
    """Papers with Code boards for language models. Results with tools, search or extra budget are left out."""
    f, by, low = DATA / "pwc.json", collections.defaultdict(lambda: collections.defaultdict(list)), {}
    if not f.exists():
        return {}
    R = [r for r in json.loads(f.read_text()) if r[4] is not None and not re.search(r"[-_.]aa([-_.]|$)", r[0]) and not PWC_SKIP.search(r[0])]
    main = {}
    for b, n in collections.Counter((r[0], r[1]) for r in R).items():
        if n > main.get(b[0], ("", 0))[1]:
            main[b[0]] = (b[1], n)
    for b, me, m, _, s, lo, *_ in R:
        if me == main[b][0] and not re.search(r"tool|search|budget|manage|ensemble|\bbo\d|best.of|heavy|vote", m, re.I):
            by[b][m].append(s); low[b] = bool(lo)
    return {f"PwC: {b.removeprefix('paperswithcode.')}": (to01({m: statistics.median(x) for m, x in v.items()}, low[b]), "paperswithcode") for b, v in by.items() if len(v) >= MIN_MODELS}


def spearman(xs, ys):
    from scipy.stats import spearmanr
    return float(spearmanr(xs, ys)[0])


OPEN = {"hfopenllm_v2", "open-medical-llm", "lm-harmony", "MMLU-Pro", "wild", "openeval", "mmlu-winogrande-afr", "swissai_apertus_evals", "ugi", "local", "national"}


def merge(scores, meta, caps, log=None, more={}):
    """Add every board that passes the check. caps: {model: capability from the smaller fit}."""
    scores, meta = dict(scores), dict(meta)
    names = Names(meta, collections.Counter(data.split(c)[0] for c, _ in scores))
    has = {data.split(v)[0]: set() for v in meta}
    for v in meta:
        has[data.split(v)[0]].add(data.split(v)[1])
    for g, (v, col) in sorted({**rows(), **pwc(), **more}.items()):
        if collected.NO_MAKERS and g.startswith(("Vendor", "PwC")):
            continue
        if g.startswith("Community") and statistics.median(v.values()) >= .4:   # an exact zero where the typical model gets 40% is a run that failed
            v = {m: s for m, s in v.items() if s > .001}
        put = collections.defaultdict(list)
        for m, s in v.items():
            b, e, new = names.find(m, col in OPEN, list(v) if g.startswith("Wide: paper") else None)
            lv = e or ("default" if new or has.get(b, {"default"}) & {"default"} or not has.get(b) else "unknown")
            put[b, lv, new].append(s)
        old = [(caps[b], s[0]) for (b, _, new), s in put.items() if b in caps]
        r = spearman(*zip(*old)) if len(old) >= 8 and len({s for _, s in old}) > 2 else float("nan")
        known = sum(not new for _, _, new in put)
        ok = (col == "national" or not r < MIN_R) and (col != "paperswithcode" or known >= 5)   # too few shared models to tell: let it in  # checked against the full fit when collected
        if log is not None:
            log.append(dict(board=g, collection=col, models=len(put), shared=len(old), r=None if r != r else round(r, 2), used=ok, family=family(g), skill=skill(g)))
        if not ok:
            continue
        for (b, lv, new), s in put.items():
            c = b if lv == "default" else f"{b}_{lv}"
            if c not in meta:
                sib = next((meta[x] for x in (b, f"{b}_unknown", f"{b}_high") if x in meta), {})
                meta[c] = dict(display_name=re.sub(r"\s*\(.*\)$", "", sib.get("display_name") or b) + ("" if lv == "default" else f" ({LABEL.get(lv, lv) if not CLAUDE.search(b) else lv})"), date=sib.get("date", ""),
                               organization=sib.get("organization", ""), accessibility=sib.get("accessibility") or ("Open weights" if col in OPEN - {"MMLU-Pro", "wild", "openeval"} else ""))
            scores[c, g] = statistics.fmean(s)
    return scores, meta


def prices(meta, scores, root):
    """{config: log $ per million tokens, 3 parts input to 1 part output}, one config per model.
    "Contributor" listings are left out: those buyers also pay with their data."""
    L = json.loads((root / "litellm_prices.json").read_text())
    names = Names(meta, collections.Counter(data.split(c)[0] for c, _ in scores))
    by = collections.defaultdict(list)
    for k, v in L.items():
        i, o = v.get("input_cost_per_token"), v.get("output_cost_per_token")
        if v.get("mode") in ("chat", "completion", "responses") and i and o and "contributor" not in k:
            b, e, new = names.find(re.sub(r"[@:].*$", "", k.split("/")[-1].split("anthropic.")[-1]))
            if not new:
                by[b].append(math.log((3 * i + o) / 4 * 1e6))
    f = root / "openrouter_models.json"
    for r in json.loads(f.read_text())["data"] if f.exists() else []:
        i, o = (data.num(r["pricing"].get(k)) for k in ("prompt", "completion"))
        if i and o and i > 0 and o > 0 and not r["id"].endswith(":free") and "contributor" not in r["id"]:
            b, e, new = names.find(r["id"].split(":")[0])
            if not new:
                by[b].append(math.log((3 * i + o) / 4 * 1e6))
    n = collections.Counter(c for c, _ in scores)
    conf = collections.defaultdict(list)
    for c in n:
        conf[data.split(c)[0]].append(c)
    # hosts differ: take the middle one
    return {max(conf[b], key=lambda c: (data.split(c)[1] == "default", n[c])): statistics.median(p) for b, p in by.items() if b in conf}


HAL = {"hal-gaia": ("GAIA", 165), "hal-corebench-hard": ("CORE-Bench Hard", 45), "hal-online-mind2web": ("Online Mind2Web", 300), "hal-scicode": ("Scicode", 65),
       "hal-swebench-verified-mini": ("SWE-bench Verified Mini", 50), "hal-assistantbench": ("AssistantBench", 33), "hal-usaco": ("USACO", 307),
       "hal-scienceagentbench": ("ScienceAgentBench", 102), "hal-taubench-airline": ("TAU-bench Airline", 50),
       "terminal-bench-2.1": ("terminal-bench-2.1", None), "terminal-bench-3.0": ("terminal-bench-3.0", None), "terminal-bench-science": ("terminal-bench-science-0.1", None)}


def tokens(meta, scores, root):
    """{(config, source): log $ per task} for results that report token use but no dollars: tokens times the model's list
    price. Within one test this lands within about 1.1 to 1.3 times the real cost, on the 160 results that report both."""
    names, price = Names(meta, collections.Counter(data.split(c)[0] for c, _ in scores)), collections.defaultdict(list)
    for k, v in json.loads((root / "litellm_prices.json").read_text()).items():
        i, o = v.get("input_cost_per_token"), v.get("output_cost_per_token")
        if v.get("mode") in ("chat", "completion", "responses") and i and o and "contributor" not in k:
            price[names.find(re.sub(r"[@:].*$", "", k.split("/")[-1].split("anthropic.")[-1]))[0]].append((i, o))
    for r in json.loads((root / "openrouter_models.json").read_text())["data"]:
        i, o = (data.num(r["pricing"].get(k)) for k in ("prompt", "completion"))
        if i and o and i > 0 and o > 0 and ":" not in r["id"] and "contributor" not in r["id"]:
            price[names.find(r["id"])[0]].append((i, o))
    got = collections.defaultdict(list)
    for r in collected.rows("results.csv") + collected.rows("tokens.csv"):
        if r.get("cost_usd") and "tokens_in" in r:   # dollars found while looking for tokens
            b, e, new = names.find(r["model"], paper=()); e = r["effort"] or e
            c0 = None if new else next((x for x in ([f"{b}_{e}"] if e else [b, f"{b}_unknown"]) if x in meta), None)
            if c0:
                got[c0, f"Cost: {r['benchmark']} (tokens table)"].append(math.log(float(r["cost_usd"])))
            continue
        t = {k[7:]: float(r[k]) for k in ("tokens_in", "tokens_out", "tokens_total") if r.get(k)} or {k: float(v.replace(",", "").rstrip(".")) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[u.lower()]
             for k, v, u in re.findall(r"tokens_(in|out|total)=(\d[\d.,]*)\s*([KkMB]?)(?![A-Za-z])", r["note"])}
        b, e, new = names.find(r["model"], paper=())
        if r["cost_usd"] or new or b not in price or not {"out", "total"} & set(t):
            continue
        i, o = (statistics.median(x[j] for x in price[b]) for j in (0, 1))
        kind = "both" if {"in", "out"} <= set(t) else "out" if "out" in t else "total"   # each kind misses something different
        usd = t["total"] * (.98 * i + .02 * o) if kind == "total" else t.get("in", 0) * i + t["out"] * o
        e = r["effort"] or e
        c0 = next((x for x in ([f"{b}_{e}"] if e else [b, f"{b}_unknown"]) if x in meta), None) or (b if e == "none" and b in meta else None)
        if c0 and usd > 0:
            got[c0, f"Cost: tokens {kind} {r['benchmark']}"].append(math.log(usd))
    n = collections.Counter(s for _, s in got)
    return {k: statistics.fmean(v) for k, v in got.items() if n[k[1]] >= 3}


def costs(meta, scores):
    """More measured costs, as log $ per task: Holistic Agent Leaderboard and other Terminal-Bench versions."""
    names, got = Names(meta, collections.Counter(data.split(c)[0] for c, _ in scores)), collections.defaultdict(list)
    for col, (b, tasks) in HAL.items():
        for m, e, c, n in duckdb.execute(f"select model, effort, cost, n from '{DATA / 'catalog.parquet'}' where collection = ? and benchmark = ? and cost > 0", [col, b]).fetchall():
            v, e2, new = names.find(m)
            e = (e or "").lower() if (e or "").lower() in data.EFFORTS else e2
            if not new and (tasks or n):
                c0 = next((x for x in ([f"{v}_{e}"] if e else [v, f"{v}_unknown"]) if x in meta), None)
                if c0:
                    got[c0, f"Cost: {b}"].append(math.log(c / (tasks or n)))
    from . import extra
    for m, e, b, z in [*community.costs(extra.latest()), *measured.boards_and_costs(extra.latest())[1]]:
        v, e2, new = names.find(m, paper=())
        c0 = None if new else next((x for x in ([f"{v}_{e}"] if e and e != "none" else [f"{v}_none"] * (e == "none") + [v, f"{v}_unknown"]) if x in meta), None)
        if c0:
            got[c0, b].append(z)
    return {k: statistics.fmean(v) for k, v in got.items()}


# makers that release the chat version of these without saying so (their untuned versions are called "base")
PLAIN = re.compile(r"gemma-?(3|4)|medgemma|qwen-?3-?(vl|coder|next|omni)|qwen-?2(\.5)?-(vl|omni|audio)|internvl|nemotron-?3|olmo-?3|falcon-?3|ministral-?3|llama-?4|granite-?[34]|phi-?[34]|smollm3|kimi|glm-?4\.|mistral-(small|large)")
APART = {"VLM-R3", "gemini-2.5-pro-preview-05-06", "hunyuan-a13b-instruct"}   # alike only when word order is ignored
# one set of weights under a host's name or a second API name
SERVED = {"kimi-k3.1-pro-together": "kimi-k3.1-pro", "Kimi 3.1 Pro": "kimi-k3.1-pro", "kimi-k3-together": "kimi-k3", "gemma-4-31B-it-self-hosted": "gemma-4-31b-it", "kimi-k2-0711-preview": "Kimi-K2-Instruct",
          "Qwen3 235B A22B FP8 Throughput": "qwen3-235b-a22b", "qwen3-235b-a22b-fp8-tput": "qwen3-235b-a22b", "open-mixtral-8x22b": "Mixtral-8x22B-Instruct-v0.1", "open-mixtral-8x7b": "Mixtral-8x7B-Instruct-v0.1",
          "open-mistral-nemo-2407": "Mistral-Nemo-Instruct-2407", "ministral-8b-2410": "Ministral-8B-Instruct-2410", "mistral-small-3.1-2503": "mistral-small-3.1-24b-instruct", "mistral-small-2503": "mistral-small-3.1-24b-instruct",
          "Mistral-Small-3.1-24B-2503": "mistral-small-3.1-24b-instruct", "mistral-small-3.2-2506": "mistral-small-3.2-24b-instruct", "mistral-small-2506": "mistral-small-3.2-24b-instruct", "Mistral-Small-3.2-24B-2506": "mistral-small-3.2-24b-instruct",
          "gemini-2.0-flash-lite-001": "gemini-2.0-flash-lite", "gpt-3.5-turbo-16k-0613": "gpt-3.5-turbo-0613", "SparkX1": "Spark-X1", "miniGemini-HD-34B": "Mini-Gemini-HD-34B", "LLaVA-OneVision2-8B-Instruct": "LLaVA-OneVision-2-8B"}
SAME_MODEL = {**SERVED, "Ministral 8B": "Ministral 8B Instruct", "QwenVL-max": "Qwen-VL-Max", "QWenVLMax": "Qwen-VL-Max", "Qwen2.5 VL 32B Instruct": "Qwen-2.5-VL-32B", "Grok-4-07-09": "grok-4-0709", "Muse-Glimmer-1.5-30B-GGUF": "muse-glimmer-1.5-30b", "Gemini-2.5-Pro-Preview-0506": "gemini-2.5-pro-preview-05-06", "Phi-4-Multi-modal": "Phi-4-Multimodal", "WizardLM-2 8x22B": "WizardLM-2-8x22B", "Falcon-7b-chat": "falcon-7b-instruct", "qwen-1.5-110b-it": "qwen1.5-110b-chat", "Qwen2-72B-Chat": "qwen2-72b-instruct", "llama-3-8b-chat": "Meta-Llama-3-8B-Instruct", "llama-3-70b-chat": "Meta-Llama-3-70B-Instruct", "Code LLaMA-34b-Instruct": "codellama-34b-instruct", "Code Llama 34B": "CodeLlama-34b", "Code-Llama 7B": "CodeLlama 7B", "Code-Llama 13B": "CodeLlama-13b", "Code-Llama 70B": "CodeLlama 70B", "Qwen2-57BA14B-Instruct": "qwen2-57b-a14b-instruct", "DeepseekCoder-V2-instruct": "DeepSeek-Coder-V2-Instruct", "deepseek-moe-16b-chat": "DeepSeekMoE 16B Chat", "DeepSeek-V2-API": "DeepSeek-V2 Chat", "DeepSeekMath-7B": "DeepSeek-Math-7B", "DeepseekMath-7B-Instruct": "DeepSeek Math 7B Instruct", "DeepSeekCoder-7B": "Deepseek-Coder 7B", "QwenVL": "Qwen-VL", "Llama 3.2 11B Instruct": "Llama-3.2-11B-Vision-Instruct", "Llama 3.2 90B Instruct": "Llama-3.2-90B-Vision-Instruct", "DeepSeek-VL 7B Chat": "DeepSeek-VL-7B-Chat", "command-a": "command-a-03-2025", "C4AI-Command-A": "command-a-03-2025", "Command A 111B": "command-a-03-2025", "Nemotron-3.5-VL-120B": "nemotron-3.5-super-vl-120b-a12b", "Nemotron-3.5-Super-120B": "nemotron-3.5-super-vl-120b-a12b", "Nemotron 3.5 Super VL 120B A20B": "nemotron-3.5-super-vl-120b-a12b", "QvQ": "QvQ-72B-Preview", "mistral-large-4-0-oss": "mistral-large-4-oss", "c4ai-command-r-35b-v01": "c4ai-command-r-v01"}


def join(scores, meta):
    """Last pass, with every name known: spellings that can only be one model are merged. Fills JOINED."""
    known, n = json.loads((DATA / "caps.json").read_text()), collections.Counter(data.split(c)[0] for c, _ in scores)
    bases = sorted({data.split(v)[0] for v in meta} | set(n), key=lambda b: (b not in known, -n[b], b))
    def soft(k, b):
        return " ".join(x for x in k.split() if x != "instruct") if PLAIN.search(b.lower()) else k
    def split_name(b):
        b = SERVED.get(b, b)
        rest, total, active = sizes(SAME_MODEL.get(b, b))
        d = re.search(r"20\d\d-?\d\d-?\d\d", b)
        apart = " preview" * ("preview" in b.lower()) + (f" {b.lower()}" if b in APART else "")
        return soft(rest, b) + (" @" + d[0].replace("-", "") if d else "") + apart, total, active
    info = {b: split_name(b) for b in bases}
    seen = collections.defaultdict(set)   # every (total, active) a family is seen with
    for rest, total, active in info.values():
        if total:
            seen[rest].add((total, active))
    def ident(b):
        rest, total, active = info[b]
        full = {x for x in seen[rest] if x[1]}
        if total and not active:
            m = {x for x in full if x[0] == total}
            total, active = next(iter(m)) if len(m) == 1 else (total, active)
        elif not total:   # no size given: only safe when the family comes in one size
            tot = {x[0] for x in seen[rest]}
            if len(tot) == 1 and len(full) <= 1 and rest and not re.search(r"gemini|granite|mixtral|hunyuan|distill|showui", b, re.I):
                total, active = (next(iter(full)) if full else (next(iter(tot)), None))
        return rest, total, active
    keep = {}
    JOINED.clear()
    for b in bases:
        if key(b) not in ("", "o") and (a := keep.setdefault(ident(b), b)) != b:
            JOINED[b] = a
    levels = collections.defaultdict(set)
    for v in [*meta, *(c for c, _ in scores)]:
        b, lv = data.split(v)
        levels[JOINED.get(b, b)].add(lv)
    touched = set(JOINED.values())
    def fix(v):
        b, lv = data.split(v)
        a = JOINED.get(b, b)
        if a in touched and {"default", "unknown"} <= levels[a] and lv in ("default", "unknown"):   # both mean "level not stated"
            return a + "_unknown" * bool(levels[a] - {"default", "unknown", "none"})
        return a + v[len(b):]
    got = collections.defaultdict(list)
    for (c, b), y in scores.items():
        got[fix(c), b].append(y)
    out, names = {}, {}
    for v in sorted(meta, key=lambda v: fix(v) != v):
        r, w = meta[v], fix(v)
        nice = re.sub(r"\s*\((?:unknown|default)\)$", "", r.get("display_name") or data.split(v)[0])
        o = out.setdefault(w, dict(r))
        for k, x in r.items():
            if x and not o.get(k):
                o[k] = x
        if data.split(w)[0] in touched and "(" not in nice and nice not in SAME_MODEL and data.split(v)[0] not in SERVED:
            names.setdefault(data.split(w)[0], set()).add(nice)
    for w, o in out.items():
        if names.get(data.split(w)[0]):   # the tidiest spelling
            lv = data.split(w)[1]
            o["display_name"] = min(names[data.split(w)[0]], key=lambda s: ("/" in s or bool(re.search(r"\dp\d", s)), " " not in s, len(s), s)) + ("" if lv == "default" else f" ({lv})")
    return {k: statistics.fmean(v) for k, v in got.items()}, out


def everything(root=None, log=None, use_tokens=False):
    """All of it: (scores, costs, meta, basket). List prices are the cost source PRICE."""
    from . import extra, fetch
    root = root or fetch.latest()
    JOINED.clear()
    s, c, meta, basket, _ = extra.merge(*data.load(root), extra.USE + (("ale",) if collected.NO_MAKERS else ("ale", "vendor")), root)   # not Epoch's SciCode: a copy of Artificial Analysis data
    s |= {k: y for k, y in collected.epoch(root).items() if k[0] in meta or data.split(k[0])[0] in meta}
    # T5 and Switch were first trained on each of these tests' own training sets, so their scores say little about the raw model
    s = {(q, x): y for (q, x), y in s.items() if not (re.match(r"(T5|Switch)-", q) and re.search(r"SuperGLUE|bool_q|common_sense_qa_2", x))}
    s, c, meta = tidy(s, c, meta)
    s, meta = merge(s, meta, json.loads((DATA / "caps.json").read_text()), log, {**collected.national(), **community.boards(extra.latest()), **measured.boards_and_costs(extra.latest())[0]})
    s, meta = join(s, meta)
    c, back = {}, c
    for (q, x), z in back.items():   # costs that came with the first sources follow their model
        m, lv = data.split(q)
        a = JOINED.get(m, m)
        to = next((y for y in (a + q[len(m):], a, f"{a}_unknown") if y in meta), None)
        if to:
            c.setdefault((to, x), z)
    meta = openness(dates(meta, extra.latest()), extra.latest())
    c = {**c, **costs(meta, s), **{(k, PRICE): z for k, z in prices(meta, s, extra.latest()).items()}}
    if use_tokens:
        c = {**tokens(meta, s, extra.latest()), **c}
    to = {}
    for q in meta:
        m, lv = data.split(q)
        if lv in data.EFFORTS and data.NO_LEVELS.match(m):
            to[q] = m if m in meta or f"{m}_unknown" not in meta else f"{m}_unknown"
    meta = {**{to[q]: {**r, "display_name": re.sub(r" \([a-z ]+\)$", "", r.get("display_name") or to[q])} for q, r in meta.items() if q in to}, **{q: r for q, r in meta.items() if q not in to}}
    s, c = ({**{(to[q], x): y for (q, x), y in d.items() if q in to}, **{k: y for k, y in d.items() if k[0] not in to}} for d in (s, c))
    people, who = collected.humans(root, {b for _, b in s})
    return {**s, **people}, c, {**meta, **who}, basket


PRICE = "Price: list"


def independent(root=None):
    """A function: model -> number of benchmark families with a score its own maker did not report (None: not found)."""
    was, joined = collected.NO_MAKERS, dict(JOINED)
    collected.NO_MAKERS = True
    try:
        fams = collections.defaultdict(set)
        for c, b in split(everything(root)[0])[0]:
            fams[data.split(c)[0]].add(data.family(b))
    finally:
        collected.NO_MAKERS = was
        JOINED.clear()
        JOINED.update(joined)
    alike = collections.defaultdict(set)   # with fewer scores a model may go by another of its spellings
    for b, f in fams.items():
        alike[key(b)] |= f
    return lambda b: len(fams[b]) if b in fams else len(alike[key(b)]) if key(b) in alike else None


def split(scores):
    """(scores to fit, scores of fine-tunes to place afterwards). The same number reported on several boards counts
    once, and a board needs 5 fitted models to be calibrated."""
    ft, once, main, side = finetunes(scores), {}, {}, {}
    rank = {"PwC": 3, "Vendor": 2, "Community": 1}   # keep the copy closest to the source
    for (c, b), y in sorted(scores.items(), key=lambda t: (rank.get(t[0][1].split(":")[0], 0), t[0][1])):
        if data.split(c)[0] in ft:
            side[c, b] = y
        elif once.setdefault((data.split(c)[0], data.family(b), round(y, 3)), b) == b or not b.startswith(data.WIDE):
            main[c, b] = y
    n = collections.defaultdict(set)
    for c, b in main:
        n[b].add(data.split(c)[0])
    return {k: v for k, v in main.items() if len(n[k[1]]) >= 5 or not k[1].startswith(data.WIDE)}, side


def plain(b):
    """Spelling without case, separators, publisher or packaging. Unlike key(), 'o1-preview' stays apart from 'o1'."""
    b = re.sub(r"(?<=\dp)(?=\d)", "", b.split("/")[-1].lower())
    b = re.sub(r"(?<=v\d)p(?=\d)", ".", b)
    b = re.sub(r"[-_ ]+", "-", re.sub(r"[-_ ](fp8|fp16|bf16)$", "", b)).strip("-").removeprefix("c4ai-")
    return {"ergo": "ergo-1.0", "nvidia-nemotron-3.5-super-vl-120b-a12b": "nemotron-3.5-super-vl"}.get(b, nemotron(b))


def tidy(scores, costs, meta):
    """'gpt-5.4-high' as a model name is gpt-5.4 at high effort: merge it with the model it belongs to."""
    bases = {key(data.split(v)[0]): data.split(v)[0] for v in sorted(meta, reverse=True) if not re.search(r"[-_ ](minimal|low|medium|high|xhigh|nothinking)$", data.split(v)[0])}
    known = json.loads((DATA / "caps.json").read_text())
    n = collections.Counter(data.split(c)[0] for c, _ in scores)
    one = {}   # of several spellings, keep the one the scale is pinned to, else the most tested
    for b in sorted({data.split(v)[0] for v in meta}, key=lambda b: (b not in known, -n[b], b)):
        one.setdefault(plain(b), b)
    def fix(c):
        b, lv = data.split(c)
        if one[plain(b)] != b:
            return fix(one[plain(b)] + c[len(b):])
        m = re.match(r"(.+?)[-_ ](minimal|low|medium|high|xhigh|nothinking)$", b) or (re.match(r"((?:claude|gemini|deepseek-v3).+?)[-_ ](thinking)$", b))
        if not m or b.startswith("gpt2") or key(m[1]) not in bases or lv not in ("default", "unknown"):
            return c
        to = bases[key(m[1])]
        return to if m[2] == "nothinking" else f"{to}_{m[2]}"
    out, meta = [], dict(meta)
    for T in (scores, costs):
        got = collections.defaultdict(list)
        for (c, b), v in T.items():
            n = fix(c)
            if n not in meta:
                to = data.split(n)[0]
                sib = next((meta[x] for x in (to, f"{to}_unknown", f"{to}_high", c) if x in meta), {})
                meta[n] = {**sib, "display_name": re.sub(r"\s*\(.*\)$", "", (sib.get("display_name") or to)) + f" ({data.split(n)[1]})"}
            got[n, b].append(v)
        out.append({k: statistics.fmean(v) for k, v in got.items()})
    return *out, {v: r for v, r in meta.items() if fix(v) == v}


OPEN_NAMES = re.compile(r"gpt-?2|gpt-neo|gpt-j|gpt-oss|pythia|^opt-|bloom|llama|mistral-7b|mixtral|mistral-nemo|gemma|phi-?[1-5]|falcon|olmo|smollm|granite|deepseek|intellect|t5|t0pp|ul2|"
                        r"yalm|glm-?\d|vicuna|alpaca|cogito|apertus|eurollm|nemotron|ministral|kimi-k|minimax-m|^ling|command-r|internvl|internlm|baichuan|ernie-4\.5-vl|llava|minicpm|ministral-8b|mistral-large-2|mistral-large-24(07|11)|mistral-small-3|pixtral|longcat|devstral-small|nex-n2|agents-a1|ornith|step-5|minimax-2\.7|qwen(?!.*(max|plus|turbo|flash))", re.I)


# Downloadable models that the sources above list as closed or do not list
SURE_OPEN = re.compile(r"codestral-?22b|command-?r\+?-?(plus)?.*104b|devstral-2-123b|ernie-4\.5-(0\.3b|21b|300b|vl)|hermes-?[2-4].*\d+b|jais.*13b|lfm2.*\d+(\.\d+)?b|nemotron.*(49b|253b)|"
                       r"ministral-8b|qwen-?2-vl-72b|seed-oss|sky-t1|zephyr-7b", re.I)


def sure_open(meta):
    return {v: {**r, "accessibility": "Open weights"} if any(SURE_OPEN.search(n.replace(" ", "-")) for n in (data.split(v)[0], r.get("display_name") or "")) else r for v, r in meta.items()}


def openness(meta, root):
    """Fill missing open/closed status from llm-stats, OpenRouter's Hugging Face links, then well-known open families.
    A model whose weights OpenRouter links to is open whatever the other sources say."""
    known, linked = {}, {}
    for r in json.loads((root / "openrouter_models.json").read_text())["data"]:
        if r.get("hugging_face_id"):
            known[key(r["id"].split(":")[0])] = known[key(r["hugging_face_id"])] = linked[key(r["id"].split(":")[0])] = linked[key(r["hugging_face_id"])] = True
    for r in json.loads((root / "llmstats_models.json").read_text()):
        known[key(r["name"])] = known[key(r["model_id"])] = bool(r["is_open"])
    out = {}
    for v, r in meta.items():
        b = data.split(v)[0]
        if key(b) in linked or key(re.sub(r"\(.*?\)", "", r.get("display_name") or b)) in linked:
            r = {**r, "accessibility": "Open weights"}
        elif not r.get("accessibility"):
            k = known.get(key(b), known.get(key(re.sub(r"\(.*?\)", "", r["display_name"]))))
            r = {**r, "accessibility": "Open weights" if (k if k is not None else bool(OPEN_NAMES.search(b))) else "Closed"}
        out[v] = r
    return out


def looked_up(meta):
    """Dates found one by one, each with its source. A month alone is approximate and never sets a record; "by" only says a model existed."""
    with open(data.DATA / "collected/dates.csv", encoding="utf8", newline="") as f:
        found = {r["model"]: r for r in csv.DictReader(f)}
    out = {}
    for v, r in meta.items():
        if (x := found.get(data.split(v)[0])) and (x["kind"] == "corrected" or not r.get("date")):
            r = {**r, "by" if x["kind"] == "by" else "date": x["date"], "looked": x["kind"] != "corrected"}
        out[v] = r
    return out


def dates(meta, root):
    """Fill missing release dates: llm-stats, then the Open LLM Leaderboard, OpenRouter's listing date, or a date in the name."""
    import datetime
    d = {key(n): day for n, day in KNOWN.items()}
    def put(name, day):
        if day:
            d.setdefault(key(name), day)
    for r in json.loads((root / "llmstats_models.json").read_text()):
        put(r["name"], r["release_date"]); put(r["model_id"], r["release_date"])
    f = root / "open_llm_leaderboard.parquet"
    if f.exists():
        for n, day in duckdb.sql(f"""select fullname, "Upload To Hub Date" from '{f}'""").fetchall():
            put(n, str(day or "")[:10])
    for n, day in community.ugi_dates(root):
        put(n, day)
    for r in json.loads((root / "openrouter_models.json").read_text())["data"]:
        put(r["id"], str(datetime.date.fromtimestamp(r["created"])))
    out = {}
    for v, r in meta.items():
        b = data.split(v)[0]
        # a name its maker keeps pointing at newer versions has no single date; "chatgpt-4o-latest-2025-01-30" carries its own
        moving = re.match(r"chatgpt-4o-latest|qwen-vl-max$", b, re.I)
        if moving:
            r = {**r, "date": (re.search(r"20\d\d-\d\d-\d\d$", b) or [""])[0]}
        if not r.get("date") and not moving:
            m = re.search(r"(20[12]\d)-?([01]\d)-?([0-3]\d)(?!\d)", b) or re.search(r"[-_](2[3-6])([01]\d)(?!\d)", b)
            day = d.get(key(b)) or (m and (f"{m[1]}-{m[2]}-{m[3]}" if len(m[1]) == 4 else f"20{m[1]}-{m[2]}-15"))
            if day and "2018" <= day <= "2026-12-31" and day[5:7] not in ("00",):
                r = {**r, "date": day}
        out[v] = r
    return out


def weights():
    from . import extra
    return {**extra.WEIGHTS, **WEIGHTS}


def finetunes(scores):
    """Models seen only on the Open LLM Leaderboard or in papers: nearly all community fine-tunes and research variants."""
    where = collections.defaultdict(set)
    for c, b in scores:
        where[data.split(c)[0]].add(b.startswith(("Wide: hfopenllm", "PwC: ", "Wide: ugi", "Wide: local", "Wide: national")))
    return {m for m, w in where.items() if w == {True}}
