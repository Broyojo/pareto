"""out/frontier.json + site/template.html -> out/index.html (self-contained)."""
import base64, datetime, html, json, re
from . import collected, explore, fetch, forecast

# who made a model, for the company filter: the first organisation listed, under one name each, or else the model's family name
ORG = {"google": "Google", "deepmind": "Google", "meta": "Meta", "alibaba": "Alibaba", "z.ai": "Z.ai", "zhipu": "Z.ai", "nvidia": "Nvidia", "xiaomi": "Xiaomi", "microsoft": "Microsoft",
       "inception labs": "Inception", "cohere": "Cohere", "mistral": "Mistral", "moonshot": "Moonshot", "allen institute": "Ai2", "baichuan": "Baichuan", "salesforce": "Salesforce", "technology innovation": "TII", "lg ai": "LG"}
FAMILY = [("Nvidia", ".*nemotron|nvlm"), ("Google", "gemini|gemma|palm[ -]|bard"), ("OpenAI", r"gpt-?(\d|o\d|ada|oss)|o[134]\b|chatgpt|computer-use-preview|text-davinci"), ("Anthropic", "claude"),
          ("Alibaba", r"mai-ui|qwen|qwq|qvq"), ("DeepSeek", r"deepseek|v3\.2-reasoning"), ("Meta", "llama|codellama|muse"), ("Mistral", "mistral|mixtral|ministral|magistral|pixtral|devstral|codestral"),
          ("Z.ai", "glm|chatglm"), ("Moonshot", "kimi|moonshot"), ("ByteDance", r"doubao|seed[- ]?\d"), ("Tencent", r"hunyuan|hy\d"), ("Baidu", "ernie"), ("Microsoft", r"phi-|mai[- ](?!ui)"), ("xAI", "grok"),
          ("MiniMax", "minimax|abab"), ("01.AI", "yi-"), ("Cohere", "command|c4ai|aya"), ("Shanghai AI Lab", "intern(lm|vl)"), ("Xiaomi", "mimo"), ("Ai2", "olmo|molmo"), ("IBM", "granite"), ("Amazon", "nova"),
          ("LG", "exaone"), ("TII", "falcon"), ("AI21 Labs", "jamba"), ("Baichuan", "baichuan"), ("StepFun", r"step-?\d"), ("InclusionAI", "(ling|ring)-"), ("Liquid AI", "lfm"), ("OpenBMB", "minicpm"), ("Perplexity", "sonar")]

TUNED = re.compile(r"synthia|gradient|prolong|simpo|sppo|-ita\b|anita|sauerkraut|japanese|korean|bllossom|sahabat|krikri|pllum|medx|aloe|med42|biollm|smaug|tulu|-cot$|iterative-dpo|pro-8b|openorca|gutenberg|uncensored|abliterated|lumen|preview$.*\+|hindi|it-dpo|wpo|hermes|dolphin|distill|r1-0528-qwen|minitron|instruct-v0\.9|2501-reasoning|cyberagent", re.I)


# benchmarks on the difficulty graph: well known, taken by many models, and spread over the scale
KNOWN = {"Wide: paper hellaswag": "HellaSwag", "Wide: paper mmlu": "MMLU", "Wide: paper gsm8k": "GSM8K", "Wide: paper humaneval": "HumanEval", "Wide: paper mmmu": "MMMU", "Wide: paper mmlu-pro": "MMLU-Pro",
         "Wide: paper gpqa-diamond": "GPQA Diamond", "Wide: paper aime-2025": "AIME 2025", "Wide: paper swe-bench-verified": "SWE-bench Verified", "ARC-AGI": "ARC-AGI", "Wide: paper terminal-bench-2.1": "Terminal-Bench 2.1",
         "FrontierMath-Tiers-1-3-v2-Private": "FrontierMath Tiers 1–3", "SimpleBench": "SimpleBench", "ARC-AGI-2": "ARC-AGI-2", "FrontierMath-Tier-4-v2-Private": "FrontierMath Tier 4", "Wide: epoch hle": "Humanity’s Last Exam",
         "MirrorCode": "MirrorCode", "Terminal-Bench 4.1": "Terminal-Bench 4.1", "Wide: paper frontiercode-2": "FrontierCode 2", "Wide: paper zerobench-site": "ZeroBench", "PostTrainBench": "PostTrainBench"}


def maker(org, name):
    first = org.split(",")[0].strip()
    if first:
        return next((v for k, v in ORG.items() if first.lower().startswith(k)), first)
    if TUNED.search(name):   # someone else's fine-tune is not the original maker's model
        return ""
    found = [m for m, pat in FAMILY if re.match(pat, name.split("/")[-1], re.I)]
    return found[0] if found else ""


def main():
    root = fetch.DATA.parent
    d = json.loads((root / "out/frontier.json").read_text())
    vf = root / "out/validation.json"
    d["validation"] = json.loads(vf.read_text()) if vf.exists() else None
    d["sources"] = [{k: s[k] for k in ("title", "url", "licence")} for s in d.get("sources") or collected.rows("sources.csv")]   # those that went into this fit
    today = max(d["snapshot"], *(t["date"] for t in d["timeline"]))
    d["forecast"], d["people"], d["progress"] = forecast.run(d, today), forecast.people(d, today), forecast.progress(d, today)
    d["forecasts"] = {v: {"all": forecast.run(d, today, v), "open": forecast.run(d, today, v, True)} for v in d["views"]}
    # tidy a model's name the way the page does
    clean = lambda s: re.sub(r"(-20\d\d-?\d\d-?\d\d)?_(\w+)$", r" (\2)", re.sub(r" \((unknown|default)\)$", "", s))
    d["counts"]["models"] = explore.build(KNOWN, maker, clean, {s["title"] for s in d["sources"]})   # the human tiers are not models
    d["sources"] = len(d["sources"])
    # community fine-tunes stay in the data but off the graphs
    keep = [i for i, t in enumerate(d["timeline"]) if not t["crowd"]]
    for v in d["views"].values():
        v["time"] = [v["time"][i] for i in keep]
    d["timeline"] = [d["timeline"][i] for i in keep]
    for x in d["configs"] + d["timeline"]:
        x["maker"] = maker(x["org"], x["name"])
    d["hard"] = sorted(([n, *d["hard"][b][1:]] for b, n in KNOWN.items() if b in d.get("hard", {})), key=lambda r: -r[2])
    js = json.dumps(d).replace("<", "\\u003c")
    (root / "out/index.html").write_text((root / "site/template.html").read_text().replace("<!--YEAR-->", str(datetime.date.today().year)).replace("<!--DAY-->", f"{datetime.date.today():%B %-d, %Y}").replace("/*MATHFONT*/", base64.b64encode((root / "site/lmmath.woff2").read_bytes()).decode()).replace("/*DATA*/null", js))
    print(root / "out/index.html")

if __name__ == "__main__":
    main()
