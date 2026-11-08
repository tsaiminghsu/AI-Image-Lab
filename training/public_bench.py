"""Public benchmarks for the local Qwen builds, next to qwen_bench (which uses this project's own features). Fixed samples of
five public sets, asked through Ollama the way this project asks Qwen (temperature 0, num_ctx 4096, no thinking):

    tmmlu     TMMLU+ (ikala/tmmluplus), Traditional Chinese multiple choice, 4 questions from each of the 66 subjects
    gsm8k     GSM8K (openai/gsm8k, test), grade-school maths, 150 questions, the final number must match
    ifeval    IFEval (google/IFEval), instructions a program can check, 200 prompts, strict prompt-level accuracy
    bfcl      BFCL v3 simple and multiple (gorilla-llm), one function call, name and arguments checked against the answers
    ocrbench  OCRBench (echo840/OCRBench), reading text in pictures, 100 questions, the answer must appear in the reply

    ComfyUI\\.venv\\Scripts\\python.exe training\\public_bench.py --fetch
    ComfyUI\\.venv\\Scripts\\python.exe training\\public_bench.py Q4_K_M Q6_K Q8_0

The scoring follows each set's published rules, written again here, so the numbers compare the builds with each other and
not with a leaderboard (other prompts, other shots, a sample). IFEval leaves out the prompts that ask for a response language
(they need langdetect); its sentence count uses a plain regex where the original uses its own splitter. --fetch reads only the
sampled rows (about 15 MB: the 67 TMMLU+ test files, the rows of the others, 100 OCRBench pictures) into
outputs/qwen_bench/public/, and nothing else is downloaded; a run reads only that folder.
"""

import argparse
import base64
import csv
import io
import json
import math
import os
import random
import re
import string
import sys
import time

import requests

import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite
import qwen_bench as qb

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "outputs", "qwen_bench", "public")
ROWS = "https://datasets-server.huggingface.co/rows"
BFCL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
SEED = 20261104
SIZES = {"tmmlu_per_subject": 4, "gsm8k": 150, "ifeval": 200, "bfcl_simple": 100, "bfcl_multiple": 50, "ocrbench": 100}
TIMEOUT = 300


# ---------------------------------------------------------------- fetching the samples


def _rows(dataset, config, split, offset, length, get=requests.get, sleep=time.sleep):
    """One page of rows. The server answers 429 to a quick series of pages (66 subjects did it), so it waits and asks again."""
    for wait in (2, 5, 15, 30, 60):
        sleep(0.5)
        r = get(ROWS, params={"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}, timeout=60)
        if r.status_code != 429:
            break
        sleep(wait)
    r.raise_for_status()
    data = r.json()
    return [row["row"] for row in data["rows"]], data["num_rows_total"]


def _all_rows(dataset, config, split, get=requests.get):
    rows, total = _rows(dataset, config, split, 0, 100, get)
    while len(rows) < total:
        more, _ = _rows(dataset, config, split, len(rows), 100, get)
        if not more:
            break
        rows += more
    return rows


def sample(items, count, seed=SEED):
    """The same `count` items every time (a fixed seed), in their original order."""
    if len(items) <= count:
        return list(items)
    picked = sorted(random.Random(seed).sample(range(len(items)), count))
    return [items[i] for i in picked]


def _save(name, rows):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f"{name}: {len(rows)} rows", flush=True)


TMMLU = "https://huggingface.co/datasets/ikala/tmmluplus/"


def _have(name):
    return os.path.exists(os.path.join(DATA, f"{name}.json"))


def fetch(get=requests.get):
    """Read the sampled rows into DATA; a set already there is kept, so a fetch stopped halfway goes on where it was. TMMLU+
    comes as its 67 test files (5.8 MB) from the dataset repository: the rows server answered 429 to one page per subject."""
    if not _have("tmmlu"):
        files = get("https://huggingface.co/api/datasets/ikala/tmmluplus/tree/main/data", timeout=60).json()
        tmmlu = []
        for path in sorted(f["path"] for f in files if f["path"].endswith("_test.csv")):
            subject = os.path.basename(path).removesuffix("_test.csv")
            r = get(f"{TMMLU}resolve/main/{path}", timeout=60)
            r.raise_for_status()
            rows = list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))
            tmmlu += [{**row, "subject": subject} for row in sample(rows, SIZES["tmmlu_per_subject"], seed=SEED + len(subject))]
        _save("tmmlu", tmmlu)
    if not _have("gsm8k"):
        _save("gsm8k", sample(_all_rows("openai/gsm8k", "main", "test", get), SIZES["gsm8k"]))
    if not _have("ifeval"):
        ifeval = [row for row in _all_rows("google/IFEval", "default", "train", get) if all(i in CHECKERS for i in row["instruction_id_list"])]
        _save("ifeval", sample(ifeval, SIZES["ifeval"]))
    if _have("bfcl") and _have("ocrbench"):
        return
    bfcl = []
    for kind in ("simple", "multiple"):
        questions = [json.loads(line) for line in get(f"{BFCL}BFCL_v3_{kind}.json", timeout=60).text.splitlines() if line.strip()]
        answers = {a["id"]: a for a in (json.loads(line) for line in get(f"{BFCL}possible_answer/BFCL_v3_{kind}.json", timeout=60).text.splitlines() if line.strip())}
        bfcl += [{**q, "kind": kind, "ground_truth": answers[q["id"]]["ground_truth"]} for q in sample(questions, SIZES[f"bfcl_{kind}"])]
    _save("bfcl", bfcl)
    ocr = sample(_all_rows("echo840/OCRBench", "default", "test", get), SIZES["ocrbench"])
    folder = os.path.join(DATA, "ocrbench")
    os.makedirs(folder, exist_ok=True)
    for n, row in enumerate(ocr):
        picture = get(row["image"]["src"], timeout=60)
        picture.raise_for_status()
        row["image"] = f"ocrbench/{n:03d}.jpg"
        with open(os.path.join(DATA, row["image"]), "wb") as f:
            f.write(picture.content)
    _save("ocrbench", ocr)


def load(name):
    with open(os.path.join(DATA, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- asking


def chat(messages, *, predict, tools=None, get=requests.get, post=requests.post):
    """The reply message of one call, with the build this run uses and the options every Qwen call of the project uses."""

    def call(base):
        body = {"model": h3_idea.current_model(), "stream": False, "think": False, "keep_alive": "10m", "messages": messages,
                "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": predict}}  # fmt: skip
        if tools:
            body["tools"] = tools
        r = post(f"{base}/api/chat", json=body, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()["message"]

    return prompt_rewrite.with_ollama(call, get=get)


# ---------------------------------------------------------------- TMMLU+


def tmmlu_prompt(row):
    options = "\n".join(f"{k}. {row[k]}" for k in "ABCD")
    return f"以下是單選題，請只回答一個選項字母（A、B、C 或 D）。\n\n{row['question']}\n{options}\n答案："


def choice_of(text):
    """The first A-D that stands on its own in the reply, or None."""
    found = re.search(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", (text or "").strip())
    return found.group(1) if found else None


def suite_tmmlu():
    for row in load("tmmlu"):
        yield f"{row['subject']}:{row['question'][:20]}", lambda row=row: _tmmlu(row)


def _tmmlu(row):
    reply = chat([{"role": "user", "content": tmmlu_prompt(row)}], predict=16)["content"]
    return choice_of(reply) == row["answer"].strip(), reply


# ---------------------------------------------------------------- GSM8K

GSM8K_PROMPT = "Solve this problem step by step. End with a final line of the form: The answer is <number>.\n\n"


def number_of(text):
    """The final answer: after "The answer is" when it is there, else the last number in the text."""
    text = (text or "").replace(",", "")
    found = re.findall(r"answer is[^0-9\-]*(-?\d+(?:\.\d+)?)", text, re.I) or re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(found[-1]) if found else None


def gold_of(answer):
    return float(answer.split("####")[-1].strip().replace(",", ""))


def suite_gsm8k():
    for n, row in enumerate(load("gsm8k")):
        yield f"gsm8k {n}", lambda row=row: _gsm8k(row)


def _gsm8k(row):
    # 600 cut off 16 of Q4's 20 misses before the answer: the model checks its work at length
    reply = chat([{"role": "user", "content": GSM8K_PROMPT + row["question"]}], predict=2048)["content"]
    got = number_of(reply)
    return got is not None and math.isclose(got, gold_of(row["answer"]), abs_tol=1e-6), reply


# ---------------------------------------------------------------- IFEval (the checks of google-research's instructions.py)


def _words(text):
    return re.findall(r"\w+", text)


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _compare(count, relation, target):
    return count < target if relation == "less than" else count >= target


def _paragraphs_stars(text, n):
    parts = re.split(r"\s?\*\*\*\s?", text)
    count = len(parts)
    for i, part in enumerate(parts):
        if not part.strip():
            if i in (0, len(parts) - 1):
                count -= 1
            else:
                return False
    return count == n


def _nth_first_word(text, num_paragraphs, nth_paragraph, first_word):
    parts = [p for p in re.split(r"\n\n", text) if p.strip()]
    if len(parts) != num_paragraphs or nth_paragraph > len(parts):
        return False
    word = parts[nth_paragraph - 1].strip().split()[0].strip().lstrip("'").lstrip('"')
    got = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        got += letter.lower()
    return got == first_word.lower()


def _postscript(text, marker):
    pattern = {"P.P.S": r"\s*p\.\s?p\.\s?s.*$", "P.S.": r"\s*p\.\s?s\..*$"}.get(marker, r"\s*" + re.escape(marker.lower()) + r".*$")
    return bool(re.findall(pattern, text.lower(), flags=re.MULTILINE))


def _bullets(text, n):
    return len(re.findall(r"^\s*\*[^\*].*$", text, re.M)) + len(re.findall(r"^\s*-.*$", text, re.M)) == n


def _highlights(text, n):
    single = [h for h in re.findall(r"\*[^\n\*]*\*", text) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", text) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double) >= n


def _sections(text, splitter, n):
    return len(re.split(r"\s?" + re.escape(splitter) + r"\s?\d+\s?", text)) - 1 >= n


def _is_json(text):
    value = text.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(fence)
    value = value.removesuffix("```").strip()
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _two_responses(text):
    parts = text.split("******")
    valid = []
    for i, part in enumerate(parts):
        if part.strip():
            valid.append(part.strip())
        elif i not in (0, len(parts) - 1):
            return False  # an empty answer between two separators
    return len(valid) == 2 and valid[0] != valid[1]


CHECKERS = {
    "keywords:existence": lambda t, k: all(re.search(w, t, re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda t, k: not any(re.search(r"\b" + re.escape(w) + r"\b", t, re.I) for w in k["forbidden_words"]),
    "keywords:frequency": lambda t, k: _compare(len(re.findall(k["keyword"], t, re.I)), k["relation"], k["frequency"]),
    "keywords:letter_frequency": lambda t, k: _compare(t.lower().count(k["letter"].lower()), k["let_relation"], k["let_frequency"]),
    "length_constraints:number_paragraphs": lambda t, k: _paragraphs_stars(t, k["num_paragraphs"]),
    "length_constraints:number_words": lambda t, k: _compare(len(_words(t)), k["relation"], k["num_words"]),
    "length_constraints:number_sentences": lambda t, k: _compare(len(_sentences(t)), k["relation"], k["num_sentences"]),
    "length_constraints:nth_paragraph_first_word": lambda t, k: _nth_first_word(t, k["num_paragraphs"], k["nth_paragraph"], k["first_word"]),
    "detectable_content:number_placeholders": lambda t, k: len(re.findall(r"\[.*?\]", t)) >= k["num_placeholders"],
    "detectable_content:postscript": lambda t, k: _postscript(t, k["postscript_marker"]),
    "detectable_format:number_bullet_lists": lambda t, k: _bullets(t, k["num_bullets"]),
    "detectable_format:constrained_response": lambda t, k: any(o in t.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe.")),
    "detectable_format:number_highlighted_sections": lambda t, k: _highlights(t, k["num_highlights"]),
    "detectable_format:multiple_sections": lambda t, k: _sections(t, k["section_spliter"], k["num_sections"]),
    "detectable_format:json_format": lambda t, k: _is_json(t),
    "detectable_format:title": lambda t, k: any(x.strip("<>").strip() for x in re.findall(r"<<[^\n]+>>", t)),
    "combination:two_responses": lambda t, k: _two_responses(t),
    "combination:repeat_prompt": lambda t, k: t.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
    "startend:end_checker": lambda t, k: t.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "startend:quotation": lambda t, k: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "change_case:capital_word_frequency": lambda t, k: _compare(len([w for w in re.findall(r"\w+", t) if w.isupper()]), k["capital_relation"], k["capital_frequency"]),
    "change_case:english_capital": lambda t, k: t.isupper(),
    "change_case:english_lowercase": lambda t, k: t.islower(),
    "punctuation:no_comma": lambda t, k: "," not in t,
}  # fmt: skip


def ifeval_checks(text, row):
    """[bool] per instruction of the row; the prompt counts only when all are true (strict prompt-level accuracy)."""
    return [bool(text.strip()) and CHECKERS[i](text, {key: v for key, v in (kw or {}).items() if v is not None})
            for i, kw in zip(row["instruction_id_list"], row["kwargs"], strict=True)]  # fmt: skip


def suite_ifeval():
    for row in load("ifeval"):
        yield f"ifeval {row['key']}", lambda row=row: _ifeval(row)


def _ifeval(row):
    reply = chat([{"role": "user", "content": row["prompt"]}], predict=1200)["content"]
    checks = ifeval_checks(reply, row)
    return all(checks), {"checks": dict(zip(row["instruction_id_list"], checks, strict=True)), "reply": reply}


# ---------------------------------------------------------------- BFCL

TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def to_schema(node):
    """A BFCL parameter schema in the JSON-schema words Ollama expects."""
    if isinstance(node, dict):
        out = {k: to_schema(v) for k, v in node.items()}
        if isinstance(out.get("type"), str):
            out["type"] = TYPES.get(out["type"], out["type"])
        return out
    if isinstance(node, list):
        return [to_schema(v) for v in node]
    return node


def tools_of(row):
    """Ollama tools for the row's functions; names keep no dots (some servers refuse them), mapped back for scoring."""
    tools, names = [], {}
    for fn in row["function"]:
        safe = fn["name"].replace(".", "_")
        names[safe] = fn["name"]
        tools.append({"type": "function", "function": {"name": safe, "description": fn.get("description", ""), "parameters": to_schema(fn["parameters"])}})
    return tools, names


def _same(value, allowed):
    """BFCL's comparison, simplified: strings ignore case, spaces and punctuation, numbers compare as numbers."""
    for want in allowed:
        if isinstance(want, str) and isinstance(value, str):
            clean = str.maketrans("", "", string.punctuation + " ")
            if value.lower().translate(clean) == want.lower().translate(clean):
                return True
        elif isinstance(want, bool) or isinstance(value, bool):
            if value is want:
                return True
        elif isinstance(want, (int, float)) and isinstance(value, (int, float)):
            if math.isclose(value, want, rel_tol=1e-9):
                return True
        elif isinstance(want, list) and isinstance(value, list):
            if len(want) == len(value) and all(_same(v, [w]) for v, w in zip(value, want, strict=True)):
                return True
        elif isinstance(want, dict) and isinstance(value, dict):
            if set(value) <= set(want) and all(_same(value[k], want[k]) for k in value) and all("" in want[k] for k in set(want) - set(value)):
                return True
        elif value == want:
            return True
    return False


def bfcl_match(calls, ground_truth, names):
    """True when the reply makes exactly one call, to the right function, every required argument right and none unknown."""
    if len(calls) != 1 or len(ground_truth) != 1:
        return False
    fn = calls[0].get("function", {})
    name = names.get(fn.get("name"), fn.get("name"))
    (want_name, want_args), = ground_truth[0].items()
    if name != want_name:
        return False
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False
    if set(args) - set(want_args):
        return False
    for key, allowed in want_args.items():
        if key not in args:
            if "" not in allowed:
                return False
        elif not _same(args[key], [a for a in allowed if a != ""]):
            return False
    return True


def suite_bfcl():
    for row in load("bfcl"):
        yield f"{row['kind']} {row['id']}", lambda row=row: _bfcl(row)


def _bfcl(row):
    tools, names = tools_of(row)
    message = chat(row["question"][0], predict=300, tools=tools)
    calls = message.get("tool_calls") or []
    return bfcl_match(calls, row["ground_truth"], names), {"calls": calls, "reply": message.get("content")}


# ---------------------------------------------------------------- OCRBench


def ocr_match(reply, answers, question_type):
    """OCRBench's rule: an answer appears in the reply; maths expressions are compared without spaces."""
    reply = (reply or "").strip()
    for answer in answers:
        if question_type == "Handwritten Mathematical Expression Recognition":
            if answer.strip().replace("\n", " ").replace(" ", "") in reply.replace("\n", " ").replace(" ", ""):
                return True
        elif answer.lower().strip().replace("\n", " ") in reply.lower().replace("\n", " "):
            return True
    return False


def suite_ocrbench():
    for n, row in enumerate(load("ocrbench")):
        yield f"{row['question_type']} {n}", lambda row=row: _ocr(row)


def _ocr(row):
    with open(os.path.join(DATA, row["image"]), "rb") as f:
        picture = base64.b64encode(f.read()).decode()
    message = chat([{"role": "user", "content": row["question"] + "\nAnswer briefly.", "images": [picture]}], predict=120)
    return ocr_match(message["content"], row["answer"], row["question_type"]), message["content"]


SUITES = {"tmmlu": suite_tmmlu, "gsm8k": suite_gsm8k, "ifeval": suite_ifeval, "bfcl": suite_bfcl, "ocrbench": suite_ocrbench}


def margin(passed, total):
    """About 95 % of the noise of one score, in points: two builds closer than this are not told apart by this sample."""
    p = passed / total if total else 0
    return 196 * math.sqrt(p * (1 - p) / total) if total else 0


def earlier(path):
    """Rows a stopped run already wrote, so a rerun into the same folder only asks the rest.

    A case that ended in a connection error is asked again, and a half-written last line is dropped."""
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not str(row.get("raw", "")).startswith(("ConnectionError", "ReadTimeout", "ConnectTimeout")):
                    rows.append(row)
    return rows


def run(builds, suites, out):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "results.jsonl")
    rows = earlier(path)
    seen = {(r["build"], r["suite"], r["case"]) for r in rows}
    for build in builds:
        os.environ["QWEN_BUILD"] = build
        gpu_topology.reset()
        print(f"=== {build}: {gpu_topology.describe()}", flush=True)
        try:
            for name in suites:
                started = time.time()
                for case, attempt in SUITES[name]():
                    if (build, name, case) in seen:
                        continue
                    t = time.time()
                    try:
                        ok, raw = attempt()
                    except (requests.RequestException, KeyError, ValueError, TypeError, gc.UsageError) as exc:
                        ok, raw = False, f"{type(exc).__name__}: {exc}"
                    row = {"build": build, "suite": name, "case": case, "ok": bool(ok), "raw": raw, "seconds": round(time.time() - t, 1)}
                    rows.append(row)
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                done = [r for r in rows if r["build"] == build and r["suite"] == name]
                print(f"  {name}: {sum(r['ok'] for r in done)}/{len(done)}, {time.time() - started:.0f} s", flush=True)
        finally:
            h3_idea.stop_pinned()
            time.sleep(3)
    table = qb.scores(rows)
    noise = "\n".join(f"- {s} {b}：±{margin(c[0], c[1]):.0f} 分" for s, cells in table.items() for b, c in cells.items())
    text = qb.report(rows, list(dict.fromkeys(r["build"] for r in rows))) +"\n\n95% 雜訊範圍（差距小於這個就分不出高下）：\n" + noise
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="Public benchmark samples for the local Qwen builds")
    p.add_argument("builds", nargs="*", help=", ".join(gpu_topology.LLM_BUILDS))  # choices= refuses an empty list here
    p.add_argument("--fetch", action="store_true", help="read the samples into outputs/qwen_bench/public (about 10 MB)")
    p.add_argument("--suites", nargs="*", default=list(SUITES), choices=list(SUITES))
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    unknown = [b for b in a.builds if b not in gpu_topology.LLM_BUILDS]
    if unknown:
        p.error(f"unknown builds {unknown}: {', '.join(gpu_topology.LLM_BUILDS)}")
    if a.fetch:
        fetch()
    if a.builds:
        run(a.builds, a.suites, a.out or os.path.join(ROOT, "outputs", "qwen_bench", "public_" + time.strftime("%Y%m%d_%H%M%S")))


if __name__ == "__main__":
    try:
        main()
    except gc.UsageError as exc:
        raise SystemExit(str(exc)) from None
    finally:
        sys.stdout.flush()
