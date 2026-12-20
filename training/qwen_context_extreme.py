"""Push Qwen3.5 9B (Q4_K_M) as far as it goes on the RTX 2070 (8 GB): which num_ctx still fits, and does it still find things.

qwen_context.py showed that at the default settings Ollama leaves part of the model on the CPU from num_ctx 16384 on
(84% in VRAM at 16384, 78% at 32768) although 1.7-1.8 GB of the card is still free. This script tries the settings that
squeeze the most out of the card, one config at a time, and tests each reachable context with questions taken from the
RULER long-context benchmark (NVIDIA, arXiv 2404.06654), which is the usual way to ask "how much of the window can the
model really use":

    single     one needle ("the special magic number for <key> is <7 digits>") in filler text, asked back
    multikey   the same plus several distractor needles with other keys; only the asked key counts
    multivalue three needles with the SAME key; all three values must come back
    vartrack   variable tracking (multi-hop): chains "VAR A = 12345", "VAR B = VAR A", ... hidden in the filler next to
               distractor chains; list every variable that ends up holding the asked value
    cwe        common words extraction (aggregation): a long numbered word list where 10 words occur ~10x as often as
               the others; name the 10 most frequent. The hardest of these for a small model.

Configs (CONFIGS): the KV cache type (f16 / q8_0 / q4_0), a smaller prompt batch (a smaller compute buffer) and num_gpu
forced to all layers (skips Ollama's conservative estimate). Each cell starts from a card cooled under COOL_C, measures
the memory actually used, prefill / first word / reply speed at 90% fill, then NIAH_SEEDS rounds of the three tasks with
the needles at different depths. Results: outputs/qwen_context/extreme_<timestamp>.json. Needs ComfyUI and the GUI's
Ollama servers stopped.

    ComfyUI\\.venv\\Scripts\\python.exe training\\qwen_context_extreme.py
    ComfyUI\\.venv\\Scripts\\python.exe training\\qwen_context_extreme.py --config q4kv_forced --ctx 32768
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_topology  # noqa: E402
import h3_idea  # noqa: E402
import qwen_context as qc  # noqa: E402

COOL_C = 60
CONTEXTS = (8192, 16384, 24576, 32768, 49152, 65536)
NIAH_SEEDS = 2
FILL = 0.9  # share of num_ctx the haystack takes
BUILD = "Q4_K_M"
CARD = "2070"
NUM_PREDICT = 48
TASKS = ("single", "multikey", "multivalue", "vartrack", "cwe")
NUM_PREDICT_BY_TASK = {"vartrack": 64, "cwe": 160}
SYL = ("ba", "ko", "ri", "ta", "mu", "ne", "so", "li", "du", "pa", "vi", "ro", "ze", "fa", "gu", "he", "ni", "yo", "ka", "tu")  # fmt: skip
KEY_WORDS = ("amber", "falcon", "harbor", "violet", "copper", "meadow", "lantern", "marble", "willow", "saffron",
             "thunder", "velvet", "glacier", "orchid", "compass", "ember")  # fmt: skip
# name -> (server env, request options). Server env is read once at server start, so each config gets its own server.
CONFIGS = {
    "base": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}, {}),
    "f16kv": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "f16"}, {}),
    "q4kv": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q4_0"}, {}),
    "q4kv_forced": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q4_0"}, {"num_gpu": 99, "num_batch": 256}),
    "q8kv_big": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}, {"num_gpu": 99}),  # for the 16 GB card
    "f16kv_big": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "f16"}, {"num_gpu": 99}),
    "q8kv_forced": ({"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}, {"num_gpu": 99, "num_batch": 256}),
}  # fmt: skip


def haystack_paragraphs():
    """Filler paragraphs: the project's own guide text (no fact words, no code fences), a Chinese+English mix."""
    out = []
    for chunk in qc.filler_answers():
        out.extend(p for p in chunk.split("\n\n") if p.strip())
    return out


def _number(rng):
    return str(rng.randint(1_000_000, 9_999_999))


def _name(rng, used):
    while True:
        n = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5))
        if n not in used:
            used.add(n)
            return n


def _filler(rng, paragraphs, target_tokens):
    lines, used = [], 0
    while used < target_tokens:
        p = paragraphs[rng.randrange(len(paragraphs))]
        lines.append(p)
        used += qc.prompt_chat.estimate_tokens(p)
    return lines


def build_task(task, target_tokens, seed, paragraphs):
    """(prompt, expected) for one RULER-style task; expected is a list of strings that must appear in the reply."""
    rng = random.Random(f"{task}-{seed}-{target_tokens}")
    if task == "vartrack":
        return _build_vartrack(rng, target_tokens, paragraphs)
    if task == "cwe":
        return _build_cwe(rng, target_tokens)
    keys = rng.sample(KEY_WORDS, 6)
    if task == "single":
        needles, ask = [(keys[0], _number(rng))], keys[0]
    elif task == "multikey":
        needles = [(k, _number(rng)) for k in keys[:5]]
        ask = rng.choice(keys[:5])
    elif task == "multivalue":
        needles = [(keys[0], _number(rng)) for _ in range(3)]
        ask = keys[0]
    else:
        raise ValueError(task)
    expected = [v for k, v in needles if k == ask]
    lines = _filler(rng, paragraphs, target_tokens)
    n = len(needles)
    depths = sorted(((i + 0.5) / n + rng.uniform(-0.3, 0.3) / n) for i in range(n))
    for (key, value), depth in sorted(zip(needles, depths, strict=True), key=lambda x: -x[1]):
        lines.insert(int(depth * len(lines)), f"One of the special magic numbers for {key} is: {value}.")
    context = "\n\n".join(lines)
    q = f"What is the special magic number for {ask} mentioned in the provided text?"
    if task == "multivalue":
        q = f"What are all the special magic numbers for {ask} mentioned in the provided text?"
    prompt = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
              f"I will quiz you about the numbers afterwards.\n\n{context}\n\n{q} Answer with only the number"
              f"{'s' if task == 'multivalue' else ''}.")  # fmt: skip
    return prompt, expected


def _build_vartrack(rng, target_tokens, paragraphs, hops=4, chains=3):
    """One chain holds the asked value, the others hold other values; each chain is `hops`+1 variables long."""
    used = set()
    lines = _filler(rng, paragraphs, target_tokens)
    expected, value = [], _number(rng)
    inserts = []  # (position, order within the chain, text)
    for c in range(chains):
        val = value if c == 0 else _number(rng)
        names = [_name(rng, used) for _ in range(hops + 1)]
        if c == 0:
            expected = names
        positions = sorted(rng.randrange(len(lines)) for _ in names)
        for i, (name, pos) in enumerate(zip(names, positions, strict=True)):
            inserts.append((pos, i, f"VAR {name} = {val}." if i == 0 else f"VAR {name} = VAR {names[i - 1]}."))
    for pos, _, text in sorted(inserts, key=lambda x: (-x[0], -x[1])):
        lines.insert(pos, text)
    prompt = ("Memorize and track the chain(s) of variable assignments hidden in the following text.\n\n"
              + "\n\n".join(lines)
              + f"\n\nFind all variables that are assigned the value {value} in the text above. "
              "Answer with only the variable names, separated by spaces.")  # fmt: skip
    return prompt, expected


def _build_cwe(rng, target_tokens, common=10, common_times=30, other_times=3):
    """A numbered word list: `common` words appear `common_times` times, every other word `other_times` times."""
    # a numbered entry is ~8-9 tokens (3-4 syllable words) (the earlier 2.73 came from a prompt Ollama had already cut in half: it reports the
    # cut length). target_tokens is the stretched estimate (fill-scale 1.25), so the real size wanted is ~0.8 of it
    entries = max(common * common_times + 60, int(target_tokens * 0.8 / 11.0))
    rest = (entries - common * common_times) // other_times
    words = set()
    while len(words) < rest + common + 10:
        words.add("".join(rng.choice(SYL) for _ in range(rng.choice((3, 4)))))
    words = sorted(words)
    rng.shuffle(words)
    top = words[:common]
    bag = top * common_times + [w for w in words[common : common + rest] for _ in range(other_times)]
    rng.shuffle(bag)
    listing = " ".join(f"{i + 1}. {w}" for i, w in enumerate(bag))
    prompt = ("Below is a numbered list of words. In it, certain words appear more often than others. Memorize the ones "
              f"that appear most often.\n\n{listing}\n\nWhat are the {common} most common words in the list above? "
              "Answer with only the words, separated by spaces.")  # fmt: skip
    return prompt, top


def grade(reply, expected):
    """Share of the expected strings (numbers, variable names, words) that appear in the reply."""
    found = set(re.findall(r"[A-Za-z0-9]+", reply))
    return sum(v in found for v in expected) / len(expected)


def post(model, prompt, num_ctx, num_predict, options):
    body = {"model": model, "prompt": prompt, "stream": False, "think": False, "keep_alive": "10m",
            "options": {"temperature": 0.0, "seed": 7, "num_ctx": num_ctx, "num_predict": num_predict, **options}}  # fmt: skip
    t0 = time.time()
    r = requests.post(f"{qc.base()}/api/generate", json=body, timeout=3600)
    if not r.ok:
        return {"error": f"HTTP {r.status_code}: {r.text[:200]}", "wall_s": time.time() - t0}
    return {**r.json(), "wall_s": time.time() - t0}


def run_cell(model, gpu, num_ctx, options, paragraphs, seeds, cool_c=COOL_C, tasks=TASKS, fill_scale=1.0):
    qs = qc._qs()
    qc.unload(model)
    temp0, waited = qs.wait_cool(gpu.uuid, limit=cool_c)
    cell = {"num_ctx": num_ctx, "start_temp_c": temp0, "cool_wait_s": waited}
    print(f"  num_ctx {num_ctx}: start {temp0:.0f}C (waited {waited}s)", flush=True)
    with qs.Sampler(gpu.uuid) as sampler:
        try:
            d = post(model, "你好", num_ctx, 1, options)
            if "error" in d:
                cell["error"] = d["error"]
                print(f"    load failed: {d['error']}", flush=True)
                return cell
            share, size = qc.vram_share(model)
            mem = qs.smi(gpu.uuid)["mem"]
            cell["fit"] = {"load_s": d["load_duration"] / 1e9, "vram_share": share, "model_bytes": size,
                           "mem_mib": mem, "free_mib": gpu.total_mib - mem}  # fmt: skip
            print(f"    in VRAM {share:.0%}, {mem:.0f} MiB used, {gpu.total_mib - mem:.0f} free, "
                  f"load {cell['fit']['load_s']:.1f}s", flush=True)  # fmt: skip
            if (share or 0) < 0.99:
                cell["note"] = "part of the model runs on the CPU"
            cell["niah"] = []
            target = int((FILL * num_ctx - 200) * fill_scale)
            for seed in seeds:
                for task in tasks:
                    prompt, expected = build_task(task, target, seed, paragraphs)
                    d = post(model, prompt, num_ctx, NUM_PREDICT_BY_TASK.get(task, NUM_PREDICT), options)
                    if "error" in d:
                        row = {"task": task, "seed": seed, "error": d["error"]}
                    else:
                        pt = d["prompt_eval_count"]
                        row = {"task": task, "seed": seed, "expected": expected, "reply": d["response"],
                               "score": grade(d["response"], expected), "prompt_tokens": pt, "fill": pt / num_ctx,
                               "prefill_tok_s": pt / (d["prompt_eval_duration"] / 1e9),
                               "first_word_s": d["prompt_eval_duration"] / 1e9,
                               "reply_tok_s": d["eval_count"] / (d["eval_duration"] / 1e9) if d.get("eval_duration") else None}  # fmt: skip
                    # Ollama cuts an over-long prompt to about half the window and reports the cut length
                    if "fill" in row and (row["fill"] > 0.98 or abs(row["prompt_tokens"] - num_ctx / 2) <= 4):
                        row["truncated"] = True
                    cell["niah"].append(row)
                    print(f"    {task:<10} seed {seed}: "
                          + (f"score {row['score']:.2f}, {row['prompt_tokens']} tok ({row['fill']:.0%}{' CUT' if row.get('truncated') else ''}), prefill {row['prefill_tok_s']:.0f} tok/s, "
                             f"first word {row['first_word_s']:.0f}s, reply {row['reply_tok_s'] or 0:.1f} tok/s"
                             if "score" in row else row["error"]), flush=True)  # fmt: skip
        except requests.RequestException as exc:
            cell["error"] = f"{type(exc).__name__}: {exc}"
            print(f"    error: {cell['error']}", flush=True)
    cell["gpu_stats"] = sampler.summary()
    return cell


def summarize(result):
    lines = []
    for name, cells in result["configs"].items():
        for c in cells:
            if "fit" not in c:
                lines.append(f"{name:<12} {c['num_ctx']:>6}  {c.get('error', '')}")
                continue
            f, rows = c["fit"], c.get("niah") or []

            def avg(task):
                v = [r["score"] for r in rows if r["task"] == task and "score" in r]
                return f"{sum(v) / len(v):.2f}" if v else " - "

            last = next((r for r in reversed(rows) if "score" in r), {})
            lines.append(
                f"{name:<12} {c['num_ctx']:>6}  VRAM {f['vram_share']:.0%} {f['mem_mib']:>5.0f}MiB free {f['free_mib']:>5.0f}  "
                + " ".join(f"{t} {avg(t)}" for t in TASKS) + "  "
                f"prefill {last.get('prefill_tok_s', 0):4.0f}tok/s first {last.get('first_word_s', 0):5.1f}s "
                f"reply {last.get('reply_tok_s') or 0:4.1f}  peak {c.get('gpu_stats', {}).get('peak_temp_c', 0):.0f}C"
            )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Qwen3.5 9B on the RTX 2070: extreme settings x context, RULER-style NIAH")
    p.add_argument("--config", action="append", choices=list(CONFIGS), help=f"default: {' '.join(CONFIGS)}")
    p.add_argument("--ctx", action="append", type=int, help=f"num_ctx (repeatable; default {CONTEXTS})")
    p.add_argument("--seeds", type=int, default=NIAH_SEEDS)
    p.add_argument("--seed-start", type=int, default=0, help="first needle seed (seeds 0..n-1 were already run)")
    p.add_argument("--task", action="append", choices=list(TASKS), help=f"default: {' '.join(TASKS)}")
    p.add_argument("--fill-scale", type=float, default=1.0, help="stretch the haystack (the token estimate runs low)")
    p.add_argument("--card", default=CARD, help="part of the card's name (default 2070; 5060 for the 16 GB card)")
    p.add_argument("--build", default=BUILD, choices=list(gpu_topology.LLM_BUILDS))
    p.add_argument("--cool-c", type=int, default=COOL_C, help="wait for the card to drop under this before each cell")
    p.add_argument("--force", action="store_true", help="run even when ComfyUI or a GUI Qwen holds a card")
    a = p.parse_args(argv)
    held = qc.busy()
    if held and not a.force:
        p.error("stop these first: " + "; ".join(held))
    gpu = next(g for g in gpu_topology.detect() if a.card in g.name)
    model = f"{h3_idea.QWEN_REPO}:{a.build}"
    folder = h3_idea.model_folder(model)
    if not folder:
        p.error("model not found")
    paragraphs = haystack_paragraphs()
    contexts = a.ctx or list(CONTEXTS)
    result = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "build": a.build, "card": gpu.name, "contexts": contexts, "fill": FILL,
              "cool_c": COOL_C, "seeds": a.seeds, "configs": {},
              "ollama": subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()}  # fmt: skip
    os.makedirs(qc.OUT_DIR, exist_ok=True)
    path = os.path.join(qc.OUT_DIR, time.strftime("extreme_%Y%m%d_%H%M%S") + ".json")
    for name in a.config or list(CONFIGS):
        env, options = CONFIGS[name]
        print(f"\n== {name}: {env} {options}", flush=True)
        qc.SERVER_ENV.clear()
        qc.SERVER_ENV.update(env)
        proc = qc.start_server(gpu, folder)
        cells = result["configs"].setdefault(name, [])
        try:
            for num_ctx in contexts:
                cells.append(run_cell(model, gpu, num_ctx, options, paragraphs, range(a.seed_start, a.seed_start + a.seeds), a.cool_c,
                                      tuple(a.task or TASKS), a.fill_scale))
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                if cells[-1].get("note") and not options:
                    print("    (spills to CPU: bigger contexts of this config skipped)", flush=True)
                    break
            qc.unload(model)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
            time.sleep(3)
    result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n" + summarize(result))
    print(f"\n{path}")


if __name__ == "__main__":
    main()
