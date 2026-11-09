"""How much context the Qwen assistant (qwen3.5:9b) should get on each card: memory, speed and how well a long chat is
remembered, at several num_ctx values.

For each card/build pair (default: RTX 2070 Q4_K_M, the chat's usual place, and RTX 5060 Ti Q4_K_M and Q8_0) this starts
a private `ollama serve` pinned to that card (qwen_speed's pinning, port PORT, so the GUI's servers are left alone) and,
for every num_ctx in CONTEXTS, after the card has cooled under COOL_C:

- fit: the share of the model in VRAM (/api/ps; below 100% part of it runs on the CPU), the card's memory after loading
  and what is left free, the load time
- speed: prompt tokens per second and the wait for the first word with the context filled to FILLS, and reply tokens/s
- long-chat memory, the main question. A made-up chat in the panel's own format (prompt_chat.SYSTEM, real assistant
  replies cut from PROMPT_GUIDE.md as the talk in between) settles six FACTS at the start, the middle and later on, then
  asks for the prompt. Scored: which facts are in the ```prompt block, by where they were said, and whether the reply
  still keeps the format (one block). Two chat styles:
    ack    - the assistant only acknowledges each fact (what is remembered is what is still in the window)
    blocks - the assistant answers each fact with the whole prompt so far, as the real panel does; sent with
             prompt_chat.fit_history with keep_block off (A) and on (B)
  CHAT_TOKENS gives two chat lengths; SEEDS repetitions each.
- overflow: the ack chat sent whole when it is longer than num_ctx, to see what Ollama itself does (prompt_eval_count,
  facts kept, format kept, or an error).

The ComfyUI and GUI Ollama servers must be stopped (checked first). Results: outputs/qwen_context/<timestamp>.json.

    ComfyUI\\.venv\\Scripts\\python.exe training\\qwen_context.py
    ComfyUI\\.venv\\Scripts\\python.exe training\\qwen_context.py --pair 2070:Q4_K_M --ctx 4096 --ctx 16384 --seeds 1
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_topology  # noqa: E402
import h3_idea  # noqa: E402
import prompt_chat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 21438  # not the GUI's 21434-21436 nor qwen_speed's 21437
COOL_C = 60
CONTEXTS = (4096, 8192, 16384, 32768)
PAIRS = (("2070", "Q4_K_M"), ("5060", "Q4_K_M"), ("5060", "Q8_0"))
FILLS = (0.25, 0.5, 0.9)
CHAT_TOKENS = (10000, 26000)  # estimated (prompt_chat.estimate_tokens) size of the two test chats
SEEDS = (0, 1, 2)
NUM_PREDICT = 600
SPEED_PREDICT = 128
TEMPERATURE = 0.6  # the chat panel's
POSITIONS = {"early": 0.08, "mid": 0.4, "late": 0.7}  # where in the chat the facts are said (share of its turns)
OUT_DIR = os.path.join(ROOT, "outputs", "qwen_context")
GUIDE = os.path.join(ROOT, "training", "PROMPT_GUIDE.md")
BUSY_PORTS = (11434, 21434, 21435, 21436)
COMFYUI = "http://127.0.0.1:8188/system_stats"

# key, what the user says, the phrase in the assistant's running prompt, the words that count as remembered. The English
# words are there because in a long chat Qwen sometimes writes the block in English (the talk in between holds English
# prompt examples); that is scored apart, as block_chinese.
FACTS = (
    ("hair", "人物是二十五歲的女生，銀灰色的短髮。", "一位二十五歲、銀灰色短髮的女生",
     ("銀灰", "銀髮", "銀色短髮", "灰色短髮", "silver-grey", "silver-gray", "silver grey", "silver gray", "silver hair",
      "grey hair", "gray hair")),
    ("outfit", "她穿一件墨綠色的燈芯絨外套。", "穿著墨綠色燈芯絨外套", ("墨綠", "燈芯絨", "corduroy", "dark green")),
    ("place", "地點在基隆港邊的一間舊倉庫裡。", "在基隆港邊的舊倉庫裡", ("倉庫", "warehouse")),
    ("light", "光線是黃昏的橘色逆光，從她背後照過來。", "黃昏的橘色逆光從背後照來", ("橘", "orange")),
    ("prop", "她手上拿著一台底片相機。", "手上拿著一台底片相機", ("底片", "相機", "camera")),
    ("framing", "構圖用半身、低角度仰拍。", "半身、低角度仰拍", ("仰拍", "低角度", "仰角", "low angle", "low-angle")),
)  # fmt: skip
ASK = "好，請把我們前面講定的畫面設定全部整理成一個 prompt，不要漏掉任何一項。"
QUESTIONS = (
    "Pony 和 Z-Image 寫提示詞的方式差在哪？",
    "score 標籤是做什麼用的？",
    "負面詞要怎麼寫比較好？",
    "人物的年齡要怎麼寫才不會被畫得太老？",
    "場景描述要寫多細？",
    "構圖的詞有哪些常用的？",
    "光線怎麼描述比較有效？",
    "服裝的細節要寫到什麼程度？",
    "可以給我看一個完整的範例嗎？",
    "這些設定在 GUI 裡要去哪裡改？",
    "如果手常常畫壞要怎麼辦？",
    "同一個角色要怎麼保持臉一致？",
)
CHUNK_CHARS = 700


def _qs():
    """qwen_speed (nvidia-smi sampling, cool-down, the prefill filler), imported only when measuring: it needs psutil,
    which the offline test environment does not have."""
    import qwen_speed

    return qwen_speed


def _banned_words():
    words = {w for _, _, _, ws in FACTS for w in ws}
    return words | {"基隆", "```"}


def filler_answers(path=GUIDE, chunk=CHUNK_CHARS):
    """Assistant replies for the talk between the facts: PROMPT_GUIDE.md cut into pieces of about `chunk` characters,
    without any paragraph that holds a fact word (it would count as remembered) or a code fence (a ```prompt block in the
    filler would be carried as the settled picture)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    banned = _banned_words()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and not any(w in p.lower() for w in banned)]
    out, cur = [], ""
    for p in paras:
        cur = f"{cur}\n\n{p}" if cur else p
        if len(cur) >= chunk:
            out.append(cur[: chunk * 2])
            cur = ""
    if cur:
        out.append(cur)
    return out


def _fact_order(seed):
    """The facts in the order they are said: rotated by the seed, so over three seeds each fact is said early, in the
    middle and late."""
    k = (2 * seed) % len(FACTS)
    return list(FACTS[k:] + FACTS[:k])


def _where(order):
    names = list(POSITIONS)
    return {fact[0]: names[i // 2] for i, fact in enumerate(order)}


def build_chat(target_tokens, seed, style, answers):
    """(history, where): a chat of about target_tokens (estimated) that says the six facts at POSITIONS, two at each.
    style "ack": the assistant only acknowledges a fact; "blocks": it answers with the whole ```prompt so far."""
    if style not in ("ack", "blocks"):
        raise ValueError(style)
    order = _fact_order(seed)
    filler, i = [], 0
    while sum(prompt_prefix_tokens(m) for m in filler) < target_tokens:
        filler.append({"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]})
        filler.append({"role": "assistant", "content": answers[(i + seed) % len(answers)]})
        i += 1
    turns = [filler[j : j + 2] for j in range(0, len(filler), 2)]
    slots = {name: round(share * len(turns)) for name, share in POSITIONS.items()}
    said, history = [], []
    groups = {name: order[2 * k : 2 * k + 2] for k, name in enumerate(POSITIONS)}
    for t, turn in enumerate(turns):
        for name, at in slots.items():
            if t == at:
                for fact in groups[name]:
                    said.append(fact)
                    history.append({"role": "user", "content": fact[1]})
                    if style == "ack":
                        history.append({"role": "assistant", "content": "好，這一點記下了。"})
                    else:
                        running = "，".join(f[2] for f in said) + "。"
                        history.append({"role": "assistant", "content": f"好，更新如下：\n```prompt\n{running}\n```"})
        history.extend(turn)
    return history, _where(order)


def prompt_prefix_tokens(message):
    return prompt_chat.estimate_tokens(message["content"])


def score(reply, where):
    """What the reply kept: per fact whether its words are in the ```prompt block, per position the share kept, and the
    format (exactly one block)."""
    block = prompt_chat.extract_block(reply, "prompt") or ""
    low = block.lower()
    kept = {key: any(w in low for w in words) for key, _, _, words in FACTS}
    by_pos = {}
    for key, pos in where.items():
        by_pos.setdefault(pos, []).append(kept[key])
    outside = re.sub(r"```.*?```", "", reply, flags=re.S)
    return {
        "kept": kept,
        "recall": sum(kept.values()) / len(kept),
        "by_position": {p: sum(v) / len(v) for p, v in by_pos.items()},
        "blocks": len(re.findall(r"```prompt", reply)),
        "format_ok": len(re.findall(r"```prompt", reply)) == 1,
        "block_chinese": bool(block) and sum(ord(c) > 0x2E80 for c in block) / len(block) > 0.3,
        "outside_chars": len(outside.strip()),
    }


# --- the server ---------------------------------------------------------------------------------------------------


def base():
    return f"http://127.0.0.1:{PORT}"


def busy():
    """What already holds a card: a running ComfyUI or a Qwen loaded by one of the GUI's servers."""
    found = []
    try:
        if requests.get(COMFYUI, timeout=2).ok:
            found.append("ComfyUI (8188)")
    except requests.RequestException:
        pass
    for port in BUSY_PORTS:
        try:
            models = requests.get(f"http://127.0.0.1:{port}/api/ps", timeout=2).json().get("models") or []
        except (requests.RequestException, ValueError):
            continue
        if models:
            found.append(f"Ollama {port}: {', '.join(m.get('name', '?') for m in models)}")
    return found


SERVER_ENV = {}  # --server-env: extra settings for the server (e.g. OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0)


def start_server(gpu, folder):
    env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{PORT}", OLLAMA_MODELS=folder, OLLAMA_VULKAN="0",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu.uuid, **SERVER_ENV)  # fmt: skip
    proc = subprocess.Popen([shutil.which("ollama"), "serve"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    for _ in range(60):
        try:
            if requests.get(f"{base()}/api/tags", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"ollama serve did not come up on port {PORT}")


def unload(model):
    requests.post(f"{base()}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    for _ in range(60):
        if not requests.get(f"{base()}/api/ps", timeout=5).json().get("models"):
            return
        time.sleep(0.5)


def vram_share(model):
    for m in requests.get(f"{base()}/api/ps", timeout=5).json().get("models", []):
        if model in (m.get("model"), m.get("name")):
            return m.get("size_vram", 0) / max(m.get("size", 1), 1), m.get("size", 0)
    return None, None


def generate(model, prompt, num_ctx, num_predict, seed=7):
    body = {"model": model, "prompt": prompt, "stream": False, "think": False, "keep_alive": "10m",
            "options": {"temperature": 0.2, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict}}  # fmt: skip
    t0 = time.time()
    r = requests.post(f"{base()}/api/generate", json=body, timeout=1800)
    r.raise_for_status()
    return {**r.json(), "wall_s": time.time() - t0}


def chat(model, messages, num_ctx, seed):
    body = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "10m",
            "options": {"temperature": TEMPERATURE, "seed": seed, "num_ctx": num_ctx, "num_predict": NUM_PREDICT}}  # fmt: skip
    t0 = time.time()
    r = requests.post(f"{base()}/api/chat", json=body, timeout=1800)
    if not r.ok:
        return {"error": f"HTTP {r.status_code}: {r.text[:300]}", "wall_s": time.time() - t0}
    d = r.json()
    return {
        "reply": d["message"]["content"],
        "prompt_tokens": d.get("prompt_eval_count"),
        "prompt_s": (d.get("prompt_eval_duration") or 0) / 1e9,
        "reply_tokens": d.get("eval_count"),
        "reply_tok_s": d["eval_count"] / (d["eval_duration"] / 1e9) if d.get("eval_duration") else None,
        "wall_s": time.time() - t0,
    }


# --- one card/build/context ------------------------------------------------------------------------------------------


def measure_fit(model, gpu, num_ctx):
    unload(model)
    before = _qs().smi(gpu.uuid)["mem"]
    d = generate(model, "你好", num_ctx, 1)
    share, size = vram_share(model)
    after = _qs().smi(gpu.uuid)["mem"]
    return {"load_s": d["load_duration"] / 1e9, "vram_share": share, "model_bytes": size,
            "mem_before_mib": before, "mem_after_mib": after, "free_mib": gpu.total_mib - after}  # fmt: skip


def measure_speed(model, num_ctx):
    out = []
    for fill in FILLS:
        prompt = _qs().prefill_prompt(int(fill * num_ctx) - SPEED_PREDICT, f"ctx-{num_ctx}-{fill}-{time.time_ns()}")
        d = generate(model, prompt, num_ctx, SPEED_PREDICT)
        out.append({
            "fill": fill, "prompt_tokens": d["prompt_eval_count"],
            "prompt_tok_s": d["prompt_eval_count"] / (d["prompt_eval_duration"] / 1e9),
            "first_word_s": d["prompt_eval_duration"] / 1e9,
            "reply_tok_s": d["eval_count"] / (d["eval_duration"] / 1e9) if d.get("eval_duration") else None,
        })  # fmt: skip
        print(f"      fill {fill:.0%}: {out[-1]['prompt_tokens']} tok, prefill {out[-1]['prompt_tok_s']:.0f} tok/s, "
              f"first word {out[-1]['first_word_s']:.1f}s, reply {out[-1]['reply_tok_s'] or 0:.1f} tok/s", flush=True)  # fmt: skip
    return out


def ask_chat(model, history, num_ctx, seed, mode):
    """mode: "fit" (prompt_chat.fit_history, keep_block off), "fit_block" (on) or "raw" (the whole chat, Ollama cuts)."""
    if mode == "raw":
        sent, system, dropped = history, prompt_chat.SYSTEM, 0
    else:
        sent, system, dropped = prompt_chat.fit_history(history, system=prompt_chat.SYSTEM, message=ASK, num_ctx=num_ctx,
                                                        keep_block=mode == "fit_block")  # fmt: skip
    messages = [{"role": "system", "content": system}, *sent, {"role": "user", "content": ASK}]
    est = sum(prompt_chat.estimate_tokens(m["content"]) for m in messages)
    res = chat(model, messages, num_ctx, seed)
    res.update(mode=mode, dropped=dropped, sent_messages=len(sent), estimated_tokens=est, carried=system != prompt_chat.SYSTEM)
    return res


def measure_memory(model, num_ctx, seeds, answers):
    rows = []
    for length in CHAT_TOKENS:
        for seed in seeds:
            runs = [("ack", "fit"), ("blocks", "fit"), ("blocks", "fit_block")]
            if length * 0.9 > num_ctx and seed == seeds[0]:
                runs.append(("ack", "raw"))
            for style, mode in runs:
                history, where = build_chat(length, seed, style, answers)
                res = ask_chat(model, history, num_ctx, 100 + seed, mode)
                if "reply" in res:
                    res["score"] = score(res["reply"], where)
                res.update(chat_tokens=length, seed=seed, style=style, where=where)
                rows.append(res)
                s = res.get("score") or {}
                print(f"      chat ~{length} seed {seed} {style}/{mode}: "
                      + (f"recall {s.get('recall', 0):.2f} {s.get('by_position')}, format {s.get('format_ok')}, "
                         f"prompt {res.get('prompt_tokens')} tok (est {res['estimated_tokens']}), dropped {res['dropped']}"
                         if s else res.get("error", "?")), flush=True)  # fmt: skip
    return rows


def run_pair(gpu, build, contexts, seeds, answers, skip_memory=False):
    model = f"{h3_idea.QWEN_REPO}:{build}"
    folder = h3_idea.model_folder(model)
    if not folder:
        yield {"gpu": gpu.name, "build": build, "error": "model not found"}
        return
    proc = start_server(gpu, folder)
    try:
        for num_ctx in contexts:
            unload(model)
            temp0, waited = _qs().wait_cool(gpu.uuid, limit=COOL_C)
            print(f"  {gpu.name} {build} num_ctx {num_ctx}: start {temp0:.0f}C (waited {waited}s)", flush=True)
            cell = {"gpu": gpu.name, "build": build, "num_ctx": num_ctx, "start_temp_c": temp0, "cool_wait_s": waited}
            with _qs().Sampler(gpu.uuid) as sampler:
                try:
                    cell["fit"] = measure_fit(model, gpu, num_ctx)
                    f = cell["fit"]
                    print(f"    in VRAM {f['vram_share']:.0%}, card {f['mem_after_mib']:.0f} MiB used, "
                          f"{f['free_mib']:.0f} free, load {f['load_s']:.1f}s", flush=True)  # fmt: skip
                    cell["speed"] = measure_speed(model, num_ctx)
                    if (f["vram_share"] or 0) < 0.99:
                        cell["memory_skipped"] = "part of the model runs on the CPU"
                    elif not skip_memory:
                        cell["memory"] = measure_memory(model, num_ctx, seeds, answers)
                except requests.RequestException as exc:
                    cell["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"    error: {cell['error']}", flush=True)
            cell["gpu_stats"] = sampler.summary()
            yield cell
        unload(model)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        time.sleep(3)


def summarize(cells):
    """One line per cell: the numbers the choice of num_ctx is made from."""
    lines = []
    for c in cells:
        if "fit" not in c:
            lines.append(f"{c['gpu']:<28} {c['build']:<7} {c.get('num_ctx', '-'):>6}  {c.get('error', '')}")
            continue
        f, sp = c["fit"], {s["fill"]: s for s in c.get("speed", [])}
        full = sp.get(FILLS[-1], {})
        mem = c.get("memory") or []

        def avg(rows):
            vals = [r["score"]["recall"] for r in rows if "score" in r]
            return f"{sum(vals) / len(vals):.2f}" if vals else "  - "

        by = {(s, m, n): [r for r in mem if r["style"] == s and r["mode"] == m and r["chat_tokens"] == n]
              for s in ("ack", "blocks") for m in ("fit", "fit_block", "raw") for n in CHAT_TOKENS}  # fmt: skip
        recall = " ".join(f"{avg(by[('ack', 'fit', n)])}/{avg(by[('blocks', 'fit', n)])}/{avg(by[('blocks', 'fit_block', n)])}"
                          for n in CHAT_TOKENS)  # fmt: skip
        fmt_ok = [r["score"]["format_ok"] for r in mem if "score" in r]
        zh = [r["score"].get("block_chinese") for r in mem if "score" in r]
        lines.append(
            f"{c['gpu'].replace('NVIDIA GeForce ', ''):<12} {c['build']:<7} {c['num_ctx']:>6}  VRAM {f['vram_share']:.0%} "
            f"{f['mem_after_mib']:>6.0f}MiB free {f['free_mib']:>5.0f}  load {f['load_s']:4.1f}s  "
            f"@90% {full.get('prompt_tok_s', 0):5.0f}tok/s first {full.get('first_word_s', 0):5.1f}s "
            f"reply {full.get('reply_tok_s') or 0:4.1f}  recall ack/A/B {recall}  "
            f"format {sum(fmt_ok)}/{len(fmt_ok)} zh {sum(map(bool, zh))}/{len(zh)}  peak {c['gpu_stats'].get('peak_temp_c', 0):.0f}C"
        )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Qwen context size per card and build: fit, speed, long-chat memory")
    p.add_argument("--pair", action="append", help="card:build, e.g. 2070:Q4_K_M (repeatable; default "
                   + " ".join(f"{g}:{b}" for g, b in PAIRS) + ")")  # fmt: skip
    p.add_argument("--ctx", action="append", type=int, help=f"num_ctx (repeatable; default {CONTEXTS})")
    p.add_argument("--seeds", type=int, default=len(SEEDS), help=f"repetitions per chat (default {len(SEEDS)})")
    p.add_argument("--skip-memory", action="store_true", help="only fit and speed")
    p.add_argument("--force", action="store_true", help="run even when ComfyUI or a GUI Qwen holds a card")
    p.add_argument("--server-env", action="append", default=[], metavar="KEY=VALUE",
                   help="extra environment for the test server (repeatable)")  # fmt: skip
    p.add_argument("--rescore", metavar="JSON", help="score the replies of an earlier run again (no card needed)")
    a = p.parse_args(argv)
    if a.rescore:
        with open(a.rescore, encoding="utf-8") as f:
            result = json.load(f)
        for cell in result["cells"]:
            for row in cell.get("memory") or []:
                if "reply" in row:
                    row["score"] = score(row["reply"], row["where"])
        with open(a.rescore, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(summarize(result["cells"]))
        return
    held = busy()
    if held and not a.force:
        p.error("stop these first (they hold a card and would spoil the memory numbers): " + "; ".join(held))
    SERVER_ENV.update(dict(x.split("=", 1) for x in a.server_env))
    pairs = [tuple(x.split(":", 1)) for x in a.pair] if a.pair else list(PAIRS)
    contexts = a.ctx or list(CONTEXTS)
    seeds = list(range(a.seeds))
    gpus = gpu_topology.detect()
    answers = filler_answers()
    result = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "cells": [],
              "settings": {"contexts": contexts, "pairs": pairs, "seeds": seeds, "chat_tokens": CHAT_TOKENS,
                           "fills": FILLS, "cool_c": COOL_C, "temperature": TEMPERATURE, "num_predict": NUM_PREDICT,
                           "reply_tokens": prompt_chat.REPLY_TOKENS, "positions": POSITIONS, "server_env": SERVER_ENV,
                           "ollama": subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()}}  # fmt: skip
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + ".json")

    def save():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    for card, build in pairs:
        gpu = next((g for g in gpus if card.lower() in g.name.lower() or card.lower() in g.uuid.lower()), None)
        if gpu is None or build not in gpu_topology.LLM_BUILDS:
            result["cells"].append({"gpu": card, "build": build, "error": "no such card or build"})
            continue
        for cell in run_pair(gpu, build, contexts, seeds, answers, a.skip_memory):
            result["cells"].append(cell)
            save()
    result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print("\n" + summarize(result["cells"]))
    print(f"\n{path}")


if __name__ == "__main__":
    main()
