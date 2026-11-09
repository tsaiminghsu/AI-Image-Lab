"""How fast the Qwen assistant runs on each card, for each build.

For every card nvidia-smi lists and every build in gpu_topology.LLM_BUILDS this starts a private `ollama serve` pinned
to that one card (CUDA_VISIBLE_DEVICES by UUID plus OLLAMA_VULKAN=0, the same pinning gpu_topology.llm_env uses), with
the settings of the real chat and agent calls (num_ctx 4096, think off), and measures:

- cold load: the model file is pushed out of the Windows file cache first (by reading COLD_EVICT_GIB of other model
  files, round-robin over a pool far larger than RAM, read-only), then loaded; the disk bytes read during the load are
  recorded so it is visible whether the load really came from disk
- warm load: unload, then load again at once (from the file cache), WARM_LOADS times
- decode: reply tokens per second from Ollama's eval_count / eval_duration, on fixed prompts with fixed seeds
- prefill: prompt tokens per second at several prompt lengths, PREFILL_REPS times each; every repetition starts with
  a different tag so Ollama cannot reuse a cached prompt prefix
- the share of the model that sat in VRAM (`/api/ps` size_vram / size; below 100% part of it ran on the CPU)
- nvidia-smi every half second: temperature, memory, power (None where the driver reports N/A), SM clock, and the
  thermal / power-cap slowdown flags

Then, per card, a soak: SOAK_MINUTES of back-to-back replies with one build, to see the temperature climb and whether
the speed drops once the card is hot. It stops early at SOAK_STOP_C.

Before each card/build pair and each soak it waits until that card is under COOL_C. The ComfyUI and GUI Ollama
servers are not touched; stop them first if they hold a card.

    ComfyUI\\.venv\\Scripts\\python.exe training\\qwen_speed.py
    ComfyUI\\.venv\\Scripts\\python.exe training\\qwen_speed.py --gpu 2070 --build Q4_K_M --soak-minutes 0 --no-cold

Results go to outputs/qwen_speed/<timestamp>.json.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import psutil
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_topology  # noqa: E402
import h3_idea  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 21437  # not the GUI's 21434/21435/21436, so a running GUI is left alone
COOL_C = 50
COOL_TIMEOUT = 900
NUM_PREDICT = 400
DECODE_RUNS = 5
PREFILL_LENGTHS = (500, 1000, 2000, 3500)  # target prompt tokens; num_ctx is 4096
PREFILL_REPS = 3
WARM_LOADS = 3
COLD_EVICT_GIB = 40  # more than the 32 GB of RAM, so the standby list cannot still hold the model
SOAK_MINUTES = 10
SOAK_BUILD = "Q4_K_M"
SOAK_STOP_C = 87
OUT_DIR = os.path.join(ROOT, "outputs", "qwen_speed")
EVICT_GLOBS = (os.path.join(ROOT, "ComfyUI", "models", "**", "*.safetensors"),
               os.path.join(ROOT, "models", "**", "*.safetensors"))  # fmt: skip

PROMPTS = [
    "請用繁體中文寫一段約 300 字的短文，介紹台北的夜市文化，包括常見的小吃和逛夜市的訣竅。",
    "Write a detailed English explanation, about 250 words, of how a bicycle gear system works and why gears help on hills.",
    "用繁體中文列出 10 個適合在咖啡廳拍攝的人像構圖建議，每一條都要說明光線和姿勢。",
    "Explain in English, in about 250 words, what a GPU does differently from a CPU when running a neural network.",
    "請用繁體中文寫一封約 250 字的信，邀請朋友週末一起去爬山，說明路線、時間和要帶的東西。",
]
FILLER = (
    "影像生成流程包含提示詞組裝、模型載入、取樣與解碼，每一步的耗時都受到顯示卡記憶體、匯流排頻寬與溫度影響。"
    "為了公平比較，我們固定上下文長度、隨機種子與輸出長度，只改變顯示卡與量化版本。"
)

SMI_FIELDS = (
    "temperature.gpu,memory.used,power.draw,clocks.sm,utilization.gpu,"
    "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap"
)


def _num(text):
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        return None


def smi(uuid):
    out = subprocess.run(["nvidia-smi", "-i", uuid, f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    f = [x.strip() for x in out.split(",")]
    return {
        "t": time.time(), "temp": _num(f[0]), "mem": _num(f[1]), "power": _num(f[2]), "clock": _num(f[3]),
        "util": _num(f[4]), "hw_thermal": f[5] == "Active", "sw_thermal": f[6] == "Active", "power_cap": f[7] == "Active",
    }  # fmt: skip


class Sampler:
    """nvidia-smi every half second on one card, in a thread."""

    def __init__(self, uuid):
        self.uuid, self.samples, self._stop = uuid, [], threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(smi(self.uuid))
            except (subprocess.SubprocessError, ValueError, IndexError):
                pass
            self._stop.wait(0.5)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def summary(self, since=None):
        s = [x for x in self.samples if since is None or x["t"] >= since]
        if not s:
            return {}
        busy = [x for x in s if (x["util"] or 0) >= 30] or s
        powers = [x["power"] for x in busy if x["power"] is not None]
        return {
            "peak_temp_c": max(x["temp"] for x in s),
            "peak_mem_mib": max(x["mem"] for x in s),
            "avg_power_w": sum(powers) / len(powers) if powers else None,
            "peak_power_w": max(powers) if powers else None,
            "median_busy_sm_mhz": sorted(x["clock"] for x in busy)[len(busy) // 2],
            "min_busy_sm_mhz": min(x["clock"] for x in busy),
            "hw_thermal_samples": sum(x["hw_thermal"] for x in s),
            "sw_thermal_samples": sum(x["sw_thermal"] for x in s),
            "power_cap_samples": sum(x["power_cap"] for x in s),
            "samples": len(s),
        }


def wait_cool(uuid, limit=COOL_C, timeout=COOL_TIMEOUT):
    start = time.time()
    temp = smi(uuid)["temp"]
    while temp >= limit and time.time() - start < timeout:
        time.sleep(5)
        temp = smi(uuid)["temp"]
    return temp, round(time.time() - start)


class Evictor:
    """Reads other model files (read-only) to push a model out of the Windows file cache. Round-robin over a pool much
    larger than RAM, so the files it reads were themselves evicted long ago and every read really goes to disk."""

    def __init__(self, skip=()):
        seen, files = set(), []
        for pattern in EVICT_GLOBS:
            for f in glob.glob(pattern, recursive=True):
                key = os.stat(f).st_ino
                if key not in seen and f not in skip:
                    seen.add(key)
                    files.append(f)
        self.files = sorted(files, key=os.path.getsize, reverse=True)
        self.pos = 0

    def evict(self, gib=COLD_EVICT_GIB):
        want, done, t0 = gib * 2**30, 0, time.time()
        buf = bytearray(16 * 2**20)
        while done < want and self.files:
            path = self.files[self.pos % len(self.files)]
            self.pos += 1
            with open(path, "rb", buffering=0) as f:
                while done < want:
                    n = f.readinto(buf)
                    if not n:
                        break
                    done += n
        return done / 2**30, time.time() - t0


def disk_read_bytes():
    return sum(d.read_bytes for d in psutil.disk_io_counters(perdisk=True).values())


def start_server(gpu, folder):
    env = dict(
        os.environ, OLLAMA_HOST=f"127.0.0.1:{PORT}", OLLAMA_MODELS=folder, OLLAMA_CONTEXT_LENGTH="4096",
        OLLAMA_VULKAN="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu.uuid,
    )  # fmt: skip
    proc = subprocess.Popen([shutil.which("ollama"), "serve"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    for _ in range(60):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/api/tags", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"ollama serve did not come up on port {PORT}")


def generate(model, prompt, seed, num_predict=NUM_PREDICT):
    body = {
        "model": model, "prompt": prompt, "stream": False, "think": False, "keep_alive": "5m",
        "options": {"temperature": 0.2, "seed": seed, "num_ctx": 4096, "num_predict": num_predict},
    }  # fmt: skip
    t0 = time.time()
    r = requests.post(f"http://127.0.0.1:{PORT}/api/generate", json=body, timeout=1800)
    r.raise_for_status()
    data = r.json()
    data["wall_s"] = time.time() - t0
    return data


def unload(model):
    requests.post(f"http://127.0.0.1:{PORT}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    for _ in range(60):
        if not requests.get(f"http://127.0.0.1:{PORT}/api/ps", timeout=5).json().get("models"):
            return
        time.sleep(0.5)


def vram_share(model):
    for m in requests.get(f"http://127.0.0.1:{PORT}/api/ps", timeout=5).json().get("models", []):
        if m.get("model") == model or m.get("name") == model:
            return m.get("size_vram", 0) / max(m.get("size", 1), 1), m.get("size", 0)
    return None, None


def decode_stats(d):
    return {
        "eval_count": d["eval_count"],
        "tok_s": d["eval_count"] / (d["eval_duration"] / 1e9),
        "wall_s": d["wall_s"],
    }


def load_once(model):
    before = disk_read_bytes()
    d = generate(model, "你好", seed=1, num_predict=1)
    return {
        "load_s": d["load_duration"] / 1e9,
        "wall_s": d["wall_s"],
        "disk_read_gib": (disk_read_bytes() - before) / 2**30,
    }


def prefill_prompt(target_tokens, tag):
    # FILLER is ~63 tokens per copy for this tokenizer (measured by prompt_eval_count); the tag goes first so no two
    # repetitions share a prefix
    copies = max(1, round(target_tokens / 63))
    return f"[{tag}]\n" + "\n".join([FILLER] * copies) + "\n\n請用一句話總結上文。"


def bench_pair(gpu, build, runs, evictor):
    model = f"{h3_idea.QWEN_REPO}:{build}"
    folder = h3_idea.model_folder(model)
    if not folder:
        return {"gpu": gpu.name, "build": build, "error": "model not found"}
    out = {"gpu": gpu.name, "build": build}
    if evictor:
        gib, secs = evictor.evict()
        out["evict"] = {"gib": gib, "seconds": secs}
        print(f"  evicted file cache: read {gib:.0f} GiB in {secs:.0f}s", flush=True)
    temp0, waited = wait_cool(gpu.uuid)
    out.update(start_temp_c=temp0, cool_wait_s=waited)
    print(f"  {gpu.name} {build}: start {temp0:.0f}C (waited {waited}s)", flush=True)
    proc = start_server(gpu, folder)
    try:
        with Sampler(gpu.uuid) as sampler:
            first = load_once(model)
            out["first_load"] = {**first, "cold_attempt": bool(evictor)}
            print(f"    first load {first['load_s']:.1f}s, disk read {first['disk_read_gib']:.1f} GiB", flush=True)
            out["vram_share"], out["model_bytes"] = vram_share(model)
            generate(model, PROMPTS[0], seed=99, num_predict=64)  # warm-up, not counted
            t_decode = time.time()
            decodes = []
            for i in range(runs):
                decodes.append(decode_stats(generate(model, PROMPTS[i % len(PROMPTS)], seed=100 + i)))
                print(
                    f"    decode {i + 1}: {decodes[-1]['tok_s']:.1f} tok/s ({decodes[-1]['eval_count']} tok)",
                    flush=True,
                )
            out["decode"] = decodes
            out["decode_gpu"] = sampler.summary(since=t_decode)
            prefill = []
            for target in PREFILL_LENGTHS:
                for rep in range(PREFILL_REPS):
                    d = generate(
                        model, prefill_prompt(target, f"{build}-{target}-{rep}-{time.time_ns()}"), seed=7, num_predict=1
                    )
                    prefill.append({
                        "target": target, "prompt_tokens": d["prompt_eval_count"],
                        "tok_s": d["prompt_eval_count"] / (d["prompt_eval_duration"] / 1e9),
                    })  # fmt: skip
                vals = [p["tok_s"] for p in prefill if p["target"] == target]
                print(f"    prefill ~{target}: {', '.join(f'{v:.0f}' for v in vals)} tok/s", flush=True)
            out["prefill"] = prefill
            warm = []
            for _ in range(WARM_LOADS):
                unload(model)
                warm.append(load_once(model))
            loads = ", ".join(f"{w['load_s']:.1f}s" for w in warm)
            print(f"    warm loads: {loads}", flush=True)
            out["warm_loads"] = warm
            unload(model)
        out["gpu_all"] = sampler.summary()
        return out
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        time.sleep(3)


def soak(gpu, build, minutes):
    model = f"{h3_idea.QWEN_REPO}:{build}"
    temp0, waited = wait_cool(gpu.uuid)
    print(f"  soak {gpu.name} {build} {minutes} min: start {temp0:.0f}C (waited {waited}s)", flush=True)
    proc = start_server(gpu, h3_idea.model_folder(model))
    out = {"gpu": gpu.name, "build": build, "minutes": minutes, "start_temp_c": temp0}
    try:
        with Sampler(gpu.uuid) as sampler:
            generate(model, "你好", seed=1, num_predict=1)
            t0, calls, i, stopped = time.time(), [], 0, None
            while time.time() - t0 < minutes * 60:
                d = generate(model, PROMPTS[i % len(PROMPTS)], seed=500 + i)
                calls.append({"t": time.time() - t0, **decode_stats(d)})
                i += 1
                hot = sampler.samples[-1]["temp"] if sampler.samples else 0
                if i % 5 == 0:
                    print(f"    {calls[-1]['t'] / 60:.1f} min: {calls[-1]['tok_s']:.1f} tok/s, {hot:.0f}C", flush=True)
                if hot >= SOAK_STOP_C:
                    stopped = f"stopped at {hot:.0f}C"
                    break
            unload(model)
        out.update(calls=calls, stopped=stopped, gpu_stats=sampler.summary(),
                   temps=[(round(s["t"] - t0, 1), s["temp"], s["clock"], s["power"], s["hw_thermal"] or s["sw_thermal"])
                          for s in sampler.samples])  # fmt: skip
        return out
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        time.sleep(3)


def main(argv=None):
    p = argparse.ArgumentParser(description="Qwen speed per card and build")
    p.add_argument("--gpu", action="append", help="part of a card name or UUID (repeatable); default all cards")
    p.add_argument("--build", action="append", choices=list(gpu_topology.LLM_BUILDS), help="default all builds")
    p.add_argument("--runs", type=int, default=DECODE_RUNS, help=f"decode runs per pair (default {DECODE_RUNS})")
    p.add_argument("--soak-minutes", type=float, default=SOAK_MINUTES, help="0 skips the soak")
    p.add_argument("--soak-build", action="append", choices=list(gpu_topology.LLM_BUILDS),
                   help=f"build for the soak (repeatable; default {SOAK_BUILD})")  # fmt: skip
    p.add_argument("--soak-only", action="store_true", help="skip the per-pair tests, run only the soaks")
    p.add_argument("--no-cold", action="store_true", help="skip pushing the model out of the file cache first")
    a = p.parse_args(argv)
    gpus = gpu_topology.detect()
    if a.gpu:
        gpus = [g for g in gpus if any(s.lower() in g.name.lower() or s.lower() in g.uuid.lower() for s in a.gpu)]
    builds = a.build or list(gpu_topology.LLM_BUILDS)
    soak_builds = a.soak_build or [SOAK_BUILD]
    evictor = None if a.no_cold or a.soak_only else Evictor()
    if evictor:
        print(f"eviction pool: {len(evictor.files)} files, {sum(map(os.path.getsize, evictor.files)) / 2**30:.0f} GiB")
    result = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pairs": [], "soaks": [],
              "settings": {"num_ctx": 4096, "think": False, "temperature": 0.2, "num_predict": NUM_PREDICT,
                           "decode_runs": a.runs, "prefill_lengths": PREFILL_LENGTHS, "prefill_reps": PREFILL_REPS,
                           "warm_loads": WARM_LOADS, "cold_evict_gib": None if a.no_cold else COLD_EVICT_GIB,
                           "cool_c": COOL_C, "soak_minutes": a.soak_minutes, "soak_builds": soak_builds,
                           "ollama": subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()}}  # fmt: skip
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + ".json")

    def save():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    if not a.soak_only:
        for gpu in gpus:
            for build in builds:
                result["pairs"].append(bench_pair(gpu, build, a.runs, evictor))
                save()
    if a.soak_minutes > 0:
        for gpu in gpus:
            for build in soak_builds:
                result["soaks"].append(soak(gpu, build, a.soak_minutes))
                save()
    result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print(f"\n{path}")


if __name__ == "__main__":
    main()
