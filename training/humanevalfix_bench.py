"""HumanEvalFix (BigCode / OctoPack, arXiv 2308.07124) on the local Qwen: "here is a function with one bug and its tests,
fix it". 164 Python problems from bigcode/humanevalpack (fetched once into outputs/qwen_bench/public/humanevalfix.json,
474 KB). The reply's code is run against the problem's own unit tests, so the score is pass@1 with greedy decoding (one
sample, temperature 0), the same execution-based measure as the paper; the prompt is this script's own wording, so the
number compares builds with each other, not with a leaderboard.

Scoring a reply: the first ```python block (else the first block, else the whole reply) + the declaration's import lines +
the tests + `check(entry_point)`, run in a throwaway directory by `python -I` with a time limit. `--validate` runs the
canonical solutions (must all pass) and the buggy ones (must all fail) first; it needs no GPU.

    ComfyUI\\.venv\\Scripts\\python.exe training\\humanevalfix_bench.py --validate
    ComfyUI\\.venv\\Scripts\\python.exe training\\humanevalfix_bench.py --card 5060 --build Q4_K_M
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_topology  # noqa: E402
import h3_idea  # noqa: E402
import qwen_context as qc  # noqa: E402

DATA = os.path.join(qc.ROOT, "outputs", "qwen_bench", "public", "humanevalfix.json")
OUT_DIR = os.path.join(qc.ROOT, "outputs", "qwen_bench", "humanevalfix")
RUN_TIMEOUT_S = 10
NUM_CTX = 8192  # the project's chat setting (gpu_topology.llm_num_ctx)
NUM_PREDICT = 2048
COOL_C = 60


def load():
    with open(DATA, encoding="utf-8") as f:
        return json.load(f)


def prompt_of(row):
    """The buggy function, the tests it must pass, and the request (the OctoPack HumanEvalFix layout)."""
    buggy = row["declaration"] + row["buggy_solution"]
    return (f"{buggy}\n{row['test']}\n\nFix bugs in {row['entry_point']}. "
            "Reply with the complete corrected function in one ```python block.")  # fmt: skip


def extract_code(reply):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, flags=re.S | re.I)
    py = re.findall(r"```(?:python|py)[ \t]*\n(.*?)```", reply, flags=re.S | re.I)
    return (py or blocks or [reply])[0]


def _imports(row):
    return "\n".join(ln for ln in row["declaration"].splitlines() if re.match(r"(import|from)\s", ln))  # top level only


def run_program(code, row, timeout=RUN_TIMEOUT_S):
    """(passed, detail): the code + the problem's tests in a temp dir under `python -I`."""
    program = f"{row['import']}\n{_imports(row)}\n{code}\n{row['test_setup']}\n{row['test']}\ncheck({row['entry_point']})\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=tmp, capture_output=True, text=True, timeout=timeout,
                               env={"SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "PATH": os.environ.get("PATH", "")})  # fmt: skip
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:200]


def validate(rows):
    good = sum(run_program(r["declaration"] + r["canonical_solution"], r)[0] for r in rows)
    bad = sum(not run_program(r["declaration"] + r["buggy_solution"], r)[0] for r in rows)
    print(f"canonical solutions pass: {good}/{len(rows)}; buggy versions fail: {bad}/{len(rows)}")
    return good == len(rows) and bad == len(rows)


def ask(model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False,
            "keep_alive": "10m", "options": {"temperature": 0.0, "seed": 7, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT,
                                             "num_gpu": 99}}  # fmt: skip
    t0 = time.time()
    r = requests.post(f"{qc.base()}/api/chat", json=body, timeout=900)
    r.raise_for_status()
    d = r.json()
    return {"reply": d["message"]["content"], "prompt_tokens": d.get("prompt_eval_count"),
            "reply_tokens": d.get("eval_count"), "wall_s": time.time() - t0}  # fmt: skip


def main(argv=None):
    p = argparse.ArgumentParser(description="HumanEvalFix pass@1 on the local Qwen")
    p.add_argument("--validate", action="store_true", help="check the scoring on the canonical/buggy code, no GPU")
    p.add_argument("--card", default="5060")
    p.add_argument("--build", default="Q4_K_M", choices=list(gpu_topology.LLM_BUILDS))
    p.add_argument("--limit", type=int, help="only the first N problems")
    p.add_argument("--cool-c", type=int, default=COOL_C)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    rows = load()
    if a.limit:
        rows = rows[: a.limit]
    if a.validate:
        sys.exit(0 if validate(rows) else 1)
    held = qc.busy()
    if held and not a.force:
        p.error("stop these first: " + "; ".join(held))
    if not validate(rows):
        p.error("the scoring does not pass its own check; not running the model")
    gpu = next(g for g in gpu_topology.detect() if a.card in g.name)
    model = f"{h3_idea.QWEN_REPO}:{a.build}"
    folder = h3_idea.model_folder(model)
    if not folder:
        p.error("model not found")
    qs = qc._qs()
    qc.SERVER_ENV.update(gpu_topology.LLM_SERVER_ENV)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + f"_{a.card}_{a.build}.json")
    result = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "card": gpu.name, "build": a.build, "num_ctx": NUM_CTX,
              "server_env": qc.SERVER_ENV, "rows": []}  # fmt: skip
    proc = qc.start_server(gpu, folder)
    try:
        temp0, waited = qs.wait_cool(gpu.uuid, limit=a.cool_c)
        print(f"{gpu.name} {a.build}: start {temp0:.0f}C (waited {waited}s)", flush=True)
        with qs.Sampler(gpu.uuid) as sampler:
            for i, row in enumerate(rows, 1):
                res = ask(model, prompt_of(row))
                code = extract_code(res["reply"])
                ok, detail = run_program(code, row)
                result["rows"].append({"task_id": row["task_id"], "bug_type": row["bug_type"], "passed": ok, "detail": detail,
                                       "had_block": "```" in res["reply"], **res})  # fmt: skip
                done = sum(r["passed"] for r in result["rows"])
                print(f"  {row['task_id']:<11} {'PASS' if ok else 'fail'}  {done}/{i}  {res['reply_tokens']} tok "
                      f"{res['wall_s']:.1f}s  {'' if ok else detail}", flush=True)  # fmt: skip
                if i % 10 == 0:
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)
        result["gpu_stats"] = sampler.summary()
        qc.unload(model)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    n = len(result["rows"])
    passed = sum(r["passed"] for r in result["rows"])
    by = {}
    for r in result["rows"]:
        by.setdefault(r["bug_type"], []).append(r["passed"])
    result.update(pass_at_1=passed / n, by_bug_type={k: f"{sum(v)}/{len(v)}" for k, v in by.items()},
                  finished=time.strftime("%Y-%m-%d %H:%M:%S"))  # fmt: skip
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\npass@1 {passed}/{n} = {passed / n:.1%}; by bug type {result['by_bug_type']}")
    print(f"peak {result['gpu_stats'].get('peak_temp_c', 0):.0f}C\n{path}")


if __name__ == "__main__":
    main()
