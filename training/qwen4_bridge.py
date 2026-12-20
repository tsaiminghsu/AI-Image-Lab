"""Qwen4 backend for the Qwen assistant: an Ollama-shaped bridge in front of an OpenAI-compatible API.

Every Qwen caller in this project posts an Ollama /api/chat body and reads ["message"]["content"]. Rather than touch
a dozen call sites, this serves the two endpoints they use (/api/tags, /api/chat, plus a no-op /api/generate for the
picture guard's unload) on 127.0.0.1:BRIDGE_PORT and forwards to Magnitude (default http://127.0.0.1:10100/inference/v1)
or any other OpenAI-compatible server configured via MAGNITUDE_URL / QWEN4_API_URL (e.g. llama-server, vLLM, cloud API).

Switch on either in the GUI dropdown (saved in training/settings/qwen_build.json as {"build": "qwen4"}) or with
QWEN_BACKEND=qwen4. h3_idea.current_model() then returns MODEL_NAME and h3_idea.find_ollama() points at the bridge
(starting it in a daemon thread when it is not up).
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

import gpu_topology

BRIDGE_PORT = 21440
MODEL_NAME = "qwen4"
DEFAULT_API_URL = "http://127.0.0.1:10100/inference/v1"
MAGNITUDE_URL = os.environ.get("QWEN4_API_URL") or os.environ.get("MAGNITUDE_URL") or DEFAULT_API_URL

_server = None


def api_url(env=None):
    """Active OpenAI-compatible base URL (QWEN4_API_URL / MAGNITUDE_URL / default Magnitude localhost)."""
    env = os.environ if env is None else env
    return (env.get("QWEN4_API_URL") or env.get("MAGNITUDE_URL") or MAGNITUDE_URL).strip().rstrip("/")


def api_headers(env=None):
    """Optional Bearer auth header for non-local OpenAI-compatible backends."""
    env = os.environ if env is None else env
    key = (env.get("QWEN4_API_KEY") or "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def saved_enabled(path=None):
    """True when the GUI's saved model choice in qwen_build.json is Qwen4."""
    try:
        with open(path or gpu_topology.BUILD_FILE, encoding="utf-8") as f:
            return (json.load(f).get("build") or "").strip().lower() == MODEL_NAME
    except (OSError, ValueError, AttributeError):
        return False


def enabled(env=None, path=None):
    """True when Qwen calls should route through the Qwen4 bridge.

    Precedence:
      1. QWEN_BACKEND env var ("qwen4" -> True; any other non-empty value -> False)
      2. QWEN_BUILD env var ("qwen4" -> True; an Ollama build like "Q4_K_M" -> False, keeping tests isolated)
      3. GUI saved choice in training/settings/qwen_build.json
    """
    env = os.environ if env is None else env
    backend = (env.get("QWEN_BACKEND") or "").strip().lower()
    if backend:
        return backend == MODEL_NAME
    build = (env.get("QWEN_BUILD") or "").strip()
    if build:
        return build.lower() == MODEL_NAME
    return saved_enabled(path)


def set_enabled(active=True, path=None):
    """Persist Qwen4 selection in qwen_build.json (switching back to Qwen3.5 uses gpu_topology.set_build)."""
    if not active:
        gpu_topology.set_build(gpu_topology.DEFAULT_BUILD, path=path)
        return
    target = path or gpu_topology.BUILD_FILE
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump({"build": MODEL_NAME}, f)
    gpu_topology.reset()


def active_choice(env=None, path=None):
    """Current dropdown value for the GUI: 'qwen4' or one of gpu_topology.LLM_BUILDS."""
    return MODEL_NAME if enabled(env, path) else gpu_topology.llm_build(env, path)


def bridge_url():
    return f"http://127.0.0.1:{BRIDGE_PORT}"


def _image_data_url(b64_data):
    """Build a data URL with the right MIME type for a base64-encoded image."""
    raw = (b64_data or "").strip()
    if raw.startswith("data:"):
        return raw
    if raw.startswith("iVBOR"):
        mime = "image/png"
    elif raw.startswith("UklGR"):
        mime = "image/webp"
    elif raw.startswith("R0lGOD"):
        mime = "image/gif"
    else:
        mime = "image/jpeg"
    return f"data:{mime};base64,{raw}"


def magnitude_model(get=requests.get, base_url=None, env=None):
    """The id the OpenAI-compatible server serves (asked dynamically so long HF paths are not hard-coded)."""
    env = os.environ if env is None else env
    explicit = (env.get("QWEN4_MODEL") or "").strip()
    if explicit:
        return explicit
    url = (base_url or api_url(env)).rstrip("/")
    r = get(f"{url}/models", headers=api_headers(env), timeout=5)
    r.raise_for_status()
    data = r.json().get("data") or []
    for m in data:
        mid = m.get("id", "")
        name = m.get("name", "")
        if "qwen4" in mid.lower() or "qwen4" in name.lower():
            return mid
    raise RuntimeError(f"後端（{url}）沒有載入 Qwen4（若用 Magnitude，請先執行 magnitude models load）")


def status_text(get=requests.get, env=None):
    """One-line GUI status describing the active Qwen4 backend."""
    url = api_url(env)
    host = url.removeprefix("http://").removeprefix("https://").split("/", 1)[0]
    try:
        magnitude_model(get=get, base_url=url, env=env)
        return f"模型：Qwen4 35B-A3B → 本機推論引擎（{host}，已就緒；若與 ComfyUI 共用 16 GB 卡請留意顯存）"
    except (requests.RequestException, RuntimeError, ValueError):
        return f"⚠️ 模型：Qwen4 尚未連線（連不上 {host}，請先啟動 Magnitude 並載入 Qwen4，或切回 Qwen3.5 9B）"


def to_openai(body, model_id):
    """Ollama /api/chat body -> OpenAI chat completions body."""
    msgs = []
    for m in body.get("messages", []):
        images = m.get("images") or []
        if images:
            content = [{"type": "text", "text": m.get("content", "")}]
            content += [{"type": "image_url", "image_url": {"url": _image_data_url(b)}} for b in images]
        else:
            content = m.get("content", "")
        msgs.append({"role": m["role"], "content": content})
    opts = body.get("options") or {}
    out = {"model": model_id, "messages": msgs, "stream": False}
    if "temperature" in opts:
        out["temperature"] = opts["temperature"]
    if "seed" in opts:
        out["seed"] = opts["seed"]
    if opts.get("num_predict", 0) > 0:
        out["max_tokens"] = opts["num_predict"]
    if body.get("format") == "json":
        out["response_format"] = {"type": "json_object"}
    # think=False is how every caller asks for a direct answer; Qwen4 defaults to high effort
    out["reasoning_effort"] = "high" if body.get("think") else "none"
    return out


def to_ollama(reply):
    """OpenAI chat completion -> Ollama /api/chat reply (the fields callers read)."""
    msg = reply["choices"][0]["message"]
    usage = reply.get("usage") or {}
    return {
        "model": MODEL_NAME,
        "message": {"role": "assistant", "content": msg.get("content") or ""},
        "done": True,
        "prompt_eval_count": usage.get("prompt_tokens"),
        "eval_count": usage.get("completion_tokens"),
    }


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/tags":
            try:
                magnitude_model()
            except (requests.RequestException, RuntimeError):
                return self._send(200, {"models": []})
            return self._send(200, {"models": [{"name": MODEL_NAME}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/generate":  # keep_alive 0 unload: Magnitude manages itself
            return self._send(200, {"done": True})
        if self.path != "/api/chat":
            return self._send(404, {"error": "not found"})
        try:
            url = api_url()
            r = requests.post(
                f"{url}/chat/completions",
                headers=api_headers(),
                json=to_openai(body, magnitude_model(base_url=url)),
                timeout=290,
            )
            r.raise_for_status()
            self._send(200, to_ollama(r.json()))
        except (requests.RequestException, RuntimeError, KeyError) as exc:
            self._send(502, {"error": str(exc)})


def ensure_running():
    """Start the bridge in a daemon thread once; returns its URL."""
    global _server
    if _server is None:
        try:
            _server = ThreadingHTTPServer(("127.0.0.1", BRIDGE_PORT), _Handler)
        except OSError:  # another process (a second GUI, or `python qwen4_bridge.py`) already serves it
            return bridge_url()
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    return bridge_url()


if __name__ == "__main__":
    ensure_running()
    print(f"Qwen4 bridge on {bridge_url()} -> {api_url()}  (Ctrl+C to stop)")
    threading.Event().wait()
