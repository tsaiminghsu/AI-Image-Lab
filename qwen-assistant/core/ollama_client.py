"""Standalone LLM client supporting local OpenAI-compatible backends (e.g. Magnitude/Qwen4, llama-server) and Ollama."""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import time
from typing import Any

import requests

from core.gpu import cuda_env_for_mode


class OllamaError(RuntimeError):
    """Raised when no LLM backend can be reached or a backend returns an invalid response."""


def _image_data_url(b64_data: str) -> str:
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


def _ollama_messages_to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        images = msg.get("images") or []
        if images:
            content: Any = [{"type": "text", "text": str(msg.get("content", ""))}]
            for img_b64 in images:
                content.append({"type": "image_url", "image_url": {"url": _image_data_url(str(img_b64))}})
        else:
            content = str(msg.get("content", ""))
        converted.append({"role": msg["role"], "content": content})
    return converted


class OllamaManager:
    """Connects to local OpenAI-compatible engines (Magnitude/llama-server) and/or Ollama."""

    def __init__(self, ollama_cfg: dict[str, Any], openai_cfg: dict[str, Any] | None = None):
        self.cfg = dict(ollama_cfg)
        self.openai_cfg = dict(openai_cfg or {})
        self._managed_proc: subprocess.Popen | None = None
        self._managed_url: str | None = None
        self._active_url: str | None = None
        self._openai_models: dict[str, str] = {}  # model_id -> human display name
        atexit.register(self.stop_managed)

    # --- OpenAI-compatible backend (Magnitude / llama-server / vLLM / cloud) ---

    def openai_base_url(self) -> str:
        if not self.openai_cfg.get("enabled", False):
            return ""
        return (self.openai_cfg.get("base_url") or "").strip().rstrip("/")

    def _openai_headers(self) -> dict[str, str]:
        key = (self.openai_cfg.get("api_key") or "").strip()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def probe_openai(self, timeout: float = 2.5, get=requests.get) -> list[str] | None:
        """Query `{openai_base_url}/models` and cache discovered model IDs and display names."""
        url = self.openai_base_url()
        if not url:
            self._openai_models = {}
            return None
        try:
            resp = get(f"{url}/models", headers=self._openai_headers(), timeout=timeout)
            if resp.status_code != 200:
                return None
            items = resp.json().get("data") or []
        except (requests.RequestException, ValueError, AttributeError):
            return None

        found: dict[str, str] = {}
        fallback: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            name = str(item.get("name") or mid.split("/")[-1]).strip()
            owned_by = str(item.get("owned_by") or "").strip().lower()
            fallback[mid] = name
            # Prefer non-Ollama-proxied models (e.g. Magnitude's Qwen4 NVFP4) or any Qwen4 model
            if "qwen4" in mid.lower() or "qwen4" in name.lower() or owned_by != "ollama":
                found[mid] = name

        chosen = found or fallback
        # Sort Qwen4 models to the front
        ordered_ids = sorted(
            chosen.keys(),
            key=lambda m: (0 if "qwen4" in m.lower() or "qwen4" in chosen[m].lower() else 1, chosen[m].lower()),
        )
        self._openai_models = {m: chosen[m] for m in ordered_ids}
        return ordered_ids

    def is_openai_model(self, model_name: str) -> bool:
        if not model_name or not self.openai_base_url():
            return False
        if model_name in self._openai_models:
            return True
        low = model_name.lower()
        return low.startswith("hf:magnitudedev/") or low.startswith("openai:")

    def display_name(self, model_name: str) -> str:
        if not model_name or model_name == "auto":
            return "自動偵測"
        if model_name in self._openai_models:
            return self._openai_models[model_name]
        tail = model_name.split("/")[-1]
        for suffix in ("-00001-of-00002.gguf", ".gguf"):
            if tail.endswith(suffix):
                tail = tail[: -len(suffix)]
        return tail

    # --- Ollama backend ---

    def _candidate_folders(self) -> list[str]:
        folders: list[str] = []
        env_dir = os.environ.get("OLLAMA_MODELS")
        if env_dir:
            folders.append(env_dir)
        for item in self.cfg.get("model_folders") or []:
            if item and item not in folders:
                folders.append(item)
        return folders

    def discover_local_models(self) -> list[str]:
        """Scan configured Ollama `model_folders/*/manifests` so local models (e.g. Qwen3.5) appear even before serving."""
        found: list[str] = []
        for folder in self._candidate_folders():
            manifests_dir = os.path.join(folder, "manifests")
            if not os.path.isdir(manifests_dir):
                continue
            for root_dir, _, files in os.walk(manifests_dir):
                for fname in sorted(files):
                    rel = os.path.relpath(os.path.join(root_dir, fname), manifests_dir).replace("\\", "/")
                    parts = rel.split("/")
                    if len(parts) < 3:
                        continue
                    tag = parts[-1]
                    if parts[0] == "hf.co":
                        model_id = f"{'/'.join(parts[:-1])}:{tag}"
                    elif parts[0] == "registry.ollama.ai" and parts[1] == "library" and len(parts) == 4:
                        model_id = f"{parts[2]}:{tag}"
                    else:
                        model_id = f"{'/'.join(parts[:-1])}:{tag}"
                    if model_id not in found:
                        found.append(model_id)
        return found

    def find_model_folder(self, model_name: str) -> str | None:
        """Return the first configured Ollama models folder that contains `model_name`."""
        name, _, tag = model_name.partition(":")
        tag = tag or "latest"
        if name.startswith("hf.co/"):
            parts = ("hf.co", *name.split("/")[1:])
        else:
            parts = ("registry.ollama.ai", "library", name)
        for folder in self._candidate_folders():
            manifest = os.path.join(folder, "manifests", *parts, tag)
            if os.path.isfile(manifest):
                return folder
        return None

    def _probe(self, url: str, timeout: float = 2.5) -> list[str] | None:
        try:
            resp = requests.get(f"{url.rstrip('/')}/api/tags", timeout=timeout)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                return [m.get("name", "") for m in models if m.get("name")]
        except (requests.RequestException, ValueError):
            return None
        return None

    def discover_urls(self) -> list[str]:
        urls: list[str] = []
        configured = (self.cfg.get("base_url") or "").strip().rstrip("/")
        if configured:
            urls.append(configured)
        if self._managed_url and self._managed_url not in urls:
            urls.append(self._managed_url)
        managed_port = int(self.cfg.get("managed_port", 21436))
        for port in (managed_port, 21435, 21434, 11434):
            u = f"http://127.0.0.1:{port}"
            if u not in urls:
                urls.append(u)
        return urls

    def stop_managed(self) -> None:
        if self._managed_proc is not None and self._managed_proc.poll() is None:
            try:
                self._managed_proc.terminate()
                self._managed_proc.wait(timeout=5)
            except Exception:
                try:
                    self._managed_proc.kill()
                except Exception:
                    pass
        self._managed_proc = None
        self._managed_url = None

    def start_managed(self, target_model: str | None = None, wait_seconds: float = 35.0) -> tuple[str, list[str]]:
        """Start a dedicated `ollama serve` on `managed_port` pointing to the model's folder."""
        port = int(self.cfg.get("managed_port", 21436))
        url = f"http://127.0.0.1:{port}"
        if self._managed_proc is not None and self._managed_proc.poll() is None:
            models = self._probe(url)
            if models is not None:
                self._active_url = url
                return url, models

        exe = shutil.which("ollama")
        if not exe:
            raise OllamaError("找不到 `ollama` 執行檔，請先安裝 Ollama、啟動 Magnitude，或在設定中填入遠端 URL。")

        model_to_find = target_model or self.cfg.get("model", "")
        if model_to_find == "auto":
            model_to_find = ""
        folder = self.find_model_folder(model_to_find) if model_to_find else None
        if not folder:
            for cand in self._candidate_folders():
                if os.path.isdir(cand):
                    folder = cand
                    break

        env = dict(os.environ)
        env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
        if folder:
            env["OLLAMA_MODELS"] = folder
        env["OLLAMA_CONTEXT_LENGTH"] = str(int(self.cfg.get("num_ctx", 8192)))
        env["OLLAMA_FLASH_ATTENTION"] = "1"
        env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
        cuda_env = cuda_env_for_mode(self.cfg.get("gpu_mode", "auto_secondary"))
        if cuda_env:
            env["OLLAMA_VULKAN"] = "0"
            env.update(cuda_env)

        self._managed_proc = subprocess.Popen(
            [exe, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._managed_url = url

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self._managed_proc.poll() is not None:
                break
            models = self._probe(url, timeout=2.0)
            if models is not None:
                self._active_url = url
                return url, models
            time.sleep(0.5)

        self.stop_managed()
        raise OllamaError(f"無法在 {url} 啟動專用 Ollama 服務，請確認埠口未被佔用且模型路徑正確。")

    def ensure_ready(self, preferred_model: str | None = None) -> tuple[str, list[str]]:
        """Locate an Ollama server holding `preferred_model`, or auto-start managed server if enabled."""
        target = preferred_model or self.cfg.get("model", "")
        if target == "auto":
            target = ""
        first_up: tuple[str, list[str]] | None = None

        for url in self.discover_urls():
            models = self._probe(url)
            if models is None:
                continue
            if first_up is None:
                first_up = (url, models)
            if target and target in models:
                self._active_url = url
                return url, models

        if self.cfg.get("auto_start", True) and target and self.find_model_folder(target):
            return self.start_managed(target_model=target)

        if first_up is not None:
            self._active_url = first_up[0]
            return first_up

        if self.cfg.get("auto_start", True):
            return self.start_managed(target_model=target)

        raise OllamaError("連不上任何本機 Ollama 服務。請先執行 `ollama serve`、啟動 Magnitude，或開啟自動啟動設定。")

    def list_models(self) -> tuple[str, list[str]]:
        """Discover models from both the OpenAI-compatible backend (Qwen4/Magnitude) and Ollama."""
        combined: list[str] = []
        endpoints: list[str] = []

        openai_models = self.probe_openai()
        if openai_models:
            label = self.openai_cfg.get("label") or "OpenAI API"
            host = self.openai_base_url().removeprefix("http://").removeprefix("https://").split("/", 1)[0]
            endpoints.append(f"{label} ({host})")
            combined.extend(openai_models)

        # Also probe any already-running Ollama without force-starting a new Ollama if Qwen4 is already ready
        ollama_url: str | None = None
        ollama_models: list[str] = []
        for url in self.discover_urls():
            probed = self._probe(url, timeout=1.5)
            if probed is not None:
                ollama_url = url
                ollama_models = probed
                break

        if ollama_url is None and not combined:
            ollama_url, ollama_models = self.ensure_ready()

        if ollama_url:
            endpoints.append(f"Ollama ({ollama_url.removeprefix('http://')})")
            for m in ollama_models:
                if m not in combined:
                    combined.append(m)

        # Also include locally downloaded Ollama manifests (auto-started on demand via managed server)
        for local_model in self.discover_local_models():
            if local_model not in combined:
                combined.append(local_model)

        if not endpoints:
            raise OllamaError("找不到可用的本機模型服務（Magnitude 與 Ollama 均未回應）。")

        return " + ".join(endpoints), combined

    def status_text(self) -> str:
        try:
            url, models = self.list_models()
            return f"🟢 後端連線正常 `{url}`｜可用模型 {len(models)} 個"
        except OllamaError as exc:
            return f"🔴 {exc}"

    def _chat_openai(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        temperature: float | None = None,
        num_predict: int | None = None,
        think: bool = False,
        reasoning_effort: str | None = None,
        timeout: float | None = None,
        post=requests.post,
    ) -> str:
        base_url = self.openai_base_url()
        if not base_url:
            raise OllamaError("尚未設定 OpenAI 相容端點 URL（例如 Magnitude http://127.0.0.1:10100/inference/v1）。")
        clean_model = model.removeprefix("openai:")
        if reasoning_effort is not None and str(reasoning_effort).strip():
            effort = str(reasoning_effort).strip().lower()
        elif think:
            effort = "high"
        else:
            effort = str(self.openai_cfg.get("reasoning_effort", "none") or "none").strip().lower()
        if effort not in ("none", "low", "high", "xhigh"):
            effort = "none"
        payload: dict[str, Any] = {
            "model": clean_model,
            "messages": _ollama_messages_to_openai(messages),
            "stream": False,
            "temperature": float(self.cfg.get("temperature", 0.4) if temperature is None else temperature),
            "max_tokens": int(self.cfg.get("num_predict", 4096) if num_predict is None else num_predict),
            "reasoning_effort": effort,
        }
        req_timeout = float(self.cfg.get("timeout_seconds", 180) if timeout is None else timeout)
        try:
            resp = post(
                f"{base_url}/chat/completions",
                headers=self._openai_headers(),
                json=payload,
                timeout=req_timeout,
            )
        except requests.RequestException as exc:
            raise OllamaError(f"呼叫 Qwen4 / OpenAI 後端失敗（{base_url}）：{exc}") from exc

        if resp.status_code != 200:
            raise OllamaError(f"Qwen4 / OpenAI 後端回傳錯誤 HTTP {resp.status_code}：{resp.text[:300]}")

        try:
            data = resp.json()
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        except (ValueError, IndexError, AttributeError) as exc:
            raise OllamaError(f"Qwen4 / OpenAI 後端回應格式異常：{resp.text[:200]}") from exc
        return str(content or "").strip()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        think: bool = False,
        reasoning_effort: str | None = None,
        timeout: float | None = None,
        post=requests.post,
    ) -> str:
        """Send a multi-turn (optionally multimodal) chat request to Magnitude/OpenAI or Ollama."""
        chosen_model = (model or self.cfg.get("model") or "").strip()

        # Refresh OpenAI-compatible model cache on demand when auto or matching an OpenAI model
        if (not chosen_model or chosen_model == "auto" or self.is_openai_model(chosen_model)) and self.openai_base_url():
            if not self._openai_models:
                self.probe_openai()
            if (not chosen_model or chosen_model == "auto") and self._openai_models:
                chosen_model = next(iter(self._openai_models))
            if self.is_openai_model(chosen_model):
                return self._chat_openai(
                    messages,
                    model=chosen_model,
                    temperature=temperature,
                    num_predict=num_predict,
                    think=think,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                    post=post,
                )

        if chosen_model == "auto":
            chosen_model = ""

        url, available = self.ensure_ready(preferred_model=chosen_model)
        if not chosen_model or (available and chosen_model not in available):
            if available:
                qwen_hits = [m for m in available if "qwen" in m.lower()]
                chosen_model = qwen_hits[0] if qwen_hits else available[0]
            elif not chosen_model:
                raise OllamaError("Ollama 服務沒有任何已下載的模型，請先啟動 Magnitude（Qwen4）或執行 `ollama pull qwen3.5:9b`。")

        ollama_think = bool(think) or (str(reasoning_effort or "").strip().lower() in ("low", "high", "xhigh"))
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "think": ollama_think,
            "keep_alive": self.cfg.get("keep_alive", "15m"),
            "options": {
                "temperature": float(self.cfg.get("temperature", 0.4) if temperature is None else temperature),
                "num_predict": int(self.cfg.get("num_predict", 4096) if num_predict is None else num_predict),
                "num_ctx": int(self.cfg.get("num_ctx", 8192) if num_ctx is None else num_ctx),
            },
        }
        req_timeout = float(self.cfg.get("timeout_seconds", 180) if timeout is None else timeout)
        try:
            resp = post(f"{url.rstrip('/')}/api/chat", json=payload, timeout=req_timeout)
        except requests.RequestException as exc:
            raise OllamaError(f"呼叫 Ollama 失敗：{exc}") from exc

        if resp.status_code != 200:
            raise OllamaError(f"Ollama 回傳錯誤 HTTP {resp.status_code}：{resp.text[:300]}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaError(f"Ollama 回應不是合法 JSON：{resp.text[:200]}") from exc

        content = (data.get("message") or {}).get("content", "")
        return content.strip()
