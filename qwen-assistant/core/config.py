"""Configuration management for standalone Qwen Assistant.

Loads `config.example.json` merged with user overrides in `data/config.json` and
optional `QWEN_*` environment variables. Completely self-contained.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config.example.json"
DATA_DIR = PROJECT_ROOT / "data"
USER_CONFIG_PATH = DATA_DIR / "config.json"
WORKSPACE_DIR = PROJECT_ROOT / "workspace"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def default_config() -> dict[str, Any]:
    if EXAMPLE_CONFIG_PATH.is_file():
        return json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "ollama": {
            "base_url": "",
            "managed_port": 21436,
            "auto_start": True,
            "model": "qwen3.5:9b",
            "gpu_mode": "auto_secondary",
            "model_folders": [],
            "num_ctx": 8192,
            "num_predict": 4096,
            "temperature": 0.4,
            "keep_alive": "15m",
            "timeout_seconds": 180,
        },
        "openai": {
            "enabled": True,
            "base_url": "http://127.0.0.1:10100/inference/v1",
            "api_key": "",
            "label": "Magnitude",
            "reasoning_effort": "low",
        },
        "project": {"root_dir": ""},
        "ui": {"host": "127.0.0.1", "port": 7870, "title": "Qwen 獨立多模態助手"},
        "agent": {"max_steps": 10, "python_timeout_seconds": 15, "enabled_plugins": ["project", "files", "python", "web"]},
        "bridge": {"enabled": False, "endpoints": {}},
    }


def load_config(config_path: Path | None = None, env: dict[str, str] | None = None) -> dict[str, Any]:
    cfg = default_config()
    path = config_path or USER_CONFIG_PATH
    if path.is_file():
        try:
            user_data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(user_data, dict):
                cfg = _deep_merge(cfg, user_data)
        except (OSError, ValueError):
            pass

    source_env = os.environ if env is None else env
    if source_env.get("QWEN_OLLAMA_URL"):
        cfg["ollama"]["base_url"] = source_env["QWEN_OLLAMA_URL"].strip()
    if source_env.get("QWEN_MODEL"):
        cfg["ollama"]["model"] = source_env["QWEN_MODEL"].strip()
    if source_env.get("QWEN_PORT"):
        try:
            cfg["ui"]["port"] = int(source_env["QWEN_PORT"])
        except ValueError:
            pass
    if source_env.get("QWEN_GPU_MODE"):
        cfg["ollama"]["gpu_mode"] = source_env["QWEN_GPU_MODE"].strip()
    openai_url = source_env.get("QWEN_OPENAI_URL") or source_env.get("MAGNITUDE_URL")
    if openai_url:
        cfg.setdefault("openai", {})["base_url"] = openai_url.strip()
        cfg["openai"]["enabled"] = True
    if source_env.get("QWEN_OPENAI_API_KEY"):
        cfg.setdefault("openai", {})["api_key"] = source_env["QWEN_OPENAI_API_KEY"].strip()
    if source_env.get("QWEN_PROJECT_DIR"):
        cfg.setdefault("project", {})["root_dir"] = source_env["QWEN_PROJECT_DIR"].strip()
    return cfg


def save_config(cfg: dict[str, Any], config_path: Path | None = None) -> Path:
    path = config_path or USER_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
