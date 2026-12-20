"""Optional decoupled HTTP Bridge plugin.

Disabled by default. Allows Qwen Assistant to talk to explicitly configured external
HTTP services (such as a local AI Image Lab instance or any custom REST service)
without coupling or importing any external codebase.
"""

from __future__ import annotations

from typing import Any

import requests

from core.registry import PluginContext, PluginMeta, ToolRegistry

MAX_RESPONSE_CHARS = 4000


def register(registry: ToolRegistry, context: PluginContext) -> None:
    bridge_cfg = context.config.get("bridge") or {}

    registry.register_plugin(
        PluginMeta(
            id="bridge",
            label="🔌 外部服務橋接（選配）",
            description="透過 HTTP API 連線至 config.json 白名單設定的外部本機服務（如 AI Image Lab），完全不綁死",
            default_enabled=bool(bridge_cfg.get("enabled", False)),
        )
    )

    def _endpoints() -> dict[str, dict[str, Any]]:
        return dict((context.config.get("bridge") or {}).get("endpoints") or {})

    def bridge_list_services() -> str:
        eps = _endpoints()
        if not eps:
            return "尚未在 config.json 的 `bridge.endpoints` 設定任何外部服務。"
        lines = []
        for key, info in eps.items():
            base = str(info.get("base_url", "")).rstrip("/")
            health = str(info.get("health_path", "/"))
            status = "🔴 未啟動／無法連線"
            if base:
                try:
                    r = requests.get(f"{base}{health}", timeout=2.5)
                    if r.status_code < 500:
                        status = f"🟢 可連線 (HTTP {r.status_code})"
                except requests.RequestException:
                    pass
            lines.append(f"- `{key}` ({info.get('name', key)}): `{base}` — {status}\n  {info.get('description', '')}")
        return "\n".join(lines)

    def bridge_request(service: str, path: str = "/", method: str = "GET", body: dict[str, Any] | None = None) -> str:
        eps = _endpoints()
        if service not in eps:
            avail = ", ".join(eps.keys()) or "（無）"
            return f"錯誤：服務 `{service}` 不在橋接白名單內。可用服務：{avail}"
        base = str(eps[service].get("base_url", "")).rstrip("/")
        if not base:
            return f"錯誤：服務 `{service}` 未設定 base_url。"
        clean_path = "/" + (path or "/").lstrip("/")
        verb = (method or "GET").strip().upper()
        if verb not in ("GET", "POST"):
            return "安全限制：橋接工具僅支援 GET 或 POST。"
        url = f"{base}{clean_path}"
        try:
            resp = requests.request(verb, url, json=body if verb == "POST" else None, timeout=15)
        except requests.RequestException as exc:
            return f"無法連線至 `{service}`（{url}）：{exc}"
        text = resp.text.strip()
        if len(text) > MAX_RESPONSE_CHARS:
            text = text[:MAX_RESPONSE_CHARS] + "\n…（回應過長已截斷）"
        return f"HTTP {resp.status_code} ({url})\n{text}"

    registry.register_tool(
        name="bridge_list_services",
        plugin_id="bridge",
        description="列出目前設定的白名單外部服務及其連線狀態",
        parameters={},
        handler=bridge_list_services,
    )
    registry.register_tool(
        name="bridge_request",
        plugin_id="bridge",
        description="向白名單內已設定的外部服務發送 GET/POST 請求",
        parameters={
            "service": "服務代號（例如 ai_image_lab）",
            "path": "API 路徑（例如 / 或 /api/status）",
            "method": "GET 或 POST（預設 GET）",
            "body": "選填 JSON 物件（僅 POST 使用）",
        },
        handler=bridge_request,
    )
