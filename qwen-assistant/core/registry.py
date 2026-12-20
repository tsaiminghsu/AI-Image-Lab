"""Extensible Tool & Plugin Registry for standalone Qwen Assistant.

Any `*_plugin.py` placed in `plugins/` exposing `register(registry, context)` is
auto-discovered at startup. Adding new capabilities never requires editing core code.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PluginMeta:
    id: str
    label: str
    description: str
    default_enabled: bool = True


@dataclass(frozen=True)
class ToolSpec:
    name: str
    plugin_id: str
    description: str
    parameters: dict[str, str]
    handler: Callable[..., Any]

    def doc_line(self) -> str:
        params = ", ".join(f"{k}: {v}" for k, v in self.parameters.items()) if self.parameters else "無參數"
        return f"- `{self.name}({params})`：{self.description}"


@dataclass
class PluginContext:
    workspace_dir: Path
    config: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, PluginMeta] = {}
        self._tools: dict[str, ToolSpec] = {}
        self.load_errors: list[str] = []

    def register_plugin(self, meta: PluginMeta) -> None:
        self._plugins[meta.id] = meta

    def register_tool(
        self,
        *,
        name: str,
        plugin_id: str,
        description: str,
        parameters: dict[str, str],
        handler: Callable[..., Any],
    ) -> None:
        if plugin_id not in self._plugins:
            raise ValueError(f"Plugin '{plugin_id}' must be registered before tool '{name}'.")
        self._tools[name] = ToolSpec(
            name=name,
            plugin_id=plugin_id,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    def plugins(self) -> list[PluginMeta]:
        return list(self._plugins.values())

    def plugin_choices(self) -> list[tuple[str, str]]:
        return [(f"{p.label} — {p.description}", p.id) for p in self._plugins.values()]

    def tools_for(self, enabled_plugins: set[str] | list[str]) -> list[ToolSpec]:
        allowed = set(enabled_plugins)
        return [t for t in self._tools.values() if t.plugin_id in allowed]

    def format_docs(self, enabled_plugins: set[str] | list[str]) -> str:
        active = self.tools_for(enabled_plugins)
        if not active:
            return ""
        return "\n".join(t.doc_line() for t in active)

    def call(self, name: str, args: dict[str, Any] | None, enabled_plugins: set[str] | list[str]) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"錯誤：找不到工具 `{name}`。"
        if spec.plugin_id not in set(enabled_plugins):
            return f"錯誤：工具 `{name}` 所屬外掛 `{spec.plugin_id}` 目前未啟用。"
        try:
            kwargs = args if isinstance(args, dict) else {}
            result = spec.handler(**kwargs)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False, indent=2, default=str)
        except TypeError as exc:
            return f"參數錯誤（{name}）：{exc}"
        except Exception as exc:  # noqa: BLE001
            return f"工具執行失敗（{name}）：{type(exc).__name__}: {exc}"

    def discover_plugins(self, plugins_dir: Path, context: PluginContext) -> None:
        if not plugins_dir.is_dir():
            return
        for path in sorted(plugins_dir.glob("*_plugin.py")):
            mod_name = f"qwen_assistant_plugin_{path.stem}"
            try:
                spec = importlib.util.spec_from_file_location(mod_name, path)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                reg = getattr(module, "register", None)
                if callable(reg):
                    reg(self, context)
            except Exception as exc:  # noqa: BLE001
                self.load_errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
