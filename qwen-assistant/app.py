"""Standalone Qwen Multimodal & Extensible Agent Assistant (Gradio Web UI).

Completely decoupled from AI Image Lab / ComfyUI. Run directly with:
    .venv\\Scripts\\python.exe app.py
"""

from __future__ import annotations

import inspect
import threading
from pathlib import Path
from typing import Any

import gradio as gr

from core.agent import run_turn
from core.attachments import AttachmentError, prepare_attachments
from core.config import DATA_DIR, PROJECT_ROOT, WORKSPACE_DIR, load_config, save_config
from core.conversations import Conversation, ConversationStore
from core.gpu import gpu_summary_markdown
from core.ollama_client import OllamaError, OllamaManager
from core.personas import PersonaStore
from core.registry import PluginContext, ToolRegistry

PLUGINS_DIR = PROJECT_ROOT / "plugins"
EXPORTS_DIR = DATA_DIR / "exports"

CUSTOM_CSS = """
#qa-sidebar {
    background: var(--background-fill-secondary);
    border-radius: 14px;
    padding: 14px !important;
    border: 1px solid var(--border-color-primary);
}
#qa-main {
    gap: 10px !important;
}
#qa-header-card {
    background: linear-gradient(135deg, rgba(59,130,246,0.10), rgba(16,185,129,0.08));
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 10px 14px;
}
#qa-mode-hint {
    background: var(--background-fill-primary);
    border-left: 3px solid #3b82f6;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.9em;
}
#qa-chatbot pre, #qa-chatbot code {
    white-space: pre-wrap !important;
    word-break: break-word !important;
}
.qa-chip-row button {
    font-size: 0.86em !important;
    text-align: left !important;
    justify-content: flex-start !important;
    white-space: normal !important;
    line-height: 1.35 !important;
    min-height: 40px !important;
}
"""


class AssistantRuntime:
    """Holds all decoupled runtime services so UI logic is clean and unit-testable."""

    def __init__(self, root_dir: Path | None = None):
        self.root = root_dir or PROJECT_ROOT
        self.config = load_config()
        self.workspace_dir = WORKSPACE_DIR if root_dir is None else (self.root / "workspace")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.ollama = OllamaManager(self.config["ollama"], self.config.get("openai"))
        self.personas = PersonaStore()
        self.conversations = ConversationStore()
        self.registry = ToolRegistry()
        self.registry.discover_plugins(
            PLUGINS_DIR if root_dir is None else (self.root / "plugins"),
            PluginContext(workspace_dir=self.workspace_dir, config=self.config),
        )
        self.stop_event = threading.Event()

    def ensure_conversation(self, conv_id: str | None) -> Conversation:
        if conv_id:
            found = self.conversations.load(conv_id)
            if found is not None:
                return found
        recent = self.conversations.list_recent(limit=1)
        if recent:
            return recent[0]
        return self.conversations.create()

    def conversation_choices(self) -> list[tuple[str, str]]:
        convs = self.conversations.list_recent(limit=40)
        if not convs:
            convs = [self.conversations.create()]
        return [(f"{c.title} ({c.updated_at[5:16]})", c.id) for c in convs]

    def mode_hint_markdown(self, mode: str, enabled_plugins: list[str]) -> str:
        if mode == "agent":
            tools = self.registry.tools_for(enabled_plugins)
            names = "、".join(f"`{t.name}`" for t in tools) if tools else "（尚未勾選任何外掛）"
            return (
                "🤖 **Agent 工具模式**：可自動呼叫勾選的外掛工具完成讀寫工作區檔案、Python 計算、網頁抓取／搜尋或外部橋接；"
                f"簡單問答或看圖會直接回答。\n\n可用工具：{names}"
            )
        return (
            "💬 **純對話模式（多模態）**：直接針對文字、附加圖片（OCR／分析）與文件（PDF／TXT／MD／CSV／程式碼）回答，"
            "速度最快且絕不觸發任何外部工具。"
        )

    def header_markdown(self, persona_id: str, mode: str, model: str) -> str:
        persona = self.personas.get(persona_id)
        mode_tag = "🤖 Agent 工具模式" if mode == "agent" else "💬 純對話模式"
        model_label = self.ollama.display_name(model) if model else "自動偵測"
        return f"### {persona.name}　｜　{mode_tag}\n{persona.description}　·　模型：`{model_label}`"

    def refresh_models(self) -> tuple[list[str], str, str]:
        default_model = (self.config["ollama"].get("model") or "").strip()
        try:
            url, models = self.ollama.list_models()
            if default_model and default_model != "auto" and default_model not in models:
                models = [default_model, *models]
            if default_model and default_model != "auto" and default_model in models:
                selected = default_model
            else:
                selected = models[0] if models else default_model
            status = f"🟢 已連線 `{url}`\n\n可用模型：{len(models)} 個｜{gpu_summary_markdown()}"
            return models, selected, status
        except OllamaError as exc:
            fallback = [default_model] if (default_model and default_model != "auto") else ["qwen3.5:9b"]
            status = f"🟡 {exc}\n\n{gpu_summary_markdown()}"
            return fallback, fallback[0], status

    def default_project_dir(self) -> str:
        configured = ((self.config.get("project") or {}).get("root_dir") or "").strip()
        if configured:
            return configured
        if (self.root.parent / ".git").exists():
            return str(self.root.parent.resolve())
        return str(self.root.resolve())

    def set_project_dir(self, path_text: str) -> str:
        cleaned = (path_text or "").strip()
        self.config.setdefault("project", {})["root_dir"] = cleaned
        save_config(self.config)
        effective = self.default_project_dir()
        if Path(effective).is_dir():
            return f"📂 目前專案目錄：`{effective}`"
        return f"⚠️ 找不到目錄：`{effective}`（請確認路徑正確）"

    def chat_turn(
        self,
        user_text: str,
        files: list[Any] | None,
        conv_id: str,
        persona_id: str,
        mode: str,
        enabled_plugins: list[str],
        model: str,
        temperature: float,
        max_steps: int,
        reasoning_effort: str | None = None,
        num_predict: int | None = None,
        project_dir: str | None = None,
    ) -> tuple[list[dict[str, str]], str, str, str, list[tuple[str, str]], str]:
        """Run one conversation turn and persist it.

        Returns: (chatbot_messages, cleared_input, steps_md, notice_md, conv_choices, conv_id)
        """
        conv = self.ensure_conversation(conv_id)
        conv.persona_id = persona_id
        conv.mode = mode
        text = (user_text or "").strip()

        file_paths: list[str] = []
        for item in files or []:
            if isinstance(item, str):
                file_paths.append(item)
            elif hasattr(item, "name"):
                file_paths.append(str(item.name))

        if not text and not file_paths:
            return (
                self._to_chatbot_messages(conv.messages),
                "",
                "",
                "請輸入訊息或附加圖片／文件。",
                self.conversation_choices(),
                conv.id,
            )

        try:
            prepared = prepare_attachments(file_paths)
        except AttachmentError as exc:
            return (
                self._to_chatbot_messages(conv.messages),
                user_text,
                "",
                f"⚠️ {exc}",
                self.conversation_choices(),
                conv.id,
            )

        display_user = text or "（已附加檔案，請協助分析）"
        att_summary = prepared.summary()
        if att_summary:
            display_user = f"{display_user}\n\n> 📎 {att_summary}"

        history_before = list(conv.messages)
        if not history_before and conv.title == "新對話":
            conv.title = self.conversations.auto_title_from(text or (prepared.image_names + [n for n, _ in prepared.document_blocks])[0])

        conv.messages.append({"role": "user", "content": display_user})

        self.stop_event.clear()
        persona = self.personas.get(persona_id)
        if project_dir is not None:
            self.config.setdefault("project", {})["root_dir"] = project_dir.strip()

        eff = reasoning_effort if reasoning_effort is not None else (self.config.get("openai") or {}).get("reasoning_effort", "low")
        max_tok = int(num_predict) if num_predict is not None else int(self.config["ollama"].get("num_predict", 4096))

        def _ask(msgs: list[dict[str, Any]]) -> str:
            return self.ollama.chat(
                msgs,
                model=model,
                temperature=float(temperature),
                num_predict=max_tok,
                reasoning_effort=eff,
            )

        try:
            result = run_turn(
                user_message=text,
                history=history_before,
                persona=persona,
                mode=mode,
                ask_fn=_ask,
                registry=self.registry,
                enabled_plugins=enabled_plugins,
                attachments=prepared,
                max_steps=int(max_steps),
                stop_event=self.stop_event,
            )
            reply_text = result.reply
            steps_md = result.steps_markdown() or "（本次對話未呼叫外部工具）"
            notices = list(prepared.warnings)
            if result.steps:
                notices.append(f"🔧 本輪共執行 {len(result.steps)} 次工具呼叫。")
            notice_md = "\n".join(notices)
        except OllamaError as exc:
            reply_text = f"⚠️ **無法取得模型回覆**：{exc}"
            steps_md = ""
            notice_md = f"⚠️ {exc}"
        except Exception as exc:  # noqa: BLE001
            reply_text = f"⚠️ **執行發生錯誤**：`{type(exc).__name__}: {exc}`"
            steps_md = ""
            notice_md = reply_text

        conv.messages.append({"role": "assistant", "content": reply_text})
        self.conversations.save(conv)

        # Remember chosen model, coding settings & plugins cleanly
        self.config["ollama"]["model"] = model
        self.config["ollama"]["num_predict"] = max_tok
        self.config.setdefault("openai", {})["reasoning_effort"] = eff
        self.config["agent"]["enabled_plugins"] = list(enabled_plugins)
        save_config(self.config)

        return (
            self._to_chatbot_messages(conv.messages),
            "",
            steps_md,
            notice_md,
            self.conversation_choices(),
            conv.id,
        )

    @staticmethod
    def _to_chatbot_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
        return [
            {"role": m["role"], "content": str(m.get("content", ""))}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]


def _blocks_accepts(param: str) -> bool:
    return param in inspect.signature(gr.Blocks.__init__).parameters


def _chatbot_kwargs() -> dict[str, Any]:
    sig = inspect.signature(gr.Chatbot.__init__).parameters
    kwargs: dict[str, Any] = {"elem_id": "qa-chatbot", "height": 420, "show_label": False}
    if "type" in sig:
        kwargs["type"] = "messages"
    return kwargs


def build_app(runtime: AssistantRuntime | None = None) -> tuple[gr.Blocks, dict[str, Any]]:
    rt = runtime or AssistantRuntime()
    initial_conv = rt.ensure_conversation(None)
    conv_choices = rt.conversation_choices()
    models, selected_model, status_md = rt.refresh_models()
    persona_choices = rt.personas.choices()
    default_persona = rt.personas.get(initial_conv.persona_id)
    plugin_choices = rt.registry.plugin_choices()
    default_plugins = [
        p
        for p in (rt.config.get("agent") or {}).get("enabled_plugins", ["project", "files", "python", "web"])
        if any(pid == p for _, pid in plugin_choices)
    ]
    default_project_dir = rt.default_project_dir()
    default_reasoning = str((rt.config.get("openai") or {}).get("reasoning_effort", "low") or "low")
    default_num_predict = int(rt.config["ollama"].get("num_predict", 4096))

    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="emerald", neutral_hue="slate")
    blocks_kwargs: dict[str, Any] = {"title": rt.config["ui"].get("title", "Qwen 獨立多模態助手")}
    launch_extra: dict[str, Any] = {}
    if _blocks_accepts("theme"):
        blocks_kwargs["theme"] = theme
    else:
        launch_extra["theme"] = theme
    if _blocks_accepts("css"):
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_extra["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        active_conv_id = gr.State(initial_conv.id)

        with gr.Row(equal_height=False):
            # --- Left Sidebar ---
            with gr.Column(scale=1, min_width=290, elem_id="qa-sidebar"):
                gr.Markdown("## ✨ Qwen 獨立助手\n脫離單一應用限制的通用多模態工作台")
                status_box = gr.Markdown(status_md)
                refresh_btn = gr.Button("🔄 重新檢查後端 / 模型", size="sm")

                gr.Markdown("---")
                with gr.Row():
                    new_conv_btn = gr.Button("➕ 新對話", variant="primary", size="sm")
                    del_conv_btn = gr.Button("🗑️ 刪除", variant="stop", size="sm")
                conv_dd = gr.Dropdown(
                    label="💬 歷史對話",
                    choices=conv_choices,
                    value=initial_conv.id,
                    interactive=True,
                )
                with gr.Row():
                    rename_tb = gr.Textbox(placeholder="重新命名目前對話…", show_label=False, scale=3)
                    rename_btn = gr.Button("改名", size="sm", scale=1)

                gr.Markdown("---")
                persona_dd = gr.Dropdown(
                    label="🎭 角色／工作流模式",
                    choices=persona_choices,
                    value=default_persona.id,
                    interactive=True,
                )
                mode_radio = gr.Radio(
                    label="⚡ 運作模式",
                    choices=[
                        ("💬 純對話（多模態／看圖／讀檔）", "chat"),
                        ("🤖 Agent 工具模式", "agent"),
                    ],
                    value=initial_conv.mode if initial_conv.mode in ("chat", "agent") else "chat",
                )
                mode_hint = gr.Markdown(
                    rt.mode_hint_markdown(
                        initial_conv.mode if initial_conv.mode in ("chat", "agent") else "chat",
                        default_plugins,
                    ),
                    elem_id="qa-mode-hint",
                )
                plugins_cbg = gr.CheckboxGroup(
                    label="🧩 啟用的 Agent 工具外掛",
                    choices=plugin_choices,
                    value=default_plugins,
                    visible=(initial_conv.mode == "agent"),
                )
                project_dir_tb = gr.Textbox(
                    label="📂 本機專案目錄（Code Review / 開發檢查用）",
                    value=default_project_dir,
                    placeholder=r"例如：D:\AI-Image-Lab",
                    visible=(initial_conv.mode == "agent"),
                )
                project_dir_msg = gr.Markdown(
                    f"📂 目前專案目錄：`{default_project_dir}`",
                    visible=(initial_conv.mode == "agent"),
                )

                with gr.Accordion("⚙️ 模型、推理強度與自訂角色設定", open=False):
                    model_dd = gr.Dropdown(
                        label="模型（Qwen4 / Ollama）",
                        choices=models,
                        value=selected_model,
                        allow_custom_value=True,
                    )
                    reasoning_dd = gr.Dropdown(
                        label="Qwen4 推理強度（寫程式／審查建議用「標準」或「深度」）",
                        choices=[
                            ("⚡ 關閉（最快，適合一般問答）", "none"),
                            ("🧠 標準推理（推薦寫程式與 Code Review）", "low"),
                            ("🔬 深度思考（複雜除錯與架構分析）", "high"),
                        ],
                        value=default_reasoning if default_reasoning in ("none", "low", "high") else "low",
                    )
                    num_predict_slider = gr.Slider(
                        label="最大回覆長度 (Tokens)",
                        minimum=1024,
                        maximum=8192,
                        step=512,
                        value=min(8192, max(1024, default_num_predict)),
                    )
                    temp_slider = gr.Slider(
                        label="創意溫度 (Temperature)",
                        minimum=0.0,
                        maximum=1.2,
                        step=0.05,
                        value=float(rt.config["ollama"].get("temperature", 0.4)),
                    )
                    max_steps_slider = gr.Slider(
                        label="Agent 最大工具步驟數",
                        minimum=1,
                        maximum=12,
                        step=1,
                        value=int(rt.config["agent"].get("max_steps", 8)),
                    )
                    gr.Markdown("#### ➕ 新增／刪除自訂角色")
                    cp_name = gr.Textbox(label="角色名稱", placeholder="例如：📚 英文論文導讀專家")
                    cp_desc = gr.Textbox(label="簡短說明", placeholder="協助精讀論文、整理公式與實驗結論")
                    cp_sys = gr.Textbox(label="System Prompt", lines=3, placeholder="你是一位專精於…")
                    with gr.Row():
                        cp_save_btn = gr.Button("儲存自訂角色", size="sm", variant="primary")
                        cp_del_btn = gr.Button("刪除目前自訂角色", size="sm")
                    cp_msg = gr.Markdown("")

            # --- Main Chat Workspace ---
            with gr.Column(scale=3, min_width=460, elem_id="qa-main"):
                header_md = gr.Markdown(
                    rt.header_markdown(default_persona.id, initial_conv.mode, selected_model),
                    elem_id="qa-header-card",
                )
                chatbot = gr.Chatbot(
                    value=rt._to_chatbot_messages(initial_conv.messages),
                    **_chatbot_kwargs(),
                )
                with gr.Accordion("🔧 工具執行紀錄（Agent 模式）", open=False):
                    steps_box = gr.Markdown("（尚未執行任何工具）")

                notice_box = gr.Markdown("")

                # 4 dynamic quick-action chips matching the selected persona
                init_chips = (default_persona.quick_prompts + ["", "", "", ""])[:4]
                with gr.Row(elem_classes=["qa-chip-row"]):
                    chip_btns = [gr.Button(init_chips[i], size="sm", visible=bool(init_chips[i])) for i in range(4)]

                with gr.Accordion("📎 附加圖片或文件（PNG / JPG / WebP / PDF / TXT / MD / CSV / JSON / 程式碼）", open=False):
                    files_input = gr.File(
                        label="拖曳或點選檔案（最多 6 個）",
                        file_count="multiple",
                        type="filepath",
                        height=100,
                    )
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="輸入任何問題、貼上文字或附加圖片／文件後按 Enter 送出…",
                        show_label=False,
                        lines=2,
                        scale=5,
                        autofocus=True,
                    )
                    with gr.Column(scale=1, min_width=110):
                        send_btn = gr.Button("🚀 送出", variant="primary")
                        stop_btn = gr.Button("⏹ 停止", size="sm")

                with gr.Row():
                    clear_btn = gr.Button("🧹 清空此對話訊息", size="sm")
                    export_btn = gr.Button("📥 匯出 Markdown", size="sm")
                    export_file = gr.File(label="匯出檔", visible=False)

        # --- Event Wiring ---
        def _chip_updates(persona_id: str):
            p = rt.personas.get(persona_id)
            prompts = (p.quick_prompts + ["", "", "", ""])[:4]
            return [gr.update(value=prompts[i], visible=bool(prompts[i])) for i in range(4)]

        def on_mode_or_persona_change(persona_id, mode, enabled_plugins, model):
            is_agent = mode == "agent"
            return (
                rt.header_markdown(persona_id, mode, model),
                rt.mode_hint_markdown(mode, enabled_plugins),
                gr.update(visible=is_agent),
                gr.update(visible=is_agent),
                gr.update(visible=is_agent),
                *_chip_updates(persona_id),
            )

        for trigger in (persona_dd.change, mode_radio.change, plugins_cbg.change, model_dd.change):
            trigger(
                fn=on_mode_or_persona_change,
                inputs=[persona_dd, mode_radio, plugins_cbg, model_dd],
                outputs=[header_md, mode_hint, plugins_cbg, project_dir_tb, project_dir_msg, *chip_btns],
            )

        project_dir_tb.change(fn=rt.set_project_dir, inputs=[project_dir_tb], outputs=[project_dir_msg])

        for idx, btn in enumerate(chip_btns):
            btn.click(
                fn=lambda persona_id, _i=idx: (rt.personas.get(persona_id).quick_prompts + [""] * 4)[_i],
                inputs=[persona_dd],
                outputs=[msg_box],
            )

        def on_refresh():
            ms, sel, st = rt.refresh_models()
            return gr.update(choices=ms, value=sel), st

        refresh_btn.click(fn=on_refresh, outputs=[model_dd, status_box])

        def on_send(
            user_text,
            files,
            conv_id,
            persona_id,
            mode,
            enabled_plugins,
            model,
            temp,
            max_steps,
            reasoning_effort,
            num_predict,
            project_dir,
        ):
            msgs, cleared, steps_md, notice_md, choices, cid = rt.chat_turn(
                user_text,
                files,
                conv_id,
                persona_id,
                mode,
                enabled_plugins,
                model,
                temp,
                max_steps,
                reasoning_effort=reasoning_effort,
                num_predict=num_predict,
                project_dir=project_dir,
            )
            return (
                msgs,
                cleared,
                None,
                steps_md,
                notice_md,
                gr.update(choices=choices, value=cid),
                cid,
            )

        send_inputs = [
            msg_box,
            files_input,
            active_conv_id,
            persona_dd,
            mode_radio,
            plugins_cbg,
            model_dd,
            temp_slider,
            max_steps_slider,
            reasoning_dd,
            num_predict_slider,
            project_dir_tb,
        ]
        send_outputs = [chatbot, msg_box, files_input, steps_box, notice_box, conv_dd, active_conv_id]
        send_btn.click(fn=on_send, inputs=send_inputs, outputs=send_outputs)
        msg_box.submit(fn=on_send, inputs=send_inputs, outputs=send_outputs)

        def on_stop():
            rt.stop_event.set()
            return "⏹ 已送出停止訊號。"

        stop_btn.click(fn=on_stop, outputs=[notice_box])

        def on_new_conv(persona_id, mode, enabled_plugins, model):
            conv = rt.conversations.create(persona_id=persona_id, mode=mode)
            choices = rt.conversation_choices()
            return (
                [],
                "（已開啟全新對話）",
                "",
                gr.update(choices=choices, value=conv.id),
                conv.id,
                rt.header_markdown(persona_id, mode, model),
                rt.mode_hint_markdown(mode, enabled_plugins),
            )

        new_conv_btn.click(
            fn=on_new_conv,
            inputs=[persona_dd, mode_radio, plugins_cbg, model_dd],
            outputs=[chatbot, steps_box, notice_box, conv_dd, active_conv_id, header_md, mode_hint],
        )

        def on_select_conv(conv_id, enabled_plugins, model):
            conv = rt.ensure_conversation(conv_id)
            is_agent = conv.mode == "agent"
            return (
                rt._to_chatbot_messages(conv.messages),
                conv.id,
                conv.persona_id,
                conv.mode if conv.mode in ("chat", "agent") else "chat",
                rt.header_markdown(conv.persona_id, conv.mode, model),
                rt.mode_hint_markdown(conv.mode, enabled_plugins),
                gr.update(visible=is_agent),
                gr.update(visible=is_agent),
                gr.update(visible=is_agent),
                *_chip_updates(conv.persona_id),
            )

        conv_dd.change(
            fn=on_select_conv,
            inputs=[conv_dd, plugins_cbg, model_dd],
            outputs=[
                chatbot,
                active_conv_id,
                persona_dd,
                mode_radio,
                header_md,
                mode_hint,
                plugins_cbg,
                project_dir_tb,
                project_dir_msg,
                *chip_btns,
            ],
        )

        def on_rename(conv_id, new_title):
            rt.conversations.rename(conv_id, new_title)
            return gr.update(choices=rt.conversation_choices(), value=conv_id), ""

        rename_btn.click(fn=on_rename, inputs=[active_conv_id, rename_tb], outputs=[conv_dd, rename_tb])

        def on_delete(conv_id, enabled_plugins, model):
            rt.conversations.delete(conv_id)
            next_conv = rt.ensure_conversation(None)
            choices = rt.conversation_choices()
            return (
                rt._to_chatbot_messages(next_conv.messages),
                gr.update(choices=choices, value=next_conv.id),
                next_conv.id,
                rt.header_markdown(next_conv.persona_id, next_conv.mode, model),
                rt.mode_hint_markdown(next_conv.mode, enabled_plugins),
            )

        del_conv_btn.click(
            fn=on_delete,
            inputs=[active_conv_id, plugins_cbg, model_dd],
            outputs=[chatbot, conv_dd, active_conv_id, header_md, mode_hint],
        )

        def on_clear(conv_id):
            conv = rt.ensure_conversation(conv_id)
            conv.messages = []
            rt.conversations.save(conv)
            return [], "（已清空本對話訊息）", ""

        clear_btn.click(fn=on_clear, inputs=[active_conv_id], outputs=[chatbot, steps_box, notice_box])

        def on_export(conv_id):
            conv = rt.ensure_conversation(conv_id)
            EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = EXPORTS_DIR / f"{conv.id}.md"
            out_path.write_text(rt.conversations.export_markdown(conv), encoding="utf-8")
            return gr.update(value=str(out_path), visible=True), f"📥 已匯出至 `{out_path.name}`"

        export_btn.click(fn=on_export, inputs=[active_conv_id], outputs=[export_file, notice_box])

        def on_save_persona(name, desc, sys_prompt, mode, model):
            try:
                created = rt.personas.upsert_custom(name=name, description=desc, system_prompt=sys_prompt)
                return (
                    gr.update(choices=rt.personas.choices(), value=created.id),
                    "",
                    "",
                    "",
                    f"✅ 已儲存自訂角色「{created.name}」",
                    rt.header_markdown(created.id, mode, model),
                )
            except ValueError as exc:
                return gr.update(), name, desc, sys_prompt, f"⚠️ {exc}", gr.update()

        cp_save_btn.click(
            fn=on_save_persona,
            inputs=[cp_name, cp_desc, cp_sys, mode_radio, model_dd],
            outputs=[persona_dd, cp_name, cp_desc, cp_sys, cp_msg, header_md],
        )

        def on_delete_persona(persona_id, mode, model):
            if rt.personas.delete_custom(persona_id):
                return (
                    gr.update(choices=rt.personas.choices(), value="general"),
                    "🗑️ 已刪除自訂角色。",
                    rt.header_markdown("general", mode, model),
                )
            return gr.update(), "ℹ️ 內建角色不可刪除（僅可刪除自訂角色）。", gr.update()

        cp_del_btn.click(
            fn=on_delete_persona,
            inputs=[persona_dd, mode_radio, model_dd],
            outputs=[persona_dd, cp_msg, header_md],
        )

    return demo, launch_extra


def main() -> None:
    rt = AssistantRuntime()
    demo, launch_extra = build_app(rt)
    ui_cfg = rt.config["ui"]
    demo.launch(
        server_name=ui_cfg.get("host", "127.0.0.1"),
        server_port=int(ui_cfg.get("port", 7870)),
        inbrowser=False,
        **launch_extra,
    )


if __name__ == "__main__":
    main()
