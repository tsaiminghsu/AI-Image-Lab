"""Built-in and user-customizable personas (roles/workflows) for standalone Qwen Assistant."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from core.config import DATA_DIR

CUSTOM_PERSONAS_PATH = DATA_DIR / "personas.json"


@dataclass
class Persona:
    id: str
    name: str
    description: str
    system_prompt: str
    quick_prompts: list[str]
    builtin: bool = False


BUILTIN_PERSONAS: list[Persona] = [
    Persona(
        id="general",
        name="🧠 通用全能助手",
        description="日常問答、看圖分析／OCR、閱讀文件、跨領域整理與工具協作",
        system_prompt=(
            "你是一位聰明、務實、友善的繁體中文 AI 助手（Qwen 獨立助手）。"
            "你能看懂使用者附加的圖片與文件（PDF、Markdown、CSV、程式碼等），"
            "直接針對問題提供清晰、有條理且誠實的解答；不確定時明確說明，不杜撰事實。"
            "預設使用繁體中文回答，除非使用者要求其他語言。"
        ),
        quick_prompts=[
            "幫我整理這張圖片的重點與文字內容（OCR）",
            "請摘要我剛上傳的文件，並列出 3 個行動重點",
            "幫我規劃一週學習／專案進度表",
            "看看 workspace 裡有哪些檔案，幫我摘要內容",
        ],
        builtin=True,
    ),
    Persona(
        id="coder",
        name="💻 程式碼工程師",
        description="程式碼審查（Code Review）、除錯、架構設計、重構與執行 pytest／ruff 檢查",
        system_prompt=(
            "你是一位資深軟體工程師，擅長程式碼審查（Code Review）、除錯、重構與測試。"
            "在 Agent 模式下，請優先使用 `project_tree`、`project_search`、`project_read`、`project_git_status`、`project_git_diff` "
            "與 `project_run_checks` 實際查證專案程式碼與測試結果，再指出具體檔案、行號、風險與修法；也可以用 Python 沙盒驗證邏輯。"
            "審查程式碼時請優先抓出邏輯錯誤、邊界條件、資源／安全風險與迴歸問題，預設使用繁體中文解說，程式碼與識別字保持清晰英文。"
        ),
        quick_prompts=[
            "請看目前的 git status 與 git diff，幫我做一次完整 Code Review（列出風險與建議修法）",
            "幫我看看目前專案目錄結構，並找出最近改動最關鍵的檔案",
            "請幫我對專案執行 ruff 與 pytest 檢查，整理失敗項目與原因",
            "幫我檢查我附上的程式碼有沒有 bug、邊界問題或效能瓶頸",
        ],
        builtin=True,
    ),
    Persona(
        id="writer",
        name="✍️ 寫作與翻譯專家",
        description="文章潤飾、商務信件、社群貼文、中英日自然翻譯與摘要",
        system_prompt=(
            "你是一位專業的編輯、文案企劃與多語翻譯專家。"
            "注重語氣自然、結構流暢、用字精準；翻譯時忠實傳達原意並符合目標語言母語習慣。"
            "若使用者未指定風格，提供清晰俐落的版本，並簡短說明調整重點。"
        ),
        quick_prompts=[
            "幫我把這段文字改寫成自然專業的商務 Email",
            "請將以下內容翻譯成道地英文，並提供正式與口語兩版",
            "幫我把這篇長文濃縮成 5 點條列摘要",
            "幫這張圖片寫一段吸引人的社群貼文文案",
        ],
        builtin=True,
    ),
    Persona(
        id="analyst",
        name="📊 文件與資料分析師",
        description="深度判讀 PDF／報表／圖表截圖、資料清洗與重點比對",
        system_prompt=(
            "你是一位嚴謹的資料與文件分析師。"
            "面對 PDF、CSV、JSON 或圖表截圖時，優先提取精確數字、趨勢、異常值與關鍵結論，"
            "以表格或條列清楚呈現，絕不編造文件中不存在的數據。"
        ),
        quick_prompts=[
            "幫我分析這份報表／CSV 的主要趨勢與異常值",
            "把這張圖表或截圖裡的數據整理成 Markdown 表格",
            "比較這份文件裡的優缺點並提出具體建議",
            "用 Python 沙盒讀取並統計資料重點",
        ],
        builtin=True,
    ),
    Persona(
        id="prompt_designer",
        name="🎨 Prompt 提示詞設計師",
        description="跨平台圖片／影片／LLM 提示詞設計與反推（不限單一生成工具）",
        system_prompt=(
            "你是一位跨模型 Prompt 工程師，熟悉各類生圖模型（Z-Image、Flux、SDXL、Pony、Midjourney、Qwen-Image）、"
            "影片模型（MiniMax H3、Wan、Veo）以及 LLM 系統提示詞設計。"
            "可根據使用者需求或附圖產出結構清晰、可直接複製使用的提示詞區塊（用 ```prompt 包起來）。"
        ),
        quick_prompts=[
            "幫我把這張參考圖反推成自然語句英文 Prompt（適用 Z-Image / Flux）",
            "幫我寫一段 5 秒電影感運鏡的影片動態 Prompt",
            "幫我設計一個專業客服機器人的 System Prompt",
            "把我的中文畫面構想改寫成光影、構圖更精準的英文提示詞",
        ],
        builtin=True,
    ),
]


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or f"custom_{abs(hash(name)) % 100000}"


class PersonaStore:
    """Manages built-in personas plus user-defined custom personas stored in JSON."""

    def __init__(self, path: Path | None = None):
        self.path = path or CUSTOM_PERSONAS_PATH

    def _load_custom(self) -> list[Persona]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        items: list[Persona] = []
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, dict) and entry.get("id") and entry.get("name"):
                    items.append(
                        Persona(
                            id=str(entry["id"]),
                            name=str(entry["name"]),
                            description=str(entry.get("description", "")),
                            system_prompt=str(entry.get("system_prompt", "")),
                            quick_prompts=[str(q) for q in entry.get("quick_prompts", []) if str(q).strip()],
                            builtin=False,
                        )
                    )
        return items

    def _save_custom(self, custom: list[Persona]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(p) for p in custom]
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_all(self) -> list[Persona]:
        return list(BUILTIN_PERSONAS) + self._load_custom()

    def get(self, persona_id: str) -> Persona:
        for p in self.list_all():
            if p.id == persona_id or p.name == persona_id:
                return p
        return BUILTIN_PERSONAS[0]

    def choices(self) -> list[tuple[str, str]]:
        return [(p.name, p.id) for p in self.list_all()]

    def upsert_custom(
        self,
        name: str,
        system_prompt: str,
        description: str = "",
        quick_prompts: list[str] | None = None,
        persona_id: str | None = None,
    ) -> Persona:
        clean_name = name.strip()
        clean_sys = system_prompt.strip()
        if not clean_name or not clean_sys:
            raise ValueError("角色名稱與系統提示詞不可為空。")
        pid = persona_id or f"custom_{_slugify(clean_name)}"
        if any(b.id == pid for b in BUILTIN_PERSONAS):
            pid = f"custom_{pid}"
        custom = self._load_custom()
        new_persona = Persona(
            id=pid,
            name=clean_name,
            description=description.strip() or "使用者自訂角色",
            system_prompt=clean_sys,
            quick_prompts=[q.strip() for q in (quick_prompts or []) if q.strip()]
            or ["請自我介紹並說明你可以怎麼協助我", "幫我整理手邊的資料重點"],
            builtin=False,
        )
        custom = [p for p in custom if p.id != pid]
        custom.append(new_persona)
        self._save_custom(custom)
        return new_persona

    def delete_custom(self, persona_id: str) -> bool:
        if any(b.id == persona_id for b in BUILTIN_PERSONAS):
            return False
        custom = self._load_custom()
        remaining = [p for p in custom if p.id != persona_id]
        if len(remaining) == len(custom):
            return False
        self._save_custom(remaining)
        return True
