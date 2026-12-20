"""Which installed picture or video model to recommend, ranked by what its licence allows first and quality second.

The order is the person's rule (2026-11-26): a model that may not be used commercially goes last, however good it is.
The quality notes are eye judgements on small samples (CHANGELOG 2026-11-26; the video ones come from earlier project
records) and the licence notes are a reading of model cards and licence summaries, not legal advice. Change a row when
either changes. No gradio and no model here.
"""

import os
import re
from dataclasses import dataclass

import chat_target

COMMERCIAL, CHECK_FIRST, NOT_COMMERCIAL = 0, 1, 2
TIER_LABELS = {COMMERCIAL: "✅ 可商用", CHECK_FIRST: "⚠️ 有條件／要先確認", NOT_COMMERCIAL: "⛔ 不能商用"}
IMAGE, VIDEO = "image", "video"


@dataclass(frozen=True)
class Model:
    key: str  # a chat_target key, except "svd" (it takes no prompt)
    label: str
    kind: str
    tier: int
    licence: str
    quality: str
    seconds: str
    fast: bool = False


# In recommendation order inside each kind: by tier, then by quality.
MODELS = (
    Model("zimage", "Z-Image Turbo", IMAGE, COMMERCIAL, "Apache-2.0",
          "場景 6/6、東亞臉 6/6、臉很自然；常比指定年齡顯老", "44–59 秒"),
    Model("sdxl", "SDXL Juggernaut XL v9", IMAGE, CHECK_FIRST,
          "CreativeML OpenRAIL-M；模型卡不准放在 API 服務後面，商用要向 RunDiffusion 確認",
          "場景 8/9、東亞臉 9/9；皮膚偏光滑", "12–26 秒", fast=True),
    Model("sd15", "SD 1.5 Realistic Vision", IMAGE, CHECK_FIRST, "OpenRAIL-M（有使用限制），原作者的商用說明未查到",
          "場景 3/3（只測 3 張）、1 張姿勢跑掉；解析度低", "4–8 秒", fast=True),
    Model("qwen_image", "Qwen-Image 2.1", IMAGE, NOT_COMMERCIAL, "Qwen Research License（非商用）",
          "場景 6/6、東亞臉 6/6、臉最自然", "123–139 秒"),
    Model("pony", "CyberRealistic Pony／Pony 系", IMAGE, NOT_COMMERCIAL,
          "Pony Diffusion V6 XL 授權禁止營利服務，衍生模型沿用", "場景 5/9、妝感重", "12–22 秒", fast=True),
    Model("h3", "MiniMax H3", VIDEO, CHECK_FIRST,
          "H3 Community License：不含美國、歐盟、英國、韓國；年營收 2,000 萬美元以下；介面要標示 MiniMax H3",
          "首幀轉 4–15 秒影片並帶聲音，專案用它做過宣傳片（本次未重測）", "Colab 或本機，數分鐘"),
    Model("animatediff", "AnimateDiff", VIDEO, CHECK_FIRST, "權重標 Apache-2.0，官方 GitHub 寫學術用途",
          "SD1.5 短動畫，512 px、約 2 秒（本次未實測）", "本機"),
    Model("svd", "SVD", VIDEO, NOT_COMMERCIAL, "原版為非商業授權（後來的社群授權是否涵蓋未確認）",
          "圖生短影片，沒有 prompt 欄（本次未實測）", "本機"),
)  # fmt: skip
FOOTNOTE = (
    "鎖臉（FaceID／InsightFace）、OpenPose 骨架、4x-UltraSharp 也限制商用：用到它們的成品不能因為底圖模型可商用就拿去營利。"
    "Wan 2.2（Apache-2.0，可商用）沒有安裝，所以沒列。授權是整理模型卡和授權摘要，不是法律意見，正式商用前請讀原文。"
)

_VIDEO_WORDS = re.compile(r"影片|視頻|短片|動畫|動起來|(?<![A-Za-z])(?:video|clip|animat\w*|motion)(?![A-Za-z])", re.I)
_COMMERCIAL_WORDS = re.compile(r"商用|商業|營利|廣告|客戶|(?<![A-Za-z])commercial(?![A-Za-z])", re.I)
_PRIVATE_WORDS = re.compile(r"非商用|非商業|(?:不|不用|不需要|沒有要)(?:商用|營利)|non[- ]commercial", re.I)
_FAST_WORDS = re.compile(r"快一點|快速|草稿|大量|趕時間|(?<![A-Za-z])(?:fast|quick|draft)(?![A-Za-z])", re.I)
_ASK = re.compile(r"自動推薦|推薦(?:最適合的)?模型(?:幫|並|，|,|$)|自動(?:挑|選)(?:模型)?")
SVD_FILE = ("checkpoints", "svd.safetensors")


def wants_recommendation(message):
    return bool(_ASK.search(message or ""))


def installed(models_dir=chat_target.MODELS_DIR):
    """The keys of the ranked models whose files are on this machine."""
    keys = set(chat_target.installed(models_dir))
    if os.path.isfile(os.path.join(models_dir, *SVD_FILE)):
        keys.add("svd")
    return keys


def ranked(kind, have=None):
    """The installed models of this kind, best first (licence, then quality)."""
    have = installed() if have is None else have
    return sorted((m for m in MODELS if m.kind == kind and m.key in have), key=lambda m: m.tier)


def commercial_wanted(texts):
    """True when the latest message that says anything about it asks for commercial use."""
    for text in reversed(list(texts)):
        if _PRIVATE_WORDS.search(text):
            return False
        if _COMMERCIAL_WORDS.search(text):
            return True
    return False


def recommend(message, history=(), have=None):
    """(Model, reason) for this request, or (None, why). Only models that write a prompt are recommended. history is the
    person's earlier messages: a wish for commercial use holds until it is taken back."""
    kind = VIDEO if _VIDEO_WORDS.search(message) else IMAGE
    options = [m for m in ranked(kind, have) if m.key in chat_target.TARGETS]
    what = "影片" if kind == VIDEO else "圖片"
    if not options:
        return None, f"本機沒有安裝可寫 prompt 的{what}模型"
    commercial = commercial_wanted([*history, message])
    if commercial:
        allowed = [m for m in options if m.tier != NOT_COMMERCIAL]
        if not allowed:
            return None, f"本機的{what}模型都不能商用"
        options = [m for m in allowed if m.tier == allowed[0].tier]
    pick, why = options[0], f"{what}排名第一"
    if _FAST_WORDS.search(message):
        quick = [m for m in options if m.fast]
        if quick:
            pick, why = quick[0], "你要快，選排名最前的快速模型"
    if commercial and pick.tier != COMMERCIAL:
        why += "；你提到商用，這個模型有條件，先確認授權"
    elif commercial:
        why += "，可商用"
    return pick, why


def note(pick, why):
    """The line shown under a reply."""
    return f"推薦模型：{pick.label}（{why}）。{TIER_LABELS[pick.tier]}：{pick.licence}"


def table(have=None):
    """Both rankings as Markdown."""
    parts = []
    for kind, title in ((IMAGE, "圖片模型"), (VIDEO, "影片模型")):
        parts += [f"**{title}**", "", "| 名次 | 模型 | 商用 | 實測／紀錄 | 時間 |", "|---|---|---|---|---|"]
        for n, m in enumerate(ranked(kind, have), 1):
            parts.append(f"| {n} | {m.label} | {TIER_LABELS[m.tier]}：{m.licence} | {m.quality} | {m.seconds} |")
        parts.append("")
    return "\n".join([*parts, FOOTNOTE])
