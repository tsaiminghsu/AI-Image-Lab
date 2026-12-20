"""What the Qwen agent can do. A tool that is not in ALL_TOOLS does not exist for the model.

The tools check their arguments and keep the rules; the work itself is the host's, a small object gui.py hands in (see
the methods used below), so this file has no gradio and the tests use a fake. Five kinds:

    look      status, last_error, pick_model, inspect_picture, score_framing, measure_picture: no side effects
    finish    enhance_picture: OpenCV pixel filters on the CPU (opencv_enhance), a new file, no picture spent
    page      set_settings, set_prompt: chat_settings' whitelist and ranges; the GUI can undo them
    pictures  best_picture, generate_picture, run_auto_tune, fix_bad_parts: spend the picture budget on the local card, through the
              GUI's routing and thermal gate, with the page's seed, character, content tier and negatives
    services  start_comfyui, free_comfyui_memory, restart_comfyui, wait_cool
    code      code_search, code_read, code_edit, code_test, code_propose: agent_code's sandbox, shown only for a fault

Nothing here reaches a cloud service, Colab or H3 (they cost money or compute units and always need the person), a shell,
or a delete. tests/test_agent_tools.py pins ALL_TOOLS.

Every picture the agent makes is looked at with the folder batch's check (image_batch.describe_with_qwen) before anything
else happens to it. A picture the check refuses stops the task, and so does a check that cannot run: the rule fails closed.
It is called with allow_photoreal because these are pictures this tool just made, not uploads; nudity and anyone who may be
under 18 are refused either way. Like every check of this kind it is not a guarantee.
"""

import json
import re
from dataclasses import dataclass
from typing import Callable

import chat_settings
import chat_tune
import error_log
import generate_character as gc
import image_batch
import model_picker
import opencv_enhance
import prompt_tune
import qwen4_bridge
import qwen_agent as qa

MAX_ARG_CHARS = 400
PROMPT_ARG_CHARS = 1200  # a picture prompt the model writes in English runs past 400; the content check still reads all of it
MAX_CODE_ARG_CHARS = 1500
MAX_FIX_VARIANTS = 2
MAX_ERRORS_SHOWN = 3

ALL_TOOLS = (
    "status", "last_error", "pick_model", "inspect_picture", "score_framing",
    "set_settings", "set_prompt",
    "best_picture", "generate_picture", "run_auto_tune", "fix_bad_parts", "swap_face",
    "local_first_frame", "local_image_to_video", "local_wan_video",
    "measure_picture", "enhance_picture",
    "start_comfyui", "free_comfyui_memory", "restart_comfyui", "wait_cool",
    "code_search", "code_read", "code_edit", "code_test", "code_propose",
)  # fmt: skip
CODE_TOOLS = tuple(name for name in ALL_TOOLS if name.startswith("code_"))
LOCAL_STILL_SIZES = ("720x1280", "704x1248", "576x1024", "480x864", "384x672", "256x256", "256x448", "448x256")
LOCAL_STILL_MODELS = ("z_image", "pony_zimage", "qwen_image_2_1")
LOCAL_WAN_SIZES = ("704x1248", "576x1024", "480x864", "384x672", "864x480", "640x640", "256x448", "448x256", "256x256")
LABELS = {
    "status": "看狀態", "last_error": "查錯誤紀錄", "pick_model": "判斷適合的模型", "inspect_picture": "看圖", "score_framing": "評分構圖",
    "set_settings": "調設定", "set_prompt": "改 Prompt 欄", "best_picture": "挑模型並生圖到達標", "generate_picture": "生圖", "run_auto_tune": "跑自動調整",
    "fix_bad_parts": "修手腳", "swap_face": "換臉", "local_first_frame": "生成本機首幀圖", "local_image_to_video": "本機圖生影片", "local_wan_video": "本機 Wan 2.2 圖生影片",
    "measure_picture": "量測畫面", "enhance_picture": "OpenCV 後製", "start_comfyui": "啟動 ComfyUI", "free_comfyui_memory": "釋放 ComfyUI 記憶體",
    "restart_comfyui": "重啟 ComfyUI", "wait_cool": "等顯示卡降溫", "code_search": "搜尋程式", "code_read": "讀程式",
    "code_edit": "改沙箱裡的程式", "code_test": "跑測試", "code_propose": "跑完整測試並產生修補",
}  # fmt: skip
# The words that make a task about a fault in the program. Only then are the code tools shown at all: they cost tokens and
# a picture task has no use for them. A tool that crashes or a traceback in last_error opens them too.
TRACE_FILE = re.compile(r"training[/\\][A-Za-z0-9_]+\.py")
WANTS_CODE = re.compile(
    r"程式|程式碼|原始碼|源碼|code\s*review|審查|檢查程式|重構|refactor|測試|pytest|ruff|函式|類別|模組|"
    r"bug|debug|除錯|報錯|當掉|閃退|壞掉|exception|traceback|修最近的錯誤",
    re.I,
)
# "Which model suits this? Do not draw yet" was answered with a picture, so this is a rule of the tool list, not a request.
NO_PICTURES = re.compile(
    r"(?:不要|不用|不必|別|先別|無須|別幫我|不要幫我|don'?t|do not)\s*(?:先|再)?(?:畫|生成|生圖|出圖|產圖|重畫|重繪|draw|generate|make|render)",
    re.I,
)
# A question about models is not a request for a picture, whatever the model makes of it: Q4 answered "一杯拿鐵的產品照用什麼模型
# 比較好？" with a picture in 5 of 6 runs (Q6 and Q8 in none), spending the card and the budget on a question.
ASKS_MODEL = re.compile(r"(?:什麼|甚麼|哪個|哪一個|哪種)\s*模型|which model", re.I)
# Compound nouns and text-generation phrases that contain 畫 / 生成 / 產生 / 重畫 but are NOT requests to draw a picture
# (e.g. "請看這張圖，說明它的畫面。", "把重畫強度調成 0.3", "幫我生成一組英文提示詞").
_NON_DRAW_WORDS = re.compile(
    r"重畫(?:強度|步數|參數|步驟|\s*cfg|\s*steps)|"
    r"(?:生成|產生|製作)(?:一個|一組|一段|一份|幾個)?[^，。！？?\n]{0,16}(?:提示詞|prompt|文案|描述|文字|腳本|故事|程式碼|code|說明|報告)|"
    r"畫(?:面|質|風|布|框|像|作|家|廊|展|冊|報|錯|得|裡|中|外|邊|板)|"
    r"(?:插|油|水彩|漫|動|壁|版|國|原|線|素描|名|圖|字|書|肖像|風景|靜物|抽象|粉彩|炭筆|色鉛筆|電影)畫",
    re.I,
)
DRAW_ORDER = re.compile(
    r"幫我畫|請畫|再畫|重畫|重新畫|畫出來|畫出(?!什麼|甚麼|來的是)|畫給我看|畫成|"
    r"畫(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)|畫個|畫張|"
    r"生圖|生(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)\s*張|"
    r"出圖|出(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)\s*張|產圖|"
    r"做(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)?\s*張|來(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)?\s*張|"
    r"(?:幫我|請|開始|重新|再)生成|生成(?:一|兩|二|三|四|五|六|七|八|九|十|\d+|幾|多)?\s*(?:張|幅)|生成(?:圖片|照片|人像|影像)|"
    r"產生(?:一|兩|二|三|四|五|六|七|八|九|十|\d+|幾|多)?\s*(?:張|幅)|產生(?:圖片|照片|人像|影像)|"
    r"(?:跑|開始|執行|幫我|用)自動調整|自動調整(?:全身|半身|特寫|構圖)|"
    r"修手腳|修手指|修手|修腳|幫我修(?:這張圖的)?(?:手|腳|手指|手臂|腿)|"
    r"(?:幫我)?局部重繪這張|幫我重繪|重繪(?:手|腳|手指|手臂|腿|這張)|"
    r"首幀|首圖|轉(?:成)?影片|圖片?轉影片|圖生影片|生成影片|做影片|讓(?:這張|圖片|她|他)動起來|wan\s*2\.?2|"
    r"(?<![A-Za-z])(?:draw|generate|render|repaint|inpaint|auto[- ]?tune)(?![A-Za-z])|"
    r"(?<![A-Za-z])make (?:me )?(?:a|an|the|\d+) (?:picture|image|photo|portrait)(?![A-Za-z])",
    re.I,
)
# Strong imperative phrases that still ask to draw even when another clause in the same message asks a question
# (e.g. "幫我畫一杯拿鐵，用什麼模型比較好你決定" or "先判斷哪個模型好，再畫一張").
_IMPERATIVE_DRAW = re.compile(
    r"幫我畫|請畫|再畫|重畫|重新畫|畫給我看|幫我生圖|開始生圖|幫我生成|請生成|開始生成|重新生成|再生成|"
    r"跑自動調整|開始自動調整|幫我自動調整|修手腳|修手指|幫我修(?:這張圖的)?(?:手|腳|手指|手臂|腿)|幫我重繪|"
    r"(?:可以|能不能|能否|可不可以|請|幫我)\s*(?:幫我|替我)?(?:畫|生圖|出圖|生成|做一張|來一張)|"
    r"(?:都可以|隨便|你決定)[，,\s]*(?:畫|生|出|做|來)|"
    r"(?<![A-Za-z])(?:please |could you |can you )?(?:draw|generate|render|repaint|inpaint) (?:a|an|me|the|this|\d+)(?![A-Za-z])",
    re.I,
)
_INFO_QUESTION = re.compile(
    r"怎麼|如何|為什麼|為何|多久|是什麼|甚麼|什麼|哪個|哪一個|哪種|哪裡|差別|比較|推薦|解釋|說明|介紹|分析|"
    r"(?<![A-Za-z])(?:how|why|what|which|explain|describe)(?![A-Za-z])",
    re.I,
)
WANTS_SEVERAL = re.compile(r"[兩二三四五六七八九十0-9]+\s*張|各一張|分別|several|\b(?:two|three|four)\s+pictures", re.I)


def wants_code(task):
    return bool(WANTS_CODE.search(task or ""))


def wants_drawing(task):
    """True when a non-empty task actually asks to draw, generate, repaint, or auto-tune a picture."""
    text = (task or "").strip()
    if not text:
        return True  # empty task (e.g. Toolbox() without a task in tests) keeps all tools visible
    if NO_PICTURES.search(text):
        return False
    cleaned = _NON_DRAW_WORDS.sub(" ", text)
    if ASKS_MODEL.search(cleaned) and not _IMPERATIVE_DRAW.search(cleaned):
        return False
    if not DRAW_ORDER.search(cleaned):
        return False
    if _INFO_QUESTION.search(cleaned) and not _IMPERATIVE_DRAW.search(cleaned):
        return False
    return True


def no_pictures(task):
    """True when the task must not draw: the person said not to, asked a question, or did not ask to make/repaint a picture."""
    return not wants_drawing(task)


def label(name):
    return LABELS.get(name, name)


def _given(args):
    """The arguments that were really given: the model writes "start": null for one it leaves out."""
    return {k: v for k, v in args.items() if v is not None}


@dataclass(frozen=True)
class Tool:
    name: str
    doc: str
    run: Callable
    params: tuple = ()  # (name, type, required)
    price: Callable = None  # args -> pictures it may make
    changes_state: bool = False  # after it, an action tried earlier is worth trying again
    code: bool = False
    ends_task: object = False  # True or a function that says so: the task is over once it succeeded, its text is the final answer
    needs_picture: bool = False  # requires self.pictures (attached or generated); hidden when no picture exists and drawing is off

    def signature(self):
        names = ", ".join(n if required else f"{n}?" for n, _, required in self.params)
        return f"{self.name}({names})"

    def check(self, args):
        args = _given(args)
        known = {n: (kind, required) for n, kind, required in self.params}
        for key in args:
            if key not in known:
                raise gc.UsageError(f"{self.name} has no argument {key!r}. Arguments: {', '.join(known) or 'none'}.")
        for key, (kind, required) in known.items():
            limit = MAX_CODE_ARG_CHARS if self.code else PROMPT_ARG_CHARS if key == "prompt" else MAX_ARG_CHARS
            if key not in args:
                if required:
                    raise gc.UsageError(f"{self.name} needs {key!r}.")
                continue
            value = args[key]
            if isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else kind):  # the model writes 1, not 1.0
                raise gc.UsageError(f"{self.name}: {key!r} must be {kind.__name__}.")
            if isinstance(value, str) and len(value) > limit:
                raise gc.UsageError(f"{self.name}: {key!r} is {len(value)} characters, longer than {limit}. Shorten it.")

    def ends(self):
        return self.ends_task() if callable(self.ends_task) else self.ends_task

    def cost(self, args):
        self.check(args)
        return self.price(args) if self.price else 0

    def call(self, args):
        return self.run(_given(args))



def swap_declared(paths, uploads, ticked):
    """Whether face_swap.swap may treat the pictures as declared. The tool's own pictures need no declaration; a picture the
    person attached counts as declared only when the person ticked the chat box's declaration; anything else that is not the
    tool's own (an upload from elsewhere) never does. The model cannot tick it: it is the page's value as the person sent it."""
    import face_swap

    return all(face_swap.is_trusted(p) or (bool(ticked) and p in uploads) for p in paths)


def source_name(path):
    import os

    return os.path.basename(str(path))


class Toolbox:
    """The tools of one task and what the task has made so far. host: see gui._AgentHost. code: a function that returns
    the task's agent_code.Sandbox (made the first time it is needed), or None when the person switched code changes off."""

    def __init__(self, host, budget, *, code=None, code_open=False, errors=error_log.recent, task="", code_mode=False):
        self.host, self.budget, self.code, self.errors, self.task = host, budget, code, errors, task
        self.code_mode = code_mode  # True, or a function asked before every step (the GUI: no picture job on the card)
        self.code_open = bool(code_open and code)
        self.pictures = []  # {"path", "prompt", "scene"} of every picture that passed the check
        self.proposal = None  # what code_propose returned
        self.edited = False
        self._tools = {t.name: t for t in self._build()}

    def _build(self):
        s, i = str, int
        return [
            Tool("status", "ComfyUI, the graphics cards, the running jobs, Ollama, the current prompt and settings.", lambda a: self.host.status()),
            Tool("last_error", "The latest errors of the program, with their tracebacks.", self._last_error, (("count", i, False),)),
            Tool("pick_model", "Only when the user asks which model suits a picture: says which and why, without drawing. Never needed before best_picture. goal: the picture in the user's words.", self._pick, (("goal", s, True),), ends_task=lambda: no_pictures(self.task)),
            Tool("inspect_picture", "Check a picture in this task (attached or generated) for wrongly drawn body parts. You can already see any attached image directly. picture: its number, default the latest.", self._inspect, (("picture", i, False),), needs_picture=True),
            Tool("score_framing", f"Score the framing of a picture 0-1. framing: {' / '.join(prompt_tune.FRAMINGS)}.", self._score, (("framing", s, True), ("picture", i, False)), needs_picture=True),
            Tool("set_settings", "Change generator settings. changes is an object, keys: " + ", ".join(f"{k} ({chat_settings.SETTINGS[k][0]})" for k in chat_settings.ORDER) + f". denoise: {chat_settings.DENOISE_DIRECTION}.", self._set_settings, (("changes", dict, True),), changes_state=True),
            Tool("set_prompt", "Put a picture prompt (Chinese, one to three sentences) into the page's prompt box.", self._set_prompt, (("prompt", s, True),), changes_state=True),
            Tool("best_picture", "The way to make a NEW still picture from text (NOT for animating an uploaded image into a video — use local_image_to_video for that). Only takes goal and optional pictures (NO framing argument). goal: the picture in the user's words, with any model they named. pictures: only when the task asks for several different pictures, how many this one may spend.", self._best, (("goal", s, True), ("pictures", i, False)), price=lambda a: 1, changes_state=True, ends_task=lambda: not WANTS_SEVERAL.search(self.task)),
            Tool("generate_picture", "Make one picture with the page's own settings and model, no checks (costs 1 picture, takes minutes). Only when the user wants exactly those settings. Without prompt it uses the page's prompt.", self._generate, (("prompt", s, False),), price=lambda a: 1, changes_state=True),
            Tool("run_auto_tune", "Several rounds of test pictures that improve the prompt towards a framing. Costs rounds x per_round.", self._auto_tune, (("goal", s, True), ("framing", s, True), ("rounds", i, False), ("per_round", i, False)), price=lambda a: a.get("rounds", 3) * a.get("per_round", 2), changes_state=True),
            Tool("fix_bad_parts", f"Repaint wrongly drawn hands, arms, legs of a picture you made. variants 1-{MAX_FIX_VARIANTS}. Costs about variants x parts.", self._fix_parts, (("picture", i, False), ("variants", i, False)), price=lambda a: a.get("variants", 1), changes_state=True),
            Tool("swap_face", "Put a face on a picture you made (runs on the CPU, costs no picture). picture: the one to change, default the latest. source: the number of another picture whose face to use; without it the face of the character anchor chosen on the page. Only the tool's own pictures or ones the user declared are allowed, never real people.", self._swap_face, (("picture", i, False), ("source", i, False)), changes_state=True, needs_picture=True),
            Tool("local_first_frame", "Generate a local first-frame still image intended as the starting image for a video (safe adult prompt, no cloud cost). prompt: English (or Chinese, auto-translated). size: one of " + ", ".join(LOCAL_STILL_SIZES) + " (default 384x672, light full-body; 704x1248 = Wan 2.2 default; 256x256/256x448/448x256 are minimum runnable video sizes). people: 1, 2, or 3. model: one of " + ", ".join(LOCAL_STILL_MODELS) + " (default z_image; pony_zimage = two-stage Pony composition + Z-Image realism).", self._local_first_frame, (("prompt", s, True), ("size", s, False), ("people", i, False), ("model", s, False)), price=lambda a: 1, changes_state=True),
            Tool("local_image_to_video", "USE THIS (not best_picture) whenever the user wants to animate an uploaded/attached picture into a 5-second video WITH AUDIO (MiniMax H3, no cloud cost, ~5 min). For silent Wan 2.2 videos use local_wan_video instead. description: English motion/camera description (optional Chinese spoken line inside <d>[Chinese] ...</d>, max ~14 chars). soundscape: English ambient audio description. picture: picture number in this task, default the latest.", self._local_video, (("description", s, True), ("soundscape", s, False), ("picture", i, False)), price=lambda a: 1, changes_state=True, needs_picture=True),
            Tool("local_wan_video", "USE THIS (not best_picture) to animate a picture from this task into a SILENT local video with Wan 2.2 5B (Apache 2.0, zero page-file pressure, ~4 min at 480x864, ~10 min at 704x1248). description: English motion/camera description. size: one of " + ", ".join(LOCAL_WAN_SIZES) + " (default 704x1248). seconds: 2.0-8.0 (default 5.0). picture: picture number in this task, default the latest.", self._local_wan_video, (("description", s, True), ("size", s, False), ("seconds", float, False), ("picture", i, False)), price=lambda a: 1, changes_state=True, needs_picture=True),
            Tool("measure_picture", "OpenCV numbers of a picture you made (brightness, contrast, sharpness, saturation, warmth) and which finishing operations they suggest. No card, no cost. picture: its number, default the latest.", self._measure, (("picture", i, False),), needs_picture=True),
            Tool("enhance_picture", "OpenCV finishing on the CPU (no card, costs no picture, content unchanged, a new file; the original stays). ops: comma-separated, run in order, at most " + str(opencv_enhance.MAX_OPS) + ": " + "; ".join(f"{k} = {v}" for k, v in opencv_enhance.OPS.items()) + ". strength 0.1-1.0, default 0.5. Run measure_picture first and only apply what the numbers call for. picture: default the latest.", self._enhance, (("ops", s, True), ("strength", float, False), ("picture", i, False)), changes_state=True, needs_picture=True),
            Tool("start_comfyui", "Start ComfyUI if it is not running (a cold start can take minutes).", lambda a: self.host.start_comfyui(), changes_state=True),
            Tool("free_comfyui_memory", "Ask ComfyUI to release its cached models.", lambda a: self.host.free_memory(), changes_state=True),
            Tool("restart_comfyui", "Restart ComfyUI, only one this tool started and only when nothing is running.", lambda a: self.host.restart_comfyui(), changes_state=True),
            Tool("wait_cool", "Wait until the picture card has cooled down.", lambda a: self.host.wait_cool(), changes_state=True),
            Tool("code_search", "Search the program with a regular expression, e.g. def check_limits to find where a function is.", lambda a: self._sandbox().search(a["pattern"]), (("pattern", s, True),), code=True),
            Tool("code_read", "Read lines of a file in training/ or of its test file tests/test_<module>.py. Give name to jump straight to a function or class, or start for a line number.", lambda a: self._sandbox().read(a["path"], a.get("start", 1), a.get("name"), **self._window()), (("path", s, True), ("name", s, False), ("start", i, False)), code=True),
            Tool("code_edit", "Replace the exact text old, which must occur once, with new, in the sandbox copy.", self._edit, (("path", s, True), ("old", s, True), ("new", s, True)), changes_state=True, code=True),
            Tool("code_test", "Run the tests that cover a file you changed, in the sandbox. target: that file, the same path as in code_edit.", lambda a: self._sandbox().test(a["target"]), (("target", s, True),), code=True),
            Tool("code_propose", "When your fix is done: run every test and hand the patch to the user, who decides. This ends the task. reason: what was wrong, in Chinese.", self._propose, (("reason", s, True),), code=True, ends_task=True),
        ]  # fmt: skip

    def allows_drawing(self):
        """True when picture-generating tools are permitted for this task and budget."""
        return self.budget.left > 0 and not no_pictures(self.task)

    def visible(self):
        """The tools shown to the model: no code tools unless a fault opened them, no picture tools once the budget is gone
        (told "0 left", the model kept trying to free memory to get more) or when the task is not a drawing request, and no
        picture-inspection/editing tools when no picture exists in this task and drawing is off."""
        drawing = self.allows_drawing()
        has_pics = bool(self.pictures) or drawing
        return [
            t for t in self._tools.values()
            if (self.code_open or not t.code) and (drawing or not t.price) and (has_pics or not t.needs_picture)
        ]

    def get(self, name):
        return self._tools.get(name)

    def state(self):
        """A short look at the page for the system prompt."""
        now = json.dumps(self.host.settings(), ensure_ascii=False)
        lines = [f"The page now: prompt = {self.host.prompt()[:200]!r}, settings = {now}"]
        if self.pictures:
            shown = [
                f"#{n} (attached by user, already shown as an image)" if p.get("uploaded") else f"#{n} {p['scene'][:60]}"
                for n, p in list(enumerate(self.pictures, 1))[-3:]
            ]
            lines.append("Pictures in this task: " + "; ".join(shown))
        return "\n".join(lines)

    def context(self):
        """Code context once code tools are open and allowed right now, else normal context (expanded for Qwen4)."""
        allowed = self.code_mode() if callable(self.code_mode) else self.code_mode
        if self.code_open and allowed:
            return qa.QWEN4_CODE if qwen4_bridge.enabled() else qa.CODE
        return qa.QWEN4_NORMAL if qwen4_bridge.enabled() else qa.NORMAL

    def _window(self):
        context = self.context()
        return {"max_lines": context.read_lines, "max_chars": context.read_chars}

    def _sandbox(self):
        if self.code is None:
            raise gc.UsageError("Code changes are switched off.")
        return self.code()

    def _picture(self, args):
        if not self.pictures:
            raise gc.UsageError("You have not made a picture in this task yet.")
        number = args.get("picture", len(self.pictures))
        if not 1 <= number <= len(self.pictures):
            raise gc.UsageError(f"picture must be 1 to {len(self.pictures)}.")
        return self.pictures[number - 1]

    def _accept(self, path, prompt, *, draft=False, model=None, uploaded=False):
        """Look at a new picture. Returns its number; ToolStop when it is refused or cannot be checked. A draft is shown but not
        kept in the gallery. model: the checkpoint, when it is not the page's."""
        try:
            verdict = self.host.review(path)
        except qa.ToolStop:
            raise
        except Exception as exc:  # noqa: BLE001 - no check, no picture: whatever went wrong, the rule fails closed
            raise qa.ToolStop(f"這張圖沒辦法檢查（{exc}），任務停止，圖不會給 Qwen 看，也不會放進結果：{path}") from exc
        if verdict["unsuitable"]:
            label = image_batch.reason_label(verdict["reason"])
            hint = (" 如果是你自己生成的虛構成人角色圖，勾選聊天框下方的聲明再附一次。"
                    if uploaded and verdict["reason"] == "real_person" else "")
            raise qa.ToolStop(f"這張圖沒有通過檢查（{label}），任務停止，圖不會給 Qwen 看，也不會放進結果：{path}{hint}")
        if draft:
            self.host.show(path)
        else:
            self.host.accept(path, prompt, model)
        self.pictures.append({"path": path, "prompt": prompt, "scene": verdict["scene"], "uploaded": uploaded})
        return len(self.pictures)

    def add_picture(self, path):
        """A picture the person attached to the task: checked like a new one, then it can be inspected and repaired."""
        return self._accept(path, "（使用者附的圖）", uploaded=True)

    def _plan(self, goal):
        """(brief, routes best first) for a request."""
        only = model_picker.named_route(f"{self.task} {goal}")
        brief = self.host.qwen(model_picker.ask_brief, goal)
        facts = self.host.facts()
        return brief, model_picker.rank(brief, goal=goal, only=only, record=model_picker.load_record(), **facts)

    def _pick(self, args):
        goal = args["goal"].strip()
        qa.check_text(goal)
        brief, order = self._plan(goal)
        rows = "；".join(f"{row['route'].label} {row['score']:.2f}（{row['why']}）" for row in order)
        return f"這是 {model_picker.kind_of(brief)} 類的圖，建議順序：{rows}。畫完會檢查：{'、'.join(model_picker.items_of(brief))}。"

    def _best(self, args):
        goal = args["goal"].strip()
        if not goal:
            raise gc.UsageError("goal is empty.")
        qa.check_text(goal)
        brief, order = self._plan(goal)
        items = model_picker.items_of(brief)
        limit = args.get("pictures", self.budget.left) if WANTS_SEVERAL.search(self.task) else self.budget.left
        local = qa.Budget(min(limit, self.budget.left))
        self.host.note(f"判斷：{model_picker.kind_of(brief)} 類的圖，先用 {order[0]['route'].label}（{order[0]['why']}）")

        def write(history, attempt):
            return model_picker.next_prompts(goal, brief, history, attempt, lambda *a: self.host.qwen(model_picker.ask_prompts, *a), self.host.note)

        def spent(count):
            local.spend(count)
            self.budget.spend(count)

        def draw(route, pair, stem, draft, shift):
            path = self.host.draw(route, pair, brief, stem, draft, shift)
            spent(1)
            self._accept(path, goal, draft=draft, model=route.key)
            return path

        def judge(path, draft):
            checked = model_picker.wants_people(brief)
            body = list(model_picker.BODY_ITEMS) if checked and not draft else []
            seen, shown = self.host.qwen(model_picker.check_picture, path, items + body)
            face, identity = self.host.measure(path) if checked else (None, None)
            parts = [item for item, fine in zip(body, shown[len(items) :], strict=True) if not fine] if body else None
            return model_picker.verdict(brief, items, seen, shown[: len(items)], face=face, measured=checked, identity=identity, parts=parts)

        def repair(path):
            paths, repaints = self.host.fix_parts(path, 1, local.left)
            spent(repaints)
            for fixed in paths:
                self._accept(fixed, goal)
            return paths[0] if paths else None

        outcome = model_picker.run(goal, brief, order, write=write, draw=draw, judge=judge, repair=repair, budget=local,
                                   should_stop=self.host.stopped, note=self.host.note, keep=model_picker.remember)  # fmt: skip
        return model_picker.summary(outcome, local.used)

    def _last_error(self, args):
        count = min(max(args.get("count", MAX_ERRORS_SHOWN), 1), MAX_ERRORS_SHOWN)
        rows = self.errors(count)
        if not rows:
            return "No errors recorded."
        if any(r.get("trace") for r in rows) and self.code:
            self.code_open = True
        text = "\n\n".join(f"[{r['at']}] {r['where']}: {r['type']}: {r['message']}\n{r.get('trace') or ''}".strip() for r in rows)
        files = sorted(set(TRACE_FILE.findall(text)))
        if files and self.code_open:  # at the end: the context keeps the end of a long result
            text += f"\nThis points into the program ({', '.join(files)}): use code_read on it, settings will not fix it."
        return text

    def _inspect(self, args):
        picture = self._picture(args)
        _, fine = self.host.qwen(model_picker.check_picture, picture["path"], list(model_picker.BODY_ITEMS))
        parts = [] if all(fine) else self.host.bad_parts(picture["path"])  # bad_parts alone lists a hand whether it is wrong or not
        wrong = "; ".join(p["what"] for p in parts) if parts else "nothing drawn wrongly"
        return f"Shows: {picture['scene']}\nWrongly drawn: {wrong}"

    def _score(self, args):
        if args["framing"] not in prompt_tune.FRAMINGS:
            raise gc.UsageError(f"framing must be one of {', '.join(prompt_tune.FRAMINGS)}.")
        verdict = self.host.score(self._picture(args)["path"], args["framing"])
        return f"Score {verdict['score']:.2f}: {verdict['en']}"

    def _set_settings(self, args):
        changes, notes = chat_settings.validate(args["changes"])
        changed = chat_settings.diff(changes, self.host.settings())
        if not changed:
            raise gc.UsageError("Nothing changed. " + " ".join(notes))
        self.host.apply_settings({k: new for k, _, new in changed})
        return chat_settings.summary(changed, notes)

    def _set_prompt(self, args):
        prompt = args["prompt"].strip()
        qa.check_text(prompt)
        self.host.set_prompt(prompt)
        return f"Prompt box now holds: {prompt}"

    def _swap_face(self, args):
        target = self._picture(args)
        if args.get("source") is not None:
            source = self._picture({"picture": args["source"]})["path"]
        else:
            source = self.host.anchor_path()
            if not source:
                raise gc.UsageError("There is no face to use. Pass source (the number of another picture), or ask the user to choose a character and its anchor picture on the page.")
        if source == target["path"]:
            raise gc.UsageError("source and picture are the same picture.")
        result = self.host.swap_face(target["path"], source)
        number = self._accept(result["output"], "（換臉）")  # the swapped picture is looked at like every new one
        score = result.get("similarity")
        return f"Picture #{number} is done: the face of {source_name(source)} put on picture #{self.pictures.index(target) + 1}" + (f", similarity {score}." if score is not None else ".")

    def _measure(self, args):
        picture = self._picture(args)
        try:
            m = opencv_enhance.measure(picture["path"])
        except (ImportError, ValueError, OSError) as exc:
            raise gc.UsageError(f"OpenCV could not measure the picture: {exc}") from exc
        todo = opencv_enhance.advice(m)
        return (f"{m['width']}x{m['height']}, brightness {m['brightness']}, contrast {m['contrast']}, sharpness {m['sharpness']}, "
                f"saturation {m['saturation']}, warmth {m['warmth']}. Suggested: {', '.join(todo) if todo else 'nothing, it is fine as it is'}.")  # fmt: skip

    def _enhance(self, args):
        picture = self._picture(args)
        strength = args.get("strength", opencv_enhance.DEFAULT_STRENGTH)
        if not opencv_enhance.MIN_STRENGTH <= strength <= opencv_enhance.MAX_STRENGTH:
            raise gc.UsageError(f"strength must be {opencv_enhance.MIN_STRENGTH} to {opencv_enhance.MAX_STRENGTH}.")
        try:
            ops = opencv_enhance.parse_ops(args["ops"])
            path = opencv_enhance.apply(picture["path"], ops, strength)
        except (ImportError, ValueError, OSError) as exc:
            raise gc.UsageError(f"OpenCV: {exc}") from exc
        number = self._accept(path, picture["prompt"])  # looked at like every new picture, though a filter cannot add content
        return f"Picture #{number} is done: {', '.join(ops)} (strength {strength}) applied to picture #{self.pictures.index(picture) + 1}."

    def _generate(self, args):
        prompt = (args.get("prompt") or self.host.prompt()).strip()
        if not prompt:
            raise gc.UsageError("There is no prompt. Pass prompt or use set_prompt first.")
        qa.check_text(prompt)
        path = self.host.make_picture(prompt)
        self.budget.spend(1)
        return f"Picture #{self._accept(path, prompt)} is done. Check it with inspect_picture or score_framing if the task asks for that; if the task only wanted a picture, finish now."

    def _auto_tune(self, args):
        plan, notes = chat_tune.validate({"rounds": 3, "per_round": 2, **args})
        if plan is None:
            raise gc.UsageError(" ".join(notes))
        qa.check_text(plan["goal"])
        attempts = self.host.auto_tune(plan, self._accept, self.budget.spend)
        done = [a for a in attempts if a["score"] is not None]
        if not done:
            raise gc.UsageError("The auto-tune made no picture: " + "; ".join(str(a["error"]) for a in attempts)[:300])
        top = prompt_tune.best(done)
        return f"{len(attempts)} attempts. Best score {top['score']}: {top['feedback']}. Best Pony prompt: {top['pony']}"

    def _fix_parts(self, args):
        variants = args.get("variants", 1)
        if not 1 <= variants <= MAX_FIX_VARIANTS:
            raise gc.UsageError(f"variants must be 1 to {MAX_FIX_VARIANTS}.")
        picture = self._picture(args)
        paths, repaints = self.host.fix_parts(picture["path"], variants, self.budget.left)
        self.budget.spend(repaints)
        if not paths:
            return "Nothing was repainted: no wrongly drawn part was found."
        return "Repainted pictures: " + ", ".join(f"#{self._accept(p, picture['prompt'])}" for p in paths)

    def _local_first_frame(self, args):
        prompt = args["prompt"].strip()
        if not prompt:
            raise gc.UsageError("prompt is empty.")
        qa.check_text(prompt)
        size = (args.get("size") or "384x672").strip().lower()
        if size not in LOCAL_STILL_SIZES:
            raise gc.UsageError(f"size must be one of {', '.join(LOCAL_STILL_SIZES)}.")
        people = args.get("people", 1)
        if people not in (1, 2, 3):
            raise gc.UsageError("people must be 1, 2, or 3.")
        model = (args.get("model") or "z_image").strip().lower()
        if model not in LOCAL_STILL_MODELS:
            raise gc.UsageError(f"model must be one of {', '.join(LOCAL_STILL_MODELS)}.")
        meta = self.host.make_local_first_frame(prompt, size, people, model)
        self.budget.spend(1)
        number = self._accept(meta["output"], prompt)
        return (
            f"Picture #{number} ({meta['width']}x{meta['height']}) is saved at {meta['output']}. "
            "It can now be passed to local_image_to_video."
        )

    def _local_video(self, args):
        description = args["description"].strip()
        if not description:
            raise gc.UsageError("description is empty.")
        qa.check_text(description)
        soundscape = (args.get("soundscape") or "").strip()
        if soundscape:
            qa.check_text(soundscape)
        picture = self._picture(args)
        meta = self.host.make_local_video(picture["path"], description, soundscape)
        self.budget.spend(1)
        return (
            f"Local video saved at {meta['output']} "
            f"({meta['width']}x{meta['height']}, {meta['frames']} frames, {meta['seconds_taken']} s)."
        )

    def _local_wan_video(self, args):
        description = args["description"].strip()
        if not description:
            raise gc.UsageError("description is empty.")
        qa.check_text(description)
        size = (args.get("size") or "704x1248").strip().lower()
        if size not in LOCAL_WAN_SIZES:
            raise gc.UsageError(f"size must be one of {', '.join(LOCAL_WAN_SIZES)}.")
        seconds = float(args.get("seconds", 5.0))
        if not 2.0 <= seconds <= 8.0:
            raise gc.UsageError("seconds must be between 2.0 and 8.0.")
        picture = self._picture(args)
        meta = self.host.make_local_wan_video(picture["path"], description, size, seconds)
        self.budget.spend(1)
        return (
            f"Wan 2.2 silent video saved at {meta['output']} "
            f"({meta['width']}x{meta['height']}, {meta['frames']} frames, {meta['seconds_taken']} s)."
        )

    def _edit(self, args):
        text = self._sandbox().edit(args["path"], args["old"], args["new"])
        self.edited = True
        return text

    def patch_pending(self):
        """True when the sandbox holds an edit that has not become a patch yet (the loop will not end on that)."""
        return self.edited and self.proposal is None

    def _propose(self, args):
        self.proposal = self._sandbox().propose(args["reason"])
        reason = "" if qa.blocked_terms(args["reason"]) else f"原因：{args['reason']}"  # the arguments of a code tool skip the loop's check
        return f"修補已備好，還沒有寫回。{reason}"
