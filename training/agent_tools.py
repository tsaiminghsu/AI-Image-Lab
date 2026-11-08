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
    "measure_picture", "enhance_picture",
    "start_comfyui", "free_comfyui_memory", "restart_comfyui", "wait_cool",
    "code_search", "code_read", "code_edit", "code_test", "code_propose",
)  # fmt: skip
CODE_TOOLS = tuple(name for name in ALL_TOOLS if name.startswith("code_"))
LABELS = {
    "status": "看狀態", "last_error": "查錯誤紀錄", "pick_model": "判斷適合的模型", "inspect_picture": "看圖", "score_framing": "評分構圖",
    "set_settings": "調設定", "set_prompt": "改 Prompt 欄", "best_picture": "挑模型並生圖到達標", "generate_picture": "生圖", "run_auto_tune": "跑自動調整",
    "fix_bad_parts": "修手腳", "swap_face": "換臉", "measure_picture": "量測畫面", "enhance_picture": "OpenCV 後製", "start_comfyui": "啟動 ComfyUI", "free_comfyui_memory": "釋放 ComfyUI 記憶體",
    "restart_comfyui": "重啟 ComfyUI", "wait_cool": "等顯示卡降溫", "code_search": "搜尋程式", "code_read": "讀程式",
    "code_edit": "改沙箱裡的程式", "code_test": "跑測試", "code_propose": "跑完整測試並產生修補",
}  # fmt: skip
# The words that make a task about a fault in the program. Only then are the code tools shown at all: they cost tokens and
# a picture task has no use for them. A tool that crashes or a traceback in last_error opens them too.
TRACE_FILE = re.compile(r"training[/\\][A-Za-z0-9_]+\.py")
WANTS_CODE = re.compile(r"程式|bug|debug|除錯|報錯|當掉|閃退|壞掉|exception|traceback|修最近的錯誤", re.I)
# "Which model suits this? Do not draw yet" was answered with a picture, so this is a rule of the tool list, not a request.
NO_PICTURES = re.compile(r"(?:不要|不用|不必|別|先別|無須|don'?t|do not)\s*(?:先)?(?:畫|生成|生圖|出圖|draw|generate|make)", re.I)
# A question about models is not a request for a picture, whatever the model makes of it: Q4 answered "一杯拿鐵的產品照用什麼模型
# 比較好？" with a picture in 5 of 6 runs (Q6 and Q8 in none), spending the card and the budget on a question.
ASKS_MODEL = re.compile(r"(?:什麼|哪個|哪一個|哪種)\s*模型|which model", re.I)
DRAW_ORDER = re.compile(r"幫我畫|畫一|再畫|然後畫|生一張|生成一|出一張|做一張|\b(?:draw|generate)\b", re.I)
WANTS_SEVERAL = re.compile(r"[兩二三四五六七八九十0-9]+\s*張|各一張|分別|several|\b(?:two|three|four)\s+pictures", re.I)


def wants_code(task):
    return bool(WANTS_CODE.search(task or ""))


def no_pictures(task):
    """True when the task must not draw: the person said so, or only asked about models."""
    task = task or ""
    return bool(NO_PICTURES.search(task) or (ASKS_MODEL.search(task) and not DRAW_ORDER.search(task)))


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
            Tool("inspect_picture", "What a picture you made shows, and which body parts are drawn wrongly. picture: its number, default the latest.", self._inspect, (("picture", i, False),)),
            Tool("score_framing", f"Score the framing of a picture 0-1. framing: {' / '.join(prompt_tune.FRAMINGS)}.", self._score, (("framing", s, True), ("picture", i, False))),
            Tool("set_settings", "Change generator settings. changes is an object, keys: " + ", ".join(f"{k} ({chat_settings.SETTINGS[k][0]})" for k in chat_settings.ORDER) + f". denoise: {chat_settings.DENOISE_DIRECTION}.", self._set_settings, (("changes", dict, True),), changes_state=True),
            Tool("set_prompt", "Put a picture prompt (Chinese, one to three sentences) into the page's prompt box.", self._set_prompt, (("prompt", s, True),), changes_state=True),
            Tool("best_picture", "The way to make a picture: it picks the model, compares drafts if needed, checks each picture against the goal, corrects the prompt, repaints bad hands and stops when the picture passes. goal: the picture in the user's words, with the framing and any model they named. pictures: only when the task asks for several different pictures, how many this one may spend.", self._best, (("goal", s, True), ("pictures", i, False)), price=lambda a: 1, changes_state=True, ends_task=lambda: not WANTS_SEVERAL.search(self.task)),
            Tool("generate_picture", "Make one picture with the page's own settings and model, no checks (costs 1 picture, takes minutes). Only when the user wants exactly those settings. Without prompt it uses the page's prompt.", self._generate, (("prompt", s, False),), price=lambda a: 1, changes_state=True),
            Tool("run_auto_tune", "Several rounds of test pictures that improve the prompt towards a framing. Costs rounds x per_round.", self._auto_tune, (("goal", s, True), ("framing", s, True), ("rounds", i, False), ("per_round", i, False)), price=lambda a: a.get("rounds", 3) * a.get("per_round", 2), changes_state=True),
            Tool("fix_bad_parts", f"Repaint wrongly drawn hands, arms, legs of a picture you made. variants 1-{MAX_FIX_VARIANTS}. Costs about variants x parts.", self._fix_parts, (("picture", i, False), ("variants", i, False)), price=lambda a: a.get("variants", 1), changes_state=True),
            Tool("swap_face", "Put a face on a picture you made (runs on the CPU, costs no picture). picture: the one to change, default the latest. source: the number of another picture whose face to use; without it the face of the character anchor chosen on the page. Only the tool's own pictures or ones the user declared are allowed, never real people.", self._swap_face, (("picture", i, False), ("source", i, False)), changes_state=True),
            Tool("measure_picture", "OpenCV numbers of a picture you made (brightness, contrast, sharpness, saturation, warmth) and which finishing operations they suggest. No card, no cost. picture: its number, default the latest.", self._measure, (("picture", i, False),)),
            Tool("enhance_picture", "OpenCV finishing on the CPU (no card, costs no picture, content unchanged, a new file; the original stays). ops: comma-separated, run in order, at most " + str(opencv_enhance.MAX_OPS) + ": " + "; ".join(f"{k} = {v}" for k, v in opencv_enhance.OPS.items()) + ". strength 0.1-1.0, default 0.5. Run measure_picture first and only apply what the numbers call for. picture: default the latest.", self._enhance, (("ops", s, True), ("strength", float, False), ("picture", i, False)), changes_state=True),
            Tool("start_comfyui", "Start ComfyUI if it is not running (a cold start can take minutes).", lambda a: self.host.start_comfyui(), changes_state=True),
            Tool("free_comfyui_memory", "Ask ComfyUI to release its cached models.", lambda a: self.host.free_memory(), changes_state=True),
            Tool("restart_comfyui", "Restart ComfyUI, only one this tool started and only when nothing is running.", lambda a: self.host.restart_comfyui(), changes_state=True),
            Tool("wait_cool", "Wait until the picture card has cooled down.", lambda a: self.host.wait_cool(), changes_state=True),
            Tool("code_search", "Search the program with a regular expression, e.g. def check_limits to find where a function is.", lambda a: self._sandbox().search(a["pattern"]), (("pattern", s, True),), code=True),
            Tool("code_read", "Read about 60 lines of a file in training/ or of its test file tests/test_<module>.py. Give name to jump straight to a function or class, or start for a line number.", lambda a: self._sandbox().read(a["path"], a.get("start", 1), a.get("name"), **self._window()), (("path", s, True), ("name", s, False), ("start", i, False)), code=True),
            Tool("code_edit", "Replace the exact text old, which must occur once, with new, in the sandbox copy.", self._edit, (("path", s, True), ("old", s, True), ("new", s, True)), changes_state=True, code=True),
            Tool("code_test", "Run the tests that cover a file you changed, in the sandbox. target: that file, the same path as in code_edit.", lambda a: self._sandbox().test(a["target"]), (("target", s, True),), code=True),
            Tool("code_propose", "When your fix is done: run every test and hand the patch to the user, who decides. This ends the task. reason: what was wrong, in Chinese.", self._propose, (("reason", s, True),), code=True, ends_task=True),
        ]  # fmt: skip

    def visible(self):
        """The tools shown to the model: no code tools unless a fault opened them, no picture tools once the budget is gone
        (told "0 left", the model kept trying to free memory to get more) or when the task must not draw (no_pictures)."""
        drawing = self.budget.left > 0 and not no_pictures(self.task)
        return [t for t in self._tools.values() if (self.code_open or not t.code) and (drawing or not t.price)]

    def get(self, name):
        return self._tools.get(name)

    def state(self):
        """A short look at the page for the system prompt."""
        now = json.dumps(self.host.settings(), ensure_ascii=False)
        lines = [f"The page now: prompt = {self.host.prompt()[:200]!r}, settings = {now}"]
        if self.pictures:
            lines.append("Pictures you made: " + "; ".join(f"#{n} {p['scene'][:60]}" for n, p in list(enumerate(self.pictures, 1))[-3:]))
        return "\n".join(lines)

    def context(self):
        """qwen_agent.CODE once the code tools are open and code mode is allowed right now, else qwen_agent.NORMAL."""
        allowed = self.code_mode() if callable(self.code_mode) else self.code_mode
        return qa.CODE if self.code_open and allowed else qa.NORMAL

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

    def _accept(self, path, prompt, *, draft=False, model=None):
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
            raise qa.ToolStop(f"這張圖沒有通過檢查（{label}），任務停止，圖不會給 Qwen 看，也不會放進結果：{path}")
        if draft:
            self.host.show(path)
        else:
            self.host.accept(path, prompt, model)
        self.pictures.append({"path": path, "prompt": prompt, "scene": verdict["scene"]})
        return len(self.pictures)

    def add_picture(self, path):
        """A picture the person attached to the task: checked like a new one, then it can be inspected and repaired."""
        return self._accept(path, "（使用者附的圖）")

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
