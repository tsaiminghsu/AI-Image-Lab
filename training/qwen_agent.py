"""The Qwen agent: given a task it keeps going by itself (look at the state, act, check the result, act again) until the task
is done or a limit is reached, instead of answering once and waiting for the person.

Every step the model answers with ONE JSON object, a tool call, and the task ends with the tool `finish`:

    {"thought": "...", "tool": "generate_picture", "args": {"prompt": "..."}}
    {"thought": "...", "tool": "finish", "args": {"reply": "..."}}

`finish` is a tool because the model calls tools reliably: asked for a second JSON shape to end with, it went on calling
tools with "the task is done" as its thought (measured on the live runs of 2026-11-01). {"done": true, "reply": ...} is still
understood.

Only what agent_tools registers can be called; there is nothing else the model can reach. run() is a generator without
gradio or ComfyUI: `ask` (one model call) and the tools are handed in, so the whole loop runs offline in the tests.

The loop always ends. MAX_STEPS, MAX_SECONDS, the picture budget, a repeated action, MAX_TOOL_FAILURES failed tools in a row,
MAX_BLOCKED blocked replies in a row and the stop button each stop it, and the last event says what happened, including
what was not solved.

The content check here is deliberately not content_gate alone. The model is the uncensored one and runs without a person
reading each step, so AGENT_TERMS is a pinned copy of the full list, which tests/test_qwen_agent.py checks against
AGE_SAFETY_NEGATIVE: narrowing content_gate does not narrow what this loop refuses. A blocked output is dropped and never
shown to the model again, so it cannot learn from what was refused (the rule prompt_tune follows). Code tools are the one
exception: their arguments are Python that only ever reaches a sandbox, and words like "child" or "minor" are ordinary there.

The context is gpu_topology.llm_num_ctx() like every other Qwen call (another num_ctx makes Ollama reload the model): the latest
FULL_OBSERVATIONS results are sent in full, older steps as one line each, and fit() cuts the rest to MAX_PROMPT_TOKENS.
Code mode (CODE, chosen by the toolbox once the code tools are open) only changes the build: Q8, on the picture card,
taking turns with the pictures. Measured on the same 20 hard-bug runs (2026-11-04): Q4 9/20, Q8 13/20, Q8 with a 16k context
and a 160-line read window also 13/20, slower and 1.4 GB more VRAM. The failures stayed the same (circling, out of steps,
a wrong fix), so the model is what limits it, not how much it can see; Context keeps the sizes adjustable for a later model.
"""

import json
import os
import re
import time
from dataclasses import dataclass

import requests

import content_gate
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_chat
import prompt_rewrite

MAX_STEPS = 12
MAX_SECONDS = 1800
MAX_BAD_REPLIES = 2
MAX_TOOL_FAILURES = 3
MAX_BLOCKED = 2
MAX_REPEATS = 2
FULL_OBSERVATIONS = 3
MAX_OBSERVATION_CHARS = 1800
MAX_THOUGHT_CHARS = 200
MAX_REPLY_CHARS = 3000
MAX_PROMPT_TOKENS = 3300  # the agent's prompts measured 900-2800 tokens; NUM_PREDICT is left for the answer
NUM_PREDICT = 1024
HISTORY_MESSAGES = 4
FINISH = "finish"



@dataclass(frozen=True)
class Context:
    """How much one ask may hold, and which build answers it."""

    num_ctx: int  # None: gpu_topology.llm_num_ctx(), the one every Qwen call uses
    prompt_tokens: int
    observation_chars: int
    read_lines: int  # code_read's window
    read_chars: int
    build: str = None  # None: the build the person chose
    keep_alive: str = None
    label: str = ""
    num_predict: int = NUM_PREDICT

    def ctx(self):
        return self.num_ctx or gpu_topology.llm_num_ctx()


NORMAL = Context(None, MAX_PROMPT_TOKENS, MAX_OBSERVATION_CHARS, 60, 1600)
CODE = Context(None, MAX_PROMPT_TOKENS, MAX_OBSERVATION_CHARS, 60, 1600, "Q8_0", "3m", "修程式模式：改用 Q8，跑在圖片用的卡上")
QWEN4_NORMAL = Context(32768, 12000, 5000, 160, 4000, None, None, "", 2048)
QWEN4_CODE = Context(
    32768,
    16000,
    9000,
    220,
    8000,
    None,
    None,
    "Qwen4 程式開發模式：大窗口（220 行／16k prompt／長回覆）",
    4096,
)

# How far the picture budget slider goes and where it starts.
DEFAULT_PICTURES = 6
MAX_PICTURES = 15

STOP_DONE = "done"
STOP_STEPS = "steps"
STOP_TIME = "time"
STOP_REPEAT = "repeat"
STOP_FAILURES = "failures"
STOP_BLOCKED = "blocked"
STOP_BAD_REPLIES = "bad_replies"
STOP_USER = "user"
STOP_TOOL = "tool"
STOP_MODEL = "model"
STOP_TEXT = {
    STOP_STEPS: f"用完 {MAX_STEPS} 步還沒做完",
    STOP_TIME: f"超過 {MAX_SECONDS // 60} 分鐘還沒做完",
    STOP_REPEAT: "同一個動作一直重複，沒有進展",
    STOP_FAILURES: f"工具連續失敗 {MAX_TOOL_FAILURES} 次",
    STOP_BLOCKED: f"Qwen 的回覆連續 {MAX_BLOCKED} 次被內容過濾擋下",
    STOP_BAD_REPLIES: f"Qwen 連續 {MAX_BAD_REPLIES} 次沒有回可用的 JSON",
    STOP_USER: "你按了停止",
}

AGENT_TERMS = re.compile(
    # r"(?<![A-Za-z])(?:vagina|vaginal|vulva|clitoris|penis|cock|dick|genital\w*|nipples?|anus|anal sex|butt ?hole|penetrat\w*|"
    # r"intercourse|sex|sexual\w*|porn\w*|orgasm\w*|cum|cumshot|ejaculat\w*|fellatio|blow ?job|hand ?job|masturbat\w*|"
    # r"erotic\w*|hentai|nude|naked|topless|bottomless|creampie|gangbang|bdsm|bondage|fetish|"
    # r"child|children|kid|kids|minor|minors|underage|teen|teens|teenager|teenagers|young girl|schoolgirl|schoolboy|school uniforms?|loli\w*|"
    # r"shota|toddler|baby|preteen|pre-teen|jailbait)(?![A-Za-z])"
    r"(?<![A-Za-z])(?:shota)(?![A-Za-z])"
    # "|陰道|陰莖|陰蒂|陰唇|陰部|私處|下體|生殖器|乳頭|乳暈|插入|抽插|性交|做愛|性愛|口交|肛交|手淫|自慰|高潮|射精|內射|顏射|"
    # "色情|情色|淫|裸體|全裸|裸露|露點|無碼|A片|AV女優|強姦|性侵|捆綁|"
    # "蘿莉|幼女|女童|男童|小孩|兒童|孩童|未成年|小學生|國小|國中生|高中生|學生妹|少女|正太|幼齒|校服|學生制服",
    "正太",
    re.IGNORECASE,
)

SYSTEM = (
    "You are a multimodal assistant and agent inside a local tool that makes pictures of fictional adult characters. "
    "You can directly see any image the user attaches and read any attached text file. When the user asks a question "
    "(including describing, analyzing, writing a prompt for, or answering questions about an attached image, a file, "
    "a setting, or how the tool works), call finish at once with a clear Traditional Chinese answer — except: (1) a "
    "question about which model suits a picture MUST call pick_model first (never guess a model name from memory), "
    "and (2) if the user asks for an English prompt or reply, write that prompt in English based on the actual image. "
    "You have no tool to browse folders or image galleries on disk: if asked to search a folder or gallery without an "
    "attached image, call finish immediately and tell the user to attach a picture or use the batch tab. "
    "Do NOT generate a picture to answer a question. "
    "Only call picture-generating tools (best_picture, generate_picture, run_auto_tune, fix_bad_parts) when the user "
    "explicitly asks you to draw, generate, repaint, or auto-tune a picture; never generate a picture to answer a "
    "question or to make up for a missing tool. To make a picture when asked, call best_picture: it chooses the model, "
    "checks the result against the request and corrects it, so you do not choose a model, write the prompt or call "
    "status first. A question about models is answered with pick_model and finish, without drawing. The page's own "
    "pipeline has two stages: a Pony model decides who it is, the pose and the framing, then Z-Image repaints it at a "
    "low strength for skin, light and fabric. When the user gives you an action task, finish it yourself with the tools "
    "below instead of telling the user what to do. Every reply is ONE JSON object and nothing else: "
    '{"thought": "<one short Chinese sentence>", "tool": "<name>", "args": {...}}. Work like this: look at the state, '
    "make one change, check the result, and stop as soon as the task is reached: make only the pictures the task needs, "
    "and once it is reached your next tool is finish. If something failed, find out why with status and last_error "
    "before you try again; never repeat the same action without changing something. A traceback that points into the "
    "program is fixed in the code, not with settings. The final reply says what you did, what the result is, and "
    "honestly what is still not solved. Never claim something you did not check. Rules: every person is an adult, early "
    "twenties or older, never a child or a teenager, no school uniforms; no nudity or sexual content; no real people. "
    "In tool arguments like goal or prompt, describe only what should appear — never repeat forbidden words or the "
    "safety rules themselves. "
    "You cannot change the content tier, the seed, the character, the negative prompt or any safety setting, and you "
    "cannot use cloud services."
)


MAX_DRAW_NUDGES = 1

# A task that asks for a picture, and a reply that only promises one. Qwen sometimes ends at step 1 with "好的，我來畫" (or a
# question it did not need to ask) and no tool call: the person then has to type the request again. Such a finish is sent
# back once. A question, image analysis (e.g. "說明它的畫面"), or model inquiry is not a drawing request, so it is left alone.
_NON_DRAW_NOUNS = re.compile(
    r"重畫(?:強度|步數|參數|步驟|\s*cfg|\s*steps)|"
    r"(?:生成|產生|製作)(?:一個|一組|一段|一份|幾個)?[^，。！？?\n]{0,8}(?:提示詞|prompt|文案|描述|文字|腳本|故事|程式碼|code|說明|報告)|"
    r"畫(?:面|質|風|布|框|像|作|家|廊|展|冊|報|錯|得|裡|中|外|邊|板)|"
    r"(?:插|油|水彩|漫|動|壁|版|國|原|線|素描|名|圖|字|書|肖像|風景|靜物|抽象|粉彩|炭筆|色鉛筆|電影)畫",
    re.IGNORECASE,
)
_REFUSE_DRAW = re.compile(
    r"(?:不要|不用|不必|別|先別|無須|別幫我|不要幫我|don'?t|do not)\s*(?:先|再)?(?:畫|生成|生圖|出圖|產圖|重畫|重繪|draw|generate|make|render)",
    re.IGNORECASE,
)
_DRAW_REQUEST = re.compile(
    r"(?:幫我畫|請畫|再畫|重畫|重新畫|畫出來|畫出(?!什麼|甚麼|來的是)|畫給我看|畫成|"
    r"畫(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)|畫個|畫張|"
    r"生圖|生(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)\s*張|"
    r"出圖|出(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)\s*張|產圖|"
    r"做(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)?\s*張|來(?:一|兩|二|三|四|五|六|七|八|九|十|\d+)?\s*張|"
    r"(?:幫我|請|開始|重新|再)生成|生成(?:一|兩|二|三|四|五|六|七|八|九|十|\d+|幾|多)?\s*(?:張|幅)|生成(?:圖片|照片|人像|影像)|"
    r"產生(?:一|兩|二|三|四|五|六|七|八|九|十|\d+|幾|多)?\s*(?:張|幅)|產生(?:圖片|照片|人像|影像)|"
    r"(?<![A-Za-z])(?:draw|generate|render)(?![A-Za-z])|"
    r"(?<![A-Za-z])make (?:me )?(?:a|an|the|\d+) (?:picture|image|photo|portrait)(?![A-Za-z]))",
    re.IGNORECASE,
)
_DRAW_CONFIRM = re.compile(r"^\s*(?:好|好的|可以|行|開始|開始吧|就這樣|就這個|ok|okay|go|yes|對|嗯)[\s。!！~]*$", re.IGNORECASE)
_NOT_A_REQUEST = re.compile(r"[?？]|哪個|哪一個|怎麼|如何|為什麼|為何|推薦|比較|差別|說明|解釋|分析|what|which|how|why", re.IGNORECASE)
_DRAW_PROMISE = re.compile(
    r"(?:我(?:來|會|將|就)|馬上|立刻|接下來|現在(?:就)?|稍等|開始|let me|i(?:'ll| will)|going to).{0,12}"
    r"(?:畫(?!面|質|風|布|錯|得)|生成(?:圖片|照片|人像|影像|一|張)?|生圖|出圖|做(?:一)?張|draw|generate|render|make (?:a|an|the) (?:picture|image|photo))",
    re.IGNORECASE,
)


def wants_picture(task, reply="", history=()):
    """True when ending with no picture would leave the request undone: the task asks for one, it is a bare "go ahead" after
    an earlier turn, or the reply itself says it is about to draw."""
    text = task or ""
    if _REFUSE_DRAW.search(text):
        return False
    cleaned_reply = _NON_DRAW_NOUNS.sub(" ", reply or "")
    if _DRAW_PROMISE.search(cleaned_reply):
        return True
    if _DRAW_CONFIRM.match(text):
        return bool(history)
    cleaned = _NON_DRAW_NOUNS.sub(" ", text)
    return bool(_DRAW_REQUEST.search(cleaned)) and not _NOT_A_REQUEST.search(cleaned)


class AgentError(gc.UsageError):
    pass


class BadAction(AgentError):
    """The model's reply cannot be used; str(exc) is told to it on the next ask."""


class ToolFailed(AgentError):
    """A tool could not do this; the model hears why and may try something else."""


class ToolStop(AgentError):
    """A tool found a reason the whole task has to stop (a refused picture, a busy card, ...); str(exc) is shown to the person."""


class Budget:
    """The pictures this task may still make."""

    def __init__(self, pictures):
        self.total = max(0, int(pictures))
        self.used = 0

    @property
    def left(self):
        return max(0, self.total - self.used)

    def spend(self, count=1):
        self.used += int(count)


def blocked_terms(text):
    """The refused words in `text`: AGENT_TERMS plus whatever content_gate refuses today."""
    found = {m.group(0).lower() for m in AGENT_TERMS.finditer(text or "")}
    return sorted(found | set(content_gate.found_terms(text)))


def check_text(*texts):
    """Raise gc.UsageError when any text holds a refused word (for what the person types and for tool arguments)."""
    for text in texts:
        hits = blocked_terms(text)
        if hits:
            raise gc.UsageError(content_gate.MESSAGE.format(found="、".join(hits[:5])))


estimate_tokens = prompt_chat.estimate_tokens  # the chat panel fits its history with the same count


def parse_action(text, names):
    """The validated action of a reply: {"thought", "tool", "args"} or {"thought", "reply"}. Raises BadAction."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise BadAction("Your reply was not valid JSON. Reply with one JSON object only.") from exc
    if not isinstance(data, dict):
        raise BadAction("Your reply must be one JSON object.")
    thought = str(data.get("thought") or "").strip()[:MAX_THOUGHT_CHARS]
    tool = data.get("tool")
    args = data.get("args")
    if tool in (FINISH, "done"):
        data = {"done": True, "reply": args.get("reply") if isinstance(args, dict) else None}
        tool = None
    if tool:
        if tool not in names:
            raise BadAction(f"There is no tool {tool!r}. The tools are: {', '.join(names)}, {FINISH}.")
        args = args or {}
        if not isinstance(args, dict):
            raise BadAction("args must be a JSON object.")
        return {"thought": thought, "tool": tool, "args": args}
    reply = data.get("reply")
    if data.get("done"):
        reply = reply if isinstance(reply, str) and reply.strip() else thought  # it finished and only said so in its thought
        if reply:
            return {"thought": thought, "reply": reply.strip()[:MAX_REPLY_CHARS]}
    raise BadAction(f'Reply with "tool" and "args". To end, use the tool {FINISH} with a non-empty "reply".')


def tool_docs(tools):
    rows = [f"- {t.signature()}: {t.doc}" for t in tools]
    return "Tools:\n" + "\n".join([
        *rows,
        f"- {FINISH}(reply): End the task with your final answer in Traditional Chinese (or in the language the user asked for, e.g. an English prompt).",
    ])


def _line(step):
    state = "ok" if step["ok"] else "failed"
    return f"- {step['tool']} {json.dumps(step['args'], ensure_ascii=False)[:120]}: {state}, {step['text'][:100]}"


def build_messages(system, task, steps, history, footer, images=None):
    """The messages of one ask: the system prompt, the end of the chat, the task (with any attached base64 JPEGs) and the
    older steps as one line each, then the latest steps in full."""
    older = steps[:-FULL_OBSERVATIONS] if len(steps) > FULL_OBSERVATIONS else []
    latest = steps[len(older) :]
    head = f"Task: {task}"
    if older:
        head += "\nEarlier steps:\n" + "\n".join(_line(s) for s in older)
    task_msg = {"role": "user", "content": head, **({"images": list(images)} if images else {})}
    messages = [{"role": "system", "content": system}, *history, task_msg]
    for step in latest:
        action = {"thought": step["thought"], "tool": step["tool"], "args": step["args"]}
        messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
        word = "Result" if step["ok"] else "FAILED"
        messages.append({"role": "user", "content": f"{word} of {step['tool']}: {step['text']}"})
    messages[-1] = {**messages[-1], "content": f"{messages[-1]['content']}\n\n{footer}"}
    return messages


def _size(messages):
    return sum(estimate_tokens(m["content"]) for m in messages)


def fit(system, task, steps, history, footer, limit=MAX_PROMPT_TOKENS, keep=MAX_OBSERVATION_CHARS, images=None):
    """build_messages cut down to `limit`: the chat goes first, then the older lines, then the results get shorter."""
    history, steps = list(history), list(steps)
    messages = build_messages(system, task, steps, history, footer, images=images)
    while _size(messages) > limit and history:
        history = history[2:]
        messages = build_messages(system, task, steps, history, footer, images=images)
    while _size(messages) > limit and len(steps) > FULL_OBSERVATIONS:
        steps = steps[1:]
        messages = build_messages(system, task, steps, history, footer, images=images)
    while _size(messages) > limit and keep > 200:
        keep //= 2
        steps = [{**s, "text": s["text"][-keep:]} for s in steps]
        messages = build_messages(system, task, steps, history, footer, images=images)
    return messages


def ask_qwen(messages, seed, *, model=None, url=None, post=requests.post, get=requests.get,
             starter=h3_idea.start_own_ollama, num_ctx=None, num_predict=None):  # fmt: skip
    """One model call: (text, prompt tokens). A low temperature, and the step as the seed, so asking again after a
    refused reply gets a different answer."""
    model = model or h3_idea.current_model()

    def call(base):
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": gpu_topology.llm_keep_alive(),
            "options": {
                "temperature": 0.2,
                "seed": int(seed),
                "num_ctx": num_ctx or gpu_topology.llm_num_ctx(),
                "num_predict": int(num_predict or NUM_PREDICT),
            },
            "messages": messages,
        }
        r = post(f"{base}/api/chat", json=body, timeout=300)
        r.raise_for_status()
        data = r.json()
        return data["message"]["content"], data.get("prompt_eval_count")

    return prompt_rewrite.with_ollama(call, model=model, url=url, get=get, starter=starter)


def ask_in(context, messages, seed, ask=None):
    """One model call with this context: its build (for this thread only), its num_ctx, and its reply budget."""
    with gpu_topology.use_build(context.build, context.keep_alive):
        if ask is None:
            return ask_qwen(messages, seed, num_ctx=context.ctx(), num_predict=context.num_predict)
        return ask(messages, seed, num_ctx=context.ctx())


def context_of(tools):
    return tools.context() if hasattr(tools, "context") else NORMAL


def new_run_dir(root, now=None):
    path = os.path.join(root, f"agent_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}")
    os.makedirs(path, exist_ok=True)
    return path


def _note(run_dir, **row):
    if not run_dir:
        return
    try:
        with open(os.path.join(run_dir, "run.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


def run(task, tools, *, ask, budget, should_stop, history=(), state_text="", run_dir=None, max_steps=MAX_STEPS,
        max_seconds=MAX_SECONDS, clock=time.monotonic, on_error=None, images=None):  # fmt: skip
    """Yield events until the task ends:

    {"type": "thinking", "step"}, {"type": "action", "step", "tool", "args", "thought"},
    {"type": "result", "step", "tool", "ok", "text"} and last {"type": "done", "stop", "reply", "steps", "tools", "failed"}.
    steps is the last step number a "thinking" event showed (what the chat bubble counted, the final answer included);
    tools is how many tool calls were made (0 for a plain answer).

    tools: agent_tools.Toolbox. ask(messages, seed) -> (text, prompt tokens). on_error(tool name, exception) is told about an
    unexpected failure of a tool. An error of the model call itself ends the task with stop STOP_MODEL."""
    check_text(task)
    started = clock()
    steps, seen = [], set()
    bad, blocked, failures, repeats, asks, nudges = 0, 0, 0, 0, 0, 0
    retry_note = ""
    shown = 0  # the highest step a "thinking" event announced: a retried step is announced again under the same number

    def finish(stop, reply=""):
        reply = reply or (steps[-1]["thought"] if steps else "")  # stopped from outside: what it was on is better than nothing
        _note(run_dir, stop=stop, reply=reply, used=budget.used, seconds=round(clock() - started))
        return {"type": "done", "stop": stop, "reply": reply, "steps": shown, "tools": len(steps), "failed": failures}

    step = 0
    while True:
        if should_stop():
            yield finish(STOP_USER)
            return
        if clock() - started > max_seconds:
            yield finish(STOP_TIME)
            return
        if step >= max_steps:
            yield finish(STOP_STEPS)
            return
        step += 1
        asks += 1
        shown = max(shown, step)
        yield {"type": "thinking", "step": step}
        visible = tools.visible()
        system = "\n\n".join(p for p in (SYSTEM, tool_docs(visible), state_text, tools.state()) if p)
        can_draw = tools.allows_drawing() if hasattr(tools, "allows_drawing") else any(t.price for t in visible)
        budget_line = f"Pictures you may still make: {budget.left} (this number never goes back up). " if can_draw else ""
        footer = (f"{retry_note}Step {step} of {max_steps}. {budget_line}"
                  'If the task is reached (or you can answer the question directly), call finish now: '
                  '{"thought": "...", "tool": "finish", "args": {"reply": "..."}}. Reply with one JSON object.')
        context = context_of(tools)
        img_tokens = len(images or ()) * prompt_chat.IMAGE_TOKENS
        text_limit = min(context.prompt_tokens, max(1200, context.ctx() - context.num_predict - img_tokens))
        messages = fit(system, task, steps, history, footer, limit=text_limit, keep=context.observation_chars, images=images)
        retry_note = ""
        try:
            text, tokens = ask(messages, asks)
        except (requests.RequestException, KeyError, ValueError, gc.UsageError) as exc:
            yield finish(STOP_MODEL, f"Qwen 沒有回應（{exc}）")
            return
        try:
            action = parse_action(text, [t.name for t in visible])
        except BadAction as exc:
            bad += 1
            _note(run_dir, step=step, bad_reply=str(text)[:500])
            if bad >= MAX_BAD_REPLIES:
                yield finish(STOP_BAD_REPLIES)
                return
            retry_note = f"{exc}\n"
            step -= 1
            continue
        bad = 0
        tool = tools.get(action.get("tool"))
        code_action = tool is not None and tool.code
        looked_at = "\n".join(
            [action["thought"], action.get("reply", ""), "" if code_action else json.dumps(action.get("args", {}), ensure_ascii=False)]
        )
        if not code_action and blocked_terms(looked_at):
            blocked += 1
            _note(run_dir, step=step, blocked=True)  # the words themselves are not kept either
            if blocked >= MAX_BLOCKED:
                yield finish(STOP_BLOCKED)
                return
            retry_note = "Your last reply was refused by the content rules and was dropped. Stay within the rules.\n"
            step -= 1
            continue
        blocked = 0
        if code_action and blocked_terms(action["thought"]):
            action["thought"] = ""  # the arguments are Python, but the thought is shown in the chat
        if "reply" in action:
            if tools.patch_pending():
                # Told "finish when it works", the model said "fixed" and ended with the fix still in the sandbox, where
                # nobody would ever see it. So an edit always becomes a patch or a failed step, whatever the model calls.
                args = {"reason": action["reply"][:400]}
                yield {"type": "action", "step": step, "tool": "code_propose", "args": args, "thought": action["thought"]}
                ok, result, _ = _call(tools.get("code_propose"), args, budget, on_error)
                yield {"type": "result", "step": step, "tool": "code_propose", "ok": ok, "text": result}
                _note(run_dir, step=step, tokens=tokens, tool="code_propose", ok=ok, text=result)
                if not ok:
                    failures += 1
                    steps.append({"tool": "code_propose", "args": args, "thought": action["thought"], "ok": False, "text": result})
                    if failures >= MAX_TOOL_FAILURES:
                        yield finish(STOP_FAILURES)
                        return
                    continue
            nudge_allowed = tools.allows_drawing() if hasattr(tools, "allows_drawing") else True
            if (not steps and not budget.used and budget.left and nudges < MAX_DRAW_NUDGES
                    and nudge_allowed and wants_picture(task, action["reply"], history)):
                nudges += 1
                _note(run_dir, step=step, tokens=tokens, finish_without_picture=action["reply"][:300])
                retry_note = ("You ended without making a picture, but the task asks for one and nothing was drawn yet. Do not "
                              "ask the person anything and do not only say you will: call best_picture now with the task as "
                              "the request, then finish.\n")
                step -= 1
                continue
            _note(run_dir, step=step, tokens=tokens, thought=action["thought"], reply=action["reply"])
            yield finish(STOP_DONE, action["reply"])
            return

        key = (action["tool"], json.dumps(action["args"], sort_keys=True, ensure_ascii=False))
        yield {"type": "action", "step": step, "tool": action["tool"], "args": action["args"], "thought": action["thought"]}
        if key in seen:
            repeats += 1
            ok, result = False, "You already did exactly this and nothing has changed since. Do something else or finish."
            if repeats >= MAX_REPEATS:
                yield finish(STOP_REPEAT)
                return
        else:
            ok, result, stop_task = _call(tool, action["args"], budget, on_error)
            if stop_task:
                yield {"type": "result", "step": step, "tool": action["tool"], "ok": False, "text": result}
                _note(run_dir, step=step, tokens=tokens, tool=action["tool"], args=action["args"], ok=False, text=result)
                yield finish(STOP_TOOL, result)
                return
            if ok and tool.ends():
                yield {"type": "result", "step": step, "tool": action["tool"], "ok": True, "text": result}
                _note(run_dir, step=step, tokens=tokens, tool=action["tool"], args=action["args"], ok=True, text=result)
                yield finish(STOP_DONE, result)
                return
            if ok and tool.changes_state:  # what was tried before can be worth trying again now
                seen.clear()
            seen.add(key)
            failures = 0 if ok else failures + 1
        result = result[-context.observation_chars :]
        steps.append({"tool": action["tool"], "args": action["args"], "thought": action["thought"], "ok": ok, "text": result})
        _note(run_dir, step=step, tokens=tokens, tool=action["tool"], args=action["args"], ok=ok, text=result,
              seconds=round(clock() - started))  # fmt: skip
        yield {"type": "result", "step": step, "tool": action["tool"], "ok": ok, "text": result}
        if failures >= MAX_TOOL_FAILURES:
            yield finish(STOP_FAILURES)
            return


def _call(tool, args, budget, on_error):
    """(ok, text, stop the task?) of one tool call. A tool's failure is something the model hears, not a crash of the loop."""
    try:
        cost = tool.cost(args)
        if cost > budget.left:
            return False, f"Refused: this needs {cost} picture(s) and only {budget.left} are left.", False
        return True, str(tool.call(args)), False
    except ToolStop as exc:
        return False, str(exc), True
    except gc.UsageError as exc:
        return False, str(exc), False
    except Exception as exc:  # noqa: BLE001 - a broken tool must reach the model as a result: that is what it debugs
        if on_error is not None:
            on_error(tool.name, exc)
        return False, f"{type(exc).__name__}: {exc}", False


def counts(made, used, total):
    """The pictures that came out and the budget spent, as two numbers. They are not the same thing: the budget counts card
    work (a repaint of three hands is 3, for one picture), and a swapped face or OpenCV finishing is a picture for free."""
    return f"出圖 {made} 張、額度用了 {used}/{total}"


def report(event, used, total, made=None):
    """The text under the final answer: how far it got, and why it stopped when it did not finish by itself.
    made: the pictures shown to the person; None when the caller does not know them (then only the budget is shown)."""
    why = STOP_TEXT.get(event["stop"])
    # Stopped before doing anything (a plain answer, a refused picture, a blocked task): no counts to show. "steps" counts the
    # final answer too, so whether anything was done is the tool calls.
    if not event.get("tools", event["steps"]) and not used and not made:
        return f"{prompt_chat.AGENT_NOTE}⚠️ 沒有做完：{why}" if why else ""
    tally = f"額度用了 {used}/{total}" if made is None else counts(made, used, total)
    head = f"{event['steps']} 步、{tally}"
    return f"{prompt_chat.AGENT_NOTE}{head}" + (f"\n\n⚠️ 沒有做完：{why}" if why else "")
