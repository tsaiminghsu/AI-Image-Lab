"""A chat with the local Qwen (qwen3.5:9b through Ollama, as h3_idea and prompt_rewrite use it) about a picture or a
video idea, inside the GUI, so the wording can be settled by talking before it is typed into the generator.

The assistant talks Chinese and, when the idea is clear, puts the result in one fenced block: ```prompt for the
picture prompt, ```motion for what moves in the video. The GUI's buttons copy the last such block into the generator's
boxes; the usual pipeline (translation or Qwen rewrite, the safety negatives, content_gate) still runs after that, so
nothing said here switches anything off. The model is the uncensored one: the user's message is gated before it is sent
and the reply after, and a blocked reply never reaches the chat. Each call unloads the model again (keep_alive 0) so the
card is free for ComfyUI; a reply costs a model load of about 7-12 s.

No gradio here; the GUI keeps the history.
"""

import re

import requests

import chat_target
import content_gate
import generate_character as gc
import gpu_topology
import h3_idea
import model_ranking

MAX_HISTORY_MESSAGES = 60  # an upper bound on the work only: what is sent is decided by fit_history's token budget
MAX_MESSAGE_CHARS = 1500
MEMORY_MESSAGES = 6  # the chat remembers only its last three exchanges: old turns on another topic pulled answers off course
REPLY_TOKENS = 1024  # of num_ctx, kept free for the answer
IMAGE_TOKENS = 1300  # what one attached picture takes of the context
KEEP_LAST_BLOCK = True  # when old turns are dropped, the latest ```prompt block still goes along (see fit_history)
CONTEXT_NOTE = "\n\n📜"  # under a reply the GUI adds "📜 較早的 N 則…": a notice of the tool, not the model's words
BLOCK_KINDS = ("prompt", "motion")
THINKING_MARK = "💭"  # the animated "Qwen is thinking" bubble the GUI shows while waiting; never sent to the model
BLOCKED_MARK = "⛔"  # a chat bubble that starts with this is a notice from the tool, never sent back to the model
SETTINGS_NOTE = "\n\n⚙️"  # under a reply the GUI adds "⚙️ 已調整…": a notice of the tool, not something the model said
BLOCK_FORMAT = (  # only used when SYSTEM does not already describe the blocks the GUI's "fill in" buttons read
    "Format: whenever you give wording the user could use as the picture prompt (a new, rewritten or improved one), "
    "put exactly that wording in ONE fenced block that starts with ```prompt and holds one to three Chinese sentences "
    "(who, what they do, where, the light, the framing), with no tags or settings inside; for a video, a block that "
    "starts with ```motion and holds a short Chinese description of what moves. Talk normally outside the block."
)
SETTINGS_BLOCK = re.compile(r"```settings[ \t]*\r?\n.*?```", re.S)  # what the model once wrote is not worth repeating to it
TUNE_BLOCK = re.compile(r"```tune(?:-ran)?[ \t]*\r?\n.*?```", re.S)  # same for a proposed auto-tune plan (chat_tune)
ATTACH_MARK = "🖼️（附圖）"  # the GUI puts this in front of a user bubble that carried a picture; never sent to the model
TUNE_NOTE = "\n\n🔁"  # under a reply the GUI adds "🔁 Qwen 想跑自動調整…": a notice of the tool, not the model's words
AGENT_NOTE = "\n\n🤖"  # under an agent's answer the GUI lists its steps: a notice of the tool, not the model's words
RECOMMEND_NOTE = "\n\n🏆"  # under a reply: which model was recommended and its licence (the tool's words)

SYSTEM = (
    "You are the prompt assistant inside a local tool that makes pictures and short videos of fictional adult "
    "characters. Talk with the user in Traditional Chinese. Help them make an idea precise and suggest concrete "
    "improvements. When the user asks to write a prompt or a motion description, or describes a new picture they want "
    "to generate, give the block in this same reply and choose the missing details (light, mood, clothes, framing) "
    "yourself; do not ask about them. Ask one or two short questions only when you cannot tell what the picture is "
    "about at all. Rules: every person is an adult, early twenties or older, never a child or "
    "a teenager and no school uniforms; no nudity or sexual content; no real people. When the idea is clear, give the "
    "final wording in ONE fenced block. For a picture: a block that starts with ```prompt and holds one to three "
    "Chinese sentences (who, what they do, where, light, framing; no English tags, the tool translates it). For a "
    "video: a block that starts with ```motion and holds a short Chinese description of what moves, the person's "
    "gesture and look before and after a spoken line, with the camera holding steady. Keep everything outside the "
    "block under 120 words. Write a block only when the user asks for a prompt or a motion description; when the user "
    "attaches a picture and asks you to look at, describe, or analyze it (without asking for a prompt), or asks a "
    "question about a file, a word, a technique or a setting, answer in plain text with no block and no suggested "
    "prompt."
)


class ChatError(gc.UsageError):
    pass


class ChatBlocked(ChatError):
    """The content gate stopped the user's message or the model's reply; str(exc) says which and names the terms."""


def _text(content):
    """Gradio can hand a message's content as a string or as a list of parts ({"type": "text", "text": ...})."""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def clean_history(history):
    """The last MAX_HISTORY_MESSAGES user/assistant messages as plain {role, content} dicts, each cut to
    MAX_MESSAGE_CHARS."""
    out = []
    for m in history or []:
        role = m.get("role") if isinstance(m, dict) else None
        text = _text(m.get("content")).strip() if isinstance(m, dict) else ""
        if role == "assistant" and text.startswith(THINKING_MARK):
            continue
        if role == "assistant" and text.startswith(BLOCKED_MARK):
            # a notice that the previous user message was stopped: neither the notice nor that message goes to the model
            if out and out[-1]["role"] == "user":
                out.pop()
            continue
        if role == "user" and text.startswith(ATTACH_MARK):
            text = text[len(ATTACH_MARK) :].strip()  # the picture is only sent with its own turn, not repeated from history
        if role == "assistant":
            for note in (SETTINGS_NOTE, TUNE_NOTE, AGENT_NOTE, CONTEXT_NOTE, RECOMMEND_NOTE):  # the tool's notes ...
                text = text.split(note, 1)[0]
            text = TUNE_BLOCK.sub("", SETTINGS_BLOCK.sub("", text)).strip()  # ... and old blocks
        if role in ("user", "assistant") and text:
            out.append({"role": role, "content": text[:MAX_MESSAGE_CHARS]})
    return out[-MAX_HISTORY_MESSAGES:]


def estimate_tokens(text):
    """A pessimistic count: about 3 ASCII characters to a token and 1.5 tokens to a CJK character. Exact counts only come
    back from the model, too late to fit the prompt that produced them."""
    wide = sum(1 for c in text if ord(c) > 127)
    return (len(text) - wide) // 3 + wide * 3 // 2 + 4


def fit_history(history, *, system, message, num_ctx, images=0, keep_block=KEEP_LAST_BLOCK, memory=MEMORY_MESSAGES):
    """(history, system, dropped): the end of a cleaned history that fits num_ctx together with the system prompt, this
    message, its pictures and REPLY_TOKENS for the answer. The oldest turns go first, a user message with the reply to it.

    Without this the GUI sent up to MAX_HISTORY_MESSAGES whole and Ollama cut the front itself, without saying so.
    keep_block: when the turns that are dropped hold a ```prompt block and the kept ones do not, the latest such block is
    added to the system prompt, so the picture that was already settled is not forgotten with the talk around it.
    memory: at most this many of the latest messages are sent even when more would fit (None = only the token budget
    decides); long-ago turns on another subject otherwise steer the answer."""
    budget = num_ctx - REPLY_TOKENS - images * IMAGE_TOKENS - estimate_tokens(message)
    full = list(history)
    recent = full if memory is None else full[-memory:] if memory > 0 else []
    if recent and recent[0]["role"] == "assistant" and len(recent) < len(full):
        recent = recent[1:]  # start on a user message, never on the answer to one that was cut

    def size(hist, sys_text):
        return estimate_tokens(sys_text) + sum(estimate_tokens(m["content"]) for m in hist)

    def trim(hist, sys_text):
        while hist and size(hist, sys_text) > budget:
            hist = hist[2:] if hist[0]["role"] == "user" and len(hist) > 1 else hist[1:]
        return hist

    kept, sent = trim(recent, system), system
    for _ in range(3):  # carrying a block makes the system longer, which can drop a turn that holds a newer block
        if not keep_block or _last_prompt_block(kept):
            break
        settled = _last_prompt_block(full[: len(full) - len(kept)])
        carried = f"{system}\n\n{SETTLED_HEAD}\n```prompt\n{settled}\n```" if settled else sent
        if carried == sent:
            break
        kept, sent = trim(recent, carried), carried
    return kept, sent, len(full) - len(kept)


SETTLED_HEAD = "Earlier in this chat (no longer shown) the picture was settled as:"


def context_note(info):
    """The line the GUI puts under a reply when older messages were not sent ("" when nothing was dropped)."""
    dropped = (info or {}).get("dropped") or 0
    if not dropped:
        return ""
    return (f"{CONTEXT_NOTE} 較早的 {dropped} 則這次沒有送給 Qwen（只帶最近 {MEMORY_MESSAGES} 則，上下文 {info.get('num_ctx')} tokens）。"
            "Qwen 只記得最近幾則；它最後給過的 prompt 區塊會自動帶著，其他要它記得的事請在新訊息裡重講一次，換主題時開新對話。")  # fmt: skip


def recommend_note(info):
    """The line the GUI puts under a reply when a model was recommended ("" otherwise)."""
    text = (info or {}).get("recommended")
    return f"{RECOMMEND_NOTE} {text}" if text else ""


def _last_prompt_block(messages):
    for m in reversed(messages):
        if m["role"] == "assistant":
            block = extract_block(m["content"], "prompt")
            if block:
                return block
    return None


def extract_block(text, kind="prompt"):
    """The text of the last ```kind block in `text`, or None. Whitespace is collapsed to single spaces. Tolerates an
    inline space after ```kind or a missing closing fence at end of reply (seen on HiDream-O1 replies)."""
    if kind not in BLOCK_KINDS:
        raise ValueError(f"kind must be one of {BLOCK_KINDS}")
    found = re.findall(rf"```{kind}[ \t]*(?:\r?\n|[ \t]+)(.*?)(?:```|$)", text or "", flags=re.S)
    return " ".join(found[-1].split()) if found else None


_PROMPT_ASK = re.compile(
    r"(?:(?:幫我|請|替我|給我|直接|把這張圖|根據這張圖|依照這張圖|寫|改寫|整理|生成|產生|產出|換成|轉成|寫成)[^，。！？?\n]{0,16}"
    r"(?:提示詞|(?<![A-Za-z])prompt(?![A-Za-z])|動作描述|影片描述))|"
    r"(?:(?:給|寫給|轉成給)\s*(?:z[-_ ]?image|pony|sdxl|juggernaut|sd ?1\.5|sd15|qwen[-_ ]?image|flux|klein|hidream|animatediff|h3|minimax|wan)[^，。！？?\n]{0,12}(?:用|的|寫|prompt|提示詞|描述|影片))|"
    r"(?:(?<![A-Za-z])(?:write|give|create|generate|rewrite)\s+(?:me\s+)?(?:a|an|the)?[^.\n]{0,24}\b(?:prompt|motion description)\b)",
    re.IGNORECASE,
)
_PROMPT_INFO_Q = re.compile(
    r"^(?:什麼是|甚麼是|請問什麼|怎麼寫|如何寫|為什麼|為何|what is|how to write|how do i write)",
    re.IGNORECASE,
)
_AGENT_ONLY_OPS = re.compile(
    r"狀態|錯誤|報錯|debug|除錯|traceback|comfyui|顯卡|顯示卡|vram|降溫|換臉|修手|修腳|量測|亮度|銳利度|調亮|銳化|"
    r"調設定|重畫強度|畫布|步數|cfg|denoise|自動調整|套用修補|程式",
    re.IGNORECASE,
)


def wants_prompt_only(text):
    """True when the user asks Qwen to write a picture prompt or video motion description (not to draw, change settings,
    check status, or debug). Lets Agent mode hand pure prompt-writing turns to prompt_chat + chat_target so every model
    gets its exact format and a fenced ```prompt / ```motion block."""
    s = (text or "").strip()
    if not s or _PROMPT_INFO_Q.search(s) or _AGENT_ONLY_OPS.search(s):
        return False
    return bool(_PROMPT_ASK.search(s))


def chat(
    history,
    message,
    *,
    model=None,
    url=None,
    post=requests.post,
    get=requests.get,
    starter=h3_idea.start_own_ollama,
    system_extra="",
    format_text=None,
    images=None,
    num_ctx=None,
    keep_block=KEEP_LAST_BLOCK,
    memory=MEMORY_MESSAGES,
    info=None,
    lang=chat_target.AUTO,
    target=chat_target.AUTO,
    random_scene=False,
):
    """The assistant's reply to `message` after `history` (a list of {role, content}). Raises ChatError for an empty
    or when Ollama or the model cannot be reached; ChatBlocked (a ChatError) when the content gate stopped the message or the reply.
    system_extra is appended to the system prompt (the GUI uses it to tell the model which settings it may change).
    format_text replaces BLOCK_FORMAT (the director desk's chat has its own blocks). images are base64 JPEGs for THIS
    message only (chat_images makes them): the history never carries a picture, so a later turn does not see it.
    The history is cut to num_ctx (default gpu_topology.llm_num_ctx()) by fit_history; a dict passed as info gets
    "dropped" (older messages not sent), "num_ctx" and "prompt_tokens" (Ollama's own count).
    lang / target (chat_target's keys, or named in the chat's words) build the system prompt for that language and
    model and add chat_target.screen on the message and the reply; both ignored with format_text. target "recommend" lets
    model_ranking choose; info["recommended"] then says which and why. random_scene (or
    asking for 隨機場景) draws the place from the scene library, on the same screened path; info["scene"] names it."""
    model = model or h3_idea.current_model()
    num_ctx = int(num_ctx or gpu_topology.llm_num_ctx())
    message = (message or "").strip()
    if not message:
        raise ChatError("請先輸入要問的內容")
    if len(message) > MAX_MESSAGE_CHARS:
        raise ChatError(f"一則訊息最多 {MAX_MESSAGE_CHARS} 字，現在是 {len(message)} 字")
    try:
        content_gate.check(message)  # before the model is started: blocked wording is never sent to it
    except gc.UsageError as exc:
        raise ChatBlocked(f"你的訊息沒有送出：{exc}") from exc
    past = clean_history(history)
    recommended = None
    if format_text is None and (target == chat_target.RECOMMEND
                                or (target == chat_target.AUTO and model_ranking.wants_recommendation(message))):
        pick, why = model_ranking.recommend(message, [m["content"] for m in past if m["role"] == "user"])
        target = pick.key if pick else chat_target.AUTO
        recommended = model_ranking.note(pick, why) if pick else why
    language, model_for = chat_target.resolve(past, message, lang, target) if format_text is None else (None, None)
    drawn = format_text is None and (random_scene or chat_target.wants_random_scene(message))
    scene = chat_target.pick_scene() if drawn else None
    targeted = bool(language or model_for or scene)
    if targeted:
        try:
            chat_target.screen(message)
        except gc.UsageError as exc:
            raise ChatBlocked(f"你的訊息沒有送出：{exc}") from exc
    own = None
    try:
        base, models = h3_idea.find_ollama(get, url)
    except h3_idea.IdeaError:
        base, models = None, []
    try:
        if model not in models:
            if starter is None:
                raise ChatError(f"{base or 'Ollama'} 沒有 {model}（現有：{', '.join(models) or '沒有任何模型'}）")
            try:
                own = starter(model)
            except h3_idea.IdeaError as exc:
                raise ChatError(str(exc)) from exc
            base = h3_idea.own_url()
        if format_text is not None:
            base_system = (format_text,)
        elif targeted:
            base_system = (chat_target.system_prompt(language, model_for),)
        else:
            base_system = (SYSTEM, "" if "```prompt" in SYSTEM else BLOCK_FORMAT)
        system = "\n\n".join(p for p in (*base_system, system_extra) if p)
        asked = message + chat_target.reminder(language, model_for, message, scene) if targeted else message
        if scene:  # a drawn scene is a new picture: the earlier blocks gave every one the same clothes
            earlier, keep_block = [m for m in past if m["role"] == "user"], False
        else:
            earlier = past
        sent, system, dropped = fit_history(earlier, system=system, message=asked, num_ctx=num_ctx,
                                            images=len(images or ()), keep_block=keep_block, memory=memory)  # fmt: skip
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "keep_alive": gpu_topology.llm_keep_alive(),
            "options": {"temperature": 0.6, "num_ctx": num_ctx},
            "messages": [
                {"role": "system", "content": system},
                *sent,
                {"role": "user", "content": asked, **({"images": list(images)} if images else {})},
            ],
        }
        try:
            r = post(f"{base}/api/chat", json=body, timeout=300)
            r.raise_for_status()
            data = r.json()
            reply = (data["message"]["content"] or "").strip()
            if info is not None:
                info.update(dropped=dropped, num_ctx=num_ctx, prompt_tokens=data.get("prompt_eval_count"))
                if recommended:
                    info["recommended"] = recommended
                if scene:
                    info["scene"] = scene["name_zh"]
        except (requests.RequestException, KeyError, ValueError) as exc:
            raise ChatError(f"Qwen 沒有回應（{exc}）") from exc
    finally:
        if own is not None:
            own.terminate()
    if not reply:
        raise ChatError("Qwen 回了空白，請再問一次")
    try:
        content_gate.check(reply)
    except gc.UsageError as exc:
        terms = "、".join(content_gate.found_terms(reply)[:5])
        raise ChatBlocked(
            f"Qwen 的回覆含有被內容過濾擋下的字（{terms}），這則回覆已丟掉、沒有放進對話；請換個說法再問一次。"
        ) from exc
    if targeted:
        try:
            chat_target.screen(reply)
        except gc.UsageError as exc:
            raise ChatBlocked(f"Qwen 的回覆已丟掉、沒有放進對話：{exc}") from exc
        reply = chat_target.clean(reply, model_for, keep_talk=bool(system_extra),
                                  asked=chat_target.without_place(message) if scene else message,
                                  said=" ".join(m["content"] for m in past if m["role"] == "user"),
                                  scene=scene,
                                  lifestyle=chat_target.wants_lifestyle(
                                      [m["content"] for m in past if m["role"] == "user"] + [message]))
    return reply
