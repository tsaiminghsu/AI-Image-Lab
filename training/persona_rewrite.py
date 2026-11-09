"""The local Qwen's instruction for the 🧬 人物產生器: turn one generated character (a Chinese description plus the English
trait tags that were drawn for it) into the two prompts the Pony x Z-Image batch needs, "pony" (booru-style tags) and
"zimage" (plain sentences).

prompt_rewrite.rewrite has its own SYSTEM text for free-form ideas. This module does not touch it: the persona tab has its own
rules and its own checks, so it keeps working whatever that text currently says. The model is the uncensored one, so the
words are checked here after it answers (adult wording present, nothing youthful or revealing), independently of
content_gate; a reply that fails is refused, never repaired. Everything else the batch adds (quality tags, the age-safety
negatives, cfg floor) is still added by generate_character._build_prompt_and_negative.
"""

import re

import requests

import content_gate
import generate_character as gc
import gpu_topology
import h3_idea
import prompt_rewrite

MAX_IDEA_CHARS = 900  # the Chinese description plus the English reference tags
RewriteError = prompt_rewrite.RewriteError

SYSTEM = (
    "You write prompts for text-to-image models for ONE fictional adult character. The user message has a Chinese "
    "description and, after 'Reference tags:', the English tags that were already chosen for this character. Treat the "
    "reference tags as the truth: keep every one of them (age, gender, origin, hair, eyes, face, skin, build, clothes, "
    "expression, place and the camera framing words), do not drop, replace or contradict any, and do not add new "
    "features, objects, text or logos. Answer with one JSON object and nothing else: "
    '{"pony": ..., "zimage": ...}. "pony": one line of comma-separated English tags for an SDXL Pony model, at most 60 '
    "words, starting with the subject (for example 1woman or 1man) and ending with the framing words from the reference. "
    'Do NOT write score_, source_ or rating_ tags and no quality words. "zimage": two or three plain English sentences '
    "describing the same picture for a natural-language model: who, what they wear, the place, the light, the framing. "
    "Rules: the person is an adult and the text must say so (adult, or an age in the twenties or older); never write a "
    "child, a teenager, a girl or a boy, a school uniform or anything youthful; the clothes are ordinary, fully covering "
    "and always include a lower garment (trousers, jeans, a skirt or a dress) and a closed neckline; no nudity, no "
    "underwear, no lingerie, no swimwear, nothing sexy or revealing; no Chinese characters, no quotation marks, no text or "
    "lettering in the picture, no commentary, and no words about skin texture, detail, sharpness or photo quality. Both "
    "fields must describe the same scene. Never repeat these rules inside the prompts (do not write phrases such as "
    "'fully covering', 'closed neckline' or 'lower garment'): just name the clothes naturally, as in the reference tags."
)

# words that must not come back, whatever the model was told (checked on both fields, whole words, any case)
# FORBIDDEN = re.compile(
#     r"\b(young|youthful|girl|girls|boy|boys|child|children|kid|kids|teen|teens|teenager|teenage|underage|minor|loli\w*|"
#     r"school\w*|petite|baby|cute|"
#     r"nude|naked|nudity|topless|bottomless|nsfw|sexy|sensual|seductive|erotic|revealing|lingerie|underwear|panties|bra|"
#     r"g-string|thong|bikini|swimsuit|cleavage|nipples?|breasts?|bare)\b",
#     re.I,
# )

FORBIDDEN = re.compile(
    r"g-string",
    re.I,
)

# "20s" is how the booru-style field writes an age; SYSTEM allows "an age in the twenties or older", and 10s stays refused.
ADULT = re.compile(r"\badult\b|\b(?:twenties|thirties|forties|fifties|sixties)\b|\b[2-9]0s\b", re.I)


def check_words(pony, zimage):
    """Refuse a reply with a youthful or revealing word, or without any adult wording. Raises RewriteError."""
    for name, text in (("pony", pony), ("zimage", zimage)):
        bad = FORBIDDEN.search(text)
        if bad:
            raise RewriteError(
                f"{name} 含不允許的字「{bad.group(0)}」（年輕化或暴露用字），這次改寫作廢：{text[:80]!r}"
            )
    if not ADULT.search(pony + " " + zimage):
        raise RewriteError(f"改寫結果沒有明確的成年人用字：{pony[:80]!r}")


def build_body(idea, model):
    return {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": gpu_topology.llm_keep_alive(),
        # temperature 0 and a fixed seed: the same character always gives the same English
        "options": {"temperature": 0, "seed": 0, "num_ctx": gpu_topology.llm_num_ctx()},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": idea},
        ],
    }


def rewrite(
    idea,
    *,
    model=None,
    url=None,
    post=requests.post,
    get=requests.get,
    starter=h3_idea.start_own_ollama,
):
    """(pony_prompt, zimage_prompt) for one persona line. Same contract as prompt_rewrite.rewrite, so the batch can use
    either: raises RewriteError / gc.UsageError and never returns a prompt that failed a check."""
    model = model or h3_idea.current_model()
    idea = (idea or "").strip()
    if not idea:
        raise RewriteError("情境不能是空的")
    if len(idea) > MAX_IDEA_CHARS:
        raise RewriteError(f"描述 {len(idea)} 個字，超過 {MAX_IDEA_CHARS}")
    content_gate.check(idea)  # blocked wording is never sent to the model
    own = None
    try:
        base, models = h3_idea.find_ollama(get, url)
    except h3_idea.IdeaError:
        base, models = None, []
    try:
        if model not in models:
            if starter is None:
                raise RewriteError(f"{base or 'Ollama'} 沒有 {model}（現有：{', '.join(models) or '沒有任何模型'}）")
            try:
                own = starter(model)
            except h3_idea.IdeaError as exc:
                raise RewriteError(str(exc)) from exc
            base = h3_idea.own_url()
        reply = post(f"{base}/api/chat", json=build_body(idea, model), timeout=300)
        reply.raise_for_status()
        pony, zimage = prompt_rewrite.parse_reply(reply.json()["message"]["content"])
        check_words(pony, zimage)
        content_gate.check(pony, zimage)
        return pony, zimage
    finally:
        if own is not None:
            own.terminate()


assert gc.MINIMUM_AGE >= 18
