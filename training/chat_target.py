"""Reply language and target model for the Qwen prompt chat (prompt_chat).

prompt_chat.SYSTEM says "talk in Traditional Chinese" and asks for a Chinese prompt block, so asking for English mostly
lost against it, and one wording served every model. Here the person picks a language and a model (the panel's two
dropdowns, or by naming them in a message) and the system prompt is BUILT for that choice instead of getting a second,
contradicting sentence appended. With neither chosen, prompt_chat behaves exactly as before.

This path screens the message and the reply with h3_local.screen (h3_colab.screen_prompt: minors and explicit wording,
no bypass), on top of content_gate. No gradio here.
"""

import os
import random
import re
import unicodedata
from collections import deque
from dataclasses import dataclass

import comfyui_client as client
import scene_library

AUTO = "auto"
RECOMMEND = "recommend"  # model_ranking picks the model for each request
LANGUAGES = {"en": "English", "zh": "Traditional Chinese"}
LANG_CHOICES = [("回覆語言：自動", AUTO), ("English", "en"), ("繁體中文", "zh")]


@dataclass(frozen=True)
class Target:
    label: str
    kind: str  # the fenced block the GUI's fill-in buttons read: "prompt" or "motion"
    reads_chinese: bool
    wording: str  # what goes inside the block
    max_words: int = 0  # for a comma-separated list: clean() drops the entries past this (0 = sentences, not a list)


TARGETS = {
    "zimage": Target(
        "Z-Image Turbo", "prompt", True,
        "three to five plain sentences, about 50 to 110 words, for Z-Image Turbo, a natural-language image model whose "
        "large text encoder rewards concrete detail: first who it is (an age in words such as \"in her twenties\", hair, "
        "clothing), what they do and their expression; then the place with two or three concrete things in it; then the "
        "time of day, the light and the colours; last the framing and lens (for example \"a medium shot at eye level, "
        "50mm, shallow depth of field\"). With one person, say they are the only person there. Words that must be "
        "readable on a sign, screen or cup go in double quotes, short and exact; otherwise do not mention writing. No tag "
        "lists and no quality words such as 8k or masterpiece",
    ),
    "pony": Target(
        "CyberRealistic Pony／Pony（booru 標籤）", "prompt", False,
        "one line of comma-separated booru-style tags for a photo-realistic SDXL Pony model such as CyberRealistic Pony, "
        "at most 35 words, in this order: 1woman or 1man, then solo when one person is there; hair and eyes; clothing; "
        "expression; pose or action; ONE framing tag (portrait, upper body, cowboy shot or full body); camera angle; "
        "place; light. When nobody is in it begin with no humans, scenery. Short tags of one to three words, no "
        "sentences, and no score_, source_, rating_, quality or style tags (the generator adds its own)", 40,
    ),
    "sdxl": Target(
        "SDXL（Juggernaut）", "prompt", False,
        "one line of short comma-separated photographic phrases for an SDXL model (subject, clothing, pose, place, light, "
        "lens and framing), at most 40 words", 50,
    ),
    "sd15": Target(
        "SD 1.5", "prompt", False,
        "one short line of comma-separated phrases for a Stable Diffusion 1.5 model, most important first, at most 35 words "
        "(its text encoder cuts long prompts)", 35,
    ),
    "qwen_image": Target(
        "Qwen-Image 2.1（非商用）", "prompt", True,
        "four to six plain sentences, about 70 to 150 words, for Qwen-Image, which follows long descriptions, puts things "
        "where it is told and draws exact text: begin with the kind of picture (for example \"A realistic photograph\"); "
        "then who it is (an age in words such as \"in her twenties\", hair, clothing), what they do and their expression; "
        "then the place and where each thing is in it (left, right, foreground, background); then the time of day, the "
        "light and the colours; last the framing and lens. With one person, say they are the only person there. Text to "
        "show goes in double quotes, exact (Chinese is fine), with where it is written; otherwise do not mention writing. "
        "No tag lists and no quality words such as 8k or masterpiece",
    ),
    "zimage_base": Target(
        "Z-Image 完整版（生圖分頁沒有）", "prompt", True,
        "three to five plain sentences, about 50 to 120 words, for Z-Image, a natural-language image model that rewards "
        "concrete detail: first who it is (an age in words such as \"in their twenties\", hair, clothing), what they do "
        "and their expression; then the place with two or three concrete things in it; then the time of day, the light "
        "and the colours; last the framing and lens. With one person, say they are the only person there. Text to show "
        "goes in double quotes, short and exact; otherwise do not mention writing. No tag lists and no quality words "
        "such as 8k or masterpiece",
    ),
    "flux2_klein": Target(
        "FLUX.2 klein 4B（生圖分頁沒有）", "prompt", False,
        "three to five flowing sentences, about 50 to 110 words, for FLUX.2 klein, which follows a description written "
        "like a photographer's notes and does not invent what is left out: first who it is (an age in words such as \"in "
        "their twenties\", hair, clothing), what they do and their expression; then the place and what stands in it; "
        "then the light (its source, direction and colour); last the framing and lens. With one person, say they are the "
        "only person there. Text to show goes in double quotes, short and exact; otherwise do not mention writing. No tag "
        "lists and no quality words such as 8k or masterpiece",
    ),
    "hidream_o1": Target(
        "HiDream-O1 Dev（生圖分頁沒有）", "prompt", False,
        "three to five plain sentences, about 50 to 110 words, for HiDream-O1, a natural-language image model: first who "
        "it is (an age in words such as \"in their twenties\", hair, clothing), what they do and their expression; then "
        "the place with two or three concrete things in it; then the time of day and the light; last the framing and "
        "lens. With one person, say they are the only person there. Text to show goes in double quotes, short and exact; "
        "otherwise do not mention writing. No tag lists and no quality words such as 8k or masterpiece",
    ),
    "animatediff": Target(
        "AnimateDiff（SD1.5 短動畫）", "prompt", False,
        "one short line of comma-separated phrases for an SD 1.5 animation, at most 30 words: the subject, the place, "
        "the light and ONE small repeating movement (of an object or of nature when nobody is in it); no camera moves (a "
        "motion LoRA does those)", 30,
    ),
    "h3": Target(
        "MiniMax H3（影片）", "motion", False,
        "one to three sentences for an image-to-video model whose first frame is fixed: only what visibly moves (gesture, "
        "look, small movement, before and after a spoken line); do not mention age, clothes or looks and add no new people, "
        "objects or places; end with "
        "\"The camera holds a steady shot.\"",
    ),
    "wan": Target(
        "Wan 2.2（影片）", "motion", True,
        "one or two plain sentences for an image-to-video model: what moves, how fast, and what the camera does; do not "
        "describe again what the first frame already shows",
    ),
}  # fmt: skip


def _checkpoints(*keys):
    return tuple(("checkpoints", client.CHECKPOINTS[k]) for k in keys)


# Any one of these files under ComfyUI/models means the model is installed.
FILES = {
    "zimage": (("diffusion_models", "z_image_turbo_bf16.safetensors"),
               ("diffusion_models", "z_image_turbo_int8_convrot.safetensors")),
    "pony": _checkpoints(*sorted(client.PONY_CHECKPOINTS)),
    "sdxl": (*_checkpoints("juggernaut"), ("checkpoints", "sd_xl_base_1.0.safetensors")),
    "sd15": (*_checkpoints(*sorted(client.SD15_CHECKPOINTS)), ("checkpoints", "v1-5-pruned-emaonly.safetensors")),
    "qwen_image": (("unet", client.QWEN_IMAGE21_MODELS["qwen_image_2_1"]["unet"]),
                   ("diffusion_models", "qwen_image_2.1_turbo_int8_convrot.safetensors")),
    # the three below are extra_models.MODELS: the diffusion model (or checkpoint) alone tells whether they are here
    "zimage_base": (("diffusion_models", "z_image_int8_convrot.safetensors"),),
    "flux2_klein": (("diffusion_models", "flux-2-klein-4b.safetensors"),),
    "hidream_o1": (("checkpoints", "hidream_o1_image_dev_fp8_scaled.safetensors"),),
    "animatediff": (("animatediff_models", client.ANIMATEDIFF_MOTION_MODULE),),
    "h3": (("unet", "minimax_h3_fl2va_pruned-Q4_K.gguf"),),
    "wan": (("diffusion_models", client.WAN_MODELS["wan22_ti2v_5b"]["unet"]),),
}  # fmt: skip
MODELS_DIR = os.path.join(client.COMFYUI_DIR, "models")


def installed(models_dir=MODELS_DIR):
    """The target keys whose model files are on this machine, in TARGETS order."""
    return [key for key in TARGETS if any(os.path.isfile(os.path.join(models_dir, *f)) for f in FILES[key])]


def target_choices(models_dir=MODELS_DIR):
    """The dropdown: only installed models (a model that is not here can still be named in a message)."""
    here = installed(models_dir)
    best = [("🏆 自動推薦", RECOMMEND)] if here else []
    return [("目標模型：自動", AUTO), *best, *((TARGETS[key].label, key) for key in here)]


_NAMES = {  # how a message names a model. Latin look-arounds, not \b: Python counts CJK as word characters.
    "zimage": r"z[-_ ]?image(?![-_ ]?base|\s*完整版)",
    "zimage_base": r"z[-_ ]?image(?:[-_ ]?base|\s*完整版)",
    "flux2_klein": r"flux(?:[-_. ]?2)?|klein",
    "hidream_o1": r"hidream(?:[-_ ]?o1)?",
    "pony": r"pony",
    "sdxl": r"sdxl|juggernaut",
    "sd15": r"sd ?1\.5|sd15|realistic[ _]?vision|cyberrealistic(?![ _]?pony)",
    "qwen_image": r"qwen[-_ ]?image",
    "animatediff": r"animatediff",
    "h3": r"h3|minimax",
    "wan": r"wan(?: ?2\.2)?",
}
_NAMES = {k: re.compile(rf"(?<![A-Za-z])(?:{v})(?![A-Za-z])", re.IGNORECASE) for k, v in _NAMES.items()}

_ASK = r"(?:用|改用|換成|要|請用|只要|全部|回答用?|回覆用?)\s*"
_TAIL = r"\s*(?:回答|回覆|回我|版|就好|prompt|提示詞)"


def _language_pattern(zh_names, en_name):
    return re.compile(rf"{_ASK}(?:{zh_names})|(?:{zh_names}){_TAIL}|(?<![A-Za-z])(?:in|use) {en_name}(?![A-Za-z])|"
                      rf"(?<![A-Za-z]){en_name} (?:please|only|prompt)", re.IGNORECASE)  # fmt: skip


_WANTS = {"en": _language_pattern("英文|英語", "english"), "zh": _language_pattern("繁體中文|繁中|中文", "chinese")}
_REFUSES = {"zh": re.compile(r"(?:不要|別用|不用)\s*(?:英文|英語)"), "en": re.compile(r"(?:不要|別用|不用)\s*(?:繁體中文|中文)")}
_CJK = re.compile("[㐀-鿿]")


def asked_language(text):
    """"en" / "zh" when the text asks for that language (the last such wish in it wins), else None."""
    found = []
    for lang, pattern in _REFUSES.items():  # "不要英文" asks for Chinese; blank it so "要英文" inside it is not read
        for m in pattern.finditer(text):
            found.append((m.start(), lang))
        text = pattern.sub(lambda m: " " * len(m.group(0)), text)
    for lang, pattern in _WANTS.items():
        found.extend((m.start(), lang) for m in pattern.finditer(text))
    return max(found)[1] if found else None


def named_target(text):
    """The one model the text names, or None for no model or several (comparing models is not choosing one)."""
    hits = [key for key, pattern in _NAMES.items() if pattern.search(text)]
    return hits[0] if len(hits) == 1 else None


def _latest(find, texts):
    return next((value for value in (find(t) for t in reversed(texts)) if value), None)


def resolve(history, message, lang=AUTO, target=AUTO):
    """(language, target) for this turn, each None when nothing chose it. A dropdown wins over the words of the chat; in
    the words the latest wish holds for the turns after it. A message written wholly in English is answered in English."""
    if lang not in (AUTO, None, *LANGUAGES) or target not in (AUTO, None, *TARGETS):
        raise ValueError(f"unknown language or target: {lang!r}, {target!r}")
    said = [m["content"] for m in history if m["role"] == "user"] + [message]
    if lang in LANGUAGES:
        language = lang
    else:
        language = _latest(asked_language, said)
        if language is None and not _CJK.search(message) and len(re.findall(r"[A-Za-z]{2,}", message)) >= 4:
            language = "en"
    model = target if target in TARGETS else _latest(named_target, said)
    return language, model


def _block_language(language, target):
    """The language inside the block: Chinese only when asked for and the model can read it."""
    if language == "zh" and (target is None or TARGETS[target].reads_chinese):
        return "zh"
    return "en"


def system_prompt(language, target):
    """The whole system prompt for a chosen language and/or model."""
    reply = LANGUAGES[language or "zh"]
    inside = LANGUAGES[_block_language(language, target)]
    if target:
        t = TARGETS[target]
        block = f"The user's model is {t.label}. Put the final wording in ONE fenced block that starts with ```{t.kind} and holds {t.wording}."
    else:
        block = ("Put the final wording in ONE fenced block: ```prompt with one to three sentences for a picture (who, what "
                 "they do, where, light, framing), or ```motion with a short description of what moves in a video.")  # fmt: skip
    return (
        "You are the prompt assistant inside a local tool that makes pictures and short videos of fictional adult "
        f"characters. Write everything outside the block in {reply}, even when earlier turns used another language. "
        f"{block} The text inside the block is written in {inside}"
        + (" with plain ASCII punctuation" if inside == "English" else "")
        + ". When you give a prompt or motion block, that block is your whole reply: no introduction, no copy of the "
        "description outside it, no offer or question after it. Choose missing details yourself instead of asking; ask "
        "one short question only when you cannot tell what the picture is about at all. A question about an attached "
        "picture, a file, a word, a technique or a setting is answered in plain text with no block. Rules: every person is an "
        "adult; keep the age the request gives, and when it gives none write someone in their twenties; never a child or "
        "a teenager and no school uniforms; no nudity or sexual content; no real people. When the request has no person "
        "or says nobody is there, the block has no person in it."
    )


_NOBODY = re.compile(r"沒有人|沒人|無人(?!機)|空無一人|(?<![A-Za-z])(?:no people|no humans|nobody|no one)(?![A-Za-z])",
                     re.IGNORECASE)  # fmt: skip


# "隨機場景": the scene is drawn by code from the project's scene library; left to itself the model kept writing the
# same few places (every picture of 2026-11-26 was a street in Taipei)
_RANDOM_SCENE = re.compile(
    r"隨機(?:的|換|生成|挑)?(?:一個|個)?場景|場景[^。，,]{0,8}隨機|換(?:一個|個)?場景(?!到|成|為|去)|不同的?場景|"
    r"(?<![A-Za-z])random (?:scene|place|background|location)s?(?![A-Za-z])",
    re.IGNORECASE,
)


def wants_random_scene(message):
    return bool(_RANDOM_SCENE.search(message or ""))


RECENT_SCENES = deque(maxlen=12)  # slugs drawn lately (this process); the model rewords a scene, so its text cannot tell


def pick_scene(recent=RECENT_SCENES, choice=random.choice):
    """A safe-tier scene from the library that was not drawn lately; it is added to `recent`."""
    scenes = scene_library.list_all("safe")
    scene = choice([s for s in scenes if s["slug"] not in recent] or scenes)
    recent.append(scene["slug"])
    return scene


def without_place(message):
    """The message without its Taiwan place names, for a turn whose scene was drawn: the place it named is replaced."""
    return _TAIWAN.sub("", message)


def reminder(language, target, message="", scene=None):
    """Appended to the message the model reads (never shown or saved): a 9B model follows the last words it saw."""
    parts = [f"Reply in {LANGUAGES[language or 'zh']}."]
    if target:
        parts.append(f"Any {TARGETS[target].kind} block is for {TARGETS[target].label}, written in "
                     f"{LANGUAGES[_block_language(language, target)]}.")  # fmt: skip
    if _NOBODY.search(message):  # the system prompt alone did not hold: Pony still put a woman in an empty bookstore
        parts.append("Nobody is in this picture: the block names no person, no man, no woman and no body part.")
        if target == "pony":
            parts.append('Start the block with "no humans, scenery".')
    if scene:
        parts.append(f"Set the picture in this place and light, replacing any place named before: {scene['prompt']}, "
                     f"{scene['lighting']}. Use those words in the block. Choose clothes, hair and a pose that suit this place.")
    # "twenty-five-year-old" reads as "five-year-old" to the screen, which then drops the whole reply (2026-11-26)
    parts.append("Write any age in digits, like 25-year-old.")
    parts.append("If you give a block, write nothing outside it.")
    return f"\n\n({' '.join(parts)})"


# whole entries of a tag list that only ask for quality: the generator adds its own (and a 9B model adds these anyway)
_QUALITY = re.compile(
    r"(?:score|source|rating)_\w+|masterpiece|(?:best|high) quality|(?:high|highly|ultra|extremely)[ -]detail(?:ed)?|"
    r"[48]k(?: resolution| uhd| quality)?|(?:high|ultra high) resolution|(?:photo[ -]?)?realistic(?: texture)?|"
    r"no (?!humans).+|"  # "no man" in a positive tag list draws a man; negatives belong to the negative prompt
    r"(?:sdxl|pony|juggernaut|animatediff)(?: (?:xl|juggernaut))?(?: style)?",  # the model's own name is not a tag
    re.IGNORECASE,
)
_BLOCK = re.compile(r"```(prompt|motion)[ \t]*(?:\r?\n|[ \t]+)(.*?)(?:```|$)", re.S)


_PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."})


def _plain(text):
    """English wording in plain ASCII ("café" -> "cafe"): the picture tabs send ASCII as it is and hand anything else to
    another rewrite. Text with Chinese in it is left as it is."""
    if _CJK.search(text):
        return text
    folded = unicodedata.normalize("NFKD", text.translate(_PUNCTUATION))
    return folded.encode("ascii", "ignore").decode("ascii")


# every person here is an adult: the booru counting tags that say girl / boy are written as woman / man
_YOUNG_TAGS = {"1girl": "1woman", "2girls": "2women", "1boy": "1man", "2boys": "2men"}
_YOUNG_TAG = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(_YOUNG_TAGS) + r")(?![A-Za-z0-9])", re.IGNORECASE)


# Pony and SD 1.5 do not read a face or a street out of "Taipei": without the words Pony drew a western woman on a
# European street (2026-11-26, seed 9000), so the tags are written in by code
LOCAL_TARGETS = ("pony", "sd15")
_PERSON = re.compile(r"(?<![A-Za-z])(?:1woman|1man|2women|2men|woman|women|man|men|female|male)(?![A-Za-z])", re.IGNORECASE)
_ASIAN = re.compile(r"(?<![A-Za-z])asian(?![A-Za-z])", re.IGNORECASE)
_OTHER_LOOKS = re.compile(  # the person asked for someone else, or Qwen wrote someone else
    r"歐美|歐洲|西方|白人|黑人|金髮|外國|拉丁|印度|中東|非洲|美國|"
    r"(?<![A-Za-z])(?:european|western|caucasian|white (?:woman|man)|black (?:woman|man)|african|latin[ao]|hispanic|"
    r"indian|middle eastern|american|blonde?)(?![A-Za-z])",
    re.IGNORECASE,
)
_TAIWAN = re.compile(
    r"台灣|臺灣|台北|臺北|新北|台中|臺中|台南|臺南|高雄|基隆|九份|"
    r"(?<![A-Za-z])(?:taiwan(?:ese)?|taipei|kaohsiung|taichung|tainan|keelung|jiufen)(?![A-Za-z])",
    re.IGNORECASE,
)
_STREET = re.compile(r"街|巷|馬路|路口|夜市|(?<![A-Za-z])(?:streets?|alley|road|night market)(?![A-Za-z])", re.IGNORECASE)


def _localise(entries, asked):
    """The tag list with "east asian" after its first person (unless other looks were asked for) and, for a place in
    Taiwan, the words for how it looks. Added near the front, so the word limit cuts other entries first."""
    text = ", ".join(entries)
    out = list(entries)
    at = next((i + 1 for i, e in enumerate(out) if _PERSON.search(e) and not e.lower().startswith("no ")), None)
    if at is not None and not _ASIAN.search(text) and not _OTHER_LOOKS.search(f"{text} {asked}"):
        out.insert(at, "east asian")
        at += 1
    where = f"{text} {asked}"
    if _TAIWAN.search(where):
        if _STREET.search(where):
            extra = [t for t in ("taiwanese street", "chinese shop signs") if t not in text.lower()]
        else:
            extra = [] if "taiwan" in text.lower() else ["taiwan"]
        start = at if at is not None else min(len(out), 2)  # a scene without people: after "no humans, scenery"
        out[start:start] = extra
    return out


# The framing the person asked for, by code: the 2026-11-26 compare asked for 半身 and got full-body Pony and SD1.5 shots.
# key -> (what the person typed, the tag for a tag list, the words that already say it in a block, the sentence to add)
FRAMINGS = {
    "portrait": (r"特寫|大頭照?|臉部近照|(?<![A-Za-z])(?:close[- ]?up|headshot)(?![A-Za-z])",
                 r"portrait|close[- ]?up|headshot|特寫|近照",
                 "A close-up portrait of the face and shoulders.", "臉部與肩膀的近距離特寫。"),
    "cowboy shot": (r"七分身|膝蓋以上|膝上|(?<![A-Za-z])(?:cowboy shot|knees? up)(?![A-Za-z])",
                    r"cowboy shot|knees? up|七分身|膝蓋以上",
                    "Framed from the knees up.", "從膝蓋以上入鏡的七分身構圖。"),
    "upper body": (r"(?<!下)半身|胸上|腰部以上|(?<![A-Za-z])(?:upper[- ]body|half[- ]body|waist[- ]up)(?![A-Za-z])",
                   r"upper[- ]body|half[- ]body|waist[- ]up|medium shot|半身|腰部以上",
                   "An upper-body shot, framed from the waist up.", "上半身構圖，從腰部以上入鏡。"),
    "full body": (r"全身(?!鏡)|(?<![A-Za-z])(?:full[- ]body|head to toe)(?![A-Za-z])",
                  r"full[- ]body|head to toe|whole figure|全身(?!鏡)",
                  "A full-body shot with the whole figure in frame from head to feet.", "全身構圖，從頭到腳完整入鏡。"),
}  # fmt: skip
FRAMINGS = {k: (re.compile(a, re.IGNORECASE), re.compile(s, re.IGNORECASE), en, zh) for k, (a, s, en, zh) in FRAMINGS.items()}
FRAMING_TAG_TARGETS = ("pony", "sdxl", "sd15")
FRAMING_SENTENCE_TARGETS = ("zimage", "qwen_image", "zimage_base", "flux2_klein", "hidream_o1")
_GROUP = re.compile(  # more than one person: "solo" would be wrong
    r"兩個|兩人|二人|三個|幾個|一群|情侶|夫妻|朋友們|大家|"
    r"(?<![A-Za-z0-9])(?:[2-9](?:women|men|girls|boys)|multiple|couple|group|crowd|friends|people|two|three|"
    r"several)(?![A-Za-z])",
    re.IGNORECASE,
)  # fmt: skip
_ONE = re.compile(r"1(?:woman|man)", re.IGNORECASE)


def asked_framing(asked):
    """The FRAMINGS key the person's words ask for, or None (the first one named wins)."""
    hits = [(m.start(), key) for key, (said, *_) in FRAMINGS.items() for m in [said.search(asked or "")] if m]
    return min(hits)[1] if hits else None


def _after_person(entries):
    """Where an added tag goes: after the first person tag and the tags already added there (solo, east asian)."""
    at = next((i + 1 for i, e in enumerate(entries) if _PERSON.search(e) and not e.lower().startswith("no ")), None)
    while at is not None and at < len(entries) and entries[at].lower() in ("solo", "east asian"):
        at += 1
    return at


def _solo(entries, asked):
    """Pony reads "solo" as one person and nobody else; the negative words alone still left passers-by (2026-11-26)."""
    text = ", ".join(entries)
    lowered = [e.lower() for e in entries]
    if "solo" in lowered or len(_ONE.findall(text)) != 1 or _GROUP.search(f"{text} {asked}"):
        return entries
    at = next(i + 1 for i, e in enumerate(entries) if _ONE.search(e))
    return [*entries[:at], "solo", *entries[at:]]


def _frame_tags(entries, asked):
    """The asked framing as a tag after the person; a different framing tag the model wrote is dropped."""
    key = asked_framing(asked)
    if key is None:
        return entries
    # every short framing entry goes (a different framing, or a synonym such as "half body": Pony got "half body" and
    # still drew to the knees) and the booru tag goes right after the person, where the model weighs it most
    framing = [said for _, said, *_ in FRAMINGS.values()]
    out = [e for e in entries if not any(s.fullmatch(e) or s.fullmatch(e.removesuffix(" shot")) for s in framing)]
    at = _after_person(out)
    if at is None:  # a framing tag only makes sense for a person
        return out
    return [*out[:at], key, *out[at:]]


def _frame_sentence(body, asked):
    """The asked framing as a last sentence, when the sentences do not say it already."""
    key = asked_framing(asked)
    if key is None or FRAMINGS[key][1].search(body):
        return body
    _, _, english, chinese = FRAMINGS[key]
    return f"{body}{chinese}" if _CJK.search(body) else f"{body.rstrip()} {english}"


# "生活照": the everyday-snapshot look. Written into the block by code, like the local tags; without it Pony and SD 1.5
# give made-up, doll-like faces
_LIFESTYLE = re.compile(r"生活照|生活感|日常照|隨手拍|手機拍|(?<![A-Za-z])(?:snapshot|candid|lifestyle)(?![A-Za-z])", re.IGNORECASE)
_PLAIN_PHOTO = re.compile(r"(?:不要|不用|取消)\s*(?:生活照|生活感|隨手拍)")
SNAPSHOT_TAGS = ("candid snapshot",)
FACE_TAGS = ("light makeup", "natural skin texture")
SNAPSHOT_SENTENCE = {
    "en": ("It looks like a casual everyday phone snapshot.",
           "It looks like a casual everyday phone snapshot, with very light makeup and natural skin texture."),
    "zh": ("整體像手機隨手拍的日常生活照。", "整體像手機隨手拍的日常生活照，淡妝、真實膚質。"),
}  # fmt: skip


def wants_lifestyle(texts):
    """True when the latest of these messages that says anything about it asks for the everyday-snapshot look."""
    for text in reversed(list(texts)):
        if _PLAIN_PHOTO.search(text):
            return False
        if _LIFESTYLE.search(text):
            return True
    return False


def _add_snapshot(entries):
    text = ", ".join(entries).lower()
    person = any(_PERSON.search(e) and not e.lower().startswith("no ") for e in entries)
    extra = [t for t in (*SNAPSHOT_TAGS, *(FACE_TAGS if person else ())) if t not in text]
    at = next((i + 1 for i, e in enumerate(entries) if _PERSON.search(e)), min(len(entries), 2))
    while at < len(entries) and entries[at] in ("east asian", "taiwanese street", "chinese shop signs"):
        at += 1
    return entries[:at] + extra + entries[at:]


# Z-Image and Qwen-Image drew western faces when neither a place nor looks were given (2026-11-26, random scenes)
LOCAL_SENTENCE_TARGETS = FRAMING_SENTENCE_TARGETS  # every sentence-writing picture model
_ONE_PERSON_WORD = re.compile(r"(?<![A-Za-z])(?:woman|women|man|men|female|male)(?![A-Za-z-])", re.IGNORECASE)
_PERSON_ZH = re.compile(r"女性|男性|女生|男生|女子|男子|女人|男人")
_ASIAN_ZH = re.compile(r"東亞|亞洲|亞裔|台灣人|臺灣人|日本人|韓國人")


def _local_sentence(body, said):
    """The sentences with "East Asian" before the first person word, unless they or the person's words give other looks."""
    if _ASIAN.search(body) or _ASIAN_ZH.search(body) or _OTHER_LOOKS.search(f"{body} {said}"):
        return body
    if _CJK.search(body):
        return _PERSON_ZH.sub(lambda m: "東亞" + m.group(0), body, count=1)
    body = _ONE_PERSON_WORD.sub(lambda m: "East Asian " + m.group(0), body, count=1)
    return re.sub(r"(?<![A-Za-z])([Aa]) (?=East Asian)", r"\1n ", body)


def _east_asian(entries, asked):
    """SDXL: "east asian" after the first person tag, unless looks are already given."""
    text = ", ".join(entries)
    at = next((i + 1 for i, e in enumerate(entries) if _PERSON.search(e) and not e.lower().startswith("no ")), None)
    if at is None or _ASIAN.search(text) or _OTHER_LOOKS.search(f"{text} {asked}"):
        return entries
    return [*entries[:at], "east asian", *entries[at:]]


# A drawn scene in a tag list. 2026-11-26: with the scene at the end of the list Juggernaut and Pony lost it (a portrait
# against a plain wall for the museum), and the model's own "underwater" / "wet hair" put an aquarium visitor in the sea
_BLURRED = re.compile(r"shallow depth of field|bokeh|soft focus|portrait framing|\d+mm(?: lens)?|f/\d(?:\.\d)?", re.IGNORECASE)
_IN_WATER = re.compile(r"underwater|wet (?:hair|skin|body|clothes|shirt)|.*swim(?:wear|suit).*", re.IGNORECASE)
_SWIMMING = re.compile(r"游泳|泳|淋濕|濕髮|(?<![A-Za-z])(?:swim\w*|underwater|wet hair)(?![A-Za-z])", re.IGNORECASE)
SCENE_WEIGHT = 1.3
# scenes whose name alone did not draw the place on Juggernaut / Pony: what has to be visible, added with the same weight
SCENE_HINTS = {
    "art_museum": "framed paintings hanging on the wall of an exhibition hall",
    "aquarium_tunnel": "dry indoor walkway behind curved glass",
}  # no commas inside: the list is split on them


def _stage(entries, scene, asked):
    """The tag list with the drawn scene right after the person, weighted, and without entries that blur it away or move
    it under water (those stay when the person asked for swimming)."""
    place, light = scene["prompt"], scene["lighting"]
    own = {t.strip().lower() for t in f"{place}, {light}".split(",")}
    out = [e for e in entries
           if e.lower() not in own and not _BLURRED.fullmatch(e)
           and (_SWIMMING.search(asked or "") or not _IN_WATER.fullmatch(e))]  # fmt: skip
    at = _after_person(out)
    if at is None:  # a scene without people: after "no humans, scenery"
        at = min(len(out), 2)
    hint = SCENE_HINTS.get(scene["slug"])
    place = place.replace(", ", " with ")  # a weighted group with a comma would be split in two
    seen = [f"({place}:{SCENE_WEIGHT})", *([f"({hint}:{SCENE_WEIGHT})"] if hint else []), light, "detailed background"]
    return [*out[:at], *(t for t in seen if t not in out), *out[at:]]


def clean(reply, target, *, keep_talk=False, asked="", lifestyle=False, said="", scene=None):
    """The reply as it is shown: only the last prompt / motion block, because the model repeats the description around it;
    English in the block becomes plain ASCII; a tag list loses its quality entries and what is past the model's word limit. keep_talk leaves the words around the
    block (a settings reply explains itself there). A reply with no such block, or with other blocks, keeps its talk.
    asked is what the person typed; for LOCAL_TARGETS it decides which local tags are added (_localise). lifestyle adds
    the everyday-snapshot wording to a picture block (never to a motion block). For LOCAL_SENTENCE_TARGETS a person is
    written as East Asian unless the block, asked or said (all the person's messages) give other looks; SDXL too. scene is
    a drawn library scene: a tag list carries it near the front (_stage)."""
    found = list(_BLOCK.finditer(reply))
    if not found:
        return reply
    last = found[-1]
    kind, body = last.group(1), _plain(last.group(2).strip())
    limit = TARGETS[target].max_words if target else 0
    if limit:
        entries = [e.strip().rstrip(".") for e in body.split(",")]
        entries = [_YOUNG_TAG.sub(lambda m: _YOUNG_TAGS[m.group(0).lower()], e)
                   for e in entries if e and not _QUALITY.fullmatch(e)]  # fmt: skip
        if target in LOCAL_TARGETS:
            entries = _localise(entries, asked)
        if lifestyle and kind == "prompt":
            entries = _add_snapshot(entries)
        if target == "sdxl":
            entries = _east_asian(entries, f"{asked} {said}")
        if target == "pony":
            entries = _solo(entries, asked)
        if scene and kind == "prompt":
            entries = _stage(entries, scene, f"{asked} {said}")
        if target in FRAMING_TAG_TARGETS:
            entries = _frame_tags(entries, asked)
        kept, words = [], 0
        for entry in entries:
            words += len(entry.split())
            if words > limit and kept:
                break
            kept.append(entry)
        body = ", ".join(kept)
    else:
        # quotes around the whole description ask a picture model to letter it (klein and HiDream replies, 2026-11-28)
        if len(body) > 1 and body[0] == body[-1] == '"' and body.count('"') == 2:
            body = body[1:-1].strip()
        if target in LOCAL_SENTENCE_TARGETS and kind == "prompt":
            body = _local_sentence(body, f"{asked} {said}")
        if target in FRAMING_SENTENCE_TARGETS:
            body = _frame_sentence(body, asked)
        if lifestyle and kind == "prompt":
            chinese = bool(_CJK.search(body))
            person = bool(re.search(r"[女男人她他]", body) if chinese else _PERSON.search(body))
            sentence = SNAPSHOT_SENTENCE["zh" if chinese else "en"][person]
            body = f"{body}{'' if chinese else ' '}{sentence}"
    block = f"```{kind}\n{body}\n```"
    if keep_talk or reply.count("```") > 2 * len(found):
        return reply[: last.start()] + block + reply[last.end() :]
    return block


def screen(text):
    """Raise gc.UsageError for wording this path never sends or shows."""
    import h3_local  # imported here: it pulls in the whole video tool chain

    h3_local.screen(text)
