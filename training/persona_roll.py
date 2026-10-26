"""Random fictional adult characters from the traits people usually ask for (the 🧬 人物產生器 tab).

Every trait is a pool of (Chinese label, English phrase). The tab lets the user narrow each pool (nothing picked = any value),
then `roll` draws N characters and returns one English prompt line per character, ready for the Pony x Z-Image batch. The
module has no gradio and no model import, so it is tested offline.

Safety: every person is an adult. The age pool starts at "early twenties" (MINIMUM_AGE is checked at import), every prompt
says "adult", and no phrase uses youth-coded wording (tests pin both). Real people are never named: traits only describe a
look, there is no field for a name or a celebrity.
"""

import random

import generate_character as gc

# Extra negative terms the tab always sends on top of the project's safety negatives. The safe tier already says
# "nsfw, nude, naked, explicit" (checked 2026-10-26), but a wide shot with a jacket and nothing named below still drew bare hips:
# the positive pull of the framing beat those words, so the missing garments are named as well. Also the open
# neckline seen with "curvy build" and a blazer. This only adds to the negatives; nothing here can remove one.
PERSONA_NEGATIVE = "bottomless, no pants, bare legs, underwear, panties, topless, plunging neckline, cleavage"

MAX_PEOPLE = 10  # pony_zimage_batch.MAX_PROMPTS: one prompt line per person, one picture each

assert gc.MINIMUM_AGE >= 18

GENDERS = [("女性", "woman"), ("男性", "man")]
AGES = [
    ("20 出頭", "adult in her early twenties"),
    ("20 代後段", "adult in her late twenties"),
    ("30 代", "adult in her thirties"),
    ("40 代", "mature adult in her forties"),
    ("50 代以上", "mature adult in her fifties"),
]
ORIGINS = [
    ("台灣人", "Taiwanese"),
    ("日本人", "Japanese"),
    ("韓國人", "Korean"),
    ("東南亞", "Southeast Asian"),
    ("印度／南亞", "South Asian"),
    ("歐美白人", "Caucasian"),
    ("黑人", "Black"),
    ("拉丁裔", "Latin American"),
    ("中東", "Middle Eastern"),
    ("混血", "mixed-race"),
]
HAIR_STYLES_F = [
    ("長直髮", "long straight hair"),
    ("長捲髮", "long wavy hair"),
    ("中長髮", "shoulder-length hair"),
    ("鮑伯短髮", "sleek bob haircut"),
    ("高馬尾", "high ponytail"),
    ("丸子頭", "hair in a bun"),
    ("編髮", "braided hair"),
    ("瀏海", "hair with bangs"),
    ("俐落短髮", "short pixie cut"),
]
HAIR_STYLES_M = [
    ("短髮", "short neat hair"),
    ("油頭", "slicked back hair"),
    ("狼尾", "mullet haircut"),
    ("捲髮", "short curly hair"),
    ("中長髮", "medium length hair"),
    ("平頭", "buzz cut"),
    ("瀏海", "hair with bangs"),
    ("燙捲分線", "soft permed hair with a side part"),
]
HAIR_COLORS = [
    ("黑色", "black hair"),
    ("深棕色", "dark brown hair"),
    ("栗色", "chestnut brown hair"),
    ("金色", "blonde hair"),
    ("亞麻灰", "ash grey hair"),
    ("銀白", "silver hair"),
    ("紅棕", "auburn hair"),
    ("挑染", "hair with subtle highlights"),
]
EYE_COLORS = [
    ("深褐色", "dark brown eyes"),
    ("淺褐色", "light brown eyes"),
    ("琥珀色", "amber eyes"),
    ("綠色", "green eyes"),
    ("藍色", "blue eyes"),
    ("灰色", "grey eyes"),
]
FACE_SHAPES = [
    ("鵝蛋臉", "oval face"),
    ("圓臉", "round face"),
    ("心形臉", "heart-shaped face"),
    ("方臉", "square jaw"),
    ("瓜子臉", "slim angular face"),
]
SKIN_TONES = [
    ("白皙", "fair skin"),
    ("自然膚色", "natural medium skin"),
    ("小麥色", "tan skin"),
    ("深膚色", "deep brown skin"),
]
BUILDS_F = [
    ("纖細", "slender build"),
    ("勻稱", "average build"),
    ("運動型", "athletic build"),
    ("曲線", "curvy build"),
    ("豐滿", "plus-size build"),
    ("高挑", "tall slender build"),
]
BUILDS_M = [
    ("精瘦", "lean build"),
    ("勻稱", "average build"),
    ("健壯", "muscular build"),
    ("寬肩", "broad shoulders, athletic build"),
    ("微胖", "stocky build"),
    ("高大", "tall build"),
]
EXTRAS_COMMON = [
    ("戴眼鏡", "wearing glasses"),
    ("雀斑", "freckles"),
    ("酒窩", "dimples"),
    ("耳環", "wearing earrings"),
    ("沒有特別特徵", ""),
]
EXTRAS_F = [
    *EXTRAS_COMMON,
    ("淚痣", "small beauty mark under one eye"),
    ("自然淡妝", "natural light makeup"),
    ("濃妝", "bold makeup"),
]
EXTRAS_M = [*EXTRAS_COMMON, ("鬍渣", "light stubble"), ("淚痣", "small beauty mark under one eye")]
# every outfit names what covers the lower body too: with only a top ("blazer", "leather jacket") a wider shot makes Pony
# draw the legs bare (seen 2026-10-26 with "cowboy shot, thighs visible": the safe tier still produced bare hips)
OUTFITS_COMMON = [
    ("休閒 T 恤牛仔褲", "casual t-shirt and jeans"),
    ("連帽衫街頭風", "oversized hoodie and cargo pants, streetwear"),
    ("上班西裝", "tailored blazer, buttoned shirt and trousers, office wear"),
    ("運動服", "sports top and track pants, sportswear"),
    ("針織毛衣", "knit sweater and long trousers"),
    ("皮衣", "leather jacket, t-shirt and jeans"),
    ("日系簡約", "Japanese minimalist outfit, knit top and wide trousers"),
    ("襯衫外套", "button-up shirt, light jacket and trousers"),
]
OUTFITS_F = [
    *OUTFITS_COMMON,
    ("洋裝", "elegant dress"),
    ("針織毛衣配長裙", "knit sweater and long skirt"),
    ("正式晚宴", "formal evening gown"),
]
OUTFITS_M = [*OUTFITS_COMMON, ("正式晚宴", "formal tuxedo")]
OUTFITS = OUTFITS_F + OUTFITS_M
EXPRESSIONS = [
    ("微笑", "gentle smile"),
    ("開心大笑", "laughing"),
    ("自信", "confident look"),
    ("冷靜", "calm neutral expression"),
    ("溫柔", "soft warm expression"),
    ("嚴肅", "serious expression"),
]
SETTINGS = [
    ("純色攝影棚", "plain studio background"),
    ("咖啡廳", "cozy cafe interior"),
    ("街頭", "city street"),
    ("公園", "park with trees"),
    ("辦公室", "modern office"),
    ("海邊", "beach at golden hour"),
    ("居家客廳", "home living room"),
    ("夜晚霓虹", "neon city at night"),
]
SHOTS = [
    ("臉部特寫", "close-up portrait, face focus, looking at viewer"),
    ("胸像", "upper body portrait, head and shoulders"),
    ("半身（到大腿）", "cowboy shot, from a distance, wide shot, thighs visible, hands visible"),
    ("全身", "full body, standing, wide shot, from a distance, head-to-toe, shoes visible"),
]

# the pools the tab offers, in display order: (key, 中文名稱, choices, gender it belongs to or None for both)
TRAITS = [
    ("age", "年齡層", AGES, None),
    ("origin", "長相／族裔風格", ORIGINS, None),
    ("hair_style_f", "髮型（女性）", HAIR_STYLES_F, "woman"),
    ("hair_style_m", "髮型（男性）", HAIR_STYLES_M, "man"),
    ("hair_color", "髮色", HAIR_COLORS, None),
    ("eyes", "眼睛顏色", EYE_COLORS, None),
    ("face", "臉型", FACE_SHAPES, None),
    ("skin", "膚色", SKIN_TONES, None),
    ("build_f", "身材（女性）", BUILDS_F, "woman"),
    ("build_m", "身材（男性）", BUILDS_M, "man"),
    ("extra_f", "特徵（女性）", EXTRAS_F, "woman"),
    ("extra_m", "特徵（男性）", EXTRAS_M, "man"),
    ("outfit_f", "穿搭（女性）", OUTFITS_F, "woman"),
    ("outfit_m", "穿搭（男性）", OUTFITS_M, "man"),
    ("expression", "表情", EXPRESSIONS, None),
    ("setting", "場景", SETTINGS, None),
    ("shot", "鏡頭", SHOTS, None),
]
# What "any" means for hair colour, eyes and skin depends on the origin, so a random Taiwanese person is not given blue eyes
# and a random Black person is not given fair skin. A pool the user narrowed is used as picked, whatever the origin.
_DARK = {"hair_color": ["黑色", "深棕色", "栗色"], "eyes": ["深褐色", "淺褐色"]}
ORIGIN_DEFAULTS = {
    "台灣人": {**_DARK, "skin": ["白皙", "自然膚色"]},
    "日本人": {**_DARK, "skin": ["白皙", "自然膚色"]},
    "韓國人": {**_DARK, "skin": ["白皙", "自然膚色"]},
    "東南亞": {**_DARK, "skin": ["自然膚色", "小麥色"]},
    "印度／南亞": {**_DARK, "skin": ["自然膚色", "小麥色", "深膚色"]},
    "黑人": {**_DARK, "skin": ["深膚色"]},
    "中東": {"hair_color": ["黑色", "深棕色", "栗色"], "eyes": ["深褐色", "淺褐色", "琥珀色", "綠色"],
             "skin": ["自然膚色", "小麥色"]},
    "拉丁裔": {"hair_color": ["黑色", "深棕色", "栗色", "紅棕"], "eyes": ["深褐色", "淺褐色", "琥珀色"],
            "skin": ["自然膚色", "小麥色"]},
}  # fmt: skip
POOLS = {key: choices for key, _, choices, _ in TRAITS}
TRAIT_NAMES = {key: name for key, name, _, _ in TRAITS}


def labels(key):
    return [label for label, _ in POOLS[key]]


def _pick_from(key, wanted, rng):
    """One (label, phrase) of pool `key`, from the labels in `wanted` (nothing wanted = the whole pool). Unknown labels are
    an error, so a typo or a stale page never silently becomes "anything"."""
    pool = POOLS[key]
    if wanted:
        by_label = dict(pool)
        unknown = [w for w in wanted if w not in by_label]
        if unknown:
            raise gc.UsageError(f"{TRAIT_NAMES[key]}沒有這個選項：{'、'.join(unknown)}")
        pool = [(w, by_label[w]) for w in wanted]
    return rng.choice(pool)


def _age_for(gender, phrase):
    """The age phrases are written for a woman ("in her ..."); a man gets "his"."""
    return phrase if gender == "woman" else phrase.replace(" her ", " his ")


def roll(count, choices=None, genders=None, rng=None):
    """Draw `count` characters. `choices` maps a trait key to the labels the user allows (missing or empty = any),
    `genders` is the list of allowed gender labels (empty = both). Returns a list of
    {"summary": 中文摘要, "prompt": English prompt line, "traits": {key: label}}; no two prompts are the same."""
    count = int(count)
    if not 1 <= count <= MAX_PEOPLE:
        raise gc.UsageError(f"一次產生 1～{MAX_PEOPLE} 位，現在是 {count}")
    choices = choices or {}
    unknown_keys = [k for k in choices if k not in POOLS]
    if unknown_keys:
        raise gc.UsageError(f"沒有這些特徵：{'、'.join(unknown_keys)}")
    rng = rng or random.SystemRandom()
    gender_pool = [g for g in GENDERS if not genders or g[0] in genders]
    if not gender_pool:
        raise gc.UsageError("性別沒有可選的選項")
    people, seen = [], set()
    for _ in range(count * 20):
        if len(people) == count:
            break
        gender_label, gender = rng.choice(gender_pool)
        traits, phrases = {}, {}
        for key, _name, _pool, only in TRAITS:
            if only and only != gender:
                continue
            wanted = choices.get(key) or ORIGIN_DEFAULTS.get(traits.get("origin"), {}).get(key)
            label, phrase = _pick_from(key, wanted, rng)
            traits[key] = label
            phrases[key] = _age_for(gender, phrase) if key == "age" else phrase
        origin = phrases.pop("origin")
        age, shot = phrases.pop("age"), phrases.pop("shot")
        details = [p for p in phrases.values() if p]
        prompt = ", ".join([f"1{gender}", f"{origin} {gender}", age, *details, shot])
        if prompt in seen:  # a narrow pool can repeat itself; ask again instead of returning twins
            continue
        seen.add(prompt)
        summary = "、".join([gender_label, *[traits[k] for k in traits if traits[k] != "沒有特別特徵"]])
        people.append({"summary": summary, "prompt": prompt, "traits": {"gender": gender_label, **traits}})
    if len(people) < count:
        raise gc.UsageError(f"你選的特徵太少，湊不出 {count} 位不同的人（只有 {len(people)} 種）：請放寬一些選項")
    return people


def prompt_lines(people):
    """The batch box content: one English prompt per line."""
    return "\n".join(p["prompt"] for p in people)


def zh_lines(people):
    """One line per person for the local Qwen (persona_rewrite): the Chinese description and the drawn English tags as the
    reference it must keep, to be turned into Pony tags and Z-Image sentences."""
    return "\n".join(f"成年人物，{p['summary'].replace('、', '，')}。Reference tags: {p['prompt']}" for p in people)


def summary_table(people):
    """A Markdown table for the page: number, Chinese summary."""
    rows = ["| # | 這位的特徵 |", "|---|---|"]
    rows += [f"| {i} | {p['summary']} |" for i, p in enumerate(people, 1)]
    return "\n".join(rows)
