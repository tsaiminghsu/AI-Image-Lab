"""model_ranking: the order of the installed models and which one is recommended."""

import chat_target as ct
import model_ranking as mr
import prompt_chat as pc
import pytest

ALL = {m.key for m in mr.MODELS}


@pytest.mark.parametrize("kind", [mr.IMAGE, mr.VIDEO])
def test_what_may_not_be_used_commercially_comes_last(kind):
    tiers = [m.tier for m in mr.ranked(kind, ALL)]
    assert tiers == sorted(tiers) and tiers[-1] == mr.NOT_COMMERCIAL


def test_the_rows_stand_in_tier_order_and_name_real_targets():
    for kind in (mr.IMAGE, mr.VIDEO):
        tiers = [m.tier for m in mr.MODELS if m.kind == kind]
        assert tiers == sorted(tiers)
    assert ALL - {"svd"} <= set(ct.TARGETS)


def test_the_licences_already_decided_in_the_project():
    tier = {m.key: m.tier for m in mr.MODELS}
    assert tier["zimage"] == mr.COMMERCIAL
    assert tier["qwen_image"] == tier["pony"] == tier["svd"] == mr.NOT_COMMERCIAL
    assert [k for k, t in tier.items() if t == mr.COMMERCIAL] == ["zimage"]


@pytest.mark.parametrize(
    ("message", "key"),
    [
        ("海邊的女生", "zimage"),
        ("商用廣告圖", "zimage"),
        ("快速出一張草稿", "sdxl"),
        ("讓她動起來的影片", "h3"),
    ],
)
def test_the_request_decides_the_recommendation(message, key):
    assert mr.recommend(message, have=ALL)[0].key == key


def test_a_non_commercial_model_is_never_recommended_while_another_is_installed():
    for message in ("海邊", "快速草稿", "影片", "最真實的臉"):
        assert mr.recommend(message, have=ALL)[0].tier != mr.NOT_COMMERCIAL


def test_commercial_wishes_hold_until_taken_back():
    earlier = ["這是客戶要商用的"]
    assert mr.recommend("快一點", earlier, have=ALL)[0].key == "zimage"
    assert mr.recommend("快一點，不用商用", earlier, have=ALL)[0].key == "sdxl"


def test_a_commercial_request_never_gets_a_model_that_forbids_it():
    pick, why = mr.recommend("商用圖", have={"qwen_image", "pony"})
    assert pick is None and "不能商用" in why
    pick, why = mr.recommend("商用影片", have=ALL)
    assert pick.key == "h3" and "先確認授權" in why


def test_only_installed_models_are_recommended():
    assert mr.recommend("海邊", have={"pony", "qwen_image"})[0].key == "qwen_image"
    assert mr.recommend("海邊", have=set())[0] is None


def test_the_table_lists_both_kinds_in_order():
    text = mr.table(ALL)
    assert text.index("Z-Image") < text.index("Juggernaut") < text.index("Qwen-Image") < text.index("MiniMax H3")
    assert text.index("MiniMax H3") < text.index("| SVD |") and "不是法律意見" in text


def test_the_dropdown_offers_the_recommendation():
    assert ("🏆 自動推薦", ct.RECOMMEND) in ct.target_choices() or not ct.installed()


class Reply:
    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": "```prompt\nA woman by the sea.\n```"}}


class Tags:
    status_code = 200

    def json(self):
        return {"models": [{"name": "m"}]}


@pytest.mark.parametrize(("message", "kw"), [("海邊", {"target": "recommend"}), ("自動推薦，海邊", {})])
def test_the_chat_uses_the_recommended_model_and_says_so(monkeypatch, message, kw):
    monkeypatch.setattr(mr, "installed", lambda *a: ALL)
    sent, info = [], {}

    def post(url, json, timeout):
        sent.append(json["messages"])
        return Reply()

    pc.chat([], message, model="m", post=post, get=lambda *a, **k: Tags(), starter=None, info=info, **kw)
    assert "Z-Image Turbo" in sent[0][0]["content"]
    note = pc.recommend_note(info)
    assert "推薦模型：Z-Image Turbo" in note and "可商用" in note
    assert pc.clean_history([{"role": "assistant", "content": "好" + note}]) == [{"role": "assistant", "content": "好"}]
