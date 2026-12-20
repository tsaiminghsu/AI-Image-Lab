"""chat_images: a picture reaches the Qwen chat only after the model has judged it fit, one per message, and never again
from the history."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import chat_images as ci  # noqa: E402
import image_batch  # noqa: E402
import prompt_chat as pc  # noqa: E402


def _file(tmp_path, name="a.png", size=10):
    path = tmp_path / name
    path.write_bytes(b"x" * size)
    return str(path)


def _fit(path, allow_photoreal=False):
    return {"unsuitable": False, "reason": "none", "scene": "一位女性站在窗邊"}


def _enc(path):
    return "BASE64:" + os.path.basename(path)


def test_the_chat_box_gives_text_and_files_in_either_shape():
    assert ci.split_message("你好 ") == ("你好", [])
    assert ci.split_message(None) == ("", [])
    assert ci.split_message({"text": " 看圖 ", "files": ["a.png", {"path": "b.png"}, {"nope": 1}, 3]}) == (
        "看圖", ["a.png", "b.png"])  # fmt: skip


def test_no_picture_means_no_check_and_no_images(tmp_path):
    def describe(path, allow_photoreal=False):
        raise AssertionError("no picture: nothing to judge")

    assert ci.prepare([], describe=describe) == [] and ci.prepare(None, describe=describe) == []


def test_a_fit_picture_is_encoded(tmp_path):
    assert ci.prepare([_file(tmp_path)], describe=_fit, encode=_enc) == ["BASE64:a.png"]


def test_a_png_with_non_image_extension_is_accepted_by_magic_bytes(tmp_path):
    renamed = tmp_path / "pasted.bin"
    renamed.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 20)
    assert ci.prepare([str(renamed)], describe=_fit, encode=_enc) == ["BASE64:pasted.bin"]


def test_only_one_picture_per_message(tmp_path):
    with pytest.raises(pc.ChatError, match="最多附 1 張"):
        ci.prepare([_file(tmp_path, "a.png"), _file(tmp_path, "b.png")], describe=_fit, encode=_enc)


def test_other_files_and_big_or_missing_files_are_refused_before_any_model_call(tmp_path):
    def describe(path, allow_photoreal=False):
        raise AssertionError("refused before the model is asked")

    with pytest.raises(pc.ChatError, match="只能附圖片"):
        ci.prepare([_file(tmp_path, "notes.txt")], describe=describe)
    with pytest.raises(pc.ChatError, match="超過"):
        ci.prepare([_file(tmp_path, "big.png", ci.MAX_BYTES + 1)], describe=describe)
    with pytest.raises(pc.ChatError, match="讀不到"):
        ci.prepare([str(tmp_path / "gone.png")], describe=describe)


@pytest.mark.parametrize("reason", sorted(image_batch.UNSUITABLE_REASONS))
def test_an_unsuitable_picture_is_blocked_with_its_reason_and_never_encoded(tmp_path, reason):
    def describe(path, allow_photoreal=False):
        return {"unsuitable": True, "reason": reason, "scene": ""}

    def encode(path):
        raise AssertionError("a refused picture is never encoded")

    with pytest.raises(pc.ChatBlocked) as info:
        ci.prepare([_file(tmp_path)], describe=describe, encode=encode)
    assert image_batch.UNSUITABLE_REASONS[reason] in str(info.value) and "沒有送出" in str(info.value)


def test_the_declaration_is_passed_on_and_the_hint_shows_only_when_it_could_help(tmp_path):
    seen = []

    def describe(path, allow_photoreal=False):
        seen.append(allow_photoreal)
        return {"unsuitable": True, "reason": "real_person", "scene": ""}

    with pytest.raises(pc.ChatBlocked) as strict:
        ci.prepare([_file(tmp_path)], describe=describe)
    with pytest.raises(pc.ChatBlocked) as loose:
        ci.prepare([_file(tmp_path)], describe=describe, allow_photoreal=True)
    assert seen == [False, True]
    assert "勾選" in str(strict.value) and "勾選" not in str(loose.value)  # the hint is for the strict mode only


def test_chat_attaches_the_pictures_to_this_message_only_and_trims_the_history():
    seen = []

    class Reply:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "好"}}

    class Tags:
        status_code = 200

        def json(self):
            return {"models": [{"name": "m"}]}

    def post(url, json=None, timeout=None):
        seen.append(json)
        return Reply()

    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i} " + "字" * 120} for i in range(10)]
    kw = dict(model="m", post=post, get=lambda *a, **k: Tags(), starter=None, num_ctx=4096)
    pc.chat(history, "看圖", images=["AAA"], **kw)
    pc.chat(history, "不看圖", **kw)
    with_image, without = seen
    assert with_image["messages"][-1] == {"role": "user", "content": "看圖", "images": ["AAA"]}
    assert "images" not in without["messages"][-1] and len(without["messages"]) == 1 + pc.MEMORY_MESSAGES + 1
    # the picture's share of the context is taken from the history: fewer, and the newest, messages go along
    sent = with_image["messages"][1:-1]
    assert 0 < len(sent) < 10 and sent[-1]["content"].startswith("msg 9")


def test_the_attach_mark_is_not_sent_back_as_history():
    history = [
        {"role": "user", "content": f"{pc.ATTACH_MARK} 這張的光線怎麼樣"},
        {"role": "assistant", "content": "偏冷。"},
    ]
    assert pc.clean_history(history)[0] == {"role": "user", "content": "這張的光線怎麼樣"}


def test_a_bubble_with_a_picture_part_gives_the_model_only_its_text():
    """The GUI shows the attached picture in the bubble; Gradio hands it back as a file part next to the text part."""
    history = [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"path": "x.png"}, "alt_text": None},
                {"type": "text", "text": f"{pc.ATTACH_MARK} 光線怎麼樣"},
            ],
        },
        {"role": "assistant", "content": "偏冷。"},
    ]
    assert pc.clean_history(history)[0] == {"role": "user", "content": "光線怎麼樣"}


def test_the_gui_chat_box_takes_a_picture_and_the_declaration_reaches_the_handler():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    assert "pz_chat_msg = gr.MultimodalTextbox(" in flat and 'file_types=["image"]' not in flat
    assert flat.count("pz_qwen, pz_chat_photoreal,") == 1  # one list of inputs ...
    assert flat.count("pz_chat_send, inputs=_chat_inputs") == 3  # ... for the send button, Enter and the fix button
    body = flat.split("def pz_chat_send(", 1)[1].split("def _last_settings", 1)[0]
    assert "chat_images.prepare(picture_paths, allow_photoreal=bool(photoreal))" in body
    assert "images=images" in body and "ATTACH_MARK" in body


@pytest.mark.parametrize("reason", image_batch.REASON_CODES)
def test_a_refusal_never_depends_on_its_label_being_present(tmp_path, monkeypatch, reason):
    """A label commented out of UNSUITABLE_REASONS broke the chat with a KeyError; the refusal must still be a refusal."""
    monkeypatch.setattr(image_batch, "UNSUITABLE_REASONS", {})

    def describe(path, allow_photoreal=False):
        return image_batch.parse_description(f'{{"unsuitable": true, "reason": "{reason}", "scene": ""}}')

    with pytest.raises(pc.ChatBlocked) as info:
        ci.prepare([_file(tmp_path)], describe=describe, encode=lambda p: "never")
    assert "沒有送出" in str(info.value) and reason in str(info.value)


def test_a_refusal_shows_qwens_own_reply_in_the_message(tmp_path):
    def describe(path, allow_photoreal=False):
        return {
            "unsuitable": True,
            "reason": "explicit",
            "scene": "",
            "raw": '{"unsuitable": true, "reason": "explicit"}',
        }

    with pytest.raises(pc.ChatBlocked) as info:
        ci.prepare([_file(tmp_path)], describe=describe, encode=lambda p: "never")
    assert "Qwen 的原始回覆" in str(info.value) and '"explicit"' in str(info.value)


def test_an_agent_answer_with_picture_previews_keeps_only_its_text_for_history():
    """gui._agent_turn puts the pictures under the text as {"path": ...} parts; the model must never get them back."""
    history = [
        {"role": "user", "content": "畫一張窗邊的女人"},
        {"role": "assistant", "content": ["完成。", {"path": "a.png"}, {"type": "file", "file": {"path": "b.png"}}]},
    ]
    assert pc.clean_history(history)[-1] == {"role": "assistant", "content": "完成。"}
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    assert '[text, *({"path": p} for p in previews)] if previews else text' in flat


def test_the_folder_of_the_agents_pictures_is_served_so_their_previews_can_show():
    """Gradio refuses a file outside allowed_paths and the whole answer is lost; the agent's runs folder must be listed."""
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    assert (
        'os.path.abspath(os.path.join(AGENT_ROOT, "runs"))'
        in flat.split("allowed_paths=[", 1)[1].split("]", 1)[0] + "]"
    )


def test_agent_turn_encodes_checked_attachments_and_passes_images_to_qa_run():
    path = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")
    flat = " ".join(open(path, encoding="utf-8").read().split())
    body = flat.split("def _agent_turn(", 1)[1].split("def agent_stop", 1)[0]
    add_pos = body.index("tools.add_picture(path)")
    enc_pos = body.index("auto_inpaint._small_jpeg(path)")
    assert add_pos < enc_pos  # picture must pass the check before it is encoded
    assert "images=encoded_images or None" in body
