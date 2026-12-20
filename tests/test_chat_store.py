"""chat_store: the Qwen panel's chat survives a page reload and a GUI restart - saved after every turn, loaded back in the
shape the page takes, its pictures kept outside Gradio's temp cache, and a broken file never breaks the page."""

import datetime
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import chat_store as cs  # noqa: E402
import prompt_chat as pc  # noqa: E402


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / "chats"
    monkeypatch.setattr(cs, "ROOT", str(folder))
    monkeypatch.setattr(cs, "_COPIED", {})
    return folder


def _picture(folder, name="up.png", data=b"\x89PNG fake"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    return str(path)


def _gradio(role, *parts):
    """A message as Gradio 6 hands it to a handler (Chatbot.preprocess): a list of typed parts."""
    content = []
    for p in parts:
        if isinstance(p, str):
            content.append({"type": "text", "text": p})
        else:
            content.append({"type": "file", "file": {"path": p["path"], "url": None}, "alt_text": None})
    return {"role": role, "metadata": None, "content": content, "options": None}


def test_a_chat_comes_back_as_it_was_saved(root, tmp_path):
    upload = _picture(tmp_path / "gradio-temp")
    history = [
        _gradio("user", {"path": upload}, f"{pc.ATTACH_MARK} 這張的光線怎麼改"),
        _gradio("assistant", "建議改成側光。"),
        _gradio("user", "那直式呢"),
        _gradio("assistant", "可以。"),
    ]
    chat_id = cs.new_id()
    cs.save(chat_id, history)
    loaded = cs.load(chat_id)

    assert [m["role"] for m in loaded] == ["user", "assistant", "user", "assistant"]
    first = loaded[0]["content"]
    assert isinstance(first[0], dict) and first[1] == f"{pc.ATTACH_MARK} 這張的光線怎麼改"
    assert os.path.dirname(first[0]["path"]) == os.path.abspath(cs.files_dir())  # the copy, not the temp upload
    assert loaded[1:] == [{"role": "assistant", "content": "建議改成側光。"}, {"role": "user", "content": "那直式呢"},
                          {"role": "assistant", "content": "可以。"}]  # fmt: skip
    # what Qwen gets from the reloaded chat is what it got before the reload
    assert pc.clean_history(loaded) == pc.clean_history(history)


def test_the_shapes_the_gui_itself_yields_are_saved_too(root):
    history = [{"role": "user", "content": "嗨"}, {"role": "assistant", "content": ["好的", {"path": "nowhere.png"}]}]
    cs.save(cs.new_id(), history)
    chat_id = cs.current()
    assert cs.load(chat_id) == [{"role": "user", "content": "嗨"},
                                {"role": "assistant", "content": f"好的\n{cs.MISSING_PICTURE}"}]  # fmt: skip


def test_an_unfinished_turn_leaves_no_thinking_bubble_but_a_refusal_stays(root):
    history = [
        _gradio("user", "第一句"),
        _gradio("assistant", f"{pc.BLOCKED_MARK} 你的訊息沒有送出：……"),
        _gradio("user", "第二句"),
        _gradio("assistant", f"{pc.THINKING_MARK} Qwen 執行中：第 3/12 步"),
    ]
    chat_id = cs.new_id()
    saved = cs.save(chat_id, history)
    assert [m["content"] for m in saved] == ["第一句", f"{pc.BLOCKED_MARK} 你的訊息沒有送出：……", "第二句"]
    assert pc.clean_history(cs.load(chat_id)) == [{"role": "user", "content": "第二句"}]


def test_a_picture_is_copied_once(root, tmp_path):
    a = _picture(tmp_path / "t1", "a.png", b"same bytes")
    b = _picture(tmp_path / "t2", "b.png", b"same bytes")
    cs.save(cs.new_id(), [_gradio("user", {"path": a}, "x"), _gradio("user", {"path": b}, "y")])
    assert len(os.listdir(cs.files_dir())) == 1
    os.remove(a)  # the temp cache is gone after a reboot; the saved chat still has its picture
    chat_id = cs.current()
    assert all(os.path.isfile(m["content"][0]["path"]) for m in cs.load(chat_id))


def test_a_picture_that_is_gone_becomes_a_line_of_text(root, tmp_path):
    upload = _picture(tmp_path / "t")
    chat_id = cs.new_id()
    cs.save(chat_id, [_gradio("user", {"path": upload}, "看圖")])
    for name in os.listdir(cs.files_dir()):
        os.remove(os.path.join(cs.files_dir(), name))
    assert cs.load(chat_id) == [{"role": "user", "content": f"{cs.MISSING_PICTURE}\n看圖"}]


def test_a_broken_file_loads_as_an_empty_chat(root, monkeypatch):
    recorded = []
    monkeypatch.setattr(cs.error_log, "record", lambda where, exc, **kw: recorded.append(where))
    chat_id = cs.new_id()
    root.mkdir(parents=True)
    (root / f"{chat_id}.json").write_text("{not json", encoding="utf-8")
    assert cs.load(chat_id) == []
    assert recorded == ["chat_store"]
    assert cs.load(cs.new_id()) == []  # never saved: empty, not an error


def test_an_empty_chat_is_not_written_and_a_new_chat_clears_current(root):
    chat_id = cs.new_id()
    assert cs.save(chat_id, []) == []
    assert not root.exists() or not os.listdir(root)
    cs.save(chat_id, [_gradio("user", "hi")])
    assert cs.current() == chat_id
    cs.set_current(None)
    assert cs.current() is None
    cs.set_current(chat_id)
    assert cs.current() == chat_id


def test_only_chat_ids_reach_the_disk(root):
    for bad in ("../../secrets", "x.json", "", None, "20261108-120000-zzzz"):
        assert not cs.valid_id(bad)
    with pytest.raises(ValueError):
        cs.set_current("../current")
    with pytest.raises(ValueError):
        cs.save("../escape", [_gradio("user", "hi")])


def test_the_list_shows_the_newest_first_with_the_first_question(root):
    times = iter([1_700_000_000, 1_700_000_100])
    older, newer = cs.new_id(lambda: 1_700_000_000), cs.new_id(lambda: 1_700_000_100)
    cs.save(older, [_gradio("user", "一個很長很長很長很長很長很長很長很長很長的問題"), _gradio("assistant", "a")],
            now=lambda: next(times))  # fmt: skip
    cs.save(newer, [_gradio("user", {"path": "gone.png"}, f"{pc.ATTACH_MARK} 第二段")], now=lambda: next(times))
    rows = cs.list_chats()
    assert [chat_id for _, chat_id in rows] == [newer, older]
    assert "第二段（1 則）" in rows[0][0] and pc.ATTACH_MARK not in rows[0][0]
    assert "…（2 則）" in rows[1][0]
    data = json.loads((root / f"{older}.json").read_text(encoding="utf-8"))
    assert data["id"] == older and data["created"] == data["updated"]


def test_agent_and_chat_modes_keep_separate_current_and_lists(root):
    agent_id = cs.new_id(lambda: 1_700_000_000)
    chat_id = cs.new_id(lambda: 1_700_000_100)
    cs.save(agent_id, [_gradio("user", "幫我查狀態")], mode="agent", now=lambda: 1_700_000_000)
    cs.save(chat_id, [_gradio("user", "寫一個海邊夕陽 prompt")], mode="chat", now=lambda: 1_700_000_100)

    assert cs.current(mode="agent") == agent_id
    assert cs.current(mode="chat") == chat_id
    assert cs.chat_mode(agent_id) == "agent"
    assert cs.chat_mode(chat_id) == "chat"

    assert [e["id"] for e in cs.list_entries(mode="agent")] == [agent_id]
    assert [e["id"] for e in cs.list_entries(mode="chat")] == [chat_id]
    assert [e["id"] for e in cs.list_entries()] == [chat_id, agent_id]

    # Starting a new chat in pure chat mode must leave agent's current chat untouched.
    cs.set_current(None, mode="chat")
    assert cs.current(mode="chat") is None
    assert cs.current(mode="agent") == agent_id


def test_legacy_files_without_mode_and_old_current_json_upgrade_safely(root):
    root.mkdir(parents=True)
    legacy_id = cs.new_id(lambda: 1_700_000_000)
    (root / f"{legacy_id}.json").write_text(
        json.dumps(
            {
                "id": legacy_id,
                "created": "2026-12-20 09:00:00",
                "updated": "2026-12-20 09:00:00",
                "messages": [{"role": "user", "content": "舊對話"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (root / "current.json").write_text(json.dumps({"id": legacy_id}), encoding="utf-8")

    assert cs.chat_mode(legacy_id) is None
    assert cs.current(mode="agent") == legacy_id
    assert cs.current(mode="chat") is None
    assert cs.list_entries(mode="agent") == []
    assert [e["id"] for e in cs.list_entries(mode="agent", include_legacy=True)] == [legacy_id]
    assert [e["id"] for e in cs.list_entries(mode="chat", include_legacy=True)] == [legacy_id]
    assert cs.list_entries(mode="chat") == []


def test_delete_removes_chat_and_clears_only_its_pointers(root):
    agent_id = cs.new_id(lambda: 1_700_000_000)
    chat_id = cs.new_id(lambda: 1_700_000_100)
    cs.save(agent_id, [_gradio("user", "agent msg")], mode="agent", now=lambda: 1_700_000_000)
    cs.save(chat_id, [_gradio("user", "chat msg")], mode="chat", now=lambda: 1_700_000_100)

    assert cs.delete(chat_id) is True
    assert cs.delete(chat_id) is False
    assert cs.current(mode="chat") is None
    assert cs.current(mode="agent") == agent_id
    with pytest.raises(ValueError):
        cs.delete("../escape")


def test_group_entries_buckets_dates_like_modern_ai_sidebars():
    today = datetime.date(2026, 12, 20)
    entries = [
        {"id": "a", "date": "2026-12-20"},
        {"id": "b", "date": "2026-12-19"},
        {"id": "c", "date": "2026-12-15"},
        {"id": "d", "date": "2026-12-01"},
        {"id": "e", "date": "2026-10-01"},
    ]
    grouped = cs.group_entries(entries, today=today)
    assert [(label, [x["id"] for x in items]) for label, items in grouped] == [
        ("今天", ["a"]),
        ("昨天", ["b"]),
        ("最近 7 天", ["c"]),
        ("最近 30 天", ["d"]),
        ("更早", ["e"]),
    ]
