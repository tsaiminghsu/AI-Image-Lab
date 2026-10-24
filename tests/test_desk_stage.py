"""The director desk's stage: the Qwen window's helpers (desk_chat), the data the timeline markup carries for the page
script (playhead, shot list, transport bar) and a guard against a GUI component hiding an imported module."""

import ast
import os
import re

import desk_chat as dk
import director as d
import prompt_chat as pc
import pytest

GUI = os.path.join(os.path.dirname(__file__), "..", "training", "gui.py")


def block(kind, body):
    return f"```{kind}\n{body}\n```"


def test_the_last_block_of_a_kind_is_used_and_lines_are_capped():
    text = block("text", "舊的") + "\n再想想\n" + block("text", "  今天跟她去哪？  ")
    assert dk.extract_lines(text, "text") == ["今天跟她去哪？"]
    assert dk.extract_lines(block("title", "一起去約會\n三個地方\n第三行不要"), "title") == ["一起去約會", "三個地方"]
    assert dk.extract_lines(block("ending", "x" * 100), "ending") == ["x" * dk.MAX_LINE_CHARS]
    assert dk.extract_lines("沒有區塊", "text") == [] and dk.extract_lines(None, "text") == []
    assert dk.extract_lines(block("title", "\n \n"), "title") == []  # an empty block says nothing
    with pytest.raises(ValueError):
        dk.extract_lines("x", "prompt")


def test_the_context_names_the_clips_the_text_track_and_the_cards():
    clips = [("a.mp4", 5.2, "硬切"), ("b.png", 3.0, "疊化 0.5 秒")]
    text = dk.context(clips, [{"text": "嗨", "start": 0, "end": 2}], ("一起去約會", ""), None, 8.2)
    assert "2 clips, about 8.2 s" in text and "1. a.mp4 - 5.2 s - 硬切" in text and "2. b.png - 3.0 s" in text
    assert '"嗨" 0-2 s' in text and "Title card: 一起去約會" in text and "Ending card: none" in text
    assert "empty" in dk.context(clips, [], None, None, 8.2).split("Text track: ")[1]
    assert "no clips" in dk.context([], [], None, None, 0)
    many = dk.context([(f"{i}.mp4", 1.0, "硬切") for i in range(30)], [], None, None, 30)
    assert "and 18 more clips" in many and "12. 11.mp4" in many and "13." not in many


def test_the_desk_format_replaces_the_picture_block_format_in_the_system_prompt(monkeypatch):
    sent = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "好"}}

    class Models:
        status_code = 200

        def json(self):
            return {"models": [{"name": "m"}]}

    def post(url, json=None, timeout=None):
        sent.append(json["messages"][0]["content"])
        return Reply()

    monkeypatch.setattr(pc, "SYSTEM", "")
    kw = dict(model="m", post=post, get=lambda url, timeout=None: Models(), starter=None)
    pc.chat([], "你好", system_extra="CTX", format_text=dk.FORMAT, **kw)
    assert sent[-1] == dk.FORMAT + "\n\nCTX" and pc.BLOCK_FORMAT not in sent[-1]
    pc.chat([], "你好", **kw)
    assert sent[-1] == pc.BLOCK_FORMAT  # the picture chat is unchanged


def segs_for(timeline):
    return d.layout(timeline, {})


def test_every_main_track_clip_carries_what_the_page_script_needs():
    timeline = [
        {"name": "a<b>.mp4", "transition": "硬切", "kind": "video", "source_seconds": 5.0, "trim_in": 1.0,
         "trim_out": 3.0, "thumb": "/t/a.jpg"},
        {"name": "p.png", "transition": "疊化 0.5 秒", "kind": "image", "seconds": 2.0},
    ]  # fmt: skip
    segs, total = segs_for(timeline)
    html = d.timeline_html(segs, total, None, None, 0, lambda p: "/f" + p)
    first = re.search(r'<div class="dk-b [^"]*dk-v1[^"]*"[^>]*data-index="0"[^>]*>', html).group(0)
    assert 'data-kind="video"' in first and 'data-name="a&lt;b&gt;.mp4"' in first and 'data-trans="硬切"' in first
    assert 'data-trim-in="1.000"' in first and 'data-trim-out="3.000"' in first and 'data-thumb="/f/t/a.jpg"' in first
    second = re.search(r'<div class="dk-b [^"]*dk-v1[^"]*"[^>]*data-index="1"[^>]*>', html).group(0)
    assert 'data-kind="image"' in second and 'data-trim-in="0.000"' in second and 'data-trans="疊化 0.5 秒"' in second


def test_the_timeline_has_a_playhead_a_timecode_and_a_split_at_the_playhead_button():
    segs, total = segs_for([{"name": "a", "transition": "硬切", "kind": "video"}])
    html = d.timeline_html(segs, total)
    assert 'class="dk-playhead"' in html and 'class="dk-tc"' in html and 'class="dk-inner"' in html
    assert any(action == "split-ph" for action, _, _ in d.TOOLBAR) and 'data-dk="split-ph"' in html
    assert 'class="dk-lane dk-ruler"' in html  # the ruler is what the page drags the playhead on


def gui_tree():
    return ast.parse(open(GUI, encoding="utf-8").read())


def test_no_gui_component_is_named_like_an_imported_module():
    tree = gui_tree()
    modules = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules |= {a.asname or a.name for a in node.names}
    assigned = set()

    class Walk(ast.NodeVisitor):
        def visit_FunctionDef(self, node):  # names inside functions are local
            pass

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store):
                assigned.add(node.id)

    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            Walk().visit(node)
    clashes = sorted(modules & assigned)
    # "desk_chat = gr.Chatbot" once replaced the desk_chat module: every call into it then failed at run time
    assert not clashes, f"these names are both imported modules and reassigned in gui.py: {clashes}"


def test_the_desk_layout_has_the_stage_pieces_the_script_looks_for():
    src = open(GUI, encoding="utf-8").read()
    for needle in ('elem_id="dk-source"', 'elem_id="dk-program"', 'elem_id="dk-transport"', 'elem_id="dk-shots"',
                   'elem_id="desk-chat-msg"', 'elem_id="desk-chat-send"', "js_on_load=DESK_STAGE_JS"):  # fmt: skip
        assert needle in src, needle
    for tab_id in (
        "shots",
        "media",
        "import",
        "source",
        "program",
        "clip",
        "text",
        "overlay",
        "sfx",
        "cards",
        "music",
        "qwen",
    ):
        assert f'id="{tab_id}"' in src, tab_id
    # the finished cut goes to the program monitor, which is brought to the front
    assert "outputs=[desk_program, cut_info, cut_log, desk_monitor_tabs]" in src
    # the page script finds the left tabs by their text
    for label in ("'素材'", "'來源'"):
        assert label in src
