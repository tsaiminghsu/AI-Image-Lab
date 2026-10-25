from pathlib import Path

from fastapi.testclient import TestClient

from conftest import sha


def open_folder(client: TestClient, folder: Path) -> dict:
    r = client.post("/api/folder/open", json={"root": str(folder)})
    assert r.status_code == 200, r.text
    return r.json()


def items_by_rel(data: dict) -> dict:
    return {i["rel"]: i for i in data["items"]}


def test_scan_statuses_and_counts(client, folder):
    data = open_folder(client, folder)
    items = items_by_rel(data)
    assert list(items) == [
        "10_ruoxi/g_sub.png",
        "a_captioned.png",
        "b_nocaption.jpg",
        "c_empty.webp",
        "d_bom.png",
        "e_badenc.png",
        "f_dup.jpg",
        "f_dup.png",
    ]
    assert items["a_captioned.png"]["status"] == "captioned"
    assert items["b_nocaption.jpg"]["status"] == "uncaptioned"
    assert items["c_empty.webp"]["status"] == "uncaptioned"
    assert items["d_bom.png"]["caption"] == "bom tag, outdoors"
    assert items["e_badenc.png"]["status"] == "read_error"
    assert items["f_dup.png"]["status"] == items["f_dup.jpg"]["status"] == "conflict"
    assert items["10_ruoxi/g_sub.png"]["dir"] == "10_ruoxi"
    assert data["counts"] == {"total": 8, "captioned": 3, "uncaptioned": 2, "problem": 3}


def test_save_writes_same_name_txt_atomically_and_backs_up(client, folder, tmp_path, image_hashes):
    item = items_by_rel(open_folder(client, folder))["a_captioned.png"]
    r = client.put(
        "/api/caption",
        json={"root": str(folder), "rel": "a_captioned.png", "text": "  new caption, 1girl \n", "etag": item["etag"]},
    )
    assert r.status_code == 200, r.text
    assert (folder / "a_captioned.txt").read_text(encoding="utf-8") == "new caption, 1girl"
    backups = list((tmp_path / "appdata" / "backups").rglob("a_captioned.png.*.txt"))
    assert [b.read_text(encoding="utf-8") for b in backups] == ["photo of ruoxi, 1girl, smile"]
    assert not list(folder.glob(".*.tmp"))
    assert {str(p): sha(Path(p)) for p in image_hashes} == image_hashes


def test_save_creates_txt_for_uncaptioned_image(client, folder):
    open_folder(client, folder)
    r = client.put("/api/caption", json={"root": str(folder), "rel": "b_nocaption.jpg", "text": "x", "etag": "none"})
    assert r.status_code == 200
    assert r.json()["counts"]["captioned"] == 4
    assert (folder / "b_nocaption.txt").read_text(encoding="utf-8") == "x"


def test_empty_save_does_not_create_a_file(client, folder):
    open_folder(client, folder)
    r = client.put("/api/caption", json={"root": str(folder), "rel": "b_nocaption.jpg", "text": " ", "etag": "none"})
    assert r.status_code == 200
    assert not (folder / "b_nocaption.txt").exists()


def test_external_change_is_a_conflict_not_an_overwrite(client, folder):
    item = items_by_rel(open_folder(client, folder))["a_captioned.png"]
    (folder / "a_captioned.txt").write_text("edited elsewhere", encoding="utf-8")
    body = {"root": str(folder), "rel": "a_captioned.png", "text": "mine", "etag": item["etag"]}
    r = client.put("/api/caption", json=body)
    assert r.status_code == 409
    assert r.json()["detail"]["current_text"] == "edited elsewhere"
    assert (folder / "a_captioned.txt").read_text(encoding="utf-8") == "edited elsewhere"
    r = client.put("/api/caption", json={**body, "force": True})
    assert r.status_code == 200
    assert (folder / "a_captioned.txt").read_text(encoding="utf-8") == "mine"


def test_blocked_files_cannot_be_saved(client, folder):
    items = items_by_rel(open_folder(client, folder))
    before = (folder / "e_badenc.txt").read_bytes()
    for rel in ("e_badenc.png", "f_dup.png"):
        r = client.put(
            "/api/caption",
            json={"root": str(folder), "rel": rel, "text": "x", "etag": items[rel]["etag"], "force": True},
        )
        assert r.status_code == 400, rel
    assert (folder / "e_badenc.txt").read_bytes() == before
    assert not (folder / "f_dup.txt").exists()


def test_unknown_or_traversal_rel_is_rejected(client, folder, tmp_path):
    open_folder(client, folder)
    outside = tmp_path / "outside.png"
    for rel in ("../outside.png", str(outside), "notes.md", "a_captioned.txt"):
        r = client.put("/api/caption", json={"root": str(folder), "rel": rel, "text": "x", "etag": "none"})
        assert r.status_code == 404, rel
        assert client.get("/api/image", params={"root": str(folder), "rel": rel}).status_code == 404
    assert not (tmp_path / "outside.txt").exists()


def test_relative_root_is_rejected(client):
    r = client.post("/api/folder/open", json={"root": "dataset"})
    assert r.status_code == 400


def test_two_folders_do_not_mix(client, folder, tmp_path):
    from conftest import make_image

    other = tmp_path / "other"
    make_image(other / "a_captioned.png", "PNG")
    item = items_by_rel(open_folder(client, folder))["a_captioned.png"]
    open_folder(client, other)
    r = client.put(
        "/api/caption", json={"root": str(folder), "rel": "a_captioned.png", "text": "for folder", "etag": item["etag"]}
    )
    assert r.status_code == 200
    assert (folder / "a_captioned.txt").read_text(encoding="utf-8") == "for folder"
    assert not (other / "a_captioned.txt").exists()


def test_writes_require_guard_header_and_local_host(folder, tmp_path):
    from app.main import create_app

    app = create_app(data_dir=tmp_path / "appdata2", serve_frontend=False)
    bare = TestClient(app, base_url="http://127.0.0.1")
    assert bare.post("/api/folder/open", json={"root": str(folder)}).status_code == 403
    assert TestClient(app, base_url="http://evil.example").get("/api/health").status_code == 400


def test_transform_endpoint(client):
    r = client.post("/api/caption/transform", json={"text": "a, b", "op": {"kind": "add", "text": "c"}})
    assert r.json() == {"text": "a, b, c", "changed": True, "matches": None}
    r = client.post(
        "/api/caption/transform", json={"text": "a, b", "op": {"kind": "replace", "text": "A", "replacement": "z"}}
    )
    assert r.json() == {"text": "z, b", "changed": True, "matches": 1}
    r = client.post("/api/caption/transform", json={"text": "a", "op": {"kind": "remove", "text": ""}})
    assert r.status_code == 400


def test_batch_preview_then_apply(client, folder, image_hashes):
    items = items_by_rel(open_folder(client, folder))
    rels = ["a_captioned.png", "b_nocaption.jpg", "e_badenc.png", "f_dup.png", "10_ruoxi/g_sub.png"]
    op = {"kind": "add", "text": "ruoxi_trigger", "position": "start"}
    preview = client.post("/api/batch/preview", json={"root": str(folder), "rels": rels, "op": op}).json()["items"]
    rows = {r["rel"]: r for r in preview}
    assert rows["a_captioned.png"]["after"] == "ruoxi_trigger, photo of ruoxi, 1girl, smile"
    assert rows["b_nocaption.jpg"]["after"] == "ruoxi_trigger"
    assert rows["e_badenc.png"]["blocked"] and not rows["e_badenc.png"]["changed"]
    assert rows["f_dup.png"]["blocked"]
    # Nothing is written by a preview.
    assert not (folder / "b_nocaption.txt").exists()

    changed = [{"rel": r["rel"], "etag": r["etag"]} for r in preview if r["changed"]]
    assert {c["rel"] for c in changed} == {"a_captioned.png", "b_nocaption.jpg", "10_ruoxi/g_sub.png"}
    # One file changes after the preview: it must be skipped, not overwritten.
    (folder / "10_ruoxi" / "g_sub.txt").write_text("changed meanwhile", encoding="utf-8")
    result = client.post("/api/batch/apply", json={"root": str(folder), "op": op, "items": changed}).json()
    assert sorted(result["applied"]) == ["a_captioned.png", "b_nocaption.jpg"]
    assert [s["rel"] for s in result["skipped"]] == ["10_ruoxi/g_sub.png"]
    assert (folder / "10_ruoxi" / "g_sub.txt").read_text(encoding="utf-8") == "changed meanwhile"
    assert (folder / "b_nocaption.txt").read_text(encoding="utf-8") == "ruoxi_trigger"
    assert result["counts"]["captioned"] == 4
    assert items["a_captioned.png"]["etag"] != items_by_rel(result)["a_captioned.png"]["etag"]
    assert {p: sha(Path(p)) for p in image_hashes} == image_hashes


def test_batch_remove_and_replace(client, folder):
    open_folder(client, folder)
    rels = ["a_captioned.png", "d_bom.png"]
    for op in ({"kind": "remove", "text": "1girl"}, {"kind": "replace", "text": "outdoors", "replacement": "indoors"}):
        preview = client.post("/api/batch/preview", json={"root": str(folder), "rels": rels, "op": op}).json()["items"]
        items = [{"rel": r["rel"], "etag": r["etag"]} for r in preview if r["changed"]]
        client.post("/api/batch/apply", json={"root": str(folder), "op": op, "items": items})
    assert (folder / "a_captioned.txt").read_text(encoding="utf-8") == "photo of ruoxi, smile"
    # The BOM is gone after a rewrite.
    assert (folder / "d_bom.txt").read_bytes() == b"bom tag, indoors"


def test_export_copies_images_and_clean_captions(client, folder, tmp_path, image_hashes):
    open_folder(client, folder)
    target = tmp_path / "export"
    r = client.post("/api/export", json={"root": str(folder), "target": str(target)})
    assert r.status_code == 200, r.text
    result = r.json()
    assert result["exported"] == 3
    reasons = {s["rel"]: s["reason"] for s in result["skipped"]}
    assert set(reasons) == {"b_nocaption.jpg", "c_empty.webp", "e_badenc.png", "f_dup.jpg", "f_dup.png"}
    assert sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()) == [
        "10_ruoxi/g_sub.png",
        "10_ruoxi/g_sub.txt",
        "a_captioned.png",
        "a_captioned.txt",
        "d_bom.png",
        "d_bom.txt",
    ]
    assert (target / "d_bom.txt").read_bytes() == b"bom tag, outdoors"
    assert sha(target / "a_captioned.png") == sha(folder / "a_captioned.png")
    assert {p: sha(Path(p)) for p in image_hashes} == image_hashes


def test_export_with_uncaptioned_images(client, folder, tmp_path):
    open_folder(client, folder)
    target = tmp_path / "export_all"
    result = client.post(
        "/api/export", json={"root": str(folder), "target": str(target), "only_captioned": False}
    ).json()
    assert result["exported"] == 5
    assert (target / "b_nocaption.jpg").exists() and not (target / "b_nocaption.txt").exists()


def test_export_joins_multiline_captions(client, folder, tmp_path):
    (folder / "a_captioned.txt").write_text("photo of ruoxi,\r\nsmile\nsecond line", encoding="utf-8")
    open_folder(client, folder)
    target = tmp_path / "export_ml"
    result = client.post("/api/export", json={"root": str(folder), "target": str(target)}).json()
    assert result["flattened"] == ["a_captioned.png"]
    assert (target / "a_captioned.txt").read_bytes() == b"photo of ruoxi, smile, second line"
    # The source TXT is left as it was.
    assert "\n" in (folder / "a_captioned.txt").read_text(encoding="utf-8")


def test_export_target_rules(client, folder, tmp_path):
    open_folder(client, folder)
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("keep", encoding="utf-8")
    for target in (folder, folder / "sub_export", tmp_path, nonempty, Path("relative")):
        r = client.post("/api/export", json={"root": str(folder), "target": str(target)})
        assert r.status_code == 400, target
    assert (nonempty / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (folder / "sub_export").exists()


def test_thumbnail_and_meta(client, folder):
    open_folder(client, folder)
    r = client.get("/api/thumb", params={"root": str(folder), "rel": "a_captioned.png"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    from io import BytesIO

    from PIL import Image

    assert max(Image.open(BytesIO(r.content)).size) == 256
    meta = client.get("/api/meta", params={"root": str(folder), "rel": "a_captioned.png"}).json()
    assert (meta["width"], meta["height"], meta["format"]) == (640, 480, "PNG")


def test_corrupt_image_gives_422_not_500(client, folder):
    (folder / "z_broken.png").write_bytes(b"not a png")
    open_folder(client, folder)
    r = client.get("/api/thumb", params={"root": str(folder), "rel": "z_broken.png"})
    assert r.status_code == 422


def test_recent_and_last_selection(client, folder):
    open_folder(client, folder)
    r = client.post("/api/folder/last", json={"root": str(folder), "rel": "d_bom.png"})
    assert r.status_code == 200
    assert client.get("/api/recent").json()["folders"] == [str(folder.resolve())]
    assert open_folder(client, folder)["last_rel"] == "d_bom.png"


def test_fs_list(client, folder):
    data = client.get("/api/fs/list", params={"path": str(folder)}).json()
    assert [d["name"] for d in data["dirs"]] == ["10_ruoxi"]
    assert data["images_here"] == 7
    assert client.get("/api/fs/list").json()["dirs"]
