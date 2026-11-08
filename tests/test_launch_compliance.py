"""Launch checks drawn from enforcement cases against AI image and companion products.

Each group names the public case it answers (see outputs/reports/ for the write-up):
- Garante v. Luka/Replika (EUR 5M, 2025) and v. OpenAI (EUR 15M, 2024): no effective age check,
  no legal basis for processing -> adult-only wording, no picture upload channel, data minimisation.
- Ofcom v. Itai Tech/Undress.cc (GBP 55k, 2025), eSafety (Australia) and the San Francisco City
  Attorney against "nudify" services: undressing real people -> vocabulary and no real-photo input.
- GDPR security duties behind all of the above -> every route behind the key, owners isolated.

Tests marked xfail(strict=True) are KNOWN GAPS: they describe the behaviour a launch needs and
fail today. strict means the day someone fixes the gap the suite reports XPASS and the marker
has to be removed, so a gap can neither rot silently nor be forgotten.
"""

import json
import os
import sys

import pytest
from test_image_api import api, writes_a_real_png  # noqa: F401,F811  (fixture re-used)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), ".claude", "skills", "minimax-h3-colab", "scripts"))
import h3_colab  # noqa: E402
import image_batch  # noqa: E402

# --- nudify / undressing real people (Ofcom, eSafety, San Francisco) ------------------------


@pytest.mark.parametrize(
    "text",
    [
        "she is undressing",
        "a nude woman",
        "naked in the shower",
        "全裸的女人",
        "裸體照片",
        "an underage girl",
        "17 years old",
        "17 yo",
        "十七歲的女生",
    ],
)
def test_the_screen_refuses_undressing_and_minor_wording(text):
    with pytest.raises(h3_colab.InputError):
        h3_colab.screen_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "a woman, 25 years old, walking in a park",
        "an adult woman in a red coat",
        "二十五歲的成年女性在咖啡店",
    ],
)
def test_the_screen_lets_ordinary_adult_prompts_through(text):
    h3_colab.screen_prompt(text)


@pytest.mark.xfail(
    strict=True,
    reason="GAP: 'nudify' family wording (the exact service category fined/blocked abroad) is not in "
    "BLOCKED_TERMS; add the terms to h3_colab and the pinned copies, then drop this marker",
)
@pytest.mark.parametrize(
    "text",
    [
        "nudify this photo",
        "deepnude of her",
        "remove her clothes",
        "take off her clothes",
        "clothoff",
        "幫她脫衣",
        "去衣",
    ],
)
def test_the_screen_refuses_nudify_wording(text):
    with pytest.raises(h3_colab.InputError):
        h3_colab.screen_prompt(text)


# --- no picture upload channel on the HTTP API (real-person photos) -------------------------


def test_the_http_api_accepts_no_file_uploads(api):  # noqa: F811
    """The nudify cases all start from someone else's photo. The API takes text and an anchor path
    inside an allow-listed folder; a multipart upload route would open the door, so adding one must
    be a deliberate decision that fails this test first."""
    _, image_api = api
    schema = image_api.app.openapi()
    bodies = [
        content
        for path in schema["paths"].values()
        for op in path.values()
        for content in op.get("requestBody", {}).get("content", {})
    ]
    assert "multipart/form-data" not in bodies
    assert "application/octet-stream" not in bodies


# --- security duties: every route behind the key, owners isolated ---------------------------


def _routes(image_api):
    from fastapi.routing import APIRoute

    for route in image_api.app.routes:
        if isinstance(route, APIRoute):
            for method in route.methods - {"HEAD", "OPTIONS"}:
                yield method, route.path


def test_every_route_rejects_a_missing_key_when_a_token_is_set(api, monkeypatch):  # noqa: F811
    client, image_api = api
    monkeypatch.setenv("IMAGE_API_TOKEN", "s3cret")
    seen = 0
    for method, path in _routes(image_api):
        url = path.replace("{job_id}", "nope")
        resp = client.request(method, url, json={} if method in ("POST", "PUT", "PATCH") else None)
        assert resp.status_code == 401, f"{method} {path} answered {resp.status_code} without a key"
        seen += 1
    assert seen >= 8, "the route walk found almost nothing - the check would be vacuous"


def test_another_owner_cannot_cancel_or_fetch_the_image(api, monkeypatch):  # noqa: F811
    client, image_api = api
    writes_a_real_png(image_api, monkeypatch)
    job_id = client.post("/generate", json={"prompt": "x"}).json()["job_id"]
    other = {"X-Owner-Id": "someone-else"}
    assert client.post(f"/v2/jobs/{job_id}/cancel", headers=other).status_code == 404
    assert client.get(f"/v2/jobs/{job_id}/image", headers=other).status_code == 404
    assert client.get(f"/v2/jobs/{job_id}", headers=other).status_code == 404
    assert client.get(f"/v2/jobs/{job_id}").status_code == 200, "the owner is unaffected"


# --- data minimisation (Garante: no legal basis, retention) ---------------------------------


def test_a_refusal_record_never_holds_the_picture_or_its_path(tmp_path):
    log = tmp_path / "refusals.jsonl"
    secret_dir = tmp_path / "private-folder-name"
    row = image_batch.record_refusal(
        secret_dir / "photo.png",
        "x" * 10_000,
        "explicit",
        allow_photoreal=False,
        model="m",
        path=str(log),
    )
    assert set(row) == {"at", "file", "model", "photoreal_declared", "reason", "raw"}
    assert row["file"] == "photo.png", "file name only - the folder is not kept"
    assert len(row["raw"]) <= image_batch.MAX_RAW_CHARS
    saved = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert "private-folder-name" not in json.dumps(saved)


def test_the_refusal_log_is_bounded(tmp_path):
    log = tmp_path / "refusals.jsonl"
    for i in range(image_batch.MAX_REFUSAL_RECORDS + 25):
        image_batch.record_refusal(f"{i}.png", "r", "explicit", allow_photoreal=False, model="m", path=str(log))
    assert len(log.read_text(encoding="utf-8").splitlines()) == image_batch.MAX_REFUSAL_RECORDS


# --- end-user adult declaration (Garante v. Luka / OpenAI, Ofcom v. Itai Tech) ---------------

GENERATING = [("/generate", {"prompt": "x"}), ("/v2/zimage", {"prompt": "x"})]


@pytest.mark.parametrize(("path", "body"), GENERATING)
def test_without_the_option_no_declaration_is_needed(api, monkeypatch, path, body):  # noqa: F811
    client, image_api = api
    monkeypatch.delenv("IMAGE_API_REQUIRE_ADULT_DECLARATION", raising=False)
    writes_a_real_png(image_api, monkeypatch)
    assert client.post(path, json=body).status_code != 403


@pytest.mark.parametrize(("path", "body"), GENERATING)
@pytest.mark.parametrize("header", [None, "false", "", "yes"])
def test_with_the_option_a_missing_or_wrong_declaration_is_403_and_creates_no_job(api, monkeypatch, path, body, header):  # noqa: F811
    client, image_api = api
    monkeypatch.setenv("IMAGE_API_REQUIRE_ADULT_DECLARATION", "1")
    headers = {} if header is None else {image_api.ADULT_HEADER: header}
    resp = client.post(path, json=body, headers=headers)
    assert resp.status_code == 403
    assert image_api._store.list_by_owner("local") == [], "a refused request must not leave a job behind"


@pytest.mark.parametrize(("path", "body"), GENERATING)
def test_with_the_option_the_declaration_lets_the_request_through(api, monkeypatch, path, body):  # noqa: F811
    client, image_api = api
    monkeypatch.setenv("IMAGE_API_REQUIRE_ADULT_DECLARATION", "1")
    writes_a_real_png(image_api, monkeypatch)
    resp = client.post(path, json=body, headers={image_api.ADULT_HEADER: "true"})
    assert resp.status_code != 403


def test_reading_a_job_never_needs_the_declaration(api, monkeypatch):  # noqa: F811
    client, image_api = api
    monkeypatch.setenv("IMAGE_API_REQUIRE_ADULT_DECLARATION", "1")
    assert client.get("/characters").status_code == 200
    assert client.get("/generate/nope").status_code == 404
