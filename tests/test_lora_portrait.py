"""training/lora_portrait.py: prompt in, Z-Image + male-portrait LoRA out. It must go through gen_custom (so the
safety negatives and cfg floor apply), wait for the card to cool before every picture, and never run a second seed
with the same number."""

import lora_portrait as lp


def test_every_picture_goes_through_gen_custom_with_the_lora_after_a_cool_down(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(lp.gpu_guard, "wait_until_cool", lambda **k: events.append("cool"))
    monkeypatch.setattr(lp.gc, "gen_custom", lambda *a, **k: events.append((a, k)))
    paths = lp.make_pictures("a portrait of an adult man", 2, 0.6, seed=100, out_dir=str(tmp_path), log=lambda *_: None)
    assert [e if e == "cool" else "gen" for e in events] == ["cool", "gen", "cool", "gen"]
    (a1, k1), (a2, k2) = events[1], events[3]
    assert a1[0] == "a portrait of an adult man" and a1[2] == "safe" and a1[6] == 100 and a2[6] == 101
    for k in (k1, k2):
        assert k["checkpoint"] == "z_image_turbo"
        assert k["zimage_lora"] == lp.LORA_FILE and k["zimage_lora_strength"] == 0.6
    assert paths[0].endswith("seed100.png") and paths[1].endswith("seed101.png")


def test_the_default_strength_is_the_measured_one():
    assert lp.DEFAULT_STRENGTH == 0.6
