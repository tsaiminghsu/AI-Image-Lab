"""launch_server / wait_until_up: a slow ComfyUI start must not orphan the process or hide behind a bare error."""

import pytest

import comfyui_client as client


class Proc:
    def __init__(self, code=None):
        self.code = code
        self.returncode = code

    def poll(self):
        return self.code


@pytest.fixture
def fast_clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(client.time, "time", lambda: now[0])
    monkeypatch.setattr(client.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


def test_wait_returns_once_the_server_answers_and_notes_the_wait(monkeypatch, fast_clock):
    monkeypatch.setattr(client, "is_server_running", lambda *a, **k: fast_clock[0] >= 40)
    notes = []
    client.wait_until_up(Proc(), 120, on_wait=notes.append)
    assert notes == [15, 30]


def test_a_timeout_leaves_the_process_running_for_the_next_wait(monkeypatch, fast_clock):
    monkeypatch.setattr(client, "is_server_running", lambda *a, **k: False)
    proc = Proc()
    with pytest.raises(TimeoutError):
        client.wait_until_up(proc, 30)
    assert proc.poll() is None  # not terminated: the caller keeps it and waits again
    monkeypatch.setattr(client, "is_server_running", lambda *a, **k: True)
    client.wait_until_up(proc, 30)


def test_a_process_that_exits_early_is_reported_not_waited_for(monkeypatch, fast_clock):
    monkeypatch.setattr(client, "is_server_running", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="exited early"):
        client.wait_until_up(Proc(code=1), 120)


def test_start_server_is_launch_then_wait(monkeypatch):
    proc = Proc()
    calls = []
    monkeypatch.setattr(client, "launch_server", lambda extra_args=None: calls.append(("launch", extra_args)) or proc)
    monkeypatch.setattr(client, "wait_until_up", lambda p, t, on_wait=None: calls.append(("wait", p is proc, t)))
    assert client.start_server(7, extra_args=["--x"]) is proc
    assert calls == [("launch", ["--x"]), ("wait", True, 7)]
