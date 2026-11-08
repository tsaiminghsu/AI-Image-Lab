"""Provider callbacks: routing, idempotency, and the assertion that keeps push and poll from
becoming two state machines.

test_the_poller_and_a_webhook_produce_identical_records is the one that matters. Everything else
here is about refusing to make a provider retry: an unknown job id, a status that is not terminal
yet, a body we cannot parse and a duplicate delivery all have to be acknowledgements, because a
webhook endpoint that answers 500 gets hammered and learns nothing.

Nothing in this repo currently asks a provider to call back - cloud_video.py and cloud_workflow.py
both poll - so this is the receiving half tested on its own.
"""

import job_contracts as jc
import job_service as svc
import job_store as js
import job_webhook as hook
import pytest
from helpers import FakeComfy
from test_output_check import make_png


@pytest.fixture
def service(tmp_path):
    store = js.FileJobStore(str(tmp_path / "jobs"), sleep=lambda _seconds: None)
    return svc.JobService(store, clock=lambda: 1000.0, artifact_root=str(tmp_path / "out"))


@pytest.fixture
def produced(tmp_path):
    """A file standing in for what the provider's storage would hand back."""
    path = tmp_path / "from_provider.png"
    path.write_bytes(make_png(64, 64))
    return str(path)


def in_flight(service, job_id="job1", provider="runpod", provider_job_id="rp-1"):
    record = service.create(
        "local", mode="txt2img_hq", catalog_id="c", params={"prompt": "x"}, job_id=job_id, backend=provider
    )
    service._begin_submitting("local", job_id)
    service.store.bind_provider_job_id("local", job_id, provider, provider_job_id)
    service._set_status("local", job_id, jc.RUNNING)
    return record


def runpod_body(status="COMPLETED", **extra):
    body = {"id": "rp-1", "status": status, "output": {"outputKey": "generated/rp-1.png"}}
    body.update(extra)
    return body


# --- parsing ------------------------------------------------------------------------------------


def test_a_runpod_completion_parses_as_a_success():
    callback = hook.parse("runpod", runpod_body())
    assert callback.terminal and callback.state == "succeeded"
    assert callback.provider_job_id == "rp-1"


@pytest.mark.parametrize("status", ["IN_QUEUE", "IN_PROGRESS"])
def test_a_runpod_status_still_in_flight_is_not_terminal(status):
    assert hook.parse("runpod", runpod_body(status)).state is None


def test_a_runpod_completion_carrying_an_error_is_a_failure():
    """worker/handler.py:96 returns {"error": ...} inside a COMPLETED envelope instead of raising,
    and cloud_video.py:396 makes the same downgrade when polling. The two have to agree or push
    and poll reach different conclusions about the same job."""
    body = runpod_body(output={"error": "CUDA out of memory"})
    assert hook.parse("runpod", body).state == "failed"


def test_runpod_timings_are_carried_through_including_a_real_zero():
    callback = hook.parse("runpod", runpod_body(delayTime=0, executionTime=4200))
    assert callback.timings == {"provider_delay_ms": 0, "provider_execution_ms": 4200}


def test_absent_runpod_timings_are_absent_rather_than_zero():
    assert hook.parse("runpod", runpod_body()).timings == {}


def test_a_replicate_success_parses_with_its_predict_time():
    callback = hook.parse(
        "replicate", {"id": "rp-x", "status": "succeeded", "metrics": {"predict_time": 12.5}, "output": ["url"]}
    )
    assert callback.state == "succeeded"
    assert callback.timings == {"gpu_seconds": 12.5}


def test_a_body_with_no_job_id_is_refused():
    with pytest.raises(hook.WebhookError, match="no job id"):
        hook.parse("runpod", {"status": "COMPLETED"})


def test_an_unknown_provider_is_refused():
    with pytest.raises(hook.WebhookError, match="no callback parser"):
        hook.parse("carrier-pigeon", {"id": "x"})


# --- routing: never make a provider retry --------------------------------------------------------


def test_a_callback_routes_through_the_reverse_index(service, produced):
    in_flight(service)
    outcome, record = hook.deliver(service, "runpod", runpod_body(), fetch=lambda _cb: produced)
    assert outcome == hook.APPLIED
    assert record["status"] == jc.COMPLETED


def test_an_unknown_provider_job_id_is_acknowledged_not_an_error(service):
    """A retry storm from a provider we cannot route tells us nothing we did not already know."""
    outcome, record = hook.deliver(service, "runpod", runpod_body())
    assert outcome == hook.NOT_FOUND
    assert record is None


def test_a_non_terminal_callback_changes_nothing(service):
    in_flight(service)
    outcome, record = hook.deliver(service, "runpod", runpod_body("IN_PROGRESS"))
    assert outcome == hook.IGNORED
    assert record["status"] == jc.RUNNING


def test_a_duplicate_delivery_is_a_no_op(service, produced):
    in_flight(service)
    _, first = hook.deliver(service, "runpod", runpod_body(), fetch=lambda _cb: produced)
    outcome, second = hook.deliver(service, "runpod", runpod_body(), fetch=lambda _cb: produced)
    assert outcome == hook.ACKNOWLEDGED
    assert jc.dumps(first) == jc.dumps(second)


def test_a_malformed_body_is_acknowledged_rather_than_retried(service):
    """A provider that sent us something unparseable will not send something better if we make it
    try again."""
    outcome, detail = hook.deliver_or_acknowledge(service, "runpod", {"status": "COMPLETED"})
    assert outcome == hook.ACKNOWLEDGED
    assert "no job id" in detail["error"]


# --- outcomes ------------------------------------------------------------------------------------


def test_a_reported_failure_concludes_the_job(service):
    in_flight(service)
    _, record = hook.deliver(service, "runpod", runpod_body("FAILED", error="boom"))
    assert record["status"] == jc.FAILED
    assert record["last_error_kind"] == "provider_failed"


def test_a_reported_cancellation_concludes_the_job(service):
    in_flight(service)
    _, record = hook.deliver(service, "runpod", runpod_body("CANCELLED"))
    assert record["status"] == jc.FAILED
    assert record["last_error_kind"] == "cancelled"


def test_a_success_whose_bytes_cannot_be_fetched_becomes_uncertain(service):
    """The provider says it worked and we cannot see the result. Concluding a failure would throw
    away work somebody paid for; concluding a success would record an artifact that is not there."""
    in_flight(service)

    def fetch(_callback):
        raise OSError("R2 said 403")

    _, record = hook.deliver(service, "runpod", runpod_body(), fetch=fetch)
    assert record["status"] == jc.SUBMISSION_UNKNOWN
    assert "artifact fetch failed" in record["last_error"]


def test_a_success_with_no_fetch_is_refused_rather_than_trusted(service):
    in_flight(service)
    with pytest.raises(hook.WebhookError, match="needs a fetch"):
        hook.deliver(service, "runpod", runpod_body())


def test_provider_timings_land_on_the_record(service, produced):
    in_flight(service)
    body = runpod_body(delayTime=0, executionTime=4200)
    _, record = hook.deliver(service, "runpod", body, fetch=lambda _cb: produced)
    assert record["provider_delay_ms"] == 0, "a reported zero is information, not 'unknown'"
    assert record["provider_execution_ms"] == 4200


# --- the assertion this module exists for ---------------------------------------------------------


def test_the_poller_and_a_webhook_produce_identical_records(tmp_path, fake_comfy, no_sleep):
    """Both paths end in job_service.apply_terminal, so the same provider report has to produce
    the same record whichever way it arrived. Two state machines that merely agree today will
    disagree the first time one of them is edited."""
    import comfyui_client as client

    polled_store = js.FileJobStore(str(tmp_path / "polled"), sleep=lambda _s: None)
    polled = svc.JobService(polled_store, clock=lambda: 1000.0, artifact_root=str(tmp_path / "a"))
    pushed_store = js.FileJobStore(str(tmp_path / "pushed"), sleep=lambda _s: None)
    pushed = svc.JobService(pushed_store, clock=lambda: 1000.0, artifact_root=str(tmp_path / "b"))

    fake_comfy.view_bytes = make_png(64, 64)
    fake_comfy.history_sequence = [FakeComfy.done()]
    output = str(tmp_path / "raw" / "out.png")

    polled.create("local", mode="txt2img_hq", catalog_id="c", params={"prompt": "x"}, job_id="job1")
    by_polling = polled.submit_local("local", "job1", lambda: client._submit_and_wait({}), output_path=output)

    in_flight(pushed, provider_job_id="rp-1")
    _, by_webhook = hook.deliver(pushed, "runpod", runpod_body(), fetch=lambda _cb: output)

    # Excluded because they describe *which* job this was or *when* the row was written, not what
    # the outcome was: the two jobs necessarily came from different providers and were written at
    # different instants. Everything that says what happened - status, artifacts, output_check,
    # submit_attempt, poll_count, last_error, completed_at, the cost tri-state - is compared.
    ignore = {"provider", "provider_job_id", "submitted_at", "updated_at", "backend", "mode", "catalog_id"}
    outcome_of = lambda record: {k: v for k, v in record.items() if k not in ignore}  # noqa: E731
    assert outcome_of(by_polling) == outcome_of(by_webhook)
    assert "status" in outcome_of(by_polling) and "artifacts" in outcome_of(by_polling), (
        "the exclusion list must never grow to the point of comparing nothing"
    )
