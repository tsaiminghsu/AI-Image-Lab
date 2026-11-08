"""Turn a provider callback into the same state transition the poller makes.

Pure parse, route and apply - no HTTP framework, so the whole thing is testable offline and can
sit behind whichever server happens to be running.

Read this part before relying on it. A webhook is an *inbound* POST from the provider's network,
and both of this repo's servers bind 127.0.0.1 (gui.py:7861, image_api.py:7862). RunPod cannot
reach either. So on this machine polling stays, permanently, for both backends: the local ComfyUI
has no callback at all - only /history and /ws - and the RunPod backend has no route home unless
somebody runs a tunnel. What this module buys is that the design is push-*capable*: the same
transition is reachable from a callback for (i) a caller on this box, such as the ai-companion
backend, (ii) a cloudflared/ngrok tunnel if one is ever set up, (iii) a worker on the LAN, and
(iv) the Lambda deployment form in web/amplify/, which has never been deployed.

The property that makes this worth keeping separate from the poller is that it is NOT a second
state machine. Both paths end in job_service.apply_terminal, and
test_the_poller_and_a_webhook_produce_identical_records asserts the two produce byte-identical
records for the same provider report.

Not wired to a producer yet: nothing in this repo sends RunPod a `webhook` field
(training/cloud_video.py and cloud_workflow.py both poll; only web/amplify's runpod.ts sets one).
Until job_service grows a cloud submit path, this is the receiving half on its own.
"""

import job_contracts as jc
import job_store as js

# RunPod's vocabulary, normalised onto ours. cloud_video.py:390 maps the same set for polling;
# keeping one table here rather than importing that one is deliberate - cloud_video's is about
# whether to keep waiting, this one is about whether to conclude.
_RUNPOD_TERMINAL = {
    "COMPLETED": "succeeded",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
    "TIMED_OUT": "failed",
}
_REPLICATE_TERMINAL = {
    "succeeded": "succeeded",
    "failed": "failed",
    "canceled": "cancelled",
}

ACKNOWLEDGED = "acknowledged"
NOT_FOUND = "not_found"
APPLIED = "applied"
IGNORED = "ignored"


class WebhookError(Exception):
    """The body is not something this provider could have sent."""


class Callback:
    """A provider report, normalised. `state` is None while the job is still in flight."""

    __slots__ = ("provider", "provider_job_id", "state", "error", "output", "timings")

    def __init__(self, provider, provider_job_id, state, error=None, output=None, timings=None):
        self.provider = provider
        self.provider_job_id = provider_job_id
        self.state = state
        self.error = error
        self.output = output or {}
        self.timings = timings or {}

    @property
    def terminal(self):
        return self.state is not None

    def __repr__(self):
        return f"Callback({self.provider}:{self.provider_job_id} {self.state or 'in-flight'})"


def _require(condition, message):
    if not condition:
        raise WebhookError(message)


def parse_runpod(body):
    _require(isinstance(body, dict), "RunPod callback body must be an object")
    provider_job_id = body.get("id")
    _require(isinstance(provider_job_id, str) and provider_job_id, "RunPod callback has no job id")
    raw_status = body.get("status")
    state = _RUNPOD_TERMINAL.get(raw_status)
    output = body.get("output") if isinstance(body.get("output"), dict) else {}
    error = body.get("error") or output.get("error")
    # worker/handler.py:96 returns {"error": ...} inside a COMPLETED envelope rather than raising,
    # so a completion carrying an error is a failure. cloud_video.py:396 makes the same downgrade
    # on the polling side; the two must agree or push and poll disagree about the same job.
    if state == "succeeded" and error:
        state = "failed"
    timings = {}
    if body.get("delayTime") is not None:
        timings["provider_delay_ms"] = body["delayTime"]
    if body.get("executionTime") is not None:
        timings["provider_execution_ms"] = body["executionTime"]
    return Callback("runpod", provider_job_id, state, error=error, output=output, timings=timings)


def parse_replicate(body):
    _require(isinstance(body, dict), "Replicate callback body must be an object")
    provider_job_id = body.get("id")
    _require(isinstance(provider_job_id, str) and provider_job_id, "Replicate callback has no job id")
    state = _REPLICATE_TERMINAL.get(body.get("status"))
    metrics = body.get("metrics") if isinstance(body.get("metrics"), dict) else {}
    timings = {}
    if metrics.get("predict_time") is not None:
        timings["gpu_seconds"] = metrics["predict_time"]
    output = body.get("output")
    return Callback("replicate", provider_job_id, state, error=body.get("error"),
                    output={"output": output}, timings=timings)


PARSERS = {"runpod": parse_runpod, "replicate": parse_replicate}


def parse(provider, body):
    parser = PARSERS.get(provider)
    _require(parser is not None, f"no callback parser for provider {provider!r}")
    return parser(body)


def deliver(service, provider, body, *, fetch=None):
    """Route a callback to its job and apply it. Returns (outcome, record_or_None).

    `fetch(callback) -> local path` materialises the produced bytes for a success, because the
    output check reads them back; a provider's artifact lives in its own storage, not here. A
    success with no fetch is refused rather than quietly recorded as complete on trust.

    Every unusual case is an acknowledgement, never an exception escaping to the caller:
    an unknown job id, a non-terminal status, a duplicate delivery. A webhook endpoint that
    answers 500 gets retried, and a provider retrying a callback we cannot route is a storm that
    tells us nothing new.
    """
    callback = parse(provider, body)
    routed = service.store.find_by_provider_job_id(provider, callback.provider_job_id)
    if routed is None:
        return NOT_FOUND, None
    owner_id, job_id = routed
    if not callback.terminal:
        return IGNORED, service.store.get(owner_id, job_id)

    current = service.store.get(owner_id, job_id)
    if current is not None and current["status"] in jc.TERMINAL_STATUSES:
        return ACKNOWLEDGED, current  # duplicate delivery, or the poller got there first

    if callback.state == "cancelled":
        return APPLIED, service._conclude_failure(
            owner_id, job_id, callback.error or "cancelled by provider", kind="cancelled")
    if callback.state == "failed":
        return APPLIED, service._conclude_failure(
            owner_id, job_id, str(callback.error or "provider reported failure"), kind="provider_failed")

    if fetch is None:
        raise WebhookError("a successful callback needs a fetch to materialise its bytes")
    try:
        local_path = fetch(callback)
    except Exception as exc:
        # The provider says it worked and we cannot see the result. That is not a failed
        # generation - concluding one would throw away work somebody paid for - so it goes to the
        # uncertain state and a reconciler or a person decides.
        return APPLIED, service._mark_uncertain(owner_id, job_id, f"artifact fetch failed: {exc}")
    return APPLIED, service.apply_terminal(owner_id, job_id, local_path, cost=callback.timings)


def deliver_or_acknowledge(service, provider, body, *, fetch=None):
    """deliver(), with a malformed body downgraded to an acknowledgement too.

    For an HTTP route: a provider that sent us something we cannot parse will not send something
    better if we make it retry.
    """
    try:
        return deliver(service, provider, body, fetch=fetch)
    except (WebhookError, js.JobStoreError) as exc:
        return ACKNOWLEDGED, {"error": str(exc)}
