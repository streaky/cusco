#!/usr/bin/env python3
from pathlib import Path
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from openai import APIStatusError, OpenAI
ROOT = Path(__file__).resolve().parents[1]
# Defaults match a service started by tools/host-test.sh, which also sets these.
BASE = os.environ.get("CUSCO_SMOKE_BASE_URL", "http://127.0.0.1:18080").rstrip("/")
TOKEN = os.environ.get("CUSCO_SMOKE_TOKEN", "host-test-token")
OUT = Path(os.environ.get("CUSCO_SMOKE_OUTPUT", ROOT / "results/smoke-report.json"))
MODEL = os.environ.get(
    "CUSCO_SMOKE_MODEL",
    "hf://unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q3_K_M.gguf",
)
SEMANTIC_WORKLOAD = Path(
    os.environ.get(
        "CUSCO_SEMANTIC_WORKLOAD",
        ROOT / "config/semantic-compaction-workload.json",
    )
)
OPENAI = OpenAI(
    api_key=TOKEN,
    base_url=f"{BASE}/openai/v1",
    max_retries=0,
    timeout=120.0,
)

STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": ["smoke-ok"]},
        "count": {"type": "integer", "enum": [1]},
    },
    "required": ["answer", "count"],
    "additionalProperties": False,
}


def structured_value(text):
    value = json.loads(text)
    assert value == {"answer": "smoke-ok", "count": 1}, (
        f"unexpected structured value: {value!r}"
    )
    return value


def chat_structured(status, body):
    status_ok(status)
    choices = body.get("choices") if isinstance(body, dict) else None
    assert isinstance(choices, list) and choices, "missing chat choices"
    content = choices[0].get("message", {}).get("content")
    assert isinstance(content, str), "missing structured chat content"
    structured_value(content)
    return True


def response_output_text(body):
    output = body.get("output") if isinstance(body, dict) else None
    assert isinstance(output, list), "missing Responses output"
    return "".join(
        part.get("text", "")
        for item in output
        if isinstance(item, dict)
        for part in item.get("content", [])
        if isinstance(part, dict) and part.get("type") == "output_text"
    )


def responses_structured(status, body):
    status_ok(status)
    structured_value(response_output_text(body))
    return True


def required_tool_call(status, body):
    status_ok(status)
    output = body.get("output") if isinstance(body, dict) else None
    assert isinstance(output, list), "missing Responses output"
    calls = [
        item for item in output
        if isinstance(item, dict) and item.get("type") == "function_call"
    ]
    assert len(calls) == 1, f"expected one function call, got {calls!r}"
    call = calls[0]
    assert call.get("name") == "lookup_weather", f"unexpected tool name: {call!r}"
    assert json.loads(call.get("arguments", "")) == {"city": "Paris"}, (
        f"unexpected tool arguments: {call!r}"
    )
    return True


def chat_structured_stream(events):
    text = "".join(
        (choice.get("delta") or {}).get("content") or ""
        for event in events
        for choice in event.get("choices", [])
        if isinstance(choice, dict)
    )
    structured_value(text)
    return any(
        any(choice.get("finish_reason") is not None for choice in event.get("choices", []))
        for event in events
    )


def response_terminal(events, status):
    terminal = events[-1] if events else {}
    response = terminal.get("response") or {}
    assert terminal.get("type") == f"response.{status}", f"unexpected terminal event: {terminal.get('type')}"
    assert response.get("status") == status, f"unexpected terminal status: {response.get('status')}"
    usage = response.get("usage") or {}
    assert usage.get("input_tokens", 0) > 0 and usage.get("output_tokens", 0) > 0, f"missing terminal usage: {usage}"
    return response


def budget_limited_response_stream(events):
    response = response_terminal(events, "incomplete")
    return (response.get("incomplete_details") or {}).get("reason") == "max_output_tokens"


def responses_structured_stream(events):
    text = "".join(
        event.get("delta", "")
        for event in events
        if event.get("type") == "response.output_text.delta"
    )
    structured_value(text)
    response_terminal(events, "completed")
    return True


def sdk_body(response):
    parsed = response.parse()
    return parsed.model_dump(mode="json") if hasattr(parsed, "model_dump") else parsed


def sdk_call(request):
    started = time.perf_counter_ns()
    try:
        response = request()
        status = response.status_code
        content_type = response.headers.get("content-type", "")
        body = sdk_body(response)
    except APIStatusError as exc:
        status = exc.status_code
        content_type = exc.response.headers.get("content-type", "")
        try:
            body = exc.response.json()
        except ValueError:
            body = exc.response.text
    except Exception as exc:
        elapsed = (time.perf_counter_ns() - started) / 1_000_000
        return 0, "application/json", {"error": str(exc)}, elapsed
    elapsed = (time.perf_counter_ns() - started) / 1_000_000
    return status, content_type, body, elapsed


def list_models():
    return sdk_call(OPENAI.models.with_raw_response.list)


def create_completion(payload):
    payload = dict(payload)
    extra_body = {
        key: payload.pop(key)
        for key in ("context_id", "compaction")
        if key in payload
    }
    return sdk_call(
        lambda: OPENAI.completions.with_raw_response.create(
            **payload,
            extra_body=extra_body or None,
        )
    )


def create_chat_completion(payload):
    payload = dict(payload)
    extra_body = {
        key: payload.pop(key)
        for key in ("context_id", "compaction")
        if key in payload
    }
    return sdk_call(
        lambda: OPENAI.chat.completions.with_raw_response.create(
            **payload,
            extra_body=extra_body or None,
        )
    )


def create_response(payload):
    payload = dict(payload)
    extra_body = {
        key: payload.pop(key)
        for key in ("seed", "context_id", "compaction")
        if key in payload
    }
    return sdk_call(
        lambda: OPENAI.responses.with_raw_response.create(
            **payload,
            extra_body=extra_body or None,
        )
    )

def response_lifecycle():
    started = time.perf_counter_ns()
    created_id = None
    continued_id = None
    try:
        created = OPENAI.responses.create(
            model=MODEL,
            input="What is two plus two? Answer with one word.",
            max_output_tokens=8,
            temperature=0,
            store=True,
            extra_body={"seed": 10},
        )
        created_id = created.id
        assert created.status == "completed", f"unexpected created status: {created.status}"
        assert created.output_text, (
            "created response has no SDK output_text: "
            f"{created.model_dump(mode='json')}"
        )

        retrieved = OPENAI.responses.retrieve(created_id)
        assert retrieved.id == created_id, "retrieved response ID changed"
        assert retrieved.output_text == created.output_text, "retrieved SDK output_text changed"

        continued = OPENAI.responses.create(
            model=MODEL,
            input="What is three plus three? Answer with one word.",
            max_output_tokens=8,
            previous_response_id=created_id,
            temperature=0,
            store=True,
            extra_body={"seed": 10},
        )
        continued_id = continued.id
        assert continued.previous_response_id == created_id, "continuation lost previous_response_id"
        assert continued.output_text, "continued response has no SDK output_text"

        try:
            OPENAI.responses.delete(created_id)
        except APIStatusError as exc:
            assert exc.status_code == 409 and exc.code == "lineage_conflict", f"unexpected parent deletion error: {exc}"
        else:
            raise AssertionError("deleted a response with a stored successor")

        OPENAI.responses.delete(continued_id)
        continued_id = None
        OPENAI.responses.delete(created_id)
        deleted_id = created_id
        created_id = None
        try:
            OPENAI.responses.retrieve(deleted_id)
        except APIStatusError as exc:
            assert exc.status_code == 404, f"deleted response returned {exc.status_code}"
        else:
            raise AssertionError("deleted response remains retrievable")

        elapsed = (time.perf_counter_ns() - started) / 1_000_000
        return 200, "application/json", {
            "id": deleted_id,
            "continued_id": continued.id,
            "output_text": created.output_text,
            "continued_output_text": continued.output_text,
            "deleted": True,
        }, elapsed
    except Exception as exc:
        elapsed = (time.perf_counter_ns() - started) / 1_000_000
        return 0, "application/json", {"error": str(exc)}, elapsed
    finally:
        for response_id in (continued_id, created_id):
            if response_id is None:
                continue
            try:
                OPENAI.responses.delete(response_id)
            except APIStatusError:
                pass


def stream_chat_completion(payload):
    payload = dict(payload)
    payload.pop("stream", None)
    extra_body = {}
    if response_format := payload.pop("response_format", None):
        extra_body["response_format"] = response_format
    try:
        return [
            chunk.model_dump(mode="json")
            for chunk in OPENAI.chat.completions.create(
                **payload,
                stream=True,
                extra_body=extra_body or None,
            )
        ]
    except APIStatusError as exc:
        raise RuntimeError(
            f"{exc}; request={exc.request.content.decode('utf-8')}"
        ) from exc

def stream_response(payload):
    payload = dict(payload)
    payload.pop("stream", None)
    extra_body = {"seed": payload.pop("seed")} if "seed" in payload else None
    return [
        event.model_dump(mode="json")
        for event in OPENAI.responses.create(
            **payload,
            stream=True,
            extra_body=extra_body,
        )
    ]


def call(method, path, payload=None):
    data = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"

    start = time.perf_counter_ns()
    request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.status
            content_type = response.headers.get("content-type", "")
            raw = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        content_type = exc.headers.get("content-type", "")
        raw = exc.read()
    except urllib.error.URLError as exc:
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        return 0, "application/json", {"error": str(exc)}, elapsed
    except Exception as exc:
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        return 0, "application/json", {"error": str(exc)}, elapsed

    elapsed = (time.perf_counter_ns() - start) / 1_000_000
    try:
        body = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        body = raw.decode("utf-8", "replace")
    return status, content_type, body, elapsed


def validate_gpu_memory(selected, body):
    def pci_id(value):
        match = re.fullmatch(
            r"([0-9a-f]{4,8}):([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])(?:-v[0-9]+)?",
            value.lower(),
        )
        if match is None:
            raise ValueError(f"invalid GPU PCI ID: {value!r}")
        return int(match[1], 16), match[2]

    ids = selected.split(",")
    expected = {pci_id(value): value for value in ids}
    if len(expected) != len(ids):
        raise ValueError("duplicate selected GPU PCI ID")
    if not isinstance(body, dict) or body.get("allocation_unavailable_reason") is not None:
        raise ValueError("server GPU allocation telemetry unavailable")
    devices = body.get("devices")
    if not isinstance(devices, list):
        raise ValueError("server GPU device inventory unavailable")
    weighted = set()
    for row in devices:
        device = row.get("device") if isinstance(row, dict) else None
        if not isinstance(device, str):
            raise ValueError("server GPU device ID unavailable")
        key = pci_id(device)
        if key not in expected:
            raise ValueError(f"server exposed unselected GPU {device}")
        weights = row.get("model_bytes")
        if type(weights) is not int or weights < 0:
            raise ValueError(f"server GPU {device} model allocation unavailable")
        if weights > 0:
            weighted.add(key)
    missing = [device for key, device in expected.items() if key not in weighted]
    if missing:
        raise ValueError(f"no server model weights allocated on selected GPUs: {', '.join(missing)}")


def stream_call(request):
    started = time.perf_counter_ns()
    events = request()
    elapsed = (time.perf_counter_ns() - started) / 1_000_000
    return 200, "text/event-stream", events, elapsed


def stable_stream_ids(events):
    keys = ("correlation_id", "inference_id", "execution_session_id")
    observed = {key: set() for key in keys}
    request_ids = set()
    for event in events:
        if isinstance(event, dict):
            if event.get("id"):
                request_ids.add(event["id"])
            cusco = event.get("cusco")
            if isinstance(cusco, dict):
                for key in keys:
                    if cusco.get(key):
                        observed[key].add(cusco[key])
            response = event.get("response")
            if isinstance(response, dict):
                if response.get("id"):
                    request_ids.add(response["id"])
                metadata = response.get("metadata")
                if isinstance(metadata, dict):
                    for key in keys:
                        if metadata.get(key):
                            observed[key].add(metadata[key])
    assert events, "stream emitted no events"
    assert len(request_ids) == 1, f"stream request IDs changed: {request_ids}"
    for key, values in observed.items():
        assert len(values) == 1, f"stream {key} changed or was missing: {values}"
    return {"request_id": next(iter(request_ids)), **{key: next(iter(values)) for key, values in observed.items()}}


def status_ok(status):
    assert status == 200, f"expected HTTP 200, got {status}"


def has(status, body, key):
    status_ok(status)
    assert isinstance(body, dict) and key in body, f"missing {key}"


def list_field(status, body, key):
    has(status, body, key)
    assert isinstance(body[key], list), f"{key} is not a list"


def imported(status, body):
    has(status, body, "tokens")
    assert body["tokens"] == ["smoke", "context"], "wrong imported tokens"


def merge_usage_fields(stats, body):
    if not isinstance(body, dict):
        return

    usage = body.get("usage")
    if isinstance(usage, dict):
        stats["input_tokens"] += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        stats["output_tokens"] += int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)

    cusco_usage = body.get("cusco")
    if isinstance(cusco_usage, dict):
        exec_usage = cusco_usage.get("usage")
        if isinstance(exec_usage, dict):
            stats["cached_tokens"] += int(exec_usage.get("cached_tokens", 0) or 0)
            stats["evaluated_tokens"] += int(exec_usage.get("evaluated_tokens", 0) or 0)
            prefill = exec_usage.get("prefill")
            if isinstance(prefill, dict):
                stats["prefill_cached_tokens"] += int(prefill.get("cached_tokens", 0) or 0)
                stats["prefill_uncached_tokens"] += int(prefill.get("uncached_tokens", 0) or 0)


def compact_cusco_usage(cusco):
    if not isinstance(cusco, dict):
        return None
    usage = cusco.get("usage")
    if not isinstance(usage, dict):
        return None
    return {
        "input_tokens": usage.get("input_tokens", 0),
        "generated_tokens": usage.get("generated_tokens", usage.get("output_tokens", 0)),
        "evaluated_tokens": usage.get("evaluated_tokens", 0),
        "cached_tokens": usage.get("cached_tokens", 0),
        "prefill": usage.get("prefill", {}),
    }


def compact_openai_usage(usage):
    if not isinstance(usage, dict):
        return None
    return {
        "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
        "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0)),
        "total_tokens": usage.get("total_tokens", 0),
    }
def response_text(body):
    if not isinstance(body, dict):
        return ""
    output = body.get("output", [])
    text = "".join(
        part.get("text", "")
        for item in output
        if isinstance(item, dict)
        for part in item.get("content", [])
        if isinstance(part, dict) and part.get("type") == "output_text"
    )
    if text:
        return text
    return "".join(
        choice.get("text", "")
        or choice.get("message", {}).get("content", "")
        for choice in body.get("choices", [])
        if isinstance(choice, dict)
    )


def normalized_text(text):
    return " ".join(text.strip().split())


def semantic_request(case, context_id, compact):
    payload = {
        "model": MODEL,
        "messages": case["messages"],
        "max_tokens": 16,
        "temperature": 0,
        "seed": 10,
        "context_id": context_id,
    }
    if compact:
        payload["compaction"] = {
            "strategy_preferences": ["window_tail"],
            "target_tokens": case["target_tokens"],
        }
    return payload


def run_semantic_comparisons(stats, latencies):
    workload = json.loads(SEMANTIC_WORKLOAD.read_text())
    comparisons = []
    for case in workload["cases"]:
        variants = {}
        passed = True
        error = None
        for variant, compact in (("control", False), ("compacted", True)):
            import_status, _, import_body, import_elapsed_ms = call(
                "POST",
                "/cusco/v1/contexts/import",
                {"tokens": case.get("tokens", [])},
            )
            latencies.append(import_elapsed_ms)
            stats["requests"] += 1
            context_id = (
                import_body.get("id")
                if import_status == 200 and isinstance(import_body, dict)
                else None
            )
            for seed_prompt in case["seed_prompts"]:
                seed_status, _, seed_body, seed_elapsed_ms = create_chat_completion(
                    {
                        "model": MODEL,
                        "messages": [{"role": "user", "content": seed_prompt}],
                        "context_id": context_id,
                        "max_tokens": 1,
                        "temperature": 0,
                        "seed": 10,
                    }
                )
                latencies.append(seed_elapsed_ms)
                stats["requests"] += 1
                merge_usage_fields(stats, seed_body)
                if seed_status != 200:
                    context_id = None
                    break
            status, _, body, elapsed_ms = create_chat_completion(
                semantic_request(case, context_id, compact)
            )
            latencies.append(elapsed_ms)
            stats["requests"] += 1
            merge_usage_fields(stats, body)
            text = response_text(body)
            normalized = normalized_text(text)
            fragments = case.get("required_fragments", [])
            variant_passed = (
                status == 200
                and bool(normalized)
                and all(
                    fragment.casefold() in normalized.casefold()
                    for fragment in fragments
                )
            )
            if "exact_normalized" in case:
                variant_passed = (
                    variant_passed and normalized == case["exact_normalized"]
                )
            compaction_result = (
                body.get("cusco", {}).get("compaction_result")
                if isinstance(body, dict)
                else None
            )
            if compact:
                variant_passed = (
                    variant_passed
                    and isinstance(compaction_result, dict)
                    and compaction_result.get("success") is True
                    and compaction_result.get("selected_strategy_id") == "window_tail:v1"
                )
            variants[variant] = {
                "status": status,
                "latency_ms": round(elapsed_ms, 3),
                "text": text,
                "normalized_text": normalized,
                "passed": variant_passed,
                "openai_usage": compact_openai_usage(
                    body.get("usage") if isinstance(body, dict) else None
                ),
                "cusco_usage": compact_cusco_usage(
                    body.get("cusco") if isinstance(body, dict) else None
                ),
                "compaction_result": compaction_result,
                "response_error": (
                    body.get("error") if isinstance(body, dict) else None
                ),
            }
            if context_id is not None:
                call("DELETE", f"/cusco/v1/contexts/{context_id}")
            if not variant_passed:
                passed = False
                error = f"{variant} failed observable semantic assertions"
        if passed and (
            variants["control"]["normalized_text"]
            != variants["compacted"]["normalized_text"]
        ):
            passed = False
            error = "compacted output diverged from the uncompacted control"
        stats["passed" if passed else "failed"] += 1
        comparisons.append(
            {
                "name": case["name"],
                "required_fragments": case.get("required_fragments", []),
                "exact_normalized": case.get("exact_normalized"),
                "passed": passed,
                "error": error,
                "variants": variants,
            }
        )
    return {
        "schema_version": workload["schema_version"],
        "workload_version": workload["workload_version"],
        "workload": str(SEMANTIC_WORKLOAD),
        "comparisons": comparisons,
        "passed": all(comparison["passed"] for comparison in comparisons),
    }




def run():
    cases = [
        (
            "model_pull",
            "POST",
            "/cusco/v1/api/pull",
            lambda: call("POST", "/cusco/v1/api/pull", {"model": MODEL, "stream": False}),
            lambda status, body: has(status, body, "status"),
        ),
        (
            "openapi",
            "GET",
            "/openai/v1/openapi.json",
            lambda: call("GET", "/openai/v1/openapi.json"),
            lambda status, body: has(status, body, "paths"),
        ),
        ("models", "GET", "/openai/v1/models", list_models, lambda status, body: list_field(status, body, "data")),
        (
            "completion",
            "POST",
            "/openai/v1/completions",
            lambda: create_completion(
                {
                    "model": MODEL,
                    "prompt": "Reply with exactly: smoke-ok",
                    "max_tokens": 4,
                    "temperature": 0,
                    "seed": 10,
                }
            ),
            lambda status, body: list_field(status, body, "choices"),
        ),
        (
            "chat",
            "POST",
            "/openai/v1/chat/completions",
            lambda: create_chat_completion(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Reply with exactly: smoke-ok"}],
                    "max_tokens": 4,
                    "temperature": 0,
                    "seed": 10,
                }
            ),
            lambda status, body: list_field(status, body, "choices"),
        ),
        (
            "chat_structured_output",
            "POST",
            "/openai/v1/chat/completions",
            lambda: create_chat_completion(
                {
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Return the requested JSON object.",
                        }
                    ],
                    "max_tokens": 64,
                    "temperature": 0,
                    "seed": 10,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "smoke_result",
                            "strict": True,
                            "schema": STRUCTURED_SCHEMA,
                        },
                    },
                }
            ),
            chat_structured,
        ),
        (
            "responses",
            "POST",
            "/openai/v1/responses",
            lambda: create_response(
                {
                    "model": MODEL,
                    "input": "Reply with exactly: smoke-ok",
                    "max_output_tokens": 4,
                    "temperature": 0,
                    "seed": 10,
                    "tool_choice": "auto",
                    "store": False,
                    "tools": [
                        {
                            "type": "function",
                            "name": "unused_smoke_tool",
                            "description": "An optional tool that the prompt does not require",
                            "parameters": {"type": "object", "properties": {}},
                        }
                    ],
                }
            ),
            lambda status, body: has(status, body, "output"),
        ),
        (
            "responses_structured_output",
            "POST",
            "/openai/v1/responses",
            lambda: create_response(
                {
                    "model": MODEL,
                    "input": "Return the requested JSON object.",
                    "max_output_tokens": 64,
                    "temperature": 0,
                    "seed": 10,
                    "store": False,
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "smoke_result",
                            "strict": True,
                            "schema": STRUCTURED_SCHEMA,
                        }
                    },
                }
            ),
            responses_structured,
        ),
        (
            "responses_required_tool_call",
            "POST",
            "/openai/v1/responses",
            lambda: create_response(
                {
                    "model": MODEL,
                    "input": "Call lookup_weather with city Paris.",
                    "max_output_tokens": 64,
                    "temperature": 0,
                    "seed": 10,
                    "store": False,
                    "tool_choice": "required",
                    "tools": [
                        {
                            "type": "function",
                            "name": "lookup_weather",
                            "description": "Look up weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {
                                        "type": "string",
                                        "enum": ["Paris"],
                                    }
                                },
                                "required": ["city"],
                                "additionalProperties": False,
                            },
                            "strict": True,
                        }
                    ],
                }
            ),
            required_tool_call,
        ),
        (
            "responses_sdk_lifecycle",
            "POST,GET,DELETE",
            "/openai/v1/responses",
            response_lifecycle,
            lambda status, body: has(status, body, "deleted"),
        ),
        (
            "context_create",
            "POST",
            "/cusco/v1/contexts",
            lambda: call("POST", "/cusco/v1/contexts", {}),
            lambda status, body: has(status, body, "id"),
        ),
        (
            "context_import",
            "POST",
            "/cusco/v1/contexts/import",
            lambda: call("POST", "/cusco/v1/contexts/import", {"tokens": ["smoke", "context"]}),
            imported,
        ),
        (
            "compaction_strategies",
            "GET",
            "/cusco/v1/compaction/strategies",
            lambda: call("GET", "/cusco/v1/compaction/strategies"),
            lambda status, body: list_field(status, body, "strategies"),
        ),
        (
            "status",
            "GET",
            "/cusco/v1/status",
            lambda: call("GET", "/cusco/v1/status"),
            lambda status, body: has(status, body, "residency"),
        ),
    ]

    results = []
    latencies = []
    context_id = None
    created_context_ids = set()
    stats = {
        "requests": 0,
        "passed": 0,
        "failed": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "evaluated_tokens": 0,
        "prefill_cached_tokens": 0,
        "prefill_uncached_tokens": 0,
    }

    for name, method, path, request, check in cases:
        status, _, body, elapsed_ms = request()
        latencies.append(elapsed_ms)
        stats["requests"] += 1
        error = None
        merge_usage_fields(stats, body)

        try:
            check(status, body)
            passed = True
            stats["passed"] += 1
            if name in {"context_create", "context_import"} and isinstance(body, dict):
                created_id = body.get("id")
                if created_id is not None:
                    created_context_ids.add(created_id)
                if name == "context_import":
                    context_id = created_id
        except AssertionError as exc:
            passed = False
            error = f"{exc}; response={body!r}"
            stats["failed"] += 1

        entry = {
            "name": name,
            "method": method,
            "path": path,
            "status": status,
            "latency_ms": round(elapsed_ms, 3),
            "passed": passed,
            "error": error,
        }
        if isinstance(body, dict):
            if isinstance(body.get("usage"), dict):
                entry["openai_usage"] = compact_openai_usage(body["usage"])
            if isinstance(body.get("cusco"), dict):
                entry["cusco_usage"] = compact_cusco_usage(body["cusco"])
        results.append(entry)

    if context_id is not None:
        status, _, body, elapsed_ms = create_completion(
            {
                "model": MODEL,
                "prompt": "This is a short context-seed paragraph used only for cache-reuse smoke checks. "
                          "It discusses determinism, admission control, and residency with deterministic behavior.",
                "context_id": context_id,
                "max_tokens": 1,
                "temperature": 0,
                "seed": 10,
            }
        )
        latencies.append(elapsed_ms)
        stats["requests"] += 1
        error = None
        merge_usage_fields(stats, body)
        try:
            list_field(status, body, "choices")
            passed = True
            stats["passed"] += 1
        except AssertionError as exc:
            passed = False
            error = str(exc)
            stats["failed"] += 1
        entry = {
            "name": "context_reuse_seed",
            "method": "POST",
            "path": "/openai/v1/completions",
            "status": status,
            "latency_ms": round(elapsed_ms, 3),
            "passed": passed,
            "error": error,
        }
        if isinstance(body, dict):
            if isinstance(body.get("usage"), dict):
                entry["openai_usage"] = compact_openai_usage(body["usage"])
            if isinstance(body.get("cusco"), dict):
                entry["cusco_usage"] = compact_cusco_usage(body["cusco"])
        results.append(entry)

        status, _, body, elapsed_ms = create_completion(
            {
                "model": MODEL,
                "prompt": "Repeat the same point in one short sentence.",
                "context_id": context_id,
                "max_tokens": 1,
                "temperature": 0,
                "seed": 10,
            }
        )
        latencies.append(elapsed_ms)
        stats["requests"] += 1
        error = None
        merge_usage_fields(stats, body)
        try:
            list_field(status, body, "choices")
            passed = True
            stats["passed"] += 1
        except AssertionError as exc:
            passed = False
            error = str(exc)
            stats["failed"] += 1
        entry = {
            "name": "context_reuse_followup",
            "method": "POST",
            "path": "/openai/v1/completions",
            "status": status,
            "latency_ms": round(elapsed_ms, 3),
            "passed": passed,
            "error": error,
        }
        if isinstance(body, dict):
            if isinstance(body.get("usage"), dict):
                entry["openai_usage"] = compact_openai_usage(body["usage"])
            if isinstance(body.get("cusco"), dict):
                entry["cusco_usage"] = compact_cusco_usage(body["cusco"])
        results.append(entry)

    if context_id is not None:
        status, _, body, elapsed_ms = create_completion(
            {
                "model": MODEL,
                "prompt": "compact this context",
                "context_id": context_id,
                "max_tokens": 1,
                "temperature": 0,
                "seed": 10,
                "compaction": {
                    "strategy_preferences": ["window_tail"],
                    "target_tokens": 1,
                },
            }
        )
        latencies.append(elapsed_ms)
        stats["requests"] += 1
        error = None
        merge_usage_fields(stats, body)
        try:
            has(status, body, "cusco")
            result = body["cusco"].get("compaction_result")
            assert result and result["success"] and result["selected_strategy_id"] == "window_tail:v1", "missing successful window-tail result"
            passed = True
            stats["passed"] += 1
        except AssertionError as exc:
            passed = False
            error = str(exc)
            stats["failed"] += 1

        entry = {
            "name": "window_tail_compaction",
            "method": "POST",
            "path": "/openai/v1/completions",
            "status": status,
            "latency_ms": round(elapsed_ms, 3),
            "passed": passed,
            "error": error,
        }
        if isinstance(body, dict):
            if isinstance(body.get("usage"), dict):
                entry["openai_usage"] = compact_openai_usage(body["usage"])
            if isinstance(body.get("cusco"), dict):
                entry["cusco_usage"] = compact_cusco_usage(body["cusco"])
        results.append(entry)

        status, _, body, elapsed_ms = create_completion(
            {
                "model": MODEL,
                "prompt": "continue after compaction",
                "context_id": context_id,
                "max_tokens": 1,
                "temperature": 0,
                "seed": 10,
            }
        )
        latencies.append(elapsed_ms)
        stats["requests"] += 1
        error = None
        merge_usage_fields(stats, body)
        try:
            list_field(status, body, "choices")
            passed = True
            stats["passed"] += 1
        except AssertionError as exc:
            passed = False
            error = str(exc)
            stats["failed"] += 1

        entry = {
            "name": "compacted_successor_continuation",
            "method": "POST",
            "path": "/openai/v1/completions",
            "status": status,
            "latency_ms": round(elapsed_ms, 3),
            "passed": passed,
            "error": error,
        }
        if isinstance(body, dict):
            if isinstance(body.get("usage"), dict):
                entry["openai_usage"] = compact_openai_usage(body["usage"])
            if isinstance(body.get("cusco"), dict):
                entry["cusco_usage"] = compact_cusco_usage(body["cusco"])
        results.append(entry)


    stream_cases = [
        (
            "chat_sse_reconstruction",
            "/openai/v1/chat/completions",
            stream_chat_completion,
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Reply with exactly: stream-ok"}],
                "max_tokens": 4,
                "temperature": 0,
                "seed": 10,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            lambda events: any(
                isinstance(event.get("usage"), dict)
                and any(choice.get("finish_reason") is not None for choice in event.get("choices", []))
                for event in events
            ),
        ),
        (
            "chat_structured_output_sse",
            "/openai/v1/chat/completions",
            stream_chat_completion,
            {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": "Return the requested JSON object.",
                    }
                ],
                "max_tokens": 64,
                "temperature": 0,
                "seed": 10,
                "stream": True,
                "stream_options": {"include_usage": True},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "smoke_result",
                        "strict": True,
                        "schema": STRUCTURED_SCHEMA,
                    },
                },
            },
            chat_structured_stream,
        ),
        (
            "responses_sse_reconstruction",
            "/openai/v1/responses",
            stream_response,
            {
                "model": MODEL,
                # No one-token output can satisfy the required JSON object.
                "input": "Return the requested JSON object.",
                "text": {"format": {"type": "json_schema", "name": "smoke_result", "strict": True, "schema": STRUCTURED_SCHEMA}},
                "max_output_tokens": 1,
                "temperature": 0,
                "seed": 10,
                "stream": True,
            },
            budget_limited_response_stream,
        ),
        (
            "responses_structured_output_sse",
            "/openai/v1/responses",
            stream_response,
            {
                "model": MODEL,
                "input": "Return the requested JSON object.",
                "max_output_tokens": 64,
                "temperature": 0,
                "seed": 10,
                "stream": True,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "smoke_result",
                        "strict": True,
                        "schema": STRUCTURED_SCHEMA,
                    }
                },
            },
            responses_structured_stream,
        ),
    ]
    for name, path, request_stream, payload, terminal_check in stream_cases:
        started = time.perf_counter_ns()
        status = 0
        events = []
        ids = None
        try:
            status, content_type, events, elapsed_ms = stream_call(
                lambda: request_stream(payload)
            )
            status_ok(status)
            assert "text/event-stream" in content_type, f"unexpected stream content type: {content_type}"
            ids = stable_stream_ids(events)
            assert terminal_check(events), "stream has no terminal event with usage"
            passed, error = True, None
            stats["passed"] += 1
        except (AssertionError, ValueError, urllib.error.URLError) as exc:
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            passed, error = False, str(exc)
            stats["failed"] += 1
        stats["requests"] += 1
        latencies.append(elapsed_ms)
        results.append(
            {
                "name": name,
                "method": "POST",
                "path": path,
                "status": status,
                "latency_ms": round(elapsed_ms, 3),
                "passed": passed,
                "error": error,
                "event_count": len(events),
                "stable_ids": ids,
            }
        )
    gpu = None
    selected = os.environ.get("CUSCO_SELECTED_GPU_PCI_IDS")
    if selected is not None or "CUSCO_REQUESTED_HOST_GPU" in os.environ:
        path = "/cusco/v1/analytics/gpu-memory"
        status, _, body, elapsed_ms = call("GET", path)
        try:
            if status != 200:
                raise ValueError(f"GPU memory endpoint returned HTTP {status}")
            if selected is None:
                raise ValueError("GPU smoke requires a selected host GPU inventory")
            validate_gpu_memory(selected, body)
            passed, error = True, None
        except ValueError as exc:
            passed, error = False, str(exc)
        stats["passed" if passed else "failed"] += 1
        stats["requests"] += 1
        latencies.append(elapsed_ms)
        results.append({
            "name": "selected_gpu_allocation", "method": "GET", "path": path,
            "status": status, "latency_ms": round(elapsed_ms, 3),
            "passed": passed, "error": error,
        })
        gpu = {
            "selected_pci_ids": selected.split(",") if selected is not None else None,
            "observed": body,
        }
    for created_id in created_context_ids:
        call("DELETE", f"/cusco/v1/contexts/{created_id}")
    call("DELETE", "/cusco/v1/api/delete", {"model": MODEL})
    reload_status, _, _, _ = call(
        "POST",
        "/cusco/v1/api/pull",
        {"model": MODEL, "stream": False},
    )
    if reload_status != 200:
        stats["failed"] += 1
    if "semantic_evidence" not in locals():
        semantic_evidence = run_semantic_comparisons(stats, latencies)
    total_prefill_work = stats["prefill_cached_tokens"] + stats["prefill_uncached_tokens"]
    if total_prefill_work:
        stats["cache_ratio"] = round(stats["prefill_cached_tokens"] / total_prefill_work, 6)
    else:
        stats["cache_ratio"] = 0.0

    stats["latency_ms"] = {
        "count": len(latencies),
        "min": round(min(latencies), 3),
        "median": round(statistics.median(latencies), 3),
        "max": round(max(latencies), 3),
    }

    report = {
        "schema_version": 1,
        "deterministic": True,
        "base_url": BASE,
        "gpu": gpu,
        "scenarios": results,
        "stats": stats,
        "semantic_evidence": semantic_evidence,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(run())
