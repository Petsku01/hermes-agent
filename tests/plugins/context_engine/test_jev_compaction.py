"""Behavior contracts for the bundled Jev context engine."""

from __future__ import annotations

import json
import socket
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from plugins.context_engine import load_context_engine


@pytest.fixture
def mkengine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Load through context-engine discovery and isolate process-level state."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    made = []

    def make(**config: Any):
        engine = load_context_engine("jev_compaction")
        assert engine is not None
        module = sys.modules[engine.__class__.__module__]
        module._COOLDOWNS.clear()
        module._SUCCESS_COOLDOWNS.clear()
        if config:
            engine = engine.__class__(config)
        engine.bind_session_state(None, f"session-{len(made)}")
        made.append(engine)
        return engine

    return make


def _module(engine: Any):
    return sys.modules[engine.__class__.__module__]


def _transcript(n: int = 20, result_size: int = 800):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "setup",
            "tool_calls": [
                {"id": "head", "function": {"name": "setup", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "head", "content": "setup complete"},
    ]
    for index in range(n):
        tid = f"call-{index}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "working",
                    "tool_calls": [
                        {
                            "id": tid,
                            "function": {
                                "name": f"tool-{index}",
                                "arguments": json.dumps({"query": f"value-{index} " * 30}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": tid,
                    "content": f"result-{index} " + "x" * result_size,
                },
            ]
        )
    messages.extend(
        [
            {"role": "assistant", "content": "recent 1"},
            {"role": "user", "content": "recent 2"},
            {"role": "assistant", "content": "recent 3"},
            {"role": "user", "content": "recent 4"},
            {"role": "assistant", "content": "recent 5"},
            {"role": "user", "content": "recent 6"},
        ]
    )
    return messages


def _answers(questions, call_score=0.9, result_score=0.9):
    return {
        key: {"noul": call_score if key.startswith("keep_call_") else result_score}
        for key in questions
    }


def test_real_discovery_registers_engine(mkengine):
    engine = mkengine()
    assert engine.name == "jev_compaction"  # must match discovery/config key
    assert engine.has_content_to_compress(_transcript(1))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.7, 0.7),
        ("0.4", 0.4),
        (True, None),
        (float("nan"), None),
        (float("inf"), None),
        (1.5, None),
        (-0.1, None),
        ({"noul": 0.5}, None),
    ],
)
def test_noul_accepts_only_finite_unit_interval_numbers(mkengine, value, expected):
    module = _module(mkengine())
    result = module._noul(value)
    if expected is None:
        assert result is None
    else:
        assert result == expected


def test_ownership_signals_are_exact(mkengine):
    module = _module(mkengine())
    assert module._is_handled(module._MARKER)
    assert module._is_handled(f"  {module._MARKER}  ")
    assert module._is_handled("payload" + module._TRUNC_SUFFIX)
    assert not module._is_handled(f"log mentions {module._MARKER} in passing")
    assert not module._is_handled("ordinary result")


def test_token_estimation_and_clipping_are_bounded(mkengine):
    module = _module(mkengine())
    assert module._est_tokens("漢字" * 100) >= 190
    assert module._est_tokens("abcdef" * 100) <= 120
    clipped, estimate = module._clip_to_tokens("a" * 12_000, 100)
    assert estimate <= 100
    assert len(clipped) < 12_000
    assert module._clip_to_tokens("a" * 100, 1_000)[0] == "a" * 100
    assert module._clip_to_tokens("", 100) == ("", 0)


def test_invalid_config_falls_back_and_relations_hold(mkengine):
    engine = mkengine(
        keep_threshold=1.7,
        truncate_threshold=-0.2,
        timeout_s=-5,
        max_batches=2.5,
        base_url="https://safe.example",
    )
    assert engine._cfg["keep_threshold"] == 0.6
    assert engine._cfg["truncate_threshold"] == 0.5
    assert engine._cfg["timeout_s"] == 45
    assert engine._cfg["max_batches"] == 6

    related = mkengine(truncate_threshold=0.9, keep_threshold=0.6)
    assert related._cfg["truncate_threshold"] <= related._cfg["keep_threshold"]
    assert mkengine(max_batches=3)._cfg["max_batches"] == 3


def test_insecure_endpoint_disables_automatic_compression(mkengine):
    engine = mkengine(base_url="http://insecure.example/v1")
    messages = _transcript(5)
    assert engine._disabled is True
    assert engine.compress(messages) is messages
    assert engine.last_stats == {"skipped": "disabled_insecure_base_url"}


def test_multi_tool_call_sites_keep_the_matching_function(mkengine):
    engine = mkengine()
    messages = [
        {
            "role": "assistant",
            "content": "parallel work",
            "tool_calls": [
                {
                    "id": "read-id",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                },
                {
                    "id": "run-id",
                    "function": {"name": "terminal", "arguments": '{"command":"pytest"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "read-id", "content": "source"},
        {"role": "tool", "tool_call_id": "run-id", "content": "passed"},
    ]
    sites = {site["tid"]: site for site in engine._call_sites(messages)}
    assert (sites["read-id"]["tool"], sites["read-id"]["input"]) == (
        "read_file",
        '{"path":"a.py"}',
    )
    assert (sites["run-id"]["tool"], sites["run-id"]["input"]) == (
        "terminal",
        '{"command":"pytest"}',
    )


def test_ambiguous_ids_are_kept_out_of_scoring(mkengine):
    engine = mkengine()
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "dup", "function": {"name": "a", "arguments": "1"}},
                {"id": "dup", "function": {"name": "b", "arguments": "2"}},
            ],
        },
        {"role": "tool", "tool_call_id": "dup", "content": "one"},
        {"role": "tool", "tool_call_id": "dup", "content": "two"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "clean", "function": {"name": "c", "arguments": "3"}}
            ],
        },
        {"role": "tool", "tool_call_id": "clean", "content": "three"},
    ]
    assert [site["tid"] for site in engine._call_sites(messages)] == ["clean"]


def test_head_protection_counts_non_system_rows_and_whole_pair(mkengine):
    engine = mkengine()
    messages = _transcript(5)
    protected = engine._protected_indices(messages)
    assert protected == {0, 1, 2, 3}
    protected_sites = [
        site
        for site in engine._call_sites(messages)
        if site["call_idx"] in protected or site["result_idx"] in protected
    ]
    assert [site["tid"] for site in protected_sites] == ["head"]


def test_fit_state_never_exceeds_budget_including_cjk(mkengine):
    engine = mkengine(max_state_tokens=50)
    state, estimate = engine._fit_state(_transcript(30, result_size=2_000))
    assert state
    assert estimate <= 50
    module = _module(engine)
    assert module._clip_to_tokens("漢字" * 2_000, 100)[1] <= 100


def test_decision_table_preserves_structure_and_text(mkengine):
    engine = mkengine(min_reclaim_tokens=1)
    scores = {
        "keep": (0.9, 0.9),
        "truncate": (0.9, 0.3),
        "marker": (0.3, 0.3),
        "middle": (0.3, 0.55),
        "bad-call": (None, 0.2),
        "bad-result": (0.2, None),
    }
    messages = _transcript(3)
    for tid in scores:
        messages[-6:-6] = [
            {
                "role": "assistant",
                "content": f"text-{tid}",
                "tool_calls": [
                    {"id": tid, "function": {"name": "work", "arguments": tid}}
                ],
            },
            {"role": "tool", "tool_call_id": tid, "content": "R" * 1_000},
        ]

    def fake_ask(_state, questions, timeout_s):
        answer = _answers(questions)
        for tid, (call_score, result_score) in scores.items():
            answer[f"keep_call_{tid}"] = {
                "noul": "invalid" if call_score is None else call_score
            }
            answer[f"keep_result_{tid}"] = {
                "noul": "invalid" if result_score is None else result_score
            }
        return answer

    engine._jev_ask = fake_ask
    output = engine.compress(messages)
    module = _module(engine)
    by_id = {
        row["tool_call_id"]: row
        for row in output
        if row.get("role") == "tool" and row.get("tool_call_id")
    }
    assert by_id["keep"]["content"] == "R" * 1_000
    assert by_id["truncate"]["content"].endswith(module._TRUNC_SUFFIX)
    # v3.5: marker may be the legacy short form OR the spill-pointer form
    # (both are ownership signals via _is_handled)
    marker_content = by_id["marker"]["content"]
    assert marker_content.startswith(module._MARKER.rstrip("]")) or \
        marker_content == module._MARKER
    assert by_id["middle"]["content"].endswith(module._TRUNC_SUFFIX)
    assert by_id["bad-call"]["content"] == "R" * 1_000
    assert by_id["bad-result"]["content"] == "R" * 1_000
    assert len(output) == len(messages)

    input_text = [
        row.get("content")
        for row in messages
        if row.get("role") in {"system", "user", "assistant"}
    ]
    output_text = [
        row.get("content")
        for row in output
        if row.get("role") in {"system", "user", "assistant"}
    ]
    assert output_text == input_text
    call_ids = {
        call["id"]
        for row in output
        for call in row.get("tool_calls") or []
    }
    assert all(
        row.get("tool_call_id") in call_ids
        for row in output
        if row.get("role") == "tool"
    )
    assert engine.last_stats["saved_est"] >= 0


def test_handled_results_are_not_rescored(mkengine):
    engine = mkengine()
    module = _module(engine)
    messages = _transcript(10)
    handled = {"call-1", "call-2", "call-3"}
    for row in messages:
        if row.get("tool_call_id") in handled:
            row["content"] = "old" + module._TRUNC_SUFFIX
    sites = engine._call_sites(messages)
    assert {
        site["tid"]
        for site in sites
        if module._is_handled(module._result_text(messages[site["result_idx"]]))
    } == handled


def test_entire_egress_payload_is_redacted(mkengine, monkeypatch):
    engine = mkengine()
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            questions = json.loads(captured["body"])["questions"]
            return json.dumps({"answers": _answers(questions)}).encode()

    def fake_urlopen(request, timeout):
        captured["body"] = request.data.decode()
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    questions = {
        "keep_call_secret": {
            "type": "noul",
            "instructions": 'write({"password":"hunter2secret"})',
        }
    }
    answers = engine._jev_ask("password=state-secret", questions, 5)
    assert answers
    assert "hunter2secret" not in captured["body"]
    assert "state-secret" not in captured["body"]
    assert captured["timeout"] <= 5


def test_redaction_failure_prevents_egress(mkengine, monkeypatch):
    engine = mkengine()
    import agent.redact as redact

    def fail(*_args, **_kwargs):
        raise RuntimeError("redactor failed")

    monkeypatch.setattr(redact, "redact_sensitive_text", fail)
    called = False

    def unexpected_urlopen(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("transport must not run")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_urlopen)
    with pytest.raises(RuntimeError, match="egress redaction failed"):
        engine._jev_ask("secret", {"q": {"instructions": "secret"}}, 5)
    assert called is False


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (urllib.error.HTTPError("url", 408, "timeout", None, None), "transient"),
        (urllib.error.HTTPError("url", 429, "limited", None, None), "transient"),
        (urllib.error.HTTPError("url", 500, "down", None, None), "transient"),
        (urllib.error.HTTPError("url", 401, "denied", None, None), "permanent"),
        (urllib.error.URLError(Exception("timed out")), "transient"),
        (urllib.error.URLError(Exception("Connection refused")), "transient"),
        (
            urllib.error.URLError(socket.gaierror(-2, "Name or service not known")),
            "permanent",
        ),
        (RuntimeError("other"), "permanent"),
    ],
)
def test_transport_error_classification(mkengine, error, expected):
    assert mkengine()._classify_transport_error(error) == expected


@pytest.mark.parametrize(
    ("error", "minimum", "maximum"),
    [
        (RuntimeError("TYPESAFE_API_KEY not set"), 850, 900),
        (urllib.error.URLError(Exception("timed out")), 250, 300),
        (urllib.error.HTTPError("url", 429, "limited", None, None), 250, 300),
        (urllib.error.HTTPError("url", 401, "denied", None, None), 850, 900),
    ],
)
def test_transport_failures_are_fail_open_and_host_visible(
    mkengine, error, minimum, maximum
):
    engine = mkengine()
    messages = _transcript()

    def fail(*_args, **_kwargs):
        raise error

    engine._jev_ask = fail
    assert engine.compress(messages) is messages
    remaining = engine._cooldown_remaining()
    assert minimum < remaining <= maximum
    cooldown = engine.get_active_compression_failure_cooldown()
    assert cooldown and cooldown["remaining_seconds"] > minimum
    assert engine.last_stats["error"]

    assert engine.compress(messages, force=True) is messages


def test_success_and_failure_cooldown_channels_have_distinct_host_behavior(mkengine):
    success = mkengine()
    success._arm_cooldown(300, "useful", success=True)
    assert success.should_compress_info(500_000) == (False, None)
    assert success.get_active_compression_failure_cooldown() is None
    assert success.compress(_transcript())
    assert success.last_stats["skipped"] == "cooldown"

    failure = mkengine()
    failure._arm_cooldown(300, "timeout", success=False)
    should, reason = failure.should_compress_info(500_000)
    assert should is False
    assert reason and "failure" in reason
    assert failure.get_active_compression_failure_cooldown() is not None

    both = mkengine()
    both._arm_cooldown(300, "useful", success=True)
    both._arm_cooldown(300, "timeout", success=False)
    assert both.should_compress_info(500_000)[1]


def test_cooldowns_expire_and_are_session_scoped(mkengine, monkeypatch):
    engine = mkengine()
    module = _module(engine)
    now = time.time()
    monkeypatch.setattr(module.time, "time", lambda: now)
    engine._arm_cooldown(10, "success", success=True)
    assert engine._cooldown_remaining() == 10
    monkeypatch.setattr(module.time, "time", lambda: now + 11)
    assert engine._cooldown_remaining() == 0
    assert engine.get_active_compression_failure_cooldown() is None

    unbound = engine.__class__({})
    unbound._arm_cooldown(300, "ignored")
    assert unbound._cooldown_remaining() == 0

    other = engine.__class__({})
    other.bind_session_state(None, "other-session")
    assert other._cooldown_remaining() == 0


def test_threshold_and_usage_host_contracts(mkengine):
    engine = mkengine()
    threshold = engine.threshold_tokens
    engine.update_model("large-model", 1_048_576)
    assert engine.threshold_tokens == threshold
    assert engine.should_compress(50_000) is False
    assert engine.should_compress(150_000) is True
    assert engine.should_compress(None) is False

    engine.update_from_response(
        {"prompt_tokens": 123, "completion_tokens": 45, "total_tokens": 168}
    )
    assert (
        engine.last_prompt_tokens,
        engine.last_completion_tokens,
        engine.last_total_tokens,
    ) == (123, 45, 168)
    engine.update_from_response({"prompt_tokens": True, "completion_tokens": "bad"})
    engine.update_from_response("not a mapping")
    assert (engine.last_prompt_tokens, engine.last_completion_tokens) == (123, 45)


def test_useful_and_useless_successes_arm_internal_cooldowns(mkengine):
    useful = mkengine(min_reclaim_tokens=2_000)
    useful._jev_ask = lambda _state, questions, timeout_s: _answers(
        questions, call_score=0.2, result_score=0.2
    )
    useful.compress(_transcript(40, result_size=1_500))
    assert useful.last_stats["saved_est"] >= 2_000
    assert 250 < useful._cooldown_remaining() <= 300
    assert useful.get_active_compression_failure_cooldown() is None
    assert useful.compression_count == 1

    useless = mkengine(min_reclaim_tokens=2_000)
    useless._jev_ask = lambda _state, questions, timeout_s: _answers(questions)
    useless.compress(_transcript(40, result_size=1_500))
    assert useless.last_stats["saved_est"] < 2_000
    assert 850 < useless._cooldown_remaining() <= 900
    assert useless.get_active_compression_failure_cooldown() is None


def test_batch_cap_keeps_unscored_work_and_avoids_cooldown(mkengine):
    engine = mkengine(max_batches=2, max_request_tokens=3_200)
    engine._jev_ask = lambda _state, questions, timeout_s: _answers(questions)
    output = engine.compress(_transcript(40), current_tokens=200_000)
    assert len(output) == len(_transcript(40))
    assert engine.last_stats["batches"] == 2
    assert engine.last_stats["unscored_kept"] > 0
    assert engine._cooldown_remaining() == 0


def test_api_timeout_never_exceeds_remaining_deadline(mkengine):
    engine = mkengine(max_request_tokens=3_200, max_total_s=12, timeout_s=45)
    timeouts = []

    def record(_state, questions, timeout_s):
        timeouts.append(timeout_s)
        return _answers(questions)

    engine._jev_ask = record
    engine.compress(_transcript(20))
    assert timeouts
    assert all(0 < timeout <= 12 for timeout in timeouts)


def test_truncation_never_grows_a_short_result(mkengine):
    engine = mkengine(truncate_head_chars=300)
    messages = _transcript(6, result_size=20)
    engine._jev_ask = lambda _state, questions, timeout_s: _answers(
        questions, call_score=0.9, result_score=0.2
    )
    output = engine.compress(messages)
    by_id = {
        row["tool_call_id"]: row["content"]
        for row in output
        if row.get("role") == "tool"
    }
    assert by_id["call-0"] == "result-0 " + "x" * 20
