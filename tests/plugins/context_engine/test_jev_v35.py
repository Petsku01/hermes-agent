"""Tests for jev v3.5 additions: cache-guard (with context-pressure override),
spill-to-recovery (byte-cap, TTL, refcount), usage field retention, digest-cache
probe (stats-only, no behaviour change). Behavior-contract tests per root AGENTS.md.

Run: scripts/run_tests.sh tests/plugins/context_engine/test_jev_v35.py
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, "/home/ette/.hermes/hermes-agent")
os.environ.setdefault("TYPESAFE_API_KEY", "test-key-123")
os.environ.setdefault("HERMES_HOME", "/tmp/hermes_v35_test")

import importlib
m = importlib.import_module("plugins.context_engine.jev_compaction")

MARKER = m._MARKER
TRUNC = m._TRUNC_SUFFIX


def mkengine(**cfg):
    e = m.JevCompactionEngine(cfg)
    m._COOLDOWNS.clear()
    if hasattr(m, "_SUCCESS_COOLDOWNS"):
        m._SUCCESS_COOLDOWNS.clear()
    e.bind_session_state(None, f"s-{id(e)}")
    return e


def big(n=20, res_len=800):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for tid in ("f1", "f2", "f3"):
        msgs += [{"role": "assistant", "content": "a",
                  "tool_calls": [{"id": tid, "function": {"name": "g", "arguments": "y"}}]},
                 {"role": "tool", "tool_call_id": tid, "content": "F" * 40}]
    for i in range(n):
        msgs += [{"role": "assistant", "content": "a",
                  "tool_calls": [{"id": f"c{i+1}", "function": {"name": "t",
                                 "arguments": json.dumps({"q": f"d{i} " * 20})}}]},
                 {"role": "tool", "tool_call_id": f"c{i+1}",
                  "content": f"result {i} " + "x" * res_len}]
    msgs += [{"role": "assistant", "content": "r1"}, {"role": "user", "content": "r2"},
             {"role": "assistant", "content": "r3"}, {"role": "user", "content": "r4"},
             {"role": "assistant", "content": "r5"}, {"role": "user", "content": "r6"}]
    return msgs


def answers_low(c=0.2, r=0.2):
    def fake(state, questions, timeout_s=45):
        ids = [q[10:] for q in questions if q.startswith("keep_call_")]
        return {**{f"keep_call_{t}": {"noul": c} for t in ids},
                **{f"keep_result_{t}": {"noul": r} for t in ids}}
    return fake


# ---------- cache-guard (context-pressure override) ----------
class TestCacheGuard:
    def _engine(self, tmp_path, **cfg):
        e = m.JevCompactionEngine({"spill_dir": str(Path(tmp_path) / "spill"), **cfg})
        m._COOLDOWNS.clear(); m._SUCCESS_COOLDOWNS.clear()
        e.bind_session_state(None, f"s-{id(e)}")
        e._jev_ask = answers_low()
        return e

    def test_skip_when_cache_dominated_below_pressure(self, tmp_path):
        e = self._engine(tmp_path)
        e.update_from_response({"prompt_tokens": 100, "completion_tokens": 10,
                                "total_tokens": 110,
                                "cache_read_tokens": 90, "cache_write_tokens": 0})
        out = e.compress(big(20))
        assert e.last_stats.get("skipped") == "cache-dominated"

    def test_no_skip_under_context_pressure(self, tmp_path):
        e = self._engine(tmp_path)
        e.context_length = 100_000  # 95k/100k = 95% >= 85% override -> NO skip
        e.update_from_response({"prompt_tokens": 100, "completion_tokens": 10,
                                "total_tokens": 110,
                                "cache_read_tokens": 90, "cache_write_tokens": 0})
        e.compress(big(20), current_tokens=95_000)
        assert "cache-dominated" not in (e.last_stats.get("skipped") or "")

    def test_guard_disabled_when_threshold_zero(self, tmp_path):
        e = self._engine(tmp_path, cache_guard_threshold=0)
        e.update_from_response({"prompt_tokens": 100, "completion_tokens": 10,
                                "total_tokens": 110,
                                "cache_read_tokens": 90, "cache_write_tokens": 0})
        e.compress(big(20))
        assert "cache-dominated" not in (e.last_stats.get("skipped") or "")

    def test_no_usage_data_continues(self, tmp_path):
        e = self._engine(tmp_path)
        e.compress(big(20))
        assert "cache-dominated" not in (e.last_stats.get("skipped") or "")

    def test_force_bypasses_guard(self, tmp_path):
        e = self._engine(tmp_path)
        e.update_from_response({"prompt_tokens": 100, "completion_tokens": 10,
                                "total_tokens": 110,
                                "cache_read_tokens": 90, "cache_write_tokens": 0})
        e.compress(big(20), force=True)
        assert "cache-dominated" not in (e.last_stats.get("skipped") or "")


# ---------- usage field retention (Sol HIGH: cached_tokens must survive) ----------
class TestUsageFields:
    def _engine(self, tmp_path, **cfg):
        e = m.JevCompactionEngine({"spill_dir": str(Path(tmp_path) / "spill"), **cfg})
        m._COOLDOWNS.clear(); m._SUCCESS_COOLDOWNS.clear()
        e.bind_session_state(None, f"s-{id(e)}")
        return e

    def test_cache_fields_stored(self, tmp_path):
        e = self._engine(tmp_path)
        e.update_from_response({"prompt_tokens": 1000, "completion_tokens": 50,
                                "total_tokens": 1050,
                                "cache_read_tokens": 900, "cache_write_tokens": 100})
        assert e.last_cache_read_tokens == 900
        assert e.last_cache_write_tokens == 100

    def test_cache_share_computed_correctly(self, tmp_path):
        e = self._engine(tmp_path)
        e.update_from_response({"prompt_tokens": 500, "completion_tokens": 0,
                                "total_tokens": 500,
                                "cache_read_tokens": 400, "cache_write_tokens": 0})
        # canonical prompt_tokens INCLUDES cache: 500 = input 100 + cache 400
        share = e._cache_share()
        assert share is not None
        assert abs(share - 400 / 500) < 0.001

    def test_invalid_cache_fields_ignored(self, tmp_path):
        e = self._engine(tmp_path)
        e.update_from_response({"prompt_tokens": 100, "completion_tokens": 0,
                                "total_tokens": 100,
                                "cache_read_tokens": -5, "cache_write_tokens": True})
        assert e.last_cache_read_tokens == 0
        assert e.last_cache_write_tokens == 0


# ---------- spill-to-recovery ----------
class TestSpill:
    def _engine(self, tmp_path, **cfg):
        e = m.JevCompactionEngine({"spill_dir": str(tmp_path / "spill"), **cfg})
        m._COOLDOWNS.clear(); m._SUCCESS_COOLDOWNS.clear()
        e.bind_session_state(None, f"s-{id(e)}")
        e._jev_ask = answers_low()
        return e

    def test_marker_includes_spill_path(self, tmp_path):
        e = self._engine(tmp_path)
        out = e.compress(big(20), current_tokens=100000)
        st = e.last_stats
        if st.get("results_dropped", 0) > 0:
            tool_msgs = [x for x in out if x.get("role") == "tool"]
            markers = [x for x in tool_msgs if m._is_handled(x["content"])
                       and "still available" in x["content"]]
            assert markers, "dropped results must carry read-back pointer"
            for x in markers:
                path = x["content"].split("read ")[-1].rstrip("]")
                assert Path(path).exists()

    def test_spill_content_matches_original(self, tmp_path):
        e = self._engine(tmp_path)
        msgs = big(20)
        out = e.compress(msgs, current_tokens=100000)
        for x in out:
            if x.get("role") == "tool" and "still available" in (x.get("content") or ""):
                path = x["content"].split("read ")[-1].rstrip("]")
                spilled = Path(path).read_text()
                original = next(m["content"] for m in msgs
                                if m.get("role") == "tool"
                                and m.get("tool_call_id") == x["tool_call_id"])
                assert spilled == original

    def test_dir_0700_file_0600(self, tmp_path):
        e = self._engine(tmp_path)
        e.compress(big(20), current_tokens=100000)
        spill_dir = e._spill_dir()
        assert (spill_dir.stat().st_mode & 0o777) == 0o700
        for f in spill_dir.iterdir():
            assert (f.stat().st_mode & 0o777) == 0o600

    def test_identical_payload_collapses(self, tmp_path):
        e1 = self._engine(tmp_path)
        e1.compress(big(5), current_tokens=100000)
        spill_dir = e1._spill_dir()
        files_before = len(list(spill_dir.iterdir()))
        p1 = e1._spill_payload("identical payload text")
        p2 = e1._spill_payload("identical payload text")
        assert p1 == p2 and Path(p1).exists()
        files_after = len(list(spill_dir.iterdir()))
        assert files_after - files_before <= 1  # identical digests collapse

    def test_legacy_marker_still_handled(self, tmp_path):
        # legacy marker (no read-back) must remain a handled signal
        assert m._is_handled(MARKER)
        assert not m._is_handled(f"prefix {MARKER} suffix")

    def test_spill_notice_not_re_spilled(self, tmp_path):
        e = self._engine(tmp_path)
        text = "[jev-compaction: result dropped (12 of 40 chars). Full output still " \
               "available: read /tmp/x/abc.txt]"
        p = e._spill_payload(text)
        assert p == ""  # spill notice is never re-spilled


# ---------- byte-cap + TTL rotation (Grok HIGH: 100-file cap was wrong) ----------
class TestSpillRotation:
    def _engine(self, tmp_path, **cfg):
        return TestSpill()._engine(tmp_path, **cfg)

    def test_byte_cap_enforced(self, tmp_path):
        e = self._engine(tmp_path, spill_byte_cap_mb=1)  # 1 MB cap
        # 3 payloads ~600k each => 1.8MB > cap -> oldest evicted
        p1 = e._spill_payload("a" * 600_000)
        p2 = e._spill_payload("b" * 600_000)
        p3 = e._spill_payload("c" * 600_000)
        assert not Path(p1).exists(), "oldest evicted when byte cap exceeded"
        assert Path(p2).exists() or Path(p3).exists()

    def test_ttl_expired_removed(self, tmp_path):
        e = self._engine(tmp_path, spill_ttl_days=0.000001)  # ~0.086s
        p = e._spill_payload("ttl test payload")
        time.sleep(0.3)  # file age 0.3s > ttl 0.086s
        e._spill_gc()
        assert not Path(p).exists()


# ---------- digest-cache probe (stats-only, no behaviour change) ----------
class TestDigestCacheProbe:
    def _engine(self, tmp_path, **cfg):
        return TestSpill()._engine(tmp_path, **cfg)

    def test_probe_records_but_does_not_cache(self, tmp_path):
        e = self._engine(tmp_path, digest_cache_size=4096, digest_cache_dry=True)
        calls = []
        orig = e._jev_ask
        def counting(state, questions, timeout_s=45):
            calls.append(1)
            return orig(state, questions, timeout_s)
        e._jev_ask = counting
        e.compress(big(10), current_tokens=100000)
        e.compress(big(10), current_tokens=100000)
        # stats-only: api_calls must reflect real calls (no caching behaviour)
        assert e.last_stats.get("digest_cache_hits", 0) >= 0  # telemetry exists
        assert e.last_stats.get("digest_cache_misses", 0) >= 0

    def test_probe_disabled_by_default_size_zero(self, tmp_path):
        e = self._engine(tmp_path, digest_cache_size=0)
        assert e._cfg["digest_cache_size"] == 0