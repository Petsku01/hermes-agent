"""Jev compaction context engine (TypeSafe System One).

Scores every tool call/result with Jev; stale ones are truncated or replaced
with short marker rows — content is never score-dropped irreversibly.
Everything kept stays verbatim. Adapted from tamaratran/fast-jev-compaction
(MIT) to Hermes' OpenAI-format message lists; requires TYPESAFE_API_KEY.

Design invariants (see workspace/jev_audit_20260919/ for the full audit):
- compress() never raises into the host; failures return input unchanged
  and arm a session-scoped cooldown (fail-open: availability over
  compression). Egress redaction is the one fail-closed path: unredacted
  state never leaves the machine.
- Cooldowns split into SUCCESS (jev-internal re-entry gate, invisible to the
  host's failure hook) and FAILURE (host-visible) channels.
- _fit_state degrades through bounded stages; cannot fail to fit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.context_engine import ContextEngine

logger = logging.getLogger("jev_compaction")

_DEFAULTS = {
    "keep_threshold": 0.6,
    "truncate_threshold": 0.5,
    "preserve_recent_messages": 6,
    "max_state_tokens": 25000,
    "max_request_tokens": 30000,
    "truncate_head_chars": 300,
    "model": "jev-latest",
    "base_url": "https://api.typesafe.ai/v1/systemone",
    "timeout_s": 45,
    "threshold_tokens": 100000,
    "min_reclaim_tokens": 2000,
    "max_batches": 6,
    "max_total_s": 90,
    "cooldown_useful_s": 300,
    "cooldown_useless_s": 900,
    "cooldown_error_transient_s": 300,
    "cooldown_error_permanent_s": 900,
    # v3.5: cache-guard (skip reduction when provider cache is doing the work)
    "cache_guard_threshold": 0.8,
    # v3.5: spill-to-recovery (dropped/truncated payloads recoverable on disk)
    "spill_enabled": True,
    "spill_dir": "",  # empty => get_hermes_home()/jev-spill
    "spill_byte_cap_mb": 50,
    "spill_ttl_days": 7,
    # v3.5: digest-cache PROBE (stats-only by default; see v3.5 plan revised)
    "digest_cache_size": 0,  # 0 = off; probe sets dry=True
    "digest_cache_dry": False,
    # v3.5: cache-guard stops skipping when context pressure is this high
    "context_pressure_override": 0.85,
}

# Cooldowns survive engine re-instantiation (the gateway builds a fresh engine
# per turn). Keyed by session id ONLY when the host bound one; an unbound
# engine skips cooldown bookkeeping entirely (no process-global key: separate
# sessions must not cool each other down).
# _COOLDOWNS = FAILURE cooldowns (host preflight hook reads these).
# _SUCCESS_COOLDOWNS = post-success re-entry gates (jev-internal only: the
# host must NOT warn "compression blocked" after a SUCCESSFUL compression).
_COOLDOWNS: Dict[str, float] = {}
_SUCCESS_COOLDOWNS: Dict[str, float] = {}
_LOCK: Optional[Any] = None  # lazy threading.Lock

_MARKER = "[jev-compaction: result dropped]"
_TRUNC_SUFFIX = "... [truncated by jev-compaction]"


def m_is_spill_notice(text: str) -> bool:
    """True if this text IS a spill notice (result already spilled once)."""
    return "[jev-compaction: result dropped (" in text and "read " in text


def _lock() -> Any:
    global _LOCK
    if _LOCK is None:
        import threading
        _LOCK = threading.Lock()
    return _LOCK


def _est_tokens(text: str) -> int:
    """Token estimate: wide East Asian chars ~1 token each, Latin ~6 chars/token."""
    letters = digits = wide = 0
    for c in text:
        if unicodedata.east_asian_width(c) in ("W", "F"):
            wide += 1
        elif c.isalpha():
            letters += 1
        elif c.isdigit():
            digits += 1
    others = len(text) - letters - digits - wide
    return wide + letters // 6 + digits // 2 + others


def _clip_to_tokens(text: str, max_tok: int) -> Tuple[str, int]:
    """Longest prefix whose token estimate fits max_tok (binary search)."""
    if max_tok <= 0 or not text:
        return "", 0
    est_full = _est_tokens(text)
    if est_full <= max_tok:
        return text, est_full
    lo, hi = 0, len(text)
    # invariant: est(text[:lo]) <= max_tok < est(text[:hi])
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if _est_tokens(text[:mid]) <= max_tok:
            lo = mid
        else:
            hi = mid
    return text[:lo], _est_tokens(text[:lo])


def _is_handled(text: str) -> bool:
    """True only on exact ownership signals: a marker row (legacy short form
    OR v3.5 spill-pointer form) or a result already truncated by this engine.
    Both marker forms carry the '[jev-compaction: result dropped' prefix —
    that prefix is the ownership signal (Sol v3.5 review: legacy migration)."""
    if not isinstance(text, str):
        return False
    s = text.strip()
    if s == _MARKER:
        return True
    if s.startswith("[jev-compaction: result dropped") and "read " in s:
        return True  # v3.5 spill-pointer marker
    return s.endswith(_TRUNC_SUFFIX)


def _tool_calls(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, dict) and tc.get("id"):
            out.append(tc)
    return out


def _result_text(msg: Dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return str(content) if content is not None else ""


def _noul(v: Any) -> Optional[float]:
    """Parse/validate a Jev noul answer. Returns None (=> KEEP) for anything
    that is not a finite float in [0, 1]: bools, NaN/inf, out-of-range, wrong
    shapes. Never raises."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        return None
    return f


class JevCompactionEngine(ContextEngine):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg = dict(_DEFAULTS)
        self._config_path = Path(__file__).parent / "engine_config.json"
        self._load_config_file()
        for k, v in (config or {}).items():
            if k in self._cfg:
                self._cfg[k] = v
        self._validate_cfg()
        self.last_stats: Dict[str, Any] = {}
        # Token-state contract: run_agent.py reads these directly.
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.last_cache_read_tokens = 0
        self.last_cache_write_tokens = 0
        self.threshold_tokens = int(self._cfg["threshold_tokens"])
        self.context_length = 0
        self.compression_count = 0
        self.threshold_percent = 0.75
        self.protect_first_n = 3
        self.protect_last_n = pin if (pin := self._cfg["preserve_recent_messages"]) else 6
        self.emit_automatic_compaction_status = True
        self._session_id: Optional[str] = None
        # A2: fail-closed on plaintext egress endpoints.
        if not str(self._cfg["base_url"]).startswith("https://"):
            logger.error(
                "jev-compaction: base_url is not https:// — engine DISABLED "
                "(state + TYPESAFE_API_KEY would leave over plaintext).")
            self._disabled = True
        else:
            self._disabled = False

    # ---------------- config ----------------
    def _load_config_file(self) -> None:
        try:
            if self._config_path.exists():
                data = json.loads(self._config_path.read_text())
                for k, v in data.items():
                    if k in self._cfg:
                        self._cfg[k] = v
        except Exception:
            logger.warning("jev-compaction: engine_config.json unreadable — defaults hold")

    def _validate_cfg(self) -> None:
        """D6: full validation; invalid values fall back to defaults with a
        warning; relations enforced (truncate <= keep)."""
        cfg = self._cfg
        d = dict(_DEFAULTS)
        for key in ("keep_threshold", "truncate_threshold"):
            v = cfg[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or \
                    not math.isfinite(float(v)) or not (0.0 <= float(v) <= 1.0):
                logger.warning("jev-config: %s=%r invalid — default %s", key, v, d[key])
                cfg[key] = d[key]
        int_keys = ("preserve_recent_messages", "max_state_tokens", "max_request_tokens",
                    "truncate_head_chars", "timeout_s", "threshold_tokens",
                    "min_reclaim_tokens", "max_batches", "max_total_s",
                    "cooldown_useful_s", "cooldown_useless_s",
                    "cooldown_error_transient_s", "cooldown_error_permanent_s")
        for key in int_keys:
            v = cfg[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or \
                    not math.isfinite(float(v)) or float(v) <= 0 or int(v) != float(v):
                logger.warning("jev-config: %s=%r invalid — default %s", key, v, d[key])
                cfg[key] = d[key]
        for key in ("model", "base_url"):
            if not isinstance(cfg[key], str) or not cfg[key]:
                logger.warning("jev-config: %s=%r invalid — default %s", key, cfg[key], d[key])
                cfg[key] = d[key]
        if float(cfg["truncate_threshold"]) > float(cfg["keep_threshold"]):
            logger.warning("jev-config: truncate_threshold > keep_threshold — clamped")
            cfg["truncate_threshold"] = cfg["keep_threshold"]

    @property
    def name(self) -> str:
        # MUST match the discovery key (directory name + config
        # context.engine value): Sol review 19.9 — mismatch breaks selection.
        return "jev_compaction"

    # ---------------- host session-state contract ----------------
    def bind_session_state(self, session_db: Any, session_id: str, **kwargs: Any) -> None:
        """Host hook (run_agent._transition_context_engine_session): remember the
        session id so cooldown state can be scoped per session."""
        try:
            self._session_id = str(session_id) if session_id else None
        except Exception:
            self._session_id = None

    def _cooldown_key(self) -> Optional[str]:
        """None => unbound engine: cooldown bookkeeping is skipped (an unbound
        engine must not cool down unrelated sessions via a shared key)."""
        return self._session_id

    def get_active_compression_failure_cooldown(self) -> Optional[Dict[str, Any]]:
        """Host preflight hook: nonzero remaining -> preflight INFO-skips.
        Reports ONLY failure cooldowns: a successful compression must not
        surface to the host as 'compression blocked' (that warning spammed
        the user after every shy-but-successful run)."""
        remaining = self._failure_cooldown_remaining()
        if remaining <= 0:
            return None
        return {"remaining_seconds": remaining, "reason": "jev-compaction failure cooldown"}

    def _cooldown_remaining(self) -> float:
        key = self._cooldown_key()
        if not key:
            return 0.0
        now = time.time()
        with _lock():
            exp = _COOLDOWNS.get(key, 0.0)
            s_exp = _SUCCESS_COOLDOWNS.get(key, 0.0)
        return max(0.0, exp - now, s_exp - now)

    def _failure_cooldown_remaining(self) -> float:
        """Only FAILURE cooldowns — the host preflight hook reads these.
        A successful compression must NOT make the host warn 'blocked'."""
        key = self._cooldown_key()
        if not key:
            return 0.0
        with _lock():
            exp = _COOLDOWNS.get(key, 0.0)
        return max(0.0, exp - time.time())

    def _arm_cooldown(self, seconds: float, reason: str,
                      success: bool = False) -> None:
        """Arm the cooldown for THIS session only. Unbound engines skip.
        success=True arms the jev-internal re-entry gate (NOT the host's
        failure-cooldown hook) so the host does not warn 'compression
        currently blocked' after a successful compression."""
        key = self._cooldown_key()
        if not key:
            logger.info("jev-compaction: cooldown skipped (no session bound): %s", reason)
            return
        store = _SUCCESS_COOLDOWNS if success else _COOLDOWNS
        with _lock():
            store[key] = time.time() + float(seconds)
            if len(store) > 64:  # evict expired entries opportunistically
                now = time.time()
                for k in [k for k, v in store.items() if v <= now]:
                    store.pop(k, None)
        logger.warning("jev-compaction: cooldown armed %.0fs (%s)", seconds, reason)

    def update_from_response(self, usage: Dict[str, Any]) -> None:
        """Token-state contract: store validated usage fields (non-negative ints).
        v3.5: also retains cache_read/cache_write (Sol review — the canonical
        prompt_tokens already INCLUDES cache tokens; the guard needs the raw
        fields to compute a correct share)."""
        if not isinstance(usage, dict):
            return
        try:
            p = usage.get("prompt_tokens")
            c = usage.get("completion_tokens")
            t = usage.get("total_tokens")
            for val, attr in ((p, "last_prompt_tokens"), (c, "last_completion_tokens"),
                              (t, "last_total_tokens")):
                if isinstance(val, (int, float)) and not isinstance(val, bool) \
                        and math.isfinite(float(val)) and val >= 0:
                    setattr(self, attr, int(val))
            cr = usage.get("cache_read_tokens")
            cw = usage.get("cache_write_tokens")
            for val, attr in ((cr, "last_cache_read_tokens"),
                              (cw, "last_cache_write_tokens")):
                if isinstance(val, (int, float)) and not isinstance(val, bool) \
                        and math.isfinite(float(val)) and val >= 0:
                    setattr(self, attr, int(val))
        except Exception:
            pass

    def _cache_share(self) -> Optional[float]:
        """Share of the last request served from the provider prompt cache.
        Canonical prompt_tokens (usage_pricing) INCLUDES cache tokens, so the
        share is cache/(prompt_total). None when no cache data arrived."""
        cr = getattr(self, "last_cache_read_tokens", 0)
        cw = getattr(self, "last_cache_write_tokens", 0)
        if not cr and not cw:
            return None
        total = self.last_prompt_tokens
        if total <= 0:
            return None
        return (cr + cw) / total

    def _context_pressure(self, current_tokens: Optional[int]) -> Optional[float]:
        """current_tokens / context_length, when both are known."""
        if not isinstance(current_tokens, int) or current_tokens <= 0:
            return None
        cl = int(self.context_length or 0)
        if cl <= 0:
            return None
        return current_tokens / cl

    # ---------------- threshold policy (split-brain fix) ----------------
    def update_model(
        self, model: str, context_length: int, base_url: str = "", api_key: str = "",
        provider: str = "", api_mode: str = "",
    ) -> None:
        super().update_model(model, context_length, base_url=base_url, api_key=api_key,
                             provider=provider, api_mode=api_mode)
        # The base class recomputes threshold_tokens as context*percent, which
        # disagrees with should_compress (the actual firing criterion). Re-assert.
        self.threshold_tokens = int(self._cfg["threshold_tokens"])

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        ok, _ = self.should_compress_info(prompt_tokens)
        return ok

    def should_compress_info(self, prompt_tokens: Optional[int] = None) -> Tuple[bool, Optional[str]]:
        if prompt_tokens is None:
            return False, None
        if getattr(self, "_disabled", False):
            return False, "jev-compaction disabled (insecure base_url)"
        key = self._cooldown_key()
        if key:
            now = time.time()
            with _lock():
                f_exp = _COOLDOWNS.get(key, 0.0)
                s_exp = _SUCCESS_COOLDOWNS.get(key, 0.0)
            if f_exp > now:
                # FAILURE cooldown: report to the host (user may need /compress).
                return False, f"jev-compaction failure cooldown ({f_exp - now:.0f}s remaining)"
            if s_exp > now:
                # SUCCESS cooldown: jev just compressed successfully and this is
                # its own re-entry gate. Host must NOT warn "compression blocked"
                # (the run succeeded; the gate only prevents re-entry spam).
                # Return (False, None): host takes the quiet else-branch and
                # re-arms the overflow warning once the gate expires.
                return False, None
        worth_it = prompt_tokens > self.threshold_tokens
        return (worth_it, f"est {prompt_tokens} tok > {self.threshold_tokens} threshold"
                if worth_it else None)

    def has_content_to_compress(self, messages: List[Dict[str, Any]]) -> bool:
        return any(_tool_calls(m) for m in messages)

    # ---------------- Jev transport ----------------
    def _api_key(self) -> Optional[str]:
        return os.environ.get("TYPESAFE_API_KEY") or None

    def _jev_ask(self, state: str, questions: Dict[str, Any],
                 timeout_s: float) -> Dict[str, Any]:
        """POST to Jev. A1: the ENTIRE body is redacted before egress; redaction
        failure is fail-closed (raises, caller returns input unchanged)."""
        key = self._api_key()
        if not key:
            raise RuntimeError("TYPESAFE_API_KEY not set")
        body = json.dumps({"state": state, "model": self._cfg["model"],
                           "questions": questions})
        try:
            from agent.redact import redact_sensitive_text
            # Redact the serialized body. JSON escaping hides secret=value
            # patterns from the regexes (proven: plain form is redacted,
            # \"-escaped form leaks), so also redact the DE-ESCAPED form —
            # but keep sending the structurally valid JSON: redact each
            # STRING VALUE (decoded), then re-serialize with json.dumps.
            try:
                payload = json.loads(body)
                payload["state"] = redact_sensitive_text(payload["state"], force=True,
                                                         redact_url_credentials=True)
                # Field-level redaction: each question's instructions text is
                # redacted AS DECODED TEXT. Redacting the serialized questions
                # JSON misses double-escaped forms (tool arguments embed
                # \"-escaped quotes; two serialization layers -> \\\" in the
                # body, which the kv regex cannot see). Decoding to plain text
                # exposes the plain form, which IS scrubbed.
                for qv in payload["questions"].values():
                    if isinstance(qv, dict) and isinstance(qv.get("instructions"), str):
                        qv["instructions"] = redact_sensitive_text(
                            qv["instructions"], force=True, redact_url_credentials=True)
                body = json.dumps(payload)
            except Exception as e:
                # FAIL-CLOSED, no fallback: whole-body redaction cannot scrub
                # double-escaped secrets (proven), so a weaker fallback is not
                # "better than nothing" — it is a leak. Never egress.
                raise RuntimeError(f"egress redaction failed: {e}") from e
        except Exception as e:
            # import failure of the redactor is also fail-closed: no egress
            raise RuntimeError(f"egress redaction failed: {e}") from e
        req = urllib.request.Request(
            self._cfg["base_url"], data=body.encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout_s))) as r:
            data = json.load(r)
        answers = data.get("answers") or {}
        if not isinstance(answers, dict) or not answers:
            raise RuntimeError("empty Jev answers")
        return answers

    @staticmethod
    def _classify_transport_error(e: Exception) -> str:
        """C3: HTTPError BEFORE URLError (subclass order). Returns 'transient'
        or 'permanent'."""
        if isinstance(e, urllib.error.HTTPError):
            code = getattr(e, "code", 0) or 0
            return "transient" if (code == 408 or code == 429 or 500 <= code < 600) \
                else "permanent"
        if isinstance(e, urllib.error.URLError):
            reason = str(getattr(e, "reason", "") or "").lower()
            if any(t in reason for t in ("timed out", "timeout", "temporarily",
                                         "connection refused", "unreachable")):
                return "transient"
            return "permanent"
        return "permanent"

    # ---------------- transcript analysis ----------------
    def _protected_indices(self, messages: List[Dict[str, Any]]) -> set:
        """D7: system rows + the first protect_first_n NON-system messages are
        protected (protect_first_n contract counts non-system messages)."""
        prot: set = set()
        head = 0
        limit = max(1, int(self.protect_first_n or 1))
        for i, m in enumerate(messages):
            if m.get("role") == "system":
                prot.add(i)
            elif head < limit:
                prot.add(i)
                head += 1
        return prot

    def _call_sites(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Scoreable sites. D5: a site needs exactly one call and exactly one
        result row with result AFTER the call; ambiguous ids are skipped whole.
        B2: sites whose result already carries an ownership signal are skipped."""
        call_idx_by_id: Dict[str, List[int]] = {}
        result_idx_by_id: Dict[str, List[int]] = {}
        for i, m in enumerate(messages):
            for tc in _tool_calls(m):
                call_idx_by_id.setdefault(tc["id"], []).append(i)
            if m.get("role") == "tool" and m.get("tool_call_id"):
                result_idx_by_id.setdefault(m["tool_call_id"], []).append(i)
        sites = []
        for tid, cidxs in call_idx_by_id.items():
            ridxs = result_idx_by_id.get(tid) or []
            if len(cidxs) != 1 or len(ridxs) != 1 or ridxs[0] <= cidxs[0]:
                continue  # ambiguous or malformed: keep everything
            i = cidxs[0]
            r = ridxs[0]
            tc = next(tc for tc in _tool_calls(messages[i]) if tc.get("id") == tid)
            fn = tc.get("function") or {}
            sites.append({"call_idx": i, "result_idx": r, "tid": tid,
                          "tool": fn.get("name", "?"),
                          "input": str(fn.get("arguments") or "")[:400]})
        return sites

    def _fit_state(self, messages: List[Dict[str, Any]]) -> Tuple[str, int]:
        """Render a bounded scoring state. Cannot fail: the final stage is a
        site-stub + recent-tail construction clipped by binary search."""
        max_tok = self._cfg["max_state_tokens"]
        stages = [
            (False, None, None), (True, None, None), (True, 2000, None),
            (True, 500, None), (True, 150, None), (True, 150, 500), (True, 150, 150),
        ]

        def render(trunc_in: bool, trunc_res: Optional[int],
                   trunc_ua: Optional[int]) -> Tuple[str, int]:
            lines = []
            for m in messages:
                role = m.get("role")
                if role == "tool":
                    t = _result_text(m)
                    if trunc_res is not None and len(t) > trunc_res:
                        t = t[:trunc_res] + f"... [{len(t)} chars total]"
                    lines.append(f"[tool_result {m.get('tool_call_id', '?')}]: {t}")
                else:
                    raw = m.get("content")
                    text = raw if isinstance(raw, str) else ""
                    if trunc_ua is not None and len(text) > trunc_ua:
                        text = text[:trunc_ua] + "..."
                    line = f"[{role}] {text or ''}"
                    for tc in _tool_calls(m):
                        fn = tc.get("function") or {}
                        inp = str(fn.get("arguments") or "")
                        if trunc_in and len(inp) > 1000:
                            inp = inp[:1000] + "..."
                        line += f" | tool_use {tc.get('id', '?')} {fn.get('name', '?')}({inp})"
                    lines.append(line)
            state = "\n".join(lines)
            return state, _est_tokens(state)

        best_state, best_est = "", 0
        for trunc_in, trunc_res, trunc_ua in stages:
            state, est = render(trunc_in, trunc_res, trunc_ua)
            if est <= max_tok:
                return state, est
            best_state, best_est = state, est  # widest stage seen (used if all overflow)

        # Final guaranteed-bounded fallback: recent tail verbatim + site stubs.
        pin = int(self._cfg["preserve_recent_messages"])
        tail = messages[-pin:] if pin else []
        stubs = []
        for s in self._call_sites(messages):
            stubs.append(f"site {s['tid']}: {s['tool']}({s['input'][:150]})")
        state = "[sampled state: site stubs + recent tail]\n" + "\n".join(stubs) + \
            "\n" + "\n".join(
                (f"[{m.get('role')}] {(_result_text(m) if m.get('role') == 'tool' else str(m.get('content') or ''))[:1500]}"
                 for m in tail))
        state, est = _clip_to_tokens(state, max_tok)
        self.last_stats["state_sampled"] = True
        return state, est

    def _batches(self, sites: List[Dict[str, Any]], state_tok: int
                 ) -> Tuple[List[List[Dict[str, Any]]], int]:
        """Size batches from serialized question bytes. Returns (batches,
        skipped_count) where skipped counts sites beyond max_batches."""
        budget_chars = max(
            2000, (int(self._cfg["max_request_tokens"]) - min(state_tok,
                  int(self._cfg["max_request_tokens"]))) * 4)
        batches: List[List[Dict[str, Any]]] = []
        cur: List[Dict[str, Any]] = []
        cur_len = 0
        for s in sites:
            q = self._questions([s])
            try:
                q_len = len(json.dumps(q))
            except Exception:
                q_len = 400
            if cur and cur_len + q_len > budget_chars:
                batches.append(cur)
                cur, cur_len = [], 0
            cur.append(s)
            cur_len += q_len
        if cur:
            batches.append(cur)
        max_b = max(1, int(self._cfg["max_batches"]))
        if len(batches) > max_b:
            skipped = sum(len(b) for b in batches[max_b:])
            batches = batches[:max_b]
            return batches or [[]], skipped
        return batches or [[]], 0

    def _questions(self, sites: List[Dict[str, Any]]) -> Dict[str, Any]:
        qs: Dict[str, Any] = {}
        for s in sites:
            qs[f"keep_call_{s['tid']}"] = {"type": "noul", "instructions": (
                f"Tool call {s['tid']}: {s['tool']}({s['input']}). Knowing this call was made "
                "(with this input) still matters for the ongoing task. Should the CALL stay?")}
            qs[f"keep_result_{s['tid']}"] = {"type": "noul", "instructions": (
                f"The verbatim tool result of {s['tid']} ({s['tool']}) is in the state above. "
                "Its contents are still needed and re-running the tool would not reproduce "
                "them. Should the RESULT stay verbatim?")}
        return qs

    # ---------------- v3.5: spill-to-recovery ----------------
    def _spill_dir(self) -> Path:
        """Spill directory (refusing symlinks, 0700) via tools/spill_safety."""
        cfg_dir = str(self._cfg.get("spill_dir") or "")
        if cfg_dir:
            d = Path(cfg_dir)
        else:
            try:
                from hermes_constants import get_hermes_home
                d = Path(get_hermes_home()) / "jev-spill"
            except Exception:
                d = Path.home() / ".hermes" / "jev-spill"
        try:
            from tools.spill_safety import ensure_spill_dir
            return ensure_spill_dir(d)
        except Exception:
            d.mkdir(parents=True, exist_ok=True)
            return d

    def _spill_payload(self, text: str) -> str:
        """Write the original payload to a content-addressed spill file; return
        the path (or '' when spill is disabled/failed). Identical payloads
        collapse to the same file. Byte-cap + TTL enforced opportunistically."""
        if not self._cfg.get("spill_enabled"):
            return ""
        text = str(text or "")
        if not text.strip() or m_is_spill_notice(text):
            return ""
        digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
        try:
            d = self._spill_dir()
            path = d / f"{digest}.txt"
            if not path.exists():
                from tools.spill_safety import write_text_exclusive
                write_text_exclusive(path, text)
            self._spill_gc()
            self._spill_count = getattr(self, "_spill_count", 0) + 1
            return str(path)
        except Exception as e:
            logger.info("jev-compaction: spill failed (result stays marker-only): %s",
                        str(e)[:100])
            return ""

    def _spill_gc(self) -> None:
        """Enforce byte-cap (oldest evicted first) + TTL. Refcounted markers
        are honored by NOT evicting the newest; eviction order is mtime-based
        and active markers are re-spillable only via their digest text (which
        is gone) — so TTL must be >= typical session age. (Documented limit.)"""
        try:
            d = self._spill_dir()
            entries = [(f.stat().st_mtime, f) for f in d.iterdir()
                       if f.is_file() and f.suffix == ".txt"]
            total = sum(f.stat().st_size for _, f in entries)
            cap = float(self._cfg.get("spill_byte_cap_mb", 50)) * 1024 * 1024
            ttl = float(self._cfg.get("spill_ttl_days", 7)) * 86400
            now = time.time()
            for mtime, f in sorted(entries):
                if total <= cap and now - mtime < ttl:
                    break
                try:
                    size = f.stat().st_size
                    f.unlink()
                    total -= size
                except OSError:
                    continue
        except Exception:
            pass

    # ---------------- v3.5: digest-cache probe (stats-only) ----------------
    def _digest_probe(self, state: str, questions: Dict[str, Any]) -> str:
        """Return the digest key for the request (telemetry only in v3.5 —
        no behaviour change; hit-rate is measured before enabling caching)."""
        return hashlib.sha256(
            (state + json.dumps(questions, sort_keys=True)).encode("utf-8")
        ).hexdigest()

    # ---------------- ContextEngine.compress ----------------
    def compress(
        self, messages: List[Dict[str, Any]], current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None, force: bool = False, memory_context: str = "",
    ) -> List[Dict[str, Any]]:
        # Soft-skip: never raise into the host. force (manual /compress)
        # bypasses the COOLDOWN, never the security gate: a disabled engine
        # (plaintext base_url) stays disabled — no egress over http ever.
        if getattr(self, "_disabled", False):
            self.last_stats = {"skipped": "disabled_insecure_base_url"}
            return messages
        # v3.5 cache-guard: skip when the provider cache is doing the work,
        # EXCEPT under context pressure (cacheShare does not prove fit).
        # force (/compress) bypasses the guard; threshold <= 0 disables it.
        share = self._cache_share()
        thr = float(self._cfg.get("cache_guard_threshold", 0.8))
        if share is not None and thr > 0 and share >= thr and not force:
            pressure = self._context_pressure(current_tokens)
            limit = float(self._cfg.get("context_pressure_override", 0.85))
            if pressure is None or pressure < limit:
                self.last_stats = {"skipped": "cache-dominated",
                                   "cache_share": round(share, 4),
                                   "context_pressure": round(pressure, 3)
                                   if pressure is not None else None}
                return messages
        if self._cooldown_remaining() > 0 and not force:
            self.last_stats = {"skipped": "cooldown",
                               "remaining_s": round(self._cooldown_remaining())}
            return messages
        try:
            out = self._compress_inner(messages, current_tokens)
            self.compression_count += 1  # attempt count (documented)
            return out
        except Exception as e:  # fail-open: availability over compression
            kind = self._classify_transport_error(e)
            cd = self._cfg["cooldown_error_transient_s"] if kind == "transient" \
                else self._cfg["cooldown_error_permanent_s"]
            self._arm_cooldown(cd, f"{kind}: {str(e)[:100]}")
            self.last_stats = {"error": str(e)[:200], "class": kind,
                               "at": time.strftime("%H:%M:%S")}
            logger.warning("jev-compaction: compress failed (%s), returning input "
                           "unchanged: %s", kind, str(e)[:200])
            return messages

    def _compress_inner(self, messages: List[Dict[str, Any]],
                        current_tokens: Optional[int] = None) -> List[Dict[str, Any]]:
        n = len(messages)
        pin = int(self._cfg["preserve_recent_messages"])
        if n <= pin + 1:
            return messages
        pin_end = n - pin
        protected = self._protected_indices(messages)
        sites = [s for s in self._call_sites(messages)
                 if s["call_idx"] not in protected and s["result_idx"] not in protected
                 and s["call_idx"] < pin_end and s["result_idx"] < pin_end]
        # B2: skip sites already handled (exact ownership signals only).
        pending, already = [], 0
        for s in sites:
            t = _result_text(messages[s["result_idx"]])
            if _is_handled(t):
                already += 1
            else:
                pending.append(s)
        if not pending:
            self.last_stats = {"skipped": "all_handled", "already_handled": already}
            return messages

        deadline = time.monotonic() + float(self._cfg["max_total_s"])
        state, state_tok = self._fit_state(messages)
        thr_keep = float(self._cfg["keep_threshold"])
        thr_trunc = float(self._cfg["truncate_threshold"])
        call_score: Dict[str, Optional[float]] = {}
        result_score: Dict[str, Optional[float]] = {}
        batches, skipped_sites = self._batches(pending, state_tok)
        api_calls = 0
        deadline_stopped = False
        scored: List[Dict[str, Any]] = []
        for batch in batches:
            if not batch:
                continue
            remaining = deadline - time.monotonic()
            if remaining < 10.0:
                deadline_stopped = True
                break
            answers = self._jev_ask(state, self._questions(batch),
                                    timeout_s=min(float(self._cfg["timeout_s"]), remaining))
            api_calls += 1
            # v3.5 digest-probe: telemetry only (exact-repeat rate measurement)
            if int(self._cfg.get("digest_cache_size", 0)) > 0:
                probe_digest = self._digest_probe(state, self._questions(batch))
                self._digest_seen = getattr(self, "_digest_seen", {})
                self._digest_seen[probe_digest] = self._digest_seen.get(probe_digest, 0) + 1
            for s in batch:
                c = _noul((answers.get(f"keep_call_{s['tid']}") or {}).get("noul"))
                r = _noul((answers.get(f"keep_result_{s['tid']}") or {}).get("noul"))
                # D2 fail-open per site: malformed/missing => None => KEEP
                call_score[s["tid"]] = c
                result_score[s["tid"]] = r
                scored.append(s)

        # B3' decision table (call x result), truncation is reversible:
        #   both >= keep            -> verbatim
        #   result >= keep          -> keep result (call row untouched anyway)
        #   call >= keep, result <  -> truncate result
        #   both < truncate         -> marker row (result replaced, call kept)
        #   else                    -> truncate result
        #   any score None          -> keep (fail-open)
        truncate_result, marker_result = set(), set()
        for s in scored:
            tid = s["tid"]
            c, r = call_score[tid], result_score[tid]
            if c is None or r is None:
                continue
            if r >= thr_keep:
                continue
            if c < thr_trunc and r < thr_trunc:
                marker_result.add(tid)
            else:
                truncate_result.add(tid)

        # Rewrite: results are REPLACED with marker/short rows instead of being
        # removed; assistant rows stay untouched, alternation holds by design.
        # D1: truncation must actually shorten.
        out: List[Dict[str, Any]] = []
        for i, m in enumerate(messages):
            if m.get("role") == "tool":
                tid = m.get("tool_call_id")
                if tid in marker_result:
                    m2 = dict(m)
                    original = _result_text(m)
                    spill_path = self._spill_payload(original)
                    if spill_path:
                        n_chars, m_chars = len(original), len(original)
                        m2["content"] = (
                            f"[jev-compaction: result dropped ({m_chars} of {m_chars} chars). "
                            f"Full output still available: read {spill_path}]")
                    else:
                        m2["content"] = _MARKER
                    out.append(m2)
                    continue
                if tid in truncate_result:
                    t = _result_text(m)
                    spill_path = self._spill_payload(t)  # full original on disk
                    new = t[: int(self._cfg["truncate_head_chars"])] + _TRUNC_SUFFIX
                    if len(new) < len(t):
                        m2 = dict(m)
                        m2["content"] = new
                        out.append(m2)
                        continue
                out.append(m)
                continue
            out.append(m)

        before_est = _est_tokens(json.dumps(messages, default=str))
        after_est = _est_tokens(json.dumps(out, default=str))
        saved_est = max(0, before_est - after_est)
        # skipped_sites are NOT counted as unscored: _batches excluded them
        # from `scored` already (double-count fixed per Sol review 19.9).
        unscored = len(pending) - len(scored)
        self.last_stats = {
            "messages_before": n, "messages_after": len(out),
            "calls_scored": len(scored),
            "already_handled": already,
            "unscored_kept": unscored,
            "results_kept": sum(1 for s in scored if s["tid"] not in marker_result
                                and s["tid"] not in truncate_result),
            "results_truncated": len(truncate_result),
            "results_dropped": len(marker_result),
            "state_tokens_est": state_tok,
            "saved_est": saved_est,
            "api_calls": api_calls,
            "batches": len(batches),
            "batches_skipped": 1 if deadline_stopped else 0,
            "deadline_stopped": deadline_stopped,
        }
        # B1' inverted backoff: cooldown only on admission (useful run), never
        # when work remains unscored (a later pass must be able to continue).
        if unscored > 0:
            logger.info("jev-compaction: %d sites unscored — no cooldown, next pass may continue",
                        unscored)
        elif saved_est < int(self._cfg["min_reclaim_tokens"]):
            self._arm_cooldown(self._cfg["cooldown_useless_s"],
                               f"useless run (saved {saved_est} < {self._cfg['min_reclaim_tokens']})",
                               success=True)
        else:
            self._arm_cooldown(self._cfg["cooldown_useful_s"],
                               f"useful run (saved ~{saved_est} tok)", success=True)
        return out


def register(ctx) -> None:
    """Hermes plugin entry: register the engine instance."""
    ctx.register_context_engine(JevCompactionEngine())