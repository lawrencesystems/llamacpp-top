#!/usr/bin/env python3
"""llamacpp-top — a top-style TUI for llama.cpp servers, router mode included, and for
the Gufo engine on the same API.

Terminal use is standard library only. With --serve, an optional Flask + Waitress
web interface displays the same dashboard and refreshes it in the browser:

    llamacpp-top                 live dashboard (Ctrl+C to quit)
    llamacpp-top --once          one snapshot, plain, for scripts/cron
    llamacpp-top --raw           dump raw Prometheus metrics for the loaded model
    llamacpp-top -i 1            refresh every second
    llamacpp-top --serve         web dashboard on 127.0.0.1:8081

Why another one: llama-server in ROUTER mode requires ?model=<id> on /metrics and
/slots, which most monitors get wrong (they see HTTP 400). This treats router mode as
the primary case -- including SEVERAL simultaneously resident models (--models-max N),
each of which gets its own slot panel rather than only the first being drawn. It also
shows speculative-decoding acceptance PER DRAFT POSITION
(from spec_decode_num_accepted_tokens_per_pos_total), which is the number you tune
--spec-draft-n-max with, and it reports the draft depth actually in force (read from
each child's own argv, so the ceiling it prints cannot go stale when the setting
changes), and it never invents hardware readings it cannot get.

It watches Gufo too, on the same API, because Gufo publishes llama.cpp's own Prometheus
metric names (llamacpp:*) and answers /props and /slots in llama.cpp's shapes. The two
engines differ in exactly two places, and this file keeps them apart there rather than
scattering conditionals:

  * how a model reports that it is RUNNING. llama.cpp names it per model in
    status.value; Gufo serves one model per process, so what /v1/models lists is what
    is up, and the extra ids are --served-model-name aliases of that same model.
  * how the SPECULATIVE settings are exposed. llama.cpp publishes each child's argv,
    Gufo publishes none of it: /props has no draft limit and neither do the metrics,
    though it does log both once per load. Where an engine does not say, the panel
    says "not reported" rather than drawing something invented.

Gufo also publishes no acceptance PER DRAFT POSITION, so that breakdown, which exists
precisely to be tuned against, cannot be reproduced there and is labelled as absent.

Licence: MIT.
"""

__version__ = "0.4.4"

import argparse
import glob
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque

try:
    import select
    import termios
    import tty
except ImportError:          # non-POSIX: keyboard control is simply unavailable
    select = None

# --------------------------------------------------------------------------------------
# palette / glyphs
# --------------------------------------------------------------------------------------

class Palette:
    """ANSI colour, or a no-op when colour is off (pipes, --no-color, NO_COLOR)."""

    def __init__(self, enabled: bool):
        self.on = enabled
        self.reset = self._c("\033[0m")
        self.bold = self._c("\033[1m")
        self.dim = self._c("\033[2m")
        self.red = self._c("\033[31m")
        self.green = self._c("\033[32m")
        self.yellow = self._c("\033[33m")
        self.blue = self._c("\033[34m")
        self.magenta = self._c("\033[35m")
        self.cyan = self._c("\033[36m")
        self.grey = self._c("\033[90m")
        self.bred = self._c("\033[91m")
        self.bgreen = self._c("\033[92m")
        self.byellow = self._c("\033[93m")
        self.bblue = self._c("\033[94m")

    def _c(self, code):
        return code if self.on else ""

    def paint(self, text, colour):
        return "%s%s%s" % (colour, text, self.reset) if self.on else text


def human(n):
    """183517 -> '183,517'; 12000 -> '12,000'."""
    try:
        return "{:,}".format(int(n))
    except Exception:
        return str(n)


def arg_int(value):
    """An argv value as an int, or None. argv elements are always strings, a flag can be
    absent, and a malformed value should not crash a monitor, so both the cast and the
    miss are handled."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _finite_int(value):
    try:
        number = float(value)
        if not math.isfinite(number):
            return None
        return int(number)
    except (TypeError, ValueError, OverflowError):
        return None


def _finite_float(value):
    """Return a finite float, or None for missing and non-finite values."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _finite_or_none(value):
    """Preserve finite numeric values and turn invalid ones into missing data."""
    return value if _finite_float(value) is not None else None


def _slot_param_text(value, digits=2, integer=False):
    """Format a slot sampling value without allowing non-finite numbers through."""
    number = _finite_int(value) if integer else _finite_float(value)
    if number is None:
        return "—"
    return str(number) if integer else ("%.*f" % (digits, number))


def _json_safe(value):
    """Recursively replace non-finite floats with JSON null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        safe = {}
        for key, item in value.items():
            if isinstance(key, float) and not math.isfinite(key):
                key = "null"
            elif not isinstance(key, (str, int, float, bool)) and key is not None:
                # Internal slot-decode keys are tuples; JSON object keys must be scalar.
                key = str(_json_safe(key))
            safe[key] = _json_safe(item)
        return safe
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def gib(b, width=6):
    try:
        return "%*.1f GiB" % (width, b / 1073741824)
    except Exception:
        return " " * width + "GiB"


def dur(seconds):
    """3700 -> '1h 1m'; 90000 -> '1d 1h 0m'."""
    try:
        s = int(seconds)
    except Exception:
        return "?"
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    if d:
        return "%dd %dh %dm" % (d, h, m)
    if h:
        return "%dh %dm" % (h, m)
    return "%dm" % m


def bar(frac, width=18, pal=None, colour=None, filled="█", empty="░"):
    frac = _finite_float(frac)
    frac = 0.0 if frac is None else max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    s = filled * n + empty * (width - n)
    if pal and pal.on and colour:
        return pal.paint(s, colour)
    return s


SPARK = "▁▂▃▄▅▆▇█"


def _spark_range(values):
    """Return values, minimum, and a finite span safe for normalization."""
    if not values:
        return [], 0.0, 1.0
    lo, hi = min(values), max(values)
    span = _finite_float(hi - lo)
    if span is None:
        scale = max(abs(lo), abs(hi), 1.0)
        values = [value / scale for value in values]
        lo, hi = min(values), max(values)
        span = _finite_float(hi - lo)
    return values, lo, span or 1.0


def spark(values, width=None):
    """Block-character sparkline. Values are normalised to their own range."""
    vals = [v for v in values if isinstance(v, (int, float)) and _finite_float(v) is not None]
    if not vals:
        return ""
    if width and len(vals) > width:
        vals = vals[-width:]
    vals, lo, span = _spark_range(vals)
    return "".join(SPARK[min(len(SPARK) - 1, int((v - lo) / span * (len(SPARK) - 1)))] for v in vals)


# --------------------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------------------

class ServerError(Exception):
    """A failure talking to llama-server, carrying the HTTP status when there was one."""

    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


def _validate_port(value, label="port"):
    """Return a TCP port, or raise the error type used by the CLI handlers."""
    try:
        if isinstance(value, bool):
            raise ValueError
        port = int(value)
        if port != value:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ServerError("invalid %s: expected an integer from 1 to 65535" % label) from None
    if not 1 <= port <= 65535:
        raise ServerError("invalid %s: expected an integer from 1 to 65535" % label)
    return port


KEY_CANDIDATES = [
    "/etc/llama/api-key",
    "~/.config/llamacpp-top/key",
    "~/.config/llama/api-key",
    "~/.llama/api-key",
]


def discover_key(explicit=None, explicit_file=None):
    """Return (key, where_it_came_from). Conventional paths are tried last so an
    explicit flag always wins, and a box with no auth simply gets None."""
    if explicit:
        return explicit, "--key"
    for cand in ([explicit_file] if explicit_file else []) + KEY_CANDIDATES:
        if not cand:
            continue
        try:
            with open(os.path.expanduser(cand)) as f:
                tok = f.read().split()
            if tok:
                return tok[0], cand
        except Exception:
            continue
    return None, None


# --------------------------------------------------------------------------------------
# engines
# --------------------------------------------------------------------------------------
#
# llama.cpp and Gufo answer much of the same API. The differences that matter are
# collected here so the rest of the file can stay free of them.

LLAMACPP, GUFO = "llamacpp", "gufo"
ENGINES = (LLAMACPP, GUFO)


def engine_of(srv):
    """Which engine a server object speaks.

    An object that does not implement engine_kind() reports llama.cpp, so a test double
    -- or any older caller -- keeps behaving exactly as it did before Gufo existed.
    """
    kind = getattr(srv, "engine_kind", None)
    if kind is None:
        return LLAMACPP
    return kind()


def is_loaded(engine, model):
    """Whether a model record from /v1/models is RUNNING.

    llama.cpp (router mode) says so per model in status.value, and an unloaded preset
    must never be named to /metrics or /slots because naming one orders a LOAD.
    Gufo has no such field and needs none: one model serves the whole process, so
    everything it lists is live. Its extra ids are --served-model-name aliases of that
    same model, which is why Server.models() folds them together -- drawing one model
    twice would double every rate and every panel.

    A SINGLE-model llama-server (plain `llama-server -m model.gguf`, no
    --models-preset) publishes no status at all: the field is something the ROUTER
    adds. Its absence therefore means "not a router preset", i.e. the one model this
    process serves, which is running by definition. Reading that absence as "unloaded"
    left every single-model server with no Slots and no Throughput panel.
    """
    if engine == GUFO:
        return True
    st = model.get("status")
    if st is None:
        return True
    return (st or {}).get("value") == "loaded"


def spec_from_journal_line(line):
    """Gufo's speculative settings, as it logs them once per load.

    Gufo exposes neither over HTTP: /props carries no draft limit and the metrics carry
    none either. Its load line does, so the caller reads the journal it already tails:

        [loader] event=load_completed ... context_tokens=1048576 speculative=dflash2
        draft_limit=7 disk_cache=enabled served_names=qwen4-35b-a3b-ud-q4,qwen

    Returns {} for any other line, which is how a caller knows to keep the last load's.
    """
    if "event=load_completed" not in line:
        return {}
    out = {}
    m = re.search(r"speculative=(\S+)", line)
    if m:
        out["spec_type"] = m.group(1)
    m = re.search(r"draft_limit=(-?\d+)", line)
    if m:
        out["draft_limit"] = int(m.group(1))
    return out


def argv_flag(argv, name, default=None):
    """A value out of an argv list.

    llama.cpp's router publishes each child's own argv under status.args on /v1/models,
    and for settings the server exposes nowhere else -- the draft ceiling above all --
    that argv is the only source, so this is how the tool reads it in one place.
    """
    argv = argv or []
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default


class EngineCaps:
    """How the engine is running, as far as it will say, with None where it will not.

    Nothing here is guessed. A monitor that invents a draft depth is worse than one that
    prints "not reported", because that number exists precisely to be tuned against.
    There are two sources: llama.cpp publishes each router child's argv, and Gufo logs
    its settings once per load and publishes them nowhere.
    """

    __slots__ = ("engine", "spec_type", "draft_limit", "vision", "cache_k", "cache_v",
                 "weights_path", "build")

    def __init__(self, engine, spec_type=None, draft_limit=None, vision=None,
                 cache_k=None, cache_v=None, weights_path=None, build=None):
        self.engine = engine
        self.spec_type = spec_type
        self.draft_limit = draft_limit
        self.vision = vision
        self.cache_k = cache_k
        self.cache_v = cache_v
        self.weights_path = weights_path
        self.build = build

    @classmethod
    def from_argv(cls, argv, engine=LLAMACPP):
        """llama.cpp: read the argv the router publishes for that child."""
        return cls(engine,
                   spec_type=argv_flag(argv, "--spec-type", "none"),
                   draft_limit=arg_int(argv_flag(argv, "--spec-draft-n-max")),
                   vision=("--mmproj" in (argv or [])),
                   cache_k=argv_flag(argv, "--cache-type-k", "f16"),
                   cache_v=argv_flag(argv, "--cache-type-v", "f16"),
                   weights_path=argv_flag(argv, "--model"))

    @classmethod
    def from_props(cls, props, journal=None, engine=GUFO):
        """Gufo: /props for the weights and the modalities, and its own load log line for
        the speculative settings. Cache quantisation is published by neither the props
        nor the metrics, so it stays None and the panel omits it rather than assuming a
        default that may not be in force."""
        props = props or {}
        j = journal or {}
        mods = props.get("modalities")
        return cls(engine,
                   spec_type=j.get("spec_type"),
                   draft_limit=j.get("draft_limit"),
                   # A missing modalities block is UNKNOWN, not "no vision": the panel
                   # draws a flag only for True, so None is the safe reading of silence.
                   vision=(bool(mods.get("vision")) if isinstance(mods, dict) else None),
                   weights_path=props.get("model_path"),
                   build=props.get("build_info"))


class Server:
    """llama.cpp or Gufo client; works in single-model mode and in router mode."""

    def __init__(self, host="127.0.0.1", port=8080, key=None, timeout=5.0, engine="auto",
                 port_explicit=None):
        port = _validate_port(port, "server port")
        if not isinstance(host, str):
            raise ServerError("invalid server address: host must be text")
        raw_host = host if isinstance(host, str) else ""
        authority = raw_host
        if "://" in raw_host:
            authority = raw_host.split("://", 1)[1]
            for delimiter in ("/", "?", "#"):
                authority = authority.split(delimiter, 1)[0]
        # Only authority userinfo is dangerous; '@' in a path/query is valid.
        if "@" in authority:
            raise ServerError("invalid server address: URL userinfo is not supported")
        try:
            parsed = urllib.parse.urlsplit(host)
        except (TypeError, ValueError):
            # urlsplit errors can include the original netloc, including credentials.
            raise ServerError("invalid server address") from None
        try:
            if parsed.scheme in ("http", "https"):
                if parsed.username is not None or parsed.password is not None:
                    raise ValueError("URL userinfo is not supported")
                if not parsed.netloc or not parsed.hostname:
                    raise ValueError("URL host is required")
                # A URL without a port uses its scheme default (443 for HTTPS), not the
                # CLI's API default of 8080. An explicit --port fills that missing port;
                # a port already present in the URL remains authoritative.
                if parsed.netloc.rsplit("@", 1)[-1].endswith(":"):
                    raise ValueError("empty port")
                url_port = parsed.port
                if url_port is not None:
                    url_port = _validate_port(url_port, "server URL port")
                if port_explicit is None:
                    port_explicit = port != 8080
                netloc = parsed.netloc
                if url_port is None and port_explicit:
                    netloc = "%s:%d" % (netloc, port)
                self.base = urllib.parse.urlunsplit(
                    (parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))
            else:
                self.base = "http://%s:%d" % (host, port)
        except (TypeError, ValueError) as e:
            raise ServerError("invalid server address: %s" % e) from None
        self.key = key
        self.timeout = timeout
        self.engine = engine          # "auto" | "llamacpp" | "gufo"
        self._engine = None           # resolved, then cached
        self._props = None            # /props, fetched at most once

    def get(self, path, params=None, raw=False, timeout=None):
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        headers = {"User-Agent": "llamacpp-top/%s" % __version__}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                body = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            raise ServerError("HTTP %d from %s%s" % (e.code, path,
                             (" - " + e.read().decode("utf-8", "replace")[:120]) if e.code == 400 else ""),
                              code=e.code)
        except Exception as e:
            raise ServerError("%s: %s" % (type(e).__name__, e))
        return body if raw else json.loads(body)

    # --- which engine is this --------------------------------------------------------
    def engine_kind(self):
        """Resolve and cache the engine, with the evidence for it.

        Gufo publishes its own metrics under a gufo_ prefix alongside llama.cpp's names,
        so the metrics body is the tell. A bare /metrics is safe to ask for on both
        engines: it names no model, and naming a model is the only thing that can order
        a LOAD. If the metrics do not settle it, /props build_info does: Gufo's is a
        semver ("0.45.0 (3b440f2)"), llama.cpp's is a build tag ("b13662-...",
        "(unknown)"), and Gufo's own build tag is not a valid llama.cpp one.
        """
        if self._engine:
            return self._engine
        if self.engine in ENGINES:
            self._engine = self.engine
            return self._engine
        self._engine = LLAMACPP              # assume, then look for the tells
        try:
            if re.search(r"^gufo_[a-z]", self.get("/metrics", raw=True), re.M):
                self._engine = GUFO
                return self._engine
        except ServerError:
            pass
        try:
            if re.match(r"^\d+\.\d+\.\d+\b", str((self.props() or {}).get("build_info") or "")):
                self._engine = GUFO
        except ServerError:
            pass
        return self._engine

    # --- endpoints -------------------------------------------------------------------
    def models(self):
        """Model records, in the shape the rest of this file expects.

        llama.cpp router mode: every preset, each carrying status.value loaded|unloaded
        and, when loaded, that child's own argv.

        Gufo: /v1/models lists the served model AND its aliases -- --served-model-name is
        repeatable, so "qwen4-35b-a3b-ud-q4" and "qwen" are one model under two names.
        Only the primary is kept, with the rest recorded as aliases, because every
        downstream rate and panel is per model and reporting one model twice would
        double them. Its status is synthesized: the process serves it, so it is loaded,
        and there is no argv to publish because it has none.
        """
        raw = self.get("/v1/models")["data"]
        if engine_of(self) != GUFO or not raw:
            return raw
        primary = str((self.props() or {}).get("model") or "").strip()
        keep = next((m for m in raw if m.get("id") == primary), None) if primary else None
        if keep is None:
            keep = raw[0]
        out = dict(keep)
        out["aliases"] = [m.get("id") for m in raw if m.get("id") != keep.get("id")]
        out["status"] = {"value": "loaded"}
        return [out]

    def props(self):
        if self._props is None:
            self._props = self.get("/props")
        return self._props

    def metrics(self, model=None):
        """Router mode needs ?model=; single-model mode does not. Try the one that fits.

        Gufo is never given the parameter. It answers either way, but on llama.cpp naming
        a model is the one request that can order a LOAD, and on Gufo it could only ever
        name the single model that is already running -- so there is nothing to gain by
        sending it and a rule to keep by not.
        """
        if model and engine_of(self) != GUFO:
            try:
                return self.get("/metrics", {"model": model}, raw=True)
            except ServerError as e:
                if "400" not in str(e):
                    raise
        return self.get("/metrics", raw=True)

    def slots(self, model=None):
        if model and engine_of(self) != GUFO:
            try:
                return self.get("/slots", {"model": model})
            except ServerError as e:
                if "400" not in str(e):
                    raise
        return self.get("/slots")

    # --- convenience -----------------------------------------------------------------
    def loaded(self):
        eng = engine_of(self)
        return [m["id"] for m in self.models() if is_loaded(eng, m)]

    def loaded_models(self):
        """Every resident model, as full records.

        A --models-max N router holds several models at once and each has its OWN
        slots, so a monitor that only reports the first one hides the rest. This is
        the multi-model counterpart to active_model().
        """
        eng = engine_of(self)
        return [m for m in self.models() if is_loaded(eng, m)]

    def active_model(self):
        """The model to report on: the loaded one, or None.

        NEVER fall back to ms[0]. In router mode /metrics?model=<id> and
        /slots?model=<id> make llama-server LOAD that model, so naming an idle
        model orders a load that evicts whatever is resident (a router typically
        runs --models-max 1). The first entry is alphabetical, not preferred, so
        that fallback made this tool evict production and load an unrelated model
        every time it caught the server mid-swap. Report "nothing loaded" instead.

        On Gufo every listed model is live, so the same rule costs nothing there, and
        --raw works without any of the router caveats.
        """
        eng = engine_of(self)
        for m in self.models():
            if is_loaded(eng, m):
                return m
        return None


# --------------------------------------------------------------------------------------
# Prometheus text parsing
# --------------------------------------------------------------------------------------

_METRIC = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
                     r"(?:\{(?P<labels>.*)\})?\s+"
                     r"(?P<value>[+-]?[0-9.]+(?:[eE][+-]?[0-9]+)?|NaN|[+-]Inf)$")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


LOG_TS = re.compile(r"^(?:\[\d+\]\s+)?(\d+)\.(\d{2})\.(\d{3})\.(\d{3})\s")

# Gufo stamps each line with a wall-clock date rather than llama.cpp's
# minutes.seconds-since-start, so its age is a subtraction from now instead of from the
# unit's uptime. Both are parsed, because a box can run either engine.
LOG_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})")


def log_age(line, svc_up, now=None):
    """Seconds since a log line was written, or None when the line cannot be aged.

    llama.cpp stamps each line with minutes.seconds since the process started, and the
    service uptime is known, so the age is one subtraction. Gufo stamps a wall-clock date
    (in local time, as journalctl prints it), so its age is a subtraction from now.
    Returns None if the line has no recognisable stamp. A line from a restarted child can
    read as older than it is; that errs towards showing something as stale, never as live.
    """
    line = line.strip()
    m = LOG_ISO.match(line)
    if m:
        try:
            # mktime reads the tuple as LOCAL time, which is what journalctl printed.
            stamp = time.mktime(tuple(int(x) for x in m.groups()) + (0, 0, -1))
            return max(0, int((now if now is not None else time.time()) - stamp))
        except Exception:
            return None
    if not svc_up:
        return None
    m = LOG_TS.match(line)
    if not m:
        return None
    return max(0, int(svc_up - (int(m.group(1)) * 60 + int(m.group(2)))))


def fmt_age(secs):
    if secs < 60:
        return "%ds" % secs
    if secs < 3600:
        return "%dm" % (secs // 60)
    return "%dh" % (secs // 3600)


def model_weights_bytes(path):
    """Total bytes of a model file, summing shards if the name is sharded."""
    if not path:
        return None
    try:
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
        if m:
            base, _, total = m.groups()
            n = int(total)
            return sum(os.path.getsize("%s-%05d-of-%05d.gguf" % (base, i, n)) for i in range(1, n + 1))
        return os.path.getsize(path)
    except Exception:
        return None


def slot_next_token(slot):
    """next_token is an ARRAY in llama.cpp (a list of dicts), not a dict.
    Be tolerant of both shapes and of null, because getting this wrong silently
    kills every derived rate."""
    nt = slot.get("next_token")
    if isinstance(nt, list):
        return nt[0] if nt and isinstance(nt[0], dict) else {}
    return nt if isinstance(nt, dict) else {}


def slot_context_used(slot):
    """Tokens this slot's context is holding.

    n_prompt_tokens is published as prompt.tokens.size() -- the slot's FULL
    sequence, which ALREADY INCLUDES the tokens generated so far. Never add
    next_token.n_decoded to it: that double counts the generation and draws
    slots above 100% while the server is enforcing the limit perfectly well.

    Measured against llama.cpp b12981 on the A9 (2026-12-07), one turn with a
    254,557-token prompt:
        n_prompt_tokens 255,236 at n_decoded  679   (= prompt + n_decoded)
        n_prompt_tokens 255,859 at n_decoded 1,299  (= prompt + n_decoded)
        n_prompt_tokens 262,143 at release          (= n_ctx - 1, truncated = 1)
    The old sum would have rendered that last moment as 103% of the window while
    the real fill was 99.98%, which is the bug this replaces.

    Note an idle slot keeps the finished turn's total, so a non-zero figure on an
    idle slot means "the last turn on this slot came to N tokens", not "N tokens
    are in use right now"."""
    return slot.get("n_prompt_tokens") or 0


def slot_phase(slot):
    """'prefill' or 'gen' for a slot that is currently processing.

    Decided by n_decoded, NOT by comparing n_prompt_tokens_processed with
    n_prompt_tokens. That field counts only freshly processed tokens -- reset to
    zero when the prompt is set up and incremented just for tokens NOT served
    from cache (server-context.cpp 4299 / 4423) -- so `processed < prompt` holds
    for nearly every request and labels generating slots as "prefill". Measured:
    processed = 21 against a 760-token prompt that had already generated 724
    tokens. n_decoded is unambiguous: it is 0 until generation starts."""
    if (slot_next_token(slot).get("n_decoded") or 0) > 0:
        return "gen"
    return "prefill"


def parse_prometheus(text):
    """-> (scalars {name: float}, series {(name, frozenset(labels)): float})."""
    scalars, series = {}, {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC.match(line)
        if not m:
            continue
        name = m.group("name").replace("llamacpp:", "")
        try:
            val = float(m.group("value"))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        labels = dict(_LABEL.findall(m.group("labels") or ""))
        scalars[name] = val
        if labels:
            series[(name, frozenset(labels.items()))] = val
    return scalars, series


# --------------------------------------------------------------------------------------
# hardware — vendor-agnostic, degrades to 'unavailable' rather than lying
# --------------------------------------------------------------------------------------

def _rd(path, cast=float, default=None):
    try:
        with open(path) as f:
            return cast(f.read().strip())
    except Exception:
        return default


def _hwmon(name):
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        if _rd(d + "/name", str) == name:
            return d
    return None


_LOCAL_BUILD = None      # memoised: the probe spawns a process, so it runs at most once


def local_llama_build():
    """The build of a llama-server on THIS machine, or "".

    Only meaningful when the server being watched IS this machine, so the caller
    checks that first. /opt/llama.cpp/VERSION is written by a source build; a distro or
    /usr/local install leaves only the binary, whose own --version is the last resort.
    Both describe the LOCAL binary, which is why a remote --host must use neither:
    printing this machine's build as the server's would be inventing a reading, and
    that is the one thing this tool refuses to do.
    """
    global _LOCAL_BUILD
    if _LOCAL_BUILD is None:
        ver = _rd("/opt/llama.cpp/VERSION", str, "") or ""
        if not ver:
            exe = shutil.which("llama-server")
            if exe:
                try:
                    res = subprocess.run([exe, "--version"], capture_output=True,
                                         text=True, timeout=5)
                    # llama_print_build_info() writes "version: <build> (...)" to STDERR,
                    # not stdout, so read BOTH or the probe silently finds nothing.
                    out = (res.stdout or "") + (res.stderr or "")
                    m = re.search(r"^version:\s*(.+)$", out, re.M)
                    if m:
                        ver = m.group(1).strip()
                    else:
                        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                        ver = lines[0] if lines else ""
                except Exception:
                    ver = ""
        _LOCAL_BUILD = ver
    return _LOCAL_BUILD


def _nv_num(x):
    """A number out of nvidia-smi, or None.

    Mining and compute cards return [N/A] for fields the driver does not expose --
    power.draw and clocks.sm especially. The old code did int(float(f[i])) across every
    field at once, so ONE unreadable field raised, the bare except swallowed it, and the
    whole GPU panel went blank rather than showing the fields it could read. Read each
    field on its own and keep the ones that parse.
    """
    x = (x or "").strip()
    if not x or x.startswith("[") or x.lower() in ("n/a", "unknown", "not supported"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


class Hardware:
    """AMD / NVIDIA / Intel GPU + CPU + RAM, best-effort. Missing pieces stay None."""

    def __init__(self):
        self.vendor = None
        self.gpu_name = None
        self.gpu_names = []          # every card nvidia-smi reports, not just the first
        self.card = None
        self.nv = None
        self.cpu_hwmon = _hwmon("k10temp") or _hwmon("coretemp") or _hwmon("zenpower")
        self._detect()

    def _detect(self):
        # AMD (amdgpu): the card that owns gpu_busy_percent
        for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
            if os.path.exists(card + "/device/gpu_busy_percent"):
                self.vendor, self.card = "amd", card + "/device"
                break
        if self.vendor:
            self.gpu_name = self._gpu_name()
            return
        # NVIDIA
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=3).stdout.strip()
                names = [l.strip() for l in out.splitlines() if l.strip()]
                if names:
                    self.vendor, self.gpu_names = "nvidia", names
                    self.gpu_name = names[0]
            except Exception:
                pass

    @staticmethod
    def _gpu_name():
        """Best-effort GPU name: lspci, then vulkaninfo, then a generic label."""
        try:
            out = subprocess.run(["lspci", "-mm", "-d", "::0300"], capture_output=True,
                                 text=True, timeout=3).stdout
            names = re.findall(r'"([^"]*)"', out)
            # lspci -mm order: "class" "vendor" "device" [rev] "subvendor" "subdevice"
            for cand in ((names[2] if len(names) > 2 else None),
                         (names[1] if len(names) > 1 else None)):
                if cand and not re.match(r"^(Device|Unknown|VGA)", cand):
                    return re.sub(r"Advanced Micro Devices, Inc\.? \[AMD/ATI\]", "AMD", cand).strip()
        except Exception:
            pass
        if shutil.which("vulkaninfo"):
            try:
                out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True,
                                     text=True, timeout=8).stdout
                m = re.search(r"deviceName\s*=\s*(.+)", out)
                if m:
                    return m.group(1).strip()
            except Exception:
                pass
        return "AMD GPU"

    def sample(self):
        d = {"vendor": self.vendor, "gpu_name": self.gpu_name, "gpus": [],
             "busy": None, "mem_used": None, "mem_total": None, "mem_label": None,
             "power": None, "temp": None, "sclk": None, "mclk": None,
             "cpu_temp": None, "ram_used": None, "ram_total": None, "load": None,
             "cpu_pct": None, "procs": None}

        if self.vendor == "amd" and self.card:
            d["busy"] = _rd(self.card + "/gpu_busy_percent", int)
            gtt_u, gtt_t = _rd(self.card + "/mem_info_gtt_used", int), _rd(self.card + "/mem_info_gtt_total", int)
            vram_u, vram_t = _rd(self.card + "/mem_info_vram_used", int), _rd(self.card + "/mem_info_vram_total", int)
            # GTT is the meaningful pool on a unified-memory APU; VRAM is the small carve-out.
            if gtt_t:
                d.update(mem_used=gtt_u, mem_total=gtt_t, mem_label="GTT")
            elif vram_t:
                d.update(mem_used=vram_u, mem_total=vram_t, mem_label="VRAM")
            d["vram_used"], d["vram_total"] = vram_u, vram_t
            for name, key in (("sclk", "pp_dpm_sclk"), ("mclk", "pp_dpm_mclk")):
                try:
                    for line in open(self.card + "/" + key):
                        if line.rstrip().endswith("*"):
                            d[name] = int(re.search(r"(\d+)Mhz", line).group(1))
                except Exception:
                    pass
            for hw in glob.glob(self.card + "/hwmon/hwmon*"):
                pw = _rd(hw + "/power1_average") or _rd(hw + "/power1_input")
                if pw is not None:
                    d["power"] = pw / 1e6
                t = _rd(hw + "/temp1_input")
                if t is not None:
                    d["temp"] = t / 1000.0
                break

        elif self.vendor == "nvidia":
            try:
                q = "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm"
                out = subprocess.run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=4).stdout.strip()
                gpus = []
                for line in out.splitlines():
                    f = [x.strip() for x in line.split(",")]
                    if len(f) < 6:
                        continue
                    bu, mu, mt, sc = _nv_num(f[0]), _nv_num(f[1]), _nv_num(f[2]), _nv_num(f[5])
                    gpus.append({
                        "name": self.gpu_names[len(gpus)] if len(gpus) < len(self.gpu_names) else None,
                        "busy": int(bu) if bu is not None else None,
                        "mem_used": int(mu * 1048576) if mu is not None else None,
                        "mem_total": int(mt * 1048576) if mt is not None else None,
                        "power": _nv_num(f[3]),
                        "temp": _nv_num(f[4]),
                        "sclk": int(sc) if sc is not None else None,
                    })
                if gpus:
                    d["gpus"] = gpus
                    # The single-GPU keys describe the FIRST card, so the memory trend,
                    # the hints and every existing reader keep working unchanged.
                    g0 = gpus[0]
                    d.update(busy=g0["busy"], mem_used=g0["mem_used"], mem_total=g0["mem_total"],
                             mem_label="VRAM", power=g0["power"], temp=g0["temp"], sclk=g0["sclk"])
            except Exception:
                pass

        if self.cpu_hwmon:
            d["cpu_temp"] = (_rd(self.cpu_hwmon + "/temp1_input") or 0) / 1000.0

        try:
            mem = {}
            for line in open("/proc/meminfo"):
                k, v = line.split(":")
                mem[k] = int(v.split()[0]) * 1024
            d["ram_total"] = mem.get("MemTotal")
            d["ram_used"] = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
        except Exception:
            pass
        try:
            d["load"] = os.getloadavg()[0]
        except Exception:
            pass
        return d


# --------------------------------------------------------------------------------------
# the dashboard
# --------------------------------------------------------------------------------------

class App:
    def __init__(self, args):
        self.args = args
        self.watch_model = getattr(args, "model", None)   # --model: pin to one resident model
        self.pal = Palette(args.color)
        if args.key_file and not os.path.exists(os.path.expanduser(args.key_file)):
            print("cannot read key file %s: no such file" % args.key_file, file=sys.stderr)
            sys.exit(2)
        key, self.key_source = discover_key(args.key, args.key_file)
        self.srv = Server(args.host, args.port, key, timeout=args.timeout,
                          engine=getattr(args, "engine", "auto"),
                          port_explicit=getattr(args, "port_explicit", None))
        self.hw = Hardware()
        self.hist = {"tps": deque(maxlen=args.history), "power": deque(maxlen=args.history),
                     "mem": deque(maxlen=args.history), "temp": deque(maxlen=args.history),
                     "busy": deque(maxlen=args.history)}
        self.hist_pm = {}         # per-model sparkline history: {model_id: deque}
        self.focus = None         # 'm' cycles the detail panels through resident models
        self.resident_ids = []    # resident model ids as of the most recent poll
        self.events = deque(maxlen=6)
        self.prev = None          # previous counters for delta rates
        self.last_loaded = None
        self.start = time.monotonic()
        self.svc_start = self._svc_start()
        self.last_good = None     # last successful snapshot: a failed poll must not blank the screen
        self.log_lines = []
        self.log_age = 0.0
        self.paused = False
        self._oldterm = None
        self._gufo_key = None      # cache key for the Gufo load-log facts below
        self._gufo_facts = {}

    def _explain(self, e):
        """Turn an exception into (what happened, what to do). A 401 is NOT 'unreachable'."""
        code = getattr(e, "code", None)
        if code in (401, 403):
            return ("authentication failed (HTTP %d) at %s" % (code, self.srv.base),
                    "this server requires an API key: pass --key-file <path>, or set "
                    "LLAMACPP_TOP_KEY / LLAMACPP_TOP_KEY_FILE")
        if code == 404:
            return ("HTTP 404 at %s" % self.srv.base,
                    "reached something that is not the expected server, or the path differs")
        if "timed out" in str(e).lower():
            return ("timed out talking to %s" % self.srv.base,
                    "a large model may still be loading - retry, or raise --timeout")
        return ("cannot reach the server at %s (%s)" % (self.srv.base, e),
                "check: systemctl status %s" % self.args.unit)

    def read_log(self):
        """Tail the server's journal. Cheap enough to refresh every few seconds."""
        if self.args.no_log:
            return []
        try:
            r = subprocess.run(["journalctl", "-u", self.args.unit, "-n", str(self.args.log_lines),
                                "--no-pager", "-o", "cat"], capture_output=True, text=True, timeout=4)
            return [l for l in r.stdout.splitlines() if l.strip()][-self.args.log_lines:]
        except Exception:
            return []

    def _svc_start(self):
        """Monotonic time the MONITORED unit became active, or None.

        Reads self.args.unit rather than a hardcoded llama-server: Gufo runs as its own
        unit, and both the log panel and the log-age maths key off this. The default is
        still llama-server, so nothing changes for the llama.cpp case.
        """
        try:
            ts = subprocess.run(["systemctl", "show", self.args.unit,
                                 "-p", "ActiveEnterTimestampMonotonic", "--value"],
                                capture_output=True, text=True, timeout=3).stdout.strip()
            return int(ts) / 1e6 if ts else None
        except Exception:
            return None

    def _local_target(self):
        """Whether --host points at this machine.

        The build fallbacks read a LOCAL binary, so they may only stand in for the
        server's own build when the server is here. Doing it for a remote --host would
        report this machine's llama.cpp as the server's.
        """
        h = (getattr(self.args, "host", "") or "").strip().lower()
        return h in ("", "127.0.0.1", "localhost", "::1", "[::1]")

    # --- how the engine is running ----------------------------------------------------
    def _caps(self, engine, model):
        """How this model is running, from whichever source that engine publishes.

        llama.cpp puts the child's argv in status.args on /v1/models. Gufo publishes no
        argv at all, so its weights and modalities come from /props and its speculative
        settings from the load line in its own journal. Nothing is guessed: what an
        engine does not say stays None and the panels say "not reported".
        """
        if engine != GUFO:
            return EngineCaps.from_argv((model.get("status") or {}).get("args"), engine)
        get = getattr(self.srv, "props", None)
        props = None
        if get is not None:
            try:
                props = get()
            except ServerError:
                props = None
        return EngineCaps.from_props(props, self.gufo_journal_facts(), engine)

    def gufo_journal_facts(self):
        """Gufo's speculative settings, which it logs once per load and serves nowhere.

        /props carries no draft ceiling and the metrics carry no limit either, so the
        load line in the journal that the log panel already tails is the only source.
        Read once per service start, because the values change only on a reload. If
        --unit does not name the unit running Gufo the line is simply absent, which
        leaves the draft depth "not reported" rather than guessed at.
        """
        key = (self.args.unit, self.svc_start)
        if self._gufo_key == key:
            return self._gufo_facts
        facts = {}
        try:
            r = subprocess.run(["journalctl", "-u", self.args.unit, "--no-pager", "-o", "cat",
                                "-n", "4000"], capture_output=True, text=True, timeout=6)
            for line in r.stdout.splitlines():
                got = spec_from_journal_line(line)
                if got:
                    facts = got          # the LAST load is the one in force
        except Exception:
            facts = {}
        self._gufo_key, self._gufo_facts = key, facts
        return facts

    # --- one poll ---------------------------------------------------------------------
    def poll(self):
        """Collect everything; never raise — fill what we can and note what we cannot."""
        out = {"ts": time.time(), "error": None}
        try:
            eng = engine_of(self.srv)
            ms = self.srv.models()
        except ServerError as e:
            out["error"], out["hint"] = self._explain(e)
            return out

        loaded = [m for m in ms if is_loaded(eng, m)]
        out["engine"] = eng
        out["models"] = ms
        out["loaded"] = loaded
        # The server's OWN build, when it reports one: /props build_info, which is right
        # for a remote box too. Empty means it did not say, and the header then falls
        # back to a LOCAL source -- but only if the server is this machine.
        props_get = getattr(self.srv, "props", None)
        try:
            out["build"] = str((props_get() or {}).get("build_info") or "") if props_get else ""
        except ServerError:
            out["build"] = ""
        # Never fall back to ms[0]: in router mode naming a model forces a LOAD, so
        # an idle model here would evict a resident one (see active_model()).
        out["active"] = loaded[0] if loaded else None

        # load/unload events
        cur = {m["id"] for m in loaded}
        if self.last_loaded is not None and cur != self.last_loaded:
            for mid in cur - self.last_loaded:
                self.events.appendleft((time.strftime("%H:%M:%S"), "loaded", mid))
            for mid in self.last_loaded - cur:
                self.events.appendleft((time.strftime("%H:%M:%S"), "unloaded", mid))
        self.last_loaded = cur

        # Honour --model, but ONLY when that model is already resident. Naming an
        # idle model through /metrics?model= orders a load, which would evict a
        # resident one, so an unloaded --model is reported as an error, not loaded.
        watch = loaded
        if self.watch_model:
            watch = [m for m in loaded
                     if self.watch_model in [m["id"]] + list(m.get("aliases") or [])]
            if not watch:
                out["error"] = ("model %r is not resident (this monitor will not order "
                                "a load)" % self.watch_model)
                known = [i for m in loaded for i in [m["id"]] + list(m.get("aliases") or [])]
                out["hint"] = "%s: %s" % ("serves" if eng == GUFO else "resident",
                                          ", ".join(known) or "none")
                return out

        # A --models-max N router can hold SEVERAL models at once, each with its own
        # slots. Collect per-model data for every resident model -- showing only the
        # first is what made the second model (and its context slots) invisible.
        residents = []
        weights_total = 0
        for m in watch:
            mid = m["id"]
            argv = ((m.get("status") or {}).get("args")) or []
            caps = self._caps(eng, m)

            d = {"id": mid, "model": m, "scalars": {}, "series": {},
                 "slots": None, "slot_decoded": {}, "metrics_error": None,
                 "cache_k": caps.cache_k,
                 "cache_v": caps.cache_v,
                 # Kept because the single-model compatibility block below copies it,
                 # though nothing draws it. llama.cpp only; Gufo has no ngl notion.
                 "ngl": argv_flag(argv, "--n-gpu-layers") if eng == LLAMACPP else None,
                 "spec_type": caps.spec_type,
                 "vision": caps.vision,
                 "build": caps.build,
                 "engine": caps.engine,
                 "spec_draft_n_max": caps.draft_limit,
                 "weights_bytes": model_weights_bytes(caps.weights_path)}
            if d["weights_bytes"]:
                weights_total += d["weights_bytes"]
            try:
                d["scalars"], d["series"] = parse_prometheus(self.srv.metrics(mid))
            except ServerError as e:
                d["metrics_error"] = str(e)
            try:
                d["slots"] = self.srv.slots(mid)
            except ServerError:
                d["slots"] = None
            # The Prometheus counters only advance when a request COMPLETES, so they
            # freeze during an in-flight generation. The per-slot n_decoded counter
            # advances continuously, so that is what a live rate must be built from.
            dec = {}
            for s in (d.get("slots") or []):
                if s.get("is_processing"):
                    decoded = slot_next_token(s).get("n_decoded") or 0
                    if _finite_or_none(decoded) is not None:
                        dec[(s.get("id"), s.get("id_task"))] = decoded
            d["slot_decoded"] = dec
            residents.append(d)

        out["resident"] = residents
        self.resident_ids = [m["id"] for m in residents]
        out["weights_bytes"] = weights_total or None
        # Single-model compatibility keys point at the first resident, so anything
        # that still reads out["scalars"] / out["slots"] works on a one-model server.
        if residents:
            first = residents[0]
            out["scalars"], out["series"] = first["scalars"], first["series"]
            out["slots"], out["slot_decoded"] = first["slots"], first["slot_decoded"]
            out["cache_k"], out["cache_v"] = first["cache_k"], first["cache_v"]
            out["ngl"] = first["ngl"]
            if first.get("metrics_error"):
                out["metrics_error"] = first["metrics_error"]

        out["hw"] = self.hw.sample()
        out["uptime"] = time.monotonic() - self.start
        if time.monotonic() - self.log_age > max(1.0, self.args.interval * 2):
            self.log_lines = self.read_log()
            self.log_age = time.monotonic()
        out["log"] = list(self.log_lines)
        self.last_good = out
        return out

    def rates(self, snap):
        """Engine-reported rates over the interval, computed PER resident model.

        The Prometheus counters only advance when a request COMPLETES, so they freeze
        mid-generation; the per-slot n_decoded counter advances continuously, so the
        live rate is built from those. Each resident model has its own counters and its
        own slots, so both are computed per model and then summed for the box total.
        """
        r = {}
        residents = snap.get("resident") or []
        prev_by_id = {}
        if self.prev:
            for m in (self.prev.get("resident") or []):
                prev_by_id[m["id"]] = m
        dt = snap.get("ts", 0) - (self.prev.get("ts", 0) if self.prev else snap.get("ts", 0))
        per = {}
        for m in residents:
            mid = m["id"]
            p = prev_by_id.get(mid)
            pm = {"gen_tps": None, "pp_tps": None, "interval_accept_pct": None,
                  "interval_drafts": None, "live_tps": None}
            if p:
                sc, ps = m.get("scalars") or {}, p.get("scalars") or {}

                def delta(name, tgt=sc, src=ps):
                    current = _finite_or_none(tgt.get(name))
                    previous = _finite_or_none(src.get(name))
                    if current is None or previous is None:
                        return None
                    return current - previous

                dgen = delta("tokens_predicted_total")
                dgens = delta("tokens_predicted_seconds_total")
                dpp = delta("prompt_tokens_total")
                dpps = delta("prompt_seconds_total")
                ddraft = delta("spec_decode_num_draft_tokens_total")
                dacc = delta("spec_decode_num_accepted_tokens_total")
                if dgen is not None and dgens is not None and dgens > 0:
                    pm["gen_tps"] = dgen / dgens
                if dpp is not None and dpps is not None and dpps > 0:
                    pm["pp_tps"] = dpp / dpps
                pm["interval_drafts"], pm["interval_accept"] = ddraft, dacc
                if ddraft is not None and dacc is not None and ddraft > 0:
                    pm["interval_accept_pct"] = 100.0 * dacc / ddraft
            # live rate from THIS model's slot decode counters (works mid-generation)
            cur = {k: v for k, v in (m.get("slot_decoded") or {}).items()
                   if _finite_or_none(v) is not None}
            prv = {k: v for k, v in ((p.get("slot_decoded") or {}) if p else {}).items()
                   if _finite_or_none(v) is not None}
            if dt > 0 and prv:
                moved = sum(v - prv[k] for k, v in cur.items() if k in prv and v >= prv[k])
                if moved > 0:
                    pm["live_tps"] = _finite_or_none(moved / dt)
            for key, value in list(pm.items()):
                pm[key] = _finite_or_none(value)
            per[mid] = pm
        r["per_model"] = per
        # Box total: the sum of every resident model's live decode rate.
        live = _finite_or_none(sum(v["live_tps"] for v in per.values() if v.get("live_tps")))
        if live:
            r["live_tps"] = live
        # Single-model compatibility keys (the first resident), so the existing
        # one-model panels and hints keep working unchanged.
        first = per.get(residents[0]["id"], {}) if residents else {}
        r["gen_tps"] = first.get("gen_tps")
        r["pp_tps"] = first.get("pp_tps")
        r["interval_accept_pct"] = first.get("interval_accept_pct")
        r["interval_drafts"] = first.get("interval_drafts")
        self.prev = snap
        return r

    def push_history(self, snap, rates):
        h = snap.get("hw") or {}
        # The box-wide tps sparkline is the SUM of every resident model's live rate.
        live = _finite_or_none(rates.get("live_tps"))
        gen = _finite_or_none(rates.get("gen_tps"))
        self.hist["tps"].append(live or gen)
        self.hist["power"].append(_finite_or_none(h.get("power")))
        self.hist["mem"].append(_finite_or_none(h.get("mem_used")))
        self.hist["temp"].append(_finite_or_none(h.get("temp")))
        busy = 0
        # Per-model history, so each model's throughput panel shows ITS own trend
        # rather than the box total.
        rates_pm = rates.get("per_model") or {}
        for m in (snap.get("resident") or []):
            pm = rates_pm.get(m["id"]) or {}
            live = _finite_or_none(pm.get("live_tps"))
            gen = _finite_or_none(pm.get("gen_tps"))
            self.hist_pm.setdefault(m["id"], deque(maxlen=self.args.history)).append(
                live or gen)
            for s in (m.get("slots") or []):
                if s.get("is_processing"):
                    busy += 1
        self.hist["busy"].append(busy)

    # --- derived figures --------------------------------------------------------------
    @staticmethod
    def spec_breakdown(scalars, series=None, draft_depth=None):
        """Overall acceptance plus per-draft-position, from the per-pos counter series.

        Takes the scalars and series of ONE model, so it works per resident model
        instead of for a single snapshot. `series` defaults to {} so a scalars-only
        call is also valid.

        `draft_depth` is that model's own --spec-draft-n-max, so the ceiling the UI
        prints is the depth actually in force rather than a remembered constant. The
        server exposes it on neither /props nor /metrics, but the router publishes each
        child's argv under status.args on /v1/models, which is where the caller reads it
        from. Passing None means "not reported": the caller then omits the ceiling
        instead of asserting a depth that may be wrong.
        """
        sc = scalars or {}
        series = series or {}
        draft = _finite_or_none(sc.get("spec_decode_num_draft_tokens_total"))
        acc = _finite_or_none(sc.get("spec_decode_num_accepted_tokens_total"))
        drafts = _finite_or_none(sc.get("spec_decode_num_drafts_total"))
        per_pos = []
        for (name, labels), val in series.items():
            if name == "spec_decode_num_accepted_tokens_per_pos_total":
                lab = dict(labels)
                val = _finite_or_none(val)
                if "position" in lab:
                    per_pos.append((int(lab["position"]), val))
        per_pos.sort()
        overall_pct = None
        if draft is not None and acc is not None and draft:
            overall_pct = _finite_float(100.0 * acc / draft)
        per_pos_pct = [
            (p, _finite_float(100.0 * val / drafts)
             if val is not None and drafts is not None and drafts else None)
            for p, val in per_pos
        ]
        return {"draft": draft, "accepted": acc, "steps": drafts,
                "overall_pct": overall_pct,
                "draft_depth": draft_depth,
                "ceiling": (draft_depth + 1) if draft_depth else None,
                "per_pos": per_pos_pct}

    @staticmethod
    def hints(snap, rates):
        """Plain-language nudges — the zerollama idea, kept short and only when actionable.

        Computed PER resident model (each has its own slots, spec acceptance and
        counters). When more than one model is resident each nudge is prefixed with
        the model id, so a hint is never ambiguous about which model it is about.
        """
        h = []
        hw = snap.get("hw") or {}
        residents = snap.get("resident") or []
        multi = len(residents) > 1
        rates_pm = rates.get("per_model") or {}

        def tag(mid):
            return ("%s: " % mid) if multi else ""

        for m in residents:
            mid = m["id"]
            sc = m.get("scalars") or {}
            spec = App.spec_breakdown(m.get("scalars") or {}, m.get("series") or {}, m.get("spec_draft_n_max"))
            if spec["overall_pct"] is not None:
                if spec["overall_pct"] < 55:
                    h.append(("warn", tag(mid) + "draft acceptance %.0f%% is near the ~55%% break-even; "
                                      "try --spec-draft-n-max 1" % spec["overall_pct"]))
                elif spec["overall_pct"] > 90 and spec["per_pos"] and spec["per_pos"][-1][1] and spec["per_pos"][-1][1] > 80:
                    h.append(("ok", tag(mid) + "acceptance %.0f%% stays high at the deepest draft "
                                    "position (%s) - a deeper --spec-draft-n-max may pay"
                              % (spec["overall_pct"],
                                 ", ".join("pos%d %.0f%%" % (p, v) for p, v in spec["per_pos"] if v is not None))))
            slot_hint = None
            for s in (m.get("slots") or []):
                ctx = s.get("n_ctx") or 0
                used = slot_context_used(s)
                if ctx and used > ctx:
                    # Should be unreachable: the server truncates at n_ctx - 1 when
                    # context shifting is off (verified). If it ever fires, the
                    # accounting is wrong somewhere rather than the server overrunning.
                    slot_hint = ("warn", tag(mid) + "slot %s reports %s tokens against a %s window - the "
                                         "server should have truncated at %s; treat the numbers as suspect"
                                 % (s.get("id"), human(used), human(ctx), human(ctx - 1)))
                    break
                if ctx and used / ctx > 0.9:
                    slot_hint = ("warn", tag(mid) + "slot %s is at %.0f%% of its context"
                                 % (s.get("id"), 100 * used / ctx))
                    break
            if slot_hint:
                h.append(slot_hint)
            deferred = _finite_int(sc.get("requests_deferred", 0))
            if deferred:
                h.append(("warn", tag(mid) + "%d request(s) queued - all slots busy; raise --parallel "
                                      "for more agents" % deferred))
            lost = _finite_int(sc.get("gufo_device_lost_total", 0))
            if lost:
                h.append(("warn", tag(mid) + "the engine reported %d lost GPU context(s) - a new "
                                  "process is the only recovery from that" % lost))
            pm = rates_pm.get(mid) or {}
            if (pm.get("interval_accept_pct") is not None and pm["interval_accept_pct"] < 20
                    and pm.get("interval_drafts") is not None and pm["interval_drafts"] > 50):
                h.append(("warn", tag(mid) + "acceptance collapsed to %.0f%% this interval - the draft is "
                                      "off-distribution for this workload" % pm["interval_accept_pct"]))

        # Memory is a whole-BOX property, not a per-model one: it decides whether
        # another resident model fits at all.
        if hw.get("mem_used") and hw.get("mem_total") and hw["mem_used"] / hw["mem_total"] > 0.9:
            h.append(("warn", "%s at %.0f%% - close to the ceiling; loading another model will evict"
                      % (hw.get("mem_label") or "memory", 100 * hw["mem_used"] / hw["mem_total"])))
        return h

    # --- rendering --------------------------------------------------------------------
    def panel(self, title, body, width, colour=None):
        """Box-drawn panel; body is a list of already-formatted strings."""
        p = self.pal
        inner = width - 2
        t = "─ %s " % title
        top = "┌" + t + "─" * max(0, inner - len(t)) + "┐"
        bot = "└" + "─" * inner + "┘"
        if p.on:
            top = p.paint(top, colour or p.grey)
            bot = p.paint(bot, colour or p.grey)
        lines = [top]
        for b in body:
            if _vlen(b) > inner:
                b = _vtrunc(b, inner - 1) + "…" + (p.reset if p.on else "")
            pad = inner - _vlen(b)
            lines.append("│" + b + " " * max(0, pad) + "│")
        lines.append(bot)
        return lines

    def render_parts(self, snap, rates):
        """The frame split into (header, body, footer).

        The header (title bar + the Models summary) is drawn FIXED at the top and
        the footer (key hints) FIXED at the bottom, the way htop pins its meters;
        ONLY the body scrolls. Lists of lines rather than one string, because the
        live loop must know how many rows each part takes so it can scroll just the
        body (see viewport).
        """
        p = self.pal
        cols = shutil.get_terminal_size((100, 30)).columns
        w = frame_width(cols, self.args.width)
        H, B, F = [], [], []

        # --- fixed header: title bar -------------------------------------------------
        stale = snap.get("error")
        if stale and self.last_good:
            # A transient timeout must not wipe the screen: keep showing the last good
            # values and flag them as stale.
            snap = self.last_good
        elif stale:
            H.append(p.paint("  " + stale, p.bred))
            H.append(p.paint("  " + (snap.get("hint")
                                     or "check: systemctl status %s" % self.args.unit), p.grey))
            return H, B, F

        act = snap.get("active")
        loaded = snap.get("loaded") or []
        hw = snap.get("hw") or {}
        sc = snap.get("scalars") or {}
        # The build to show: the server's own report first (right even for a remote
        # box), then a LOCAL source -- but only when the server is this machine.
        ver = snap.get("build") or ""
        if not ver and self._local_target():
            ver = local_llama_build()
        head = "llamacpp-top %s" % __version__
        up = (time.clock_gettime(time.CLOCK_MONOTONIC) - self.svc_start) if self.svc_start else snap.get("uptime", 0)
        if (snap.get("engine") or LLAMACPP) == GUFO:
            # Gufo's build comes from /props, which is right even for a remote box --
            # unlike the llama.cpp branch, which reads a local file and so only knows the
            # version of the machine it is running on.
            gver = next((m.get("build") for m in (snap.get("resident") or []) if m.get("build")), "")
            right = "gufo %s  ·  service up %s  ·  %s" % (gver or "(build not reported)",
                                                          dur(up), time.strftime("%H:%M:%S"))
        else:
            right = "%s%s  ·  service up %s  ·  %s" % ("llama.cpp " if ver else "", ver,
                                                       dur(up), time.strftime("%H:%M:%S"))
        H.append(p.paint(head, p.bold) + " " * max(1, w - len(head) - len(right)) + p.paint(right, p.grey))
        H.append(p.paint("─" * w, p.grey))
        if stale:
            H.append(p.paint("  ! %s   (showing last good values)" % stale, p.bred))

        # --- resident models -------------------------------------------------------
        # A --models-max N router can hold several models at once, each with its OWN
        # slots. Show one row per resident model so both are visible at a glance; the
        # unloaded presets are folded into a single dim line and are never named.
        residents = snap.get("resident") or []
        rates_pm = rates.get("per_model") or {}
        multi = len(residents) > 1
        mbody = []
        for m in residents:
            mod = m.get("model") or {}
            # The engine's own report of how it speculates: llama.cpp from the child's
            # argv, Gufo from its load log line. None means it does not publish it, which
            # is not the same as "none" and must not be drawn as one.
            stype = m.get("spec_type")
            sl = m.get("slots") or []
            if sl:
                ctx_txt = "%d x %s" % (len(sl), human(sl[0].get("n_ctx")))
                busy = sum(1 for s in sl if s.get("is_processing"))
                slot_txt = "%d/%d busy" % (busy, len(sl))
            else:
                ctx_txt, slot_txt = "-", "-"
            pm = rates_pm.get(m["id"]) or {}
            gen = pm.get("live_tps")
            if gen is None:
                gen = pm.get("gen_tps")
            gen_txt = ("%.1f t/s" % gen) if gen else "-"
            spec = self.spec_breakdown(m.get("scalars") or {}, m.get("series") or {}, m.get("spec_draft_n_max"))
            short = ("%s" % stype).replace("draft-", "")
            if stype is None:
                spec_txt = "not reported"
            elif stype != "none" and spec.get("overall_pct") is not None:
                spec_txt = "%s %d%%" % (short, round(spec["overall_pct"]))
            elif stype != "none":
                spec_txt = short
            else:
                spec_txt = "none"
            flags = ""
            if m.get("vision"):
                flags = "  " + p.paint("VISION", p.magenta)
            mbody.append("  %s %s %s  ctx %-13s %-9s %9s  spec %-9s%s" % (
                p.paint("●", p.bgreen), p.paint("%-28s" % (m["id"][:28]), p.bold),
                p.paint("[loaded]", p.grey), ctx_txt, slot_txt, gen_txt, spec_txt, flags))
        others = [(mod.get("id"), (mod.get("status") or {}).get("value") or "?")
                  for mod in (snap.get("models") or []) if mod not in (snap.get("loaded") or [])]
        if others:
            txt = "  ○ unloaded: " + ", ".join(mid for mid, _ in others)
            mbody.append(p.paint(_vtrunc(txt, w - 4), p.grey) +
                         p.paint("  (naming one would load it)", p.grey))
        if not mbody:
            mbody.append(p.paint("  (no models reported by the server)", p.grey))
        # The Models summary belongs to the FIXED header: it stays on screen while the
        # body scrolls, so you never lose sight of what is resident.
        H += self.panel("Models" + (" (%d resident)" % len(residents) if multi else ""), mbody, w, p.blue)
        H.append("")

        # --- everything below is the scrollable BODY ---------------------------------
        L = B
        # --- per-model detail: slots, throughput, speculative decoding --------------
        detail = residents
        if self.focus is not None and residents:
            detail = [residents[self.focus % len(residents)]]
        for m in detail:
            mid = m["id"]
            tag = " - %s" % mid if multi else ""
            pm = rates_pm.get(mid) or {}
            msc = m.get("scalars") or {}

            # slots -- each resident model has its OWN slot set
            slots = m.get("slots") or []
            sbody = []
            if slots:
                for s in slots:
                    used = slot_context_used(s)
                    ctx = s.get("n_ctx") or 1
                    frac = used / ctx
                    col = p.red if frac > 0.9 else (p.yellow if frac > 0.6 else p.bgreen)
                    if s.get("is_processing"):
                        state = p.paint("BUSY", p.byellow)
                        phase = (p.paint("prefill", p.blue) if slot_phase(s) == "prefill"
                                 else p.paint("gen    ", p.bgreen))
                    else:
                        state = p.paint("idle", p.grey)
                        phase = p.paint("       ", p.grey)
                    sbody.append("  slot %-2s %s %s %s %8s/%-9s" % (
                        s.get("id"), state, phase, bar(frac, 14, p, col), human(used), human(ctx)))
            else:
                sbody.append(p.paint("  (no /slots data)", p.grey))
            for s in slots:
                pr = s.get("params")
                if s.get("is_processing") and isinstance(pr, dict):
                    max_tokens = pr.get("max_tokens")
                    max_tokens_text = (str(max_tokens)
                                       if _finite_or_none(max_tokens) is not None else "—")
                    sbody.append(p.paint(
                        "  slot %s sampling: temp %s  top_p %s  top_k %s  min_p %s  repeat %s  "
                        "max %s  spec %s" % (
                            s.get("id"),
                            _slot_param_text(pr.get("temperature", 0)),
                            _slot_param_text(pr.get("top_p", 0)),
                            _slot_param_text(pr.get("top_k", 0), integer=True),
                            _slot_param_text(pr.get("min_p", 0)),
                            _slot_param_text(pr.get("repeat_penalty", 0)),
                            max_tokens_text, "on" if s.get("speculative") else "off"), p.grey))
                    break
            if slots:
                run = int(msc.get("requests_processing", 0))
                q = int(msc.get("requests_deferred", 0))
                sbody.append("  %s running, %s queued" % (
                    p.paint(str(run), p.bgreen if run else p.grey),
                    p.paint(str(q), p.byellow if q else p.grey)))
            L += self.panel("Slots" + tag, sbody, w, p.blue)
            L.append("")

            # throughput + speculative decoding -- per model
            if msc or m.get("metrics_error"):
                if m.get("metrics_error"):
                    tbody = [p.paint("  metrics unavailable: %s" % m["metrics_error"], p.bred)]
                    gps = pps = 0.0
                else:
                    ppt = msc.get("prompt_tokens_total", 0)
                    pc = msc.get("prompt_tokens_cached_total", 0)
                    gen = msc.get("tokens_predicted_total", 0)
                    pps = (_finite_float(ppt / msc["prompt_seconds_total"])
                           if msc.get("prompt_seconds_total") else 0.0)
                    gps = (_finite_float(gen / msc["tokens_predicted_seconds_total"])
                           if msc.get("tokens_predicted_seconds_total") else 0.0)
                    pps_text = "—" if pps is None else "%.0f" % pps
                    gps_text = "—" if gps is None else "%.1f" % gps
                    ppt_finite = _finite_or_none(msc.get("prompt_tokens_total"))
                    pc_finite = _finite_or_none(msc.get("prompt_tokens_cached_total"))
                    hit = None
                    if ppt_finite is not None and pc_finite is not None:
                        cache_denominator = _finite_float(ppt_finite + pc_finite)
                        if cache_denominator:
                            hit = _finite_float(100.0 * pc_finite / cache_denominator)
                    hit_text = "—" if hit is None else "%.1f%%" % hit
                    tbody = [
                        "  prompt    %12s tok  @ %7s tok/s avg" % (human(ppt), pps_text),
                        "  cache     %12s tok  %s of prompt tokens served from cache" % (human(pc), hit_text),
                        "  generated %12s tok  @ %7s tok/s avg" % (human(gen), gps_text),
                        "  longest   %12s tok" % human(msc.get("n_tokens_max", 0)),
                    ]
                sparkline = spark(list(self.hist_pm.get(mid, [])), width=min(40, w - 34))
                if pm.get("live_tps") is not None:
                    tbody.append("  right now %12s      %s %s" % (
                        p.paint("%.1f tok/s" % pm["live_tps"], p.bgreen), sparkline,
                        p.paint("live, from slot decode counters", p.grey)))
                elif msc.get("requests_processing", 0):
                    tbody.append("  right now %12s      %s %s" % (
                        p.paint("generating", p.byellow), sparkline,
                        p.paint("(rate appears after the first interval)", p.grey)))
                elif pm.get("gen_tps") is not None:
                    tbody.append("  %s %s" % (sparkline,
                        p.paint("last interval: %.1f tok/s (counters advance on completion only)"
                                % pm["gen_tps"], p.grey)))
                L += self.panel("Throughput" + tag, tbody, w, p.green)
                L.append("")

                spec = self.spec_breakdown(m.get("scalars") or {}, m.get("series") or {}, m.get("spec_draft_n_max"))
                dbody = []
                if spec["draft"]:
                    op = spec["overall_pct"]
                    col = (p.grey if op is None else
                           (p.bgreen if op > 70 else (p.yellow if op > 55 else p.bred)))
                    op_text = "—" if op is None else "%.1f%%" % op
                    accepted_text = (human(spec["accepted"])
                                     if spec["accepted"] is not None else "—")
                    steps_text = human(spec["steps"]) if spec["steps"] is not None else "—"
                    dbody.append("  accepted  %s  %s/%s draft tokens  (%s steps)" % (
                        p.paint(op_text, col), accepted_text, human(spec["draft"]), steps_text))
                    if spec["steps"] and spec["accepted"] is not None:
                        ceiling = spec.get("ceiling")
                        note = ("a draft of %d can yield at most %d" % (spec["draft_depth"], ceiling)
                                if ceiling else "draft depth not reported by this server")
                        rate = _finite_float(spec["accepted"] / spec["steps"])
                        rate_text = "—" if rate is None else "%.2f" % rate
                        dbody.append("  rate      %s accepted tokens per draft round  %s" % (
                            p.paint(rate_text, p.bblue),
                            p.paint("(%s)" % note, p.grey)))
                    ck, cv = m.get("cache_k"), m.get("cache_v")
                    if ck is None and cv is None:
                        # Saying "full precision" here would be asserting a default this
                        # engine never published. The KV quant is a real quality lever,
                        # so it is better to admit it is unknown.
                        dbody.append(p.paint("  KV cache  type not published by this engine", p.grey))
                    else:
                        dbody.append(p.paint("  KV cache  K %s / V %s   (%s)" % (
                            ck, cv,
                            "quantised - cheaper, slightly lower quality" if "q8" in str(ck) + str(cv)
                            else "full precision"), p.grey))
                    if spec["per_pos"]:
                        parts = []
                        for pos, pct in spec["per_pos"]:
                            parts.append("pos%d %s" % (pos, ("%5.1f%%" % pct) if pct is not None else "  n/a"))
                        dbody.append("  by draft position: " + "   ".join(parts))
                        if len(spec["per_pos"]) > 1:
                            first_pct = spec["per_pos"][0][1]
                            last_pct = spec["per_pos"][-1][1]
                            if first_pct is not None and last_pct is not None:
                                drop = first_pct - last_pct
                                dbody.append(p.paint("  the last position is %.0f points below the first - that gap is "
                                                     "what a deeper draft has to earn back" % drop, p.grey))
                    elif m.get("engine") == GUFO:
                        # Not an oversight and not a bug to "fix" by inventing numbers:
                        # gufo publishes draft totals and no per-position series, and this
                        # breakdown exists precisely to be tuned against, so say so.
                        dbody.append(p.paint("  by draft position: not published by this engine "
                                             "- it reports draft totals only", p.grey))
                else:
                    if m.get("spec_type") is None:
                        dbody.append(p.paint("  no speculative drafts this interval, and this engine does "
                                             "not publish its settings", p.grey))
                        dbody.append(p.paint("  (llama.cpp publishes each child's argv; Gufo logs its own "
                                             "once per load, so --unit has to name it)", p.grey))
                    else:
                        dbody.append(p.paint("  no speculation active on this model (spec-type = none)", p.grey))
                        dbody.append(p.paint("  for a model whose GGUF has MTP heads, spec-type = draft-mtp is "
                                             "near-free speed", p.grey))
                L += self.panel("Speculative decoding" + tag, dbody, w, p.cyan)
                L.append("")

        # --- hardware
        hbody = []
        gpus = hw.get("gpus") or []
        if len(gpus) > 1:
            # One block per card. The single-GPU layout below describes GPU 0 only, so on
            # a multi-GPU box it hid every other card -- and their VRAM, load and power are
            # the whole reason to look at such a box.
            for i, g in enumerate(gpus):
                hbody.append("  GPU%d %s" % (i, g.get("name") or "?"))
                bits = []
                if g.get("busy") is not None:
                    col = p.red if g["busy"] > 85 else (p.yellow if g["busy"] > 40 else p.green)
                    bits.append("load %s %3d%%" % (bar(g["busy"] / 100, 10, p, col), g["busy"]))
                if g.get("mem_used") is not None and g.get("mem_total"):
                    frac = g["mem_used"] / g["mem_total"]
                    col = p.red if frac > 0.9 else (p.yellow if frac > 0.7 else p.green)
                    bits.append("VRAM %s %s / %s" % (bar(frac, 10, p, col),
                                gib(g["mem_used"]).strip(), gib(g["mem_total"]).strip()))
                hbody.append("    " + "   ".join(bits))
                tail = []
                if g.get("power") is not None:
                    tail.append(p.paint("%.1f W" % g["power"], p.byellow))
                if g.get("temp") is not None:
                    tail.append(p.paint("%.0f\u00b0C" % g["temp"], p.red if g["temp"] > 85 else p.green))
                if g.get("sclk"):
                    tail.append("%d MHz" % g["sclk"])
                if tail:
                    hbody.append("    " + "  \u00b7  ".join(tail))
            if len(self.hist["mem"]) > 1 and hw.get("mem_used"):
                hbody.append("  hist  %s %s" % (spark(list(self.hist["mem"]), width=18),
                                                p.paint("GPU0 memory trend", p.grey)))
        elif hw.get("gpu_name"):
            hbody.append("  GPU   %s" % hw["gpu_name"])
            if hw.get("busy") is not None:
                col = p.red if hw["busy"] > 85 else (p.yellow if hw["busy"] > 40 else p.green)
                hbody.append("  load  %s %3d%%" % (bar(hw["busy"] / 100, 18, p, col), hw["busy"]))
            if len(self.hist["mem"]) > 1 and hw.get("mem_used"):
                frac = hw["mem_used"] / hw["mem_total"]
                col = p.red if frac > 0.9 else (p.yellow if frac > 0.7 else p.green)
                hbody.append("  %-5s %s %s / %s" % (hw.get("mem_label") or "mem",
                            bar(frac, 18, p, col), gib(hw["mem_used"]).strip(), gib(hw["mem_total"]).strip()))
                wb = snap.get("weights_bytes")
                if wb:
                    hbody.append(p.paint("  split %s weights  ·  %s KV + buffers  ·  %s free" % (
                        gib(wb).strip(), gib(max(0, hw["mem_used"] - wb)).strip(),
                        gib(max(0, hw["mem_total"] - hw["mem_used"])).strip()), p.grey))
                hbody.append("  hist  %s %s" % (spark(list(self.hist["mem"]), width=18),
                                               p.paint("memory trend", p.grey)))
            parts = []
            if hw.get("power") is not None:
                parts.append(p.paint("%.1f W" % hw["power"], p.byellow))
            if hw.get("temp") is not None:
                parts.append(p.paint("%.0f°C" % hw["temp"], p.red if hw["temp"] > 85 else p.green))
            if hw.get("sclk"):
                parts.append("%d MHz" % hw["sclk"])
            if hw.get("mclk"):
                parts.append("mem %d MHz" % hw["mclk"])
            if parts:
                hbody.append("  pwr   " + "  ·  ".join(parts))
        else:
            hbody.append(p.paint("  no GPU telemetry found (AMD sysfs / nvidia-smi absent)", p.grey))
        if hw.get("cpu_temp") is not None:
            hbody.append("  CPU   %s%s" % (p.paint("%.0f°C" % hw["cpu_temp"],
                        p.red if hw["cpu_temp"] > 90 else p.green),
                        ("   load %.2f" % hw["load"]) if hw.get("load") is not None else ""))
        if hw.get("ram_used") and hw.get("ram_total"):
            frac = hw["ram_used"] / hw["ram_total"]
            hbody.append("  RAM   %s %s / %s" % (bar(frac, 18, p, p.cyan),
                                                 gib(hw["ram_used"]).strip(), gib(hw["ram_total"]).strip()))
        L += self.panel("Hardware", hbody, w, p.yellow)
        L.append("")

        # --- log tail
        log = snap.get("log") or []
        if log:
            lb = []
            stale_n = 0
            for ln in log:
                if re.search(r"(^|\s)E\s|error|Error|failed|FAIL|out of memory", ln):
                    col = p.bred
                elif re.search(r"(^|\s)W\s|warn|Warn", ln):
                    col = p.byellow
                elif re.search(r"listening|ready|loaded|starting", ln, re.I):
                    col = p.bgreen
                else:
                    col = p.grey
                age = log_age(ln, up)
                if age is not None and age > 120:
                    # an old error is history, not news: dim it so the eye goes to
                    # whatever is actually happening now
                    col = p.grey
                    stale_n += 1
                tag = fmt_age(age) if age is not None else "?"
                lb.append("  %s %s" % (p.paint("%5s" % tag, p.grey),
                                       p.paint(_vtrunc(ln.strip(), w - 11), col)))
            title = "Log (%s, last %d)" % (self.args.unit, len(lb))
            if stale_n:
                title += "  -  %d older than 2 min, dimmed" % stale_n
            L += self.panel(title, lb, w, p.grey)
            L.append("")

        # --- hints + events
        hints = self.hints(snap, rates)
        if hints:
            hb = []
            for kind, msg in hints:
                hb.append("  " + p.paint(("! " if kind == "warn" else "· ") + msg,
                                         p.byellow if kind == "warn" else p.grey))
            L += self.panel("Hints", hb, w, p.byellow)
            L.append("")
        if self.events:
            eb = ["  %s  %-9s %s" % (t, k, m) for t, k, m in list(self.events)[:5]]
            L += self.panel("Events", eb, w, p.magenta)
            L.append("")

        # --- fixed footer (key hints). The position indicator is added by the live
        #     loop, since only it knows the terminal height.
        if self.args.once:
            F.append(p.paint("  one-shot snapshot (--once)  ·  %s"
                             % ("colour on" if p.on else "colour off"), p.grey))
        else:
            focus_txt = ""
            if len(self.resident_ids) > 1:
                focus_txt = "  ·  m focus%s" % (
                    " (%s)" % self.resident_ids[self.focus % len(self.resident_ids)]
                    if self.focus is not None else "")
            F.append(p.paint(
                "  ↑/↓ scroll  ·  wheel scrolls  ·  space/b page  ·  g/G top/bottom  ·  "
                "p pause  ·  r reset%s  ·  q quit  ·  refresh %gs  ·  %s%s" % (
                    focus_txt, self.args.interval, "colour on" if p.on else "colour off",
                    ("  ·  key from %s" % self.key_source) if self.key_source else ""), p.grey))
        return H, B, F

    def render_lines(self, snap, rates):
        """The whole frame as one flat list: header + body + footer (--once, tests)."""
        H, B, F = self.render_parts(snap, rates)
        return H + B + F

    def render(self, snap, rates):
        """The whole frame as one string (--once and the CLI helpers)."""
        return "\n".join(self.render_lines(snap, rates))

    @staticmethod
    def _readkey(timeout=0.0):
        """One byte from the controlling terminal, or None if nothing is ready.

        Reads the RAW fd with os.read, not sys.stdin.read: sys.stdin is buffered, so
        the first read() slurps a whole multi-byte escape sequence into Python's
        buffer, after which a select() on the fd reports "not readable" even though
        bytes remain -- which split arrows and SGR mouse reports into a lone ESC plus
        phantom presses. os.read returns exactly the bytes the kernel has, so select
        and the read always agree.
        """
        if not select or not sys.stdin.isatty():
            return None
        try:
            dr, _, _ = select.select([sys.stdin.fileno()], [], [], timeout)
            if not dr:
                return None
            b = os.read(sys.stdin.fileno(), 1)
            return b.decode("utf-8", "replace") if b else None
        except Exception:
            return None

    def _readkey_seq(self):
        """One keypress as a string, full escape sequences included.

        Arrow and page keys arrive as CSI sequences ("\\033[A" is up) and mouse
        reports as SGR sequences ("\\033[<64;10;5M"); _readkey() reads a single
        byte, so a bare read sees a lone ESC and then "[" and "A" as phantom
        presses. A whole sequence is consumed here -- CSI/SS3 ends at the first
        final byte (0x40-0x7E) -- so a mouse report arrives intact instead of being
        chopped after three bytes. Follow-on bytes use a short timeout, so a real
        Escape key does not stall the refresh loop."""
        k = self._readkey()
        if k != "\033":
            return k
        seq = "\033"
        c = self._readkey(0.02)
        if c is None:
            return seq
        seq += c
        if c in ("[", "O"):
            while True:
                c = self._readkey(0.02)
                if c is None:
                    break
                seq += c
                if "\x40" <= c <= "\x7e":        # CSI/SS3 final byte
                    break
        return seq

    # --- loop -------------------------------------------------------------------------
    def run(self):
        if self.args.raw:
            act = self.srv.active_model()
            if not act:
                print("no model known to the server", file=sys.stderr)
                return 2
            sys.stdout.write(self.srv.metrics(act["id"]))
            return 0

        if self.args.once:
            snap = self.poll()
            rates = self.rates(snap)
            self.push_history(snap, rates)
            if self.args.json:
                out = {k: v for k, v in snap.items() if k != "series"}
                out["resident"] = [{k: v for k, v in m.items() if k != "series"}
                                   for m in (snap.get("resident") or [])]
                out["rates"] = rates
                out["spec"] = {m["id"]: self.spec_breakdown(m.get("scalars") or {}, m.get("series") or {}, m.get("spec_draft_n_max"))
                               for m in (snap.get("resident") or [])}
                print(json.dumps(_json_safe(out), default=str, indent=2, allow_nan=False))
            else:
                print(self.render(snap, rates))
            return 0 if not snap.get("error") else 1

        if not sys.stdout.isatty() and not self.args.force:
            print("not a terminal - use --once (one snapshot) or --force to stream anyway",
                  file=sys.stderr)
            return 2

        p = self.pal
        # Mouse-wheel reporting needs a tty on both ends; leave it off otherwise.
        mouse_on = bool(self.args.mouse) and sys.stdout.isatty() and select and sys.stdin.isatty()
        sys.stdout.write("\033[?25l")                 # hide cursor
        if mouse_on:
            sys.stdout.write("\033[?1000h\033[?1006h")  # wheel events, SGR encoding
        sys.stdout.flush()
        if select and sys.stdin.isatty():
            try:
                self._oldterm = termios.tcgetattr(sys.stdin)
                tty.setcbreak(sys.stdin.fileno())
            except Exception:
                self._oldterm = None
        try:
            snap = self.poll()
            rates = self.rates(snap)
            self.push_history(snap, {})
            drawn = 0
            self.scroll = 0            # first body row shown; 0 = top

            def draw(snapshot, rt):
                """Render and paint one frame from the CURRENT snapshot -- no polling.

                Called on the refresh tick AND immediately on a keypress, so a scroll or
                focus change repaints at once instead of waiting out the interval.
                Returns (body_rows, body_len) for the key handling.
                """
                header, body, footer = self.render_parts(snapshot, rt)
                if self.paused:
                    footer = footer + [p.paint("  PAUSED", p.byellow)]
                rows = max(2, shutil.get_terminal_size((100, 30)).lines)
                # htop-style: the header (title + Models) and the footer (key hints)
                # are pinned; ONLY the body scrolls, so the top and bottom never move.
                # Spend one row on a position indicator while the body overflows.
                avail = max(1, rows - len(header) - len(footer))
                overflow = len(body) > avail
                body_rows = max(1, (avail - 1) if overflow else avail)
                visible, self.scroll, above, below = viewport(body, body_rows, self.scroll)
                if overflow:
                    pos = ("  ·  %d above" % above) if above else ""
                    more = ("  ·  %d below - ↑/↓ or wheel" % below) if below else ""
                    visible.append(p.paint("  lines %d-%d of %d%s%s"
                                           % (self.scroll + 1, self.scroll + len(visible),
                                              len(body), pos, more), p.grey))
                # clear + home, single write: no flicker. Deliberately no trailing
                # newline: when the frame fills the screen exactly, that newline
                # scrolls by one row and every later row lands in the wrong place.
                sys.stdout.write("\033[H\033[2J" + "\n".join(header + visible + footer))
                sys.stdout.flush()
                return body_rows, len(body)

            while True:
                t0 = time.monotonic()
                if not self.paused:
                    snap = self.poll()
                    rates = self.rates(snap)
                    self.push_history(snap, rates)
                body_rows, body_len = draw(snap, rates)
                drawn += 1
                if self.args.frames and drawn >= self.args.frames:
                    break
                deadline = t0 + self.args.interval
                while True:            # scroll · pause · reset · focus · quit
                    k = self._readkey_seq()
                    mo = parse_mouse(k) if mouse_on else None
                    redraw = False
                    if mo:
                        delta = scroll_delta_mouse(mo[0])
                        if delta:
                            new = max(0, self.scroll + delta)
                            redraw = new != self.scroll
                            self.scroll = new
                    elif k in ("q", "Q"):
                        raise KeyboardInterrupt
                    elif k in ("p", "P"):
                        self.paused = not self.paused
                        redraw = True
                    elif k in ("r", "R"):
                        for dq in self.hist.values():
                            dq.clear()
                        for dq in self.hist_pm.values():
                            dq.clear()
                        self.events.clear()
                        redraw = True
                    elif k in ("m", "M") and len(self.resident_ids) > 1:
                        # cycle the detail panels: model 0, model 1, ..., back to all
                        self.focus = 0 if self.focus is None else self.focus + 1
                        if self.focus >= len(self.resident_ids):
                            self.focus = None
                        redraw = True
                    else:
                        move = scroll_delta(k, max(1, body_rows - 1))
                        if move == "top":
                            new = 0
                        elif move == "bottom":
                            new = body_len
                        elif move:
                            new = max(0, self.scroll + move)
                        else:
                            new = self.scroll
                        redraw = new != self.scroll
                        self.scroll = new
                    if redraw:
                        # Repaint immediately from the SAME snapshot: no re-poll and no
                        # history push, so scrolling reacts instantly and does not rack up
                        # sparkline samples or network calls.
                        body_rows, body_len = draw(snap, rates)
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.02)
        except KeyboardInterrupt:
            pass
        finally:
            if self._oldterm is not None:
                try:
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._oldterm)
                except Exception:
                    pass
            if mouse_on:
                sys.stdout.write("\033[?1000l\033[?1006l")   # stop reporting the mouse
            sys.stdout.write("\033[?25h\033[0m\n")
            sys.stdout.flush()
        return 0


def _vlen(s):
    """Visible length: strip ANSI escapes so padding lines up."""
    return len(re.sub(r"\033\[[0-9;]*m", "", s))


def _vtrunc(s, width):
    """Truncate to a visible width, keeping ANSI escapes intact."""
    out, vis, i = [], 0, 0
    while i < len(s):
        if s[i] == "\033":
            m = re.match(r"\033\[[0-9;]*m", s[i:])
            if m:
                out.append(m.group(0))
                i += m.end()
                continue
        if vis >= width:
            break
        out.append(s[i])
        vis += 1
        i += 1
    return "".join(out)


def frame_width(cols, requested=None, floor=72, cap=160):
    """Width to draw the frame at, for a terminal `cols` columns wide.

    The frame must NEVER be wider than the terminal. An over-wide frame wraps, and
    every wrapped line costs an extra row -- so on a terminal that is already too
    short, drawing too wide makes the vertical problem worse. The floor exists to
    keep the panels legible, so it only applies when there is room for it.
    """
    w = requested or cols
    if cols < floor:
        return max(1, min(w, cols))
    return max(floor, min(w, cap))


def viewport(lines, height, offset):
    """An htop-style window over a frame that may be taller than the terminal.

    The TOP is shown by default (offset 0) and the caller moves offset with the
    scroll keys -- the opposite of what a plain write does, which scrolls the
    screen and leaves you looking at the bottom of the frame.

    Returns (visible, offset, hidden_above, hidden_below). offset is clamped, so
    the caller can store the returned value back and repeated scrolling cannot
    drift past the end.
    """
    n = len(lines)
    if height <= 0 or n <= height:
        return list(lines), 0, 0, 0
    off = max(0, min(int(offset or 0), n - height))
    return list(lines[off:off + height]), off, off, n - off - height


def scroll_delta(key, page):
    """What a keypress does to the scroll position.

    Returns rows to scroll (positive is down), the sentinels "top" and "bottom",
    or None when the key does not scroll. Pure, so the whole key map is testable
    without a terminal.
    """
    if key in ("j", "\033[B"):          # j, down arrow
        return 1
    if key in ("k", "\033[A"):          # k, up arrow
        return -1
    if key in (" ", "\033[6~"):         # space, PageDown
        return page
    if key in ("b", "\033[5~"):         # b, PageUp
        return -page
    if key == "g":
        return "top"
    if key == "G":
        return "bottom"
    return None


def parse_mouse(seq):
    """(kind, x, y) for an SGR (1006) mouse report, or None if it is not one.

    kind is one of wheelup / wheeldown / wheelleft / wheelright, or press /
    release / drag / move for buttons. Only what the dashboard acts on is decoded;
    anything else is reported so the caller can ignore it. A pure function, so the
    encoding (which is easy to get subtly wrong) is unit-testable without a terminal.
    """
    if not seq or not seq.startswith("\033[<"):
        return None
    m = re.match(r"^\033\[<(\d+);(\d+);(\d+)([Mm])$", seq)
    if not m:
        return None
    code, x, y, final = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    low = code & 0b11
    if code & 0b01000000:                    # buttons 4-7: the wheel / extra buttons
        return (("wheelup", "wheeldown", "wheelleft", "wheelright")[low], x, y)
    if code & 0b00100000:                    # motion flag
        return (("drag" if code & 0b1 else "move"), x, y)
    return (("press" if final == "M" else "release"), x, y)


def scroll_delta_mouse(kind):
    """Rows a mouse-wheel event scrolls (up is negative), or None for other events."""
    return {"wheelup": -3, "wheeldown": 3}.get(kind)


# --------------------------------------------------------------------------------------
# optional web interface
# --------------------------------------------------------------------------------------

WEB_CSS = r"""
:root {
  color-scheme: light dark;
  --bg: #f3f5f7;
  --surface: #ffffff;
  --surface-muted: #f8fafb;
  --ink: #17212b;
  --muted: #64748b;
  --line: #dce3e9;
  --accent: #087f8c;
  --accent-soft: #e5f4f5;
  --good: #147d64;
  --warn: #9a5b08;
  --bad: #b42318;
  --shadow: 0 1px 2px rgba(15, 23, 42, .04), 0 8px 24px rgba(15, 23, 42, .04);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #10151b;
    --surface: #18212a;
    --surface-muted: #1d2832;
    --ink: #e7edf2;
    --muted: #9aa9b8;
    --line: #2d3a46;
    --accent: #55c7d0;
    --accent-soft: #203b42;
    --good: #69d3ae;
    --warn: #f2bd67;
    --bad: #f28b82;
    --shadow: 0 1px 2px rgba(0, 0, 0, .18), 0 10px 28px rgba(0, 0, 0, .12);
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Avenir Next", "Segoe UI", sans-serif;
  font-size: 14px;
  line-height: 1.45;
}
button, input { font: inherit; }
a { color: var(--accent); }
.topbar {
  max-width: 1440px;
  margin: 0 auto;
  padding: 30px 32px 22px;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 24px;
}
.eyebrow {
  margin: 0 0 5px;
  color: var(--accent);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: .13em;
  text-transform: uppercase;
}
h1, h2, h3, h4, p { margin-top: 0; }
h1 { margin-bottom: 5px; font-size: 28px; letter-spacing: -.025em; }
h2 { margin-bottom: 0; font-size: 17px; letter-spacing: -.01em; }
h3 { margin-bottom: 0; font-size: 15px; }
h4 { margin-bottom: 0; font-size: 14px; }
.subtitle { margin: 0; color: var(--muted); }
.header-actions { display: flex; align-items: center; gap: 14px; padding-top: 8px; }
.status {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  color: var(--muted);
  font-size: 12px;
  white-space: nowrap;
}
.status::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--good); }
.status.attention::before { background: var(--bad); }
.refresh-form { margin: 0; }
.refresh-button {
  min-height: 42px;
  padding: 9px 17px;
  border: 1px solid var(--accent);
  border-radius: 9px;
  background: var(--accent);
  color: var(--surface);
  cursor: pointer;
  font-weight: 700;
}
.refresh-button:hover { filter: brightness(1.06); }
.refresh-button:focus-visible, summary:focus-visible, button:focus-visible {
  outline: 3px solid var(--accent);
  outline-offset: 3px;
}
.dashboard { max-width: 1440px; margin: 0 auto; padding: 0 32px 36px; }
.summary-grid, .metric-grid, .model-panels, .gpu-grid, .activity-grid {
  display: grid;
  gap: 14px;
}
.metric-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.summary-grid { grid-template-columns: repeat(5, minmax(0, 1fr)); margin-bottom: 24px; }
.metric {
  min-width: 0;
  padding: 16px 17px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  box-shadow: var(--shadow);
}
.metric-label { display: block; margin-bottom: 7px; color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
.metric-value { display: block; overflow-wrap: anywhere; font-size: 23px; line-height: 1.15; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.metric-detail { display: block; margin-top: 6px; color: var(--muted); font-size: 12px; }
.section-heading, .panel-heading, .model-header, .gpu-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.section-heading { margin: 25px 0 12px; }
.section-heading .count, .panel-heading .count { color: var(--muted); font-size: 12px; }
.panel {
  min-width: 0;
  padding: 18px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--surface);
  box-shadow: var(--shadow);
}
.panel-heading { margin-bottom: 15px; }
.panel-heading .count { font-weight: 400; }
.model-card {
  margin-bottom: 16px;
  padding: 20px;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: var(--surface);
  box-shadow: var(--shadow);
}
.model-header { align-items: flex-start; margin-bottom: 17px; }
.model-identity { display: flex; align-items: center; flex-wrap: wrap; gap: 9px; min-width: 0; }
.model-identity h3 { overflow-wrap: anywhere; }
.status-dot { width: 9px; height: 9px; flex: 0 0 auto; border-radius: 50%; background: var(--good); }
.badge, .tag {
  display: inline-flex;
  align-items: center;
  min-height: 23px;
  padding: 3px 8px;
  border-radius: 6px;
  background: var(--surface-muted);
  color: var(--muted);
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
}
.badge.loaded { background: var(--accent-soft); color: var(--accent); }
.badge.busy { background: var(--accent-soft); color: var(--accent); }
.badge.warn { background: #fff2d9; color: var(--warn); }
.model-panels { grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); align-items: start; }
.model-panels .panel:last-child { grid-column: 1 / -1; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; text-align: left; }
th { color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; }
th, td { padding: 10px 8px; border-bottom: 1px solid var(--line); vertical-align: middle; }
th:first-child, td:first-child { padding-left: 0; }
th:last-child, td:last-child { padding-right: 0; }
td { font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: 0; }
.meter { min-width: 110px; }
.meter-label { display: flex; justify-content: space-between; gap: 10px; margin-bottom: 6px; color: var(--muted); font-size: 12px; }
.meter-label strong { color: var(--ink); font-weight: 600; white-space: nowrap; }
.progress { height: 7px; overflow: hidden; border-radius: 999px; background: var(--line); }
.progress > span { display: block; height: 100%; border-radius: inherit; background: var(--accent); }
.sampling-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(90px, 1fr));
  gap: 8px;
  margin-top: 14px;
  padding-top: 13px;
  border-top: 1px solid var(--line);
}
.sampling-item { padding: 8px 10px; border-radius: 8px; background: var(--surface-muted); }
.sampling-item small { display: block; color: var(--muted); font-size: 10px; }
.sampling-item strong { display: block; margin-top: 2px; font-size: 13px; font-variant-numeric: tabular-nums; }
.empty { margin: 0; padding: 18px 0; color: var(--muted); }
.unloaded { margin-top: 14px; padding: 14px 16px; border: 1px dashed var(--line); border-radius: 10px; color: var(--muted); }
.unloaded strong { color: var(--ink); font-weight: 600; }
.unloaded small { display: block; margin-top: 4px; }
.sparkline { display: block; width: 100%; height: 42px; margin-top: 14px; overflow: visible; }
.sparkline polyline { fill: none; stroke: var(--accent); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
.position-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; margin-top: 14px; }
.position { padding: 10px 12px; border-radius: 8px; background: var(--surface-muted); }
.position span { display: block; color: var(--muted); font-size: 12px; }
.position strong { display: block; margin-top: 3px; font-size: 17px; font-variant-numeric: tabular-nums; }
.gpu-grid { grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin-bottom: 16px; }
.gpu-card { padding: 15px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface-muted); }
.gpu-title { align-items: baseline; margin-bottom: 13px; }
.gpu-title span { color: var(--muted); font-size: 12px; text-align: right; }
.gpu-card .meter + .meter { margin-top: 13px; }
.gpu-facts { display: flex; flex-wrap: wrap; gap: 7px 14px; margin-top: 14px; color: var(--muted); font-size: 12px; }
.system-strip { padding-top: 4px; }
.system-strip .metric-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.system-strip .meter { margin-top: 15px; }
.activity-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); align-items: start; }
.notice-list, .event-list, .log-list { margin: 0; padding: 0; list-style: none; }
.notice-list li, .event-list li { padding: 9px 0; border-bottom: 1px solid var(--line); }
.notice-list li:last-child, .event-list li:last-child { border-bottom: 0; }
.notice.warn { color: var(--warn); }
.notice.ok { color: var(--good); }
.event-list time, .log-list time { display: inline-block; min-width: 58px; margin-right: 8px; color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
.log-list li { display: flex; gap: 8px; padding: 8px 0; border-bottom: 1px solid var(--line); overflow-wrap: anywhere; }
.log-list li:last-child { border-bottom: 0; }
.log-list .log-age { flex: 0 0 42px; color: var(--muted); font-size: 12px; }
.log-list .error { color: var(--bad); }
.log-list .warning { color: var(--warn); }
.log-list .success { color: var(--good); }
.alert { padding: 13px 15px; border-radius: 9px; background: var(--surface-muted); }
.alert.error { border: 1px solid var(--bad); color: var(--bad); }
.alert strong { display: block; margin-bottom: 3px; }
.alert span { font-size: 12px; }
.footer { max-width: 1440px; margin: 0 auto; padding: 0 32px 28px; color: var(--muted); font-size: 12px; }
.footer span { margin-right: 14px; }
@media (max-width: 1100px) {
  .summary-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .activity-grid { grid-template-columns: 1fr; }
}
@media (max-width: 900px) {
  .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
  .topbar { padding: 22px 18px 18px; flex-direction: column; gap: 16px; }
  .dashboard { padding: 0 18px 28px; }
  .header-actions { width: 100%; justify-content: space-between; padding-top: 0; }
  .summary-grid, .metric-grid, .model-panels { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .model-panels .panel:last-child { grid-column: auto; }
  .footer { padding: 0 18px 24px; }
}
@media (max-width: 480px) {
  h1 { font-size: 24px; }
  .summary-grid, .metric-grid, .model-panels { grid-template-columns: 1fr; }
  .model-card, .panel { padding: 15px; }
  .metric-value { font-size: 21px; }
}
@media (prefers-reduced-motion: no-preference) {
  .refresh-button { transition: filter .15s ease; }
}
"""

WEB_SCRIPT = r"""
(function () {
  const pollMs = __POLL_MS__;
  const regionIds = [
    "dashboard-header-details",
    "connection-status",
    "dashboard-main",
    "dashboard-footer"
  ];
  let inFlight = false;
  let timer = null;

  function replaceRegions(doc) {
    regionIds.forEach(function (id) {
      const next = doc.getElementById(id);
      const current = document.getElementById(id);
      if (next && current) {
        current.replaceWith(next);
      }
    });
  }

  function cancelScheduled() {
    if (timer !== null) {
      window.clearTimeout(timer);
      timer = null;
    }
  }

  function schedule() {
    cancelScheduled();
    timer = window.setTimeout(function () {
      timer = null;
      refresh();
    }, pollMs);
  }

  async function refresh() {
    cancelScheduled();
    if (inFlight) {
      return;
    }
    inFlight = true;
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    const abortTimer = controller ? window.setTimeout(function () {
      controller.abort();
    }, Math.max(10000, pollMs * 2)) : null;
    try {
      const response = await fetch("/dashboard/fragment", {
        cache: "no-store",
        headers: {"X-Requested-With": "XMLHttpRequest"},
        signal: controller ? controller.signal : undefined
      });
      if (!response.ok) {
        throw new Error("dashboard request failed: " + response.status);
      }
      const html = await response.text();
      const doc = new DOMParser().parseFromString(html, "text/html");
      replaceRegions(doc);
    } catch (error) {
      // Keep the last good snapshot visible and let the next poll retry.
      const status = document.getElementById("connection-status");
      if (status) {
        status.classList.add("attention");
        status.textContent = "Refresh failed";
      }
    } finally {
      if (abortTimer !== null) {
        window.clearTimeout(abortTimer);
      }
      inFlight = false;
      schedule();
    }
  }

  const form = document.querySelector(".refresh-form");
  if (form && window.fetch && window.DOMParser) {
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      refresh();
    });
  }
  schedule();
})();
"""


def _web_escape(value):
    return html.escape(str(value), quote=True)


def _web_text(value, fallback="—"):
    if value is None or value == "":
        return _web_escape(fallback)
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and _web_finite_float(value) is None):
        return _web_escape(fallback)
    return _web_escape(value)


def _web_finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _web_percent(value):
    number = _web_finite_float(value)
    return "—" if number is None else "%d%%" % round(number)


def _web_integer(value):
    number = _web_finite_float(value)
    return "—" if number is None else str(int(number))


def _web_number(value, digits=1, suffix=""):
    number = _web_finite_float(value)
    if number is None:
        return "—"
    return "%.*f%s" % (digits, number, suffix)


def _web_gib_pair(used, total):
    used_number = _web_finite_float(used)
    total_number = _web_finite_float(total)
    if used_number is None or total_number is None:
        return "—"
    return "%.1f / %.1f GiB" % (
        used_number / 1073741824, total_number / 1073741824)


def _web_metric(label, value, detail=""):
    if value is None or value == "":
        value = "—"
    detail_html = ('<span class="metric-detail">%s</span>' % _web_escape(detail)) if detail else ""
    return ('<div class="metric"><span class="metric-label">%s</span>'
            '<strong class="metric-value">%s</strong>%s</div>'
            % (_web_escape(label), _web_escape(value), detail_html))


def _web_metrics(items, class_name="metric-grid"):
    return '<div class="%s">%s</div>' % (
        _web_escape(class_name), "".join(_web_metric(*item) for item in items))


def _web_meter(label, fraction, value):
    number = _web_finite_float(fraction)
    if number is None:
        pct = 0
    else:
        number = max(0.0, min(1.0, number))
        pct = int(round(number * 100))
    return ('<div class="meter"><div class="meter-label"><span>%s</span>'
            '<strong>%s</strong></div><div class="progress" role="progressbar" '
            'aria-label="%s" aria-valuemin="0" aria-valuemax="100" aria-valuenow="%d">'
            '<span style="width: %d%%"></span></div></div>'
            % (_web_escape(label), _web_escape(value), _web_escape(label), pct, pct))


def _web_sparkline(values, label):
    vals = []
    for value in values or []:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = _web_finite_float(value)
            if number is not None:
                vals.append(number)
    if len(vals) < 2:
        return ""
    vals, lo, span = _spark_range(vals)
    points = " ".join(
        "%g,%g" % (i * 100.0 / (len(vals) - 1), 38.0 - (v - lo) / span * 34.0)
        for i, v in enumerate(vals))
    return ('<svg class="sparkline" viewBox="0 0 100 40" preserveAspectRatio="none" '
            'role="img" aria-label="%s"><polyline points="%s" /></svg>'
            % (_web_escape(label), points))


def _web_panel(title, body, subtitle=""):
    subtitle_html = ('<span class="count">%s</span>' % _web_escape(subtitle)) if subtitle else ""
    return ('<section class="panel"><div class="panel-heading"><h3>%s</h3>%s</div>%s</section>'
            % (_web_escape(title), subtitle_html, body))


def _web_empty(message):
    return '<p class="empty">%s</p>' % _web_escape(message)


def _web_model_card(dashboard, model, rates):
    mid = model.get("id") or "unknown"
    scalars = model.get("scalars") or {}
    queued = _web_integer(scalars.get("requests_deferred", 0) or 0)
    slots = model.get("slots") or []
    pm = (rates.get("per_model") or {}).get(mid) or {}
    spec = App.spec_breakdown(scalars, model.get("series") or {}, model.get("spec_draft_n_max"))
    busy = sum(1 for slot in slots if isinstance(slot, dict) and slot.get("is_processing"))
    prompt = scalars.get("prompt_tokens_total", 0) or 0
    cached = scalars.get("prompt_tokens_cached_total", 0) or 0
    prompt_finite = _web_finite_float(scalars.get("prompt_tokens_total"))
    cached_finite = _web_finite_float(scalars.get("prompt_tokens_cached_total"))
    cache_hit = None
    if prompt_finite is not None and cached_finite is not None:
        cache_denominator = _finite_float(prompt_finite + cached_finite)
        if cache_denominator:
            cache_hit = _finite_float(100.0 * cached_finite / cache_denominator)
    spec_pct = spec.get("overall_pct")
    spec_type = model.get("spec_type")
    spec_name = str(spec_type).replace("draft-", "") if spec_type is not None else "not reported"
    badges = ['<span class="badge loaded">loaded</span>']
    if model.get("vision"):
        badges.append('<span class="badge">vision</span>')
    header = ('<div class="model-header"><div class="model-identity">'
              '<span class="status-dot"></span><h3>%s</h3>%s</div>'
              '<span class="tag">%s</span></div>'
              % (_web_escape(mid), "".join(badges), _web_escape(spec_name)))
    metrics = _web_metrics([
        ("Live rate", _web_number(pm.get("live_tps"), 1, " tok/s"), "from slot decode counters"),
        ("Slots", "%d / %d busy" % (busy, len(slots)), "%s queued" % queued),
        ("Draft acceptance", _web_number(spec_pct, 1, "%"), spec_name),
        ("Cache hit", _web_number(cache_hit, 1, "%"), "%s cached tokens" % human(cached)),
    ])

    slot_rows = []
    sampling = ""
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        used = slot_context_used(slot)
        context = slot.get("n_ctx") or 1
        fraction = used / context if context else 0
        processing = bool(slot.get("is_processing"))
        phase = slot_phase(slot) if processing else "idle"
        state_class = "busy" if processing else ""
        state = phase if processing else "idle"
        slot_rows.append(
            '<tr><td><strong>%s</strong></td><td><span class="badge %s">%s</span></td>'
            '<td>%s</td><td>%s</td></tr>'
            % (_web_escape(slot.get("id")), state_class, _web_escape(state),
               _web_escape("%s / %s tokens" % (human(used), human(context))),
               _web_meter("Context fill", fraction, _web_percent(fraction * 100))))
        if processing and not sampling and isinstance(slot.get("params"), dict):
            params = slot["params"]
            sampling_items = []
            for label, key in (("Temperature", "temperature"), ("Top P", "top_p"),
                               ("Top K", "top_k"), ("Min P", "min_p"),
                               ("Repeat penalty", "repeat_penalty"), ("Max tokens", "max_tokens")):
                sampling_items.append(
                    '<span class="sampling-item"><small>%s</small><strong>%s</strong></span>'
                    % (_web_escape(label), _web_text(params.get(key))))
            sampling_items.append(
                '<span class="sampling-item"><small>Speculation</small><strong>%s</strong></span>'
                % ("on" if slot.get("speculative") else "off"))
            sampling = '<div class="sampling-grid">%s</div>' % "".join(sampling_items)
    if slot_rows:
        slots_body = ('<div class="table-wrap"><table><thead><tr><th>Slot</th><th>State</th>'
                      '<th>Context</th><th>Fill</th></tr></thead><tbody>%s</tbody></table></div>'
                      % "".join(slot_rows))
        if sampling:
            slots_body += sampling
    else:
        slots_body = _web_empty("No /slots data reported")

    if model.get("metrics_error"):
        throughput_body = '<div class="alert error"><strong>Metrics unavailable</strong><span>%s</span></div>' % _web_escape(model["metrics_error"])
    elif scalars:
        prompt_seconds = scalars.get("prompt_seconds_total") or 0
        predicted_seconds = scalars.get("tokens_predicted_seconds_total") or 0
        generated = scalars.get("tokens_predicted_total", 0) or 0
        prompt_avg = prompt / prompt_seconds if prompt_seconds else None
        generated_avg = generated / predicted_seconds if predicted_seconds else None
        history = (getattr(dashboard, "hist_pm", {}) or {}).get(mid, [])
        throughput_body = _web_metrics([
            ("Prompt average", _web_number(prompt_avg, 1, " tok/s"), "%s tokens" % human(prompt)),
            ("Generated average", _web_number(generated_avg, 1, " tok/s"), "%s tokens" % human(generated)),
            ("Longest sequence", human(scalars.get("n_tokens_max", 0)), "tokens"),
            ("Last interval rate", _web_number(pm.get("gen_tps"), 1, " tok/s"), "completion counters"),
        ]) + _web_sparkline(history, "%s throughput history" % mid)
    else:
        throughput_body = _web_empty("No metrics reported")

    if spec.get("draft"):
        accepted = spec.get("accepted")
        draft = spec.get("draft")
        steps = spec.get("steps")
        accepted_text = human(accepted) if accepted is not None else "—"
        steps_text = human(steps) if steps is not None else "—"
        per_position = "".join(
            '<div class="position"><span>Position %s</span><strong>%s</strong></div>'
            % (_web_escape(position), _web_number(pct, 1, "%"))
            for position, pct in spec.get("per_pos") or [])
        if per_position:
            per_position = '<div class="position-grid">%s</div>' % per_position
        else:
            per_position = '<p class="empty">Draft-position acceptance is not published by this engine</p>'
        cache_type = "Not published"
        if model.get("cache_k") is not None or model.get("cache_v") is not None:
            cache_type = "K %s / V %s" % (model.get("cache_k") or "?", model.get("cache_v") or "?")
        spec_body = _web_metrics([
            ("Accepted", "%s / %s" % (accepted_text, human(draft)), "draft tokens"),
            ("Draft rounds", steps_text, "accepted tokens per round: %s" % _web_number(
                accepted / steps if accepted is not None and steps else None, 2)),
            ("Draft depth", spec.get("draft_depth"), "maximum yield: %s" % (spec.get("ceiling") if spec.get("ceiling") is not None else "—")),
            ("KV cache", cache_type, "as reported by the engine"),
        ]) + per_position
    elif spec_type == "none":
        spec_body = _web_empty("No speculation active on this model")
    else:
        spec_body = _web_empty("Draft settings are not reported by this engine")

    panels = (
        _web_panel("Slots", slots_body, "%d busy · %s queued" % (busy, queued))
        + _web_panel("Throughput", throughput_body, "live and cumulative")
        + _web_panel("Speculative decoding", spec_body, spec_name))
    return ('<article class="model-card">%s%s<div class="model-panels">%s</div></article>'
            % (header, metrics, panels))


def _web_hardware(snap):
    hw = snap.get("hw") or {}
    gpus = hw.get("gpus") or []
    if not gpus and hw.get("gpu_name"):
        gpus = [hw]
    gpu_cards = []
    for index, gpu in enumerate(gpus):
        if not isinstance(gpu, dict):
            continue
        meters = []
        if gpu.get("busy") is not None:
            meters.append(_web_meter("GPU load", (gpu.get("busy") or 0) / 100.0,
                                     _web_percent(gpu["busy"])))
        if gpu.get("mem_used") is not None and gpu.get("mem_total"):
            meters.append(_web_meter("Memory", gpu["mem_used"] / gpu["mem_total"],
                                     _web_gib_pair(gpu["mem_used"], gpu["mem_total"])))
        facts = []
        if gpu.get("power") is not None:
            facts.append(_web_number(gpu["power"], 1, " W"))
        if gpu.get("temp") is not None:
            facts.append(_web_number(gpu["temp"], 0, "°C"))
        if gpu.get("sclk"):
            facts.append("%s MHz" % human(gpu["sclk"]))
        gpu_cards.append(
            '<article class="gpu-card"><div class="gpu-title"><h4>GPU %d</h4><span>%s</span></div>'
            '%s<div class="gpu-facts">%s</div></article>'
            % (index, _web_escape(gpu.get("name") or "name not reported"), "".join(meters),
               " · ".join(_web_escape(fact) for fact in facts) or "—"))
    system_metrics = []
    if hw.get("cpu_temp") is not None:
        system_metrics.append(("CPU temperature", _web_number(hw["cpu_temp"], 0, "°C"), ""))
    if hw.get("load") is not None:
        system_metrics.append(("Load average", _web_number(hw["load"], 2), "1 minute"))
    if snap.get("weights_bytes"):
        system_metrics.append(("Model weights", gib(snap["weights_bytes"]).strip(), "on disk"))
    system_body = ""
    if system_metrics:
        system_body += _web_metrics(system_metrics, "metric-grid")
    if hw.get("ram_used") is not None and hw.get("ram_total"):
        system_body += _web_meter("System RAM", hw["ram_used"] / hw["ram_total"],
                                  _web_gib_pair(hw["ram_used"], hw["ram_total"]))
    if not gpu_cards and not system_body:
        body = _web_empty("No hardware telemetry found")
    else:
        body = ""
        if gpu_cards:
            body += '<div class="gpu-grid">%s</div>' % "".join(gpu_cards)
        if system_body:
            body += '<div class="system-strip">%s</div>' % system_body
    return _web_panel("Hardware", body, "%d GPU(s)" % len(gpu_cards))


def _web_activity(dashboard, snap, rates):
    sections = []
    hints_func = getattr(dashboard, "hints", None)
    hints = hints_func(snap, rates) if callable(hints_func) else []
    if hints:
        items = "".join('<li class="notice %s">%s</li>'
                        % (_web_escape(kind), _web_escape(message)) for kind, message in hints)
        sections.append(_web_panel("Hints", '<ul class="notice-list">%s</ul>' % items))
    events = list(getattr(dashboard, "events", []) or [])[:5]
    if events:
        items = "".join('<li><time>%s</time><span class="badge">%s</span> %s</li>'
                        % (_web_escape(timestamp), _web_escape(kind), _web_escape(mid))
                        for timestamp, kind, mid in events)
        sections.append(_web_panel("Events", '<ul class="event-list">%s</ul>' % items))
    lines = snap.get("log") or []
    if lines:
        svc_start = getattr(dashboard, "svc_start", None)
        up = (time.monotonic() - svc_start) if svc_start else (snap.get("uptime") or 0)
        items = []
        for line in lines:
            text = str(line)
            age = log_age(text, up)
            age_text = fmt_age(age) if age is not None else "—"
            if re.search(r"(^|\s)E\s|error|Error|failed|FAIL|out of memory", text):
                cls = "error"
            elif re.search(r"(^|\s)W\s|warn|Warn", text):
                cls = "warning"
            elif re.search(r"listening|ready|loaded|starting", text, re.I):
                cls = "success"
            else:
                cls = ""
            items.append('<li><span class="log-age">%s</span><span class="%s">%s</span></li>'
                         % (_web_escape(age_text), cls, _web_escape(text)))
        unit = getattr(getattr(dashboard, "args", None), "unit", "server")
        sections.append(_web_panel("Server log", '<ol class="log-list">%s</ol>' % "".join(items), unit))
    if not sections:
        return ""
    return '<section class="activity-grid">%s</section>' % "".join(sections)


def render_web_dashboard(dashboard, snap, rates, partial=False):
    """Render a structured HTML view, or just the regions a browser can replace."""
    original = snap or {}
    error = original.get("error")
    last_good = getattr(dashboard, "last_good", None)
    stale = bool(error and last_good)
    snap = last_good if stale else original
    rates = rates or {}
    residents = snap.get("resident") or []
    hw = snap.get("hw") or {}
    models = snap.get("models") or []
    loaded = snap.get("loaded") or [m.get("model") or {} for m in residents]
    loaded_ids = {m.get("id") for m in loaded}
    unloaded = [m for m in models if m.get("id") not in loaded_ids]
    total_slots = sum(len(m.get("slots") or []) for m in residents)
    active_slots = sum(1 for m in residents for s in (m.get("slots") or [])
                       if isinstance(s, dict) and s.get("is_processing"))
    gpus = hw.get("gpus") or []
    gpu = gpus[0] if gpus and isinstance(gpus[0], dict) else hw
    gpu_memory = None
    if gpu.get("mem_used") is not None and gpu.get("mem_total"):
        gpu_memory = _web_gib_pair(gpu["mem_used"], gpu["mem_total"])
    summary = _web_metrics([
        ("Resident models", len(residents), "%d unloaded model%s" % (len(unloaded), "" if len(unloaded) == 1 else "s")),
        ("Active slots", active_slots, "%d total slot%s" % (total_slots, "" if total_slots == 1 else "s")),
        ("Live throughput", _web_number(rates.get("live_tps"), 1, " tok/s"), "sum of resident models"),
        ("GPU memory", gpu_memory, gpu.get("mem_label") or "VRAM"),
        ("System RAM", (_web_gib_pair(hw["ram_used"], hw["ram_total"])
                        if hw.get("ram_used") is not None and hw.get("ram_total") else None), "system memory"),
    ], "metric-grid summary-grid")

    if residents:
        model_content = "".join(_web_model_card(dashboard, model, rates) for model in residents)
    else:
        model_content = _web_empty("No resident models reported")
    if unloaded:
        names = ", ".join(str(m.get("id")) for m in unloaded)
        model_content += ('<div class="unloaded"><strong>Unloaded:</strong> %s'
                          '<small>Naming one would load it; this monitor never does that implicitly.</small></div>'
                          % _web_escape(names))
    models_section = ('<section class="models-section"><div class="section-heading">'
                      '<h2>Models</h2><span class="count">%d resident</span></div>%s</section>'
                      % (len(residents), model_content))

    engine = "Gufo" if snap.get("engine") == GUFO else "llama.cpp"
    build = snap.get("build") or "Build not reported"
    updated = time.strftime("%H:%M:%S", time.localtime(snap.get("ts") or time.time()))
    status_class = "status attention" if error else "status"
    status_text = "Attention" if error else "Connected"
    header_details = ('<div id="dashboard-header-details"><p class="eyebrow">%s</p>'
                      '<h1>Runtime overview</h1><p class="subtitle">%s · %s · uptime %s · updated %s</p></div>'
                      % (_web_escape(engine.upper()), _web_escape(build), _web_escape(engine),
                         _web_escape(dur(snap.get("uptime", 0))), _web_escape(updated)))
    status = '<span id="connection-status" class="%s">%s</span>' % (status_class, status_text)
    header = ('<header class="topbar">%s<div class="header-actions">%s'
              '<form class="refresh-form" method="get" action="/">'
              '<button class="refresh-button" type="submit">Refresh</button></form></div></header>'
              % (header_details, status))
    alert = ""
    if error:
        hint = original.get("hint") or snap.get("hint") or ""
        alert = ('<div class="alert error" role="alert"><strong>%s</strong><span>%s%s</span></div>'
                 % (_web_escape(error), _web_escape(hint),
                    " · Showing last good snapshot" if stale else ""))
    main = ('<main id="dashboard-main" class="dashboard">' + alert + summary + models_section
            + _web_hardware(snap) + _web_activity(dashboard, snap, rates) + '</main>')
    footer = ('<footer id="dashboard-footer" class="footer"><span>Background refresh · no full-page reload</span>'
              '<span>llamacpp-top %s</span><span>%s</span></footer>'
              % (_web_escape(__version__), _web_escape(updated)))
    if partial:
        return header_details + status + main + footer
    try:
        poll_ms = max(100, int(float(getattr(dashboard.args, "interval", 2)) * 1000))
    except (AttributeError, TypeError, ValueError, OverflowError):
        poll_ms = 2000
    script = WEB_SCRIPT.replace("__POLL_MS__", str(poll_ms))
    content = header + main
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Runtime overview · llamacpp-top</title><style>%s</style></head>'
            '<body>%s%s<script>%s</script></body></html>'
            % (WEB_CSS, content, footer, script))


def create_web_app(dashboard):
    """Build a Flask application around the existing dashboard snapshot.

    Full-page and fragment requests share the same locked collection path. Flask
    remains a lazy import for terminal and one-shot use.
    """
    from flask import Flask

    web = Flask(__name__)
    dashboard_lock = threading.Lock()

    def render_snapshot(partial=False):
        # App owns mutable polling history, so serialize the complete critical section.
        with dashboard_lock:
            snap = dashboard.poll()
            rates = dashboard.rates(snap)
            dashboard.push_history(snap, rates)
            return render_web_dashboard(dashboard, snap, rates, partial=partial)

    @web.route("/")
    def index():
        # no-store also makes the manual form refresh deterministic.
        return render_snapshot(), 200, {"Cache-Control": "no-store"}

    @web.route("/dashboard/fragment")
    def dashboard_fragment():
        return render_snapshot(partial=True), 200, {"Cache-Control": "no-store"}

    return web


def serve_web(dashboard, host, port):
    """Run the dashboard through Waitress, not Python's development HTTP server."""
    port = _validate_port(port, "serve port")
    try:
        from waitress import serve
        web = create_web_app(dashboard)
    except ImportError as e:
        raise ServerError(
            "web mode requires Flask and Waitress; install llamacpp-top[serve]") from e

    print("Serving llamacpp-top on http://%s:%d (Ctrl+C to stop)" % (host, port),
          file=sys.stderr)
    try:
        serve(web, host=host, port=port)
    except KeyboardInterrupt:
        pass
    except OSError as e:
        raise ServerError("cannot listen on %s:%d: %s" % (host, port, e)) from e
    except (TypeError, ValueError) as e:
        raise ServerError("cannot listen on %s:%d: %s" % (host, port, e)) from e
    return 0


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

class _PortAction(argparse.Action):
    """Remember whether --port was explicitly supplied, including --port=NNN."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.port_explicit = True


def build_parser():
    p = argparse.ArgumentParser(
        prog="llamacpp-top",
        description="A top-style TUI for llama.cpp servers (single-model and router mode) "
                    "and for the Gufo engine.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  llamacpp-top                              live dashboard (API 127.0.0.1:8080)
  llamacpp-top --host 10.0.0.5 -i 1         another host, 1 s refresh
  llamacpp-top --host https://gufo.example --serve
                                            web dashboard for a remote Gufo URL
  llamacpp-top --serve --serve-port 9090    web dashboard on localhost:9090
  llamacpp-top --once --json                machine-readable snapshot
  llamacpp-top --raw                        raw Prometheus metrics

notes:
  * router mode (llama-server --models-preset ...) needs ?model=<id> on /metrics and
    /slots; this tool always supplies it, which is why most monitors show 400s here.
  * the server must be started with --metrics.
  * gufo is detected automatically and never needs ?model=: one model serves the whole
    process, its extra /v1/models ids are --served-model-name aliases of that same
    model, and it publishes llama.cpp's own metric names. Its speculative settings are
    on no HTTP route, so pass --unit gufo to read them from its load log; it publishes
    no acceptance PER DRAFT POSITION at all, and the panel says so.
  * GPU power is read from the driver's averaged sensor, which lags ~10-30 s after a
    load stops; a one-shot reading taken immediately after work will read high.
""")
    p.set_defaults(port_explicit="LLAMACPP_TOP_PORT" in os.environ)
    p.add_argument("--host", default=os.environ.get("LLAMACPP_TOP_HOST", "127.0.0.1"),
                   help="API server host or http(s) URL (default 127.0.0.1)")
    p.add_argument("--port", action=_PortAction, type=int,
                   default=os.environ.get("LLAMACPP_TOP_PORT", "8080"),
                   help="API server port (default 8080; explicit with a URL host fills "
                        "a missing URL port)")
    p.add_argument("--serve", action="store_true",
                   help="serve the dashboard over HTTP instead of using the terminal")
    p.add_argument("--serve-host", default=os.environ.get("LLAMACPP_TOP_SERVE_HOST", "127.0.0.1"),
                   help="web interface bind address (default 127.0.0.1)")
    p.add_argument("--serve-port", type=int,
                   default=os.environ.get("LLAMACPP_TOP_SERVE_PORT", "8081"),
                   help="web interface port (default 8081)")
    p.add_argument("--key", default=os.environ.get("LLAMACPP_TOP_KEY"),
                   help="API key (default: none; env LLAMACPP_TOP_KEY)")
    p.add_argument("--key-file", default=os.environ.get("LLAMACPP_TOP_KEY_FILE"),
                   help="file containing the API key (first whitespace-separated token)")
    p.add_argument("--model", default=os.environ.get("LLAMACPP_TOP_MODEL"),
                   help="watch only this model id; it must ALREADY be resident, because naming "
                        "an idle model would load it (default: show every resident model)")
    p.add_argument("--engine", choices=("auto",) + ENGINES,
                   default=os.environ.get("LLAMACPP_TOP_ENGINE", "auto"),
                   help="server engine (default: auto -- detected from the metrics and "
                        "/props, so this is only needed to force it)")
    p.add_argument("-i", "--interval", type=float, default=2.0, help="refresh seconds (default 2)")
    p.add_argument("-n", "--history", type=int, default=60, help="sparkline history points (default 60)")
    p.add_argument("-W", "--width", type=int, default=None, help="force output width")
    p.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout seconds (default 5)")
    p.add_argument("--once", action="store_true", help="print one snapshot and exit")
    p.add_argument("--json", action="store_true", help="with --once, emit JSON")
    p.add_argument("--raw", action="store_true", help="dump raw Prometheus metrics and exit")
    p.add_argument("--force", action="store_true", help="stream even when stdout is not a TTY")
    p.add_argument("--no-mouse", dest="mouse", action="store_false", default=True,
                   help="disable mouse-wheel scrolling (frees click-drag for text selection)")
    p.add_argument("--frames", type=int, default=0,
                   help="render N frames then exit (for tests/screenshots; 0 = run until Ctrl+C)")
    p.add_argument("--unit", default=os.environ.get("LLAMACPP_TOP_UNIT", "llama-server"),
                   help="systemd unit to tail for the log panel (default llama-server)")
    p.add_argument("--log-lines", type=int, default=6, help="log lines to show (default 6)")
    p.add_argument("--no-log", action="store_true", help="hide the log panel")
    p.add_argument("--no-color", dest="color", action="store_false", default=None,
                   help="disable colour")
    p.add_argument("--color", dest="color", action="store_true", help="force colour")
    p.add_argument("--version", action="version", version="llamacpp-top " + __version__)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.serve and (args.once or args.raw or args.json or args.frames != 0):
        parser.error("--serve cannot be combined with --once, --raw, --json, or nonzero --frames")
    if args.color is None:
        args.color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    try:
        app = App(args)
        if args.serve:
            return serve_web(app, args.serve_host, args.serve_port)
        return app.run()
    except ServerError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
