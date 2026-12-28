#!/usr/bin/env python3
"""Tests for the optional Flask web interface."""

import importlib.util
import contextlib
import io
import json
import pathlib
import shutil
import subprocess
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = ROOT / "llamacpp_top.py"


def load():
    spec = importlib.util.spec_from_file_location("llamacpp_top_web_test", MODULE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lt = load()
FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None


def real_app_with_metrics(metrics, slots=None, model_args=None, extra=None):
    """Build a real App whose server supplies one model and the given metrics."""
    args = ["--no-log", "--port", "9999"] + list(extra or [])
    app = lt.App(lt.build_parser().parse_args(args))
    status = {"value": "loaded"}
    if model_args is not None:
        status["args"] = model_args

    class FakeServer:
        def models(self):
            return [{"id": "model-a", "status": status}]

        def metrics(self, model=None):
            return metrics

        def slots(self, model=None):
            return [] if slots is None else slots

    app.srv = FakeServer()
    return app


class FakeDashboard:
    args = SimpleNamespace(interval=2)

    def poll(self):
        return {"error": None}

    def rates(self, snap):
        return {"live_tps": 12.5}

    def push_history(self, snap, rates):
        pass

    def render(self, snap, rates):
        return "Models (1 resident)\n<model> & status"


class RichDashboard(FakeDashboard):
    args = SimpleNamespace(interval=2, width=None, unit="llama-server", log_lines=6, no_log=False)
    events = [("12:00:00", "loaded", "model-a")]

    def poll(self):
        return {
            "ts": 1700000000, "error": None, "engine": "llamacpp", "build": "b1234",
            "uptime": 3670, "weights_bytes": 8 * 1024 ** 3,
            "active": {"id": "model-a"},
            "loaded": [{"id": "model-a", "status": {"value": "loaded"}}],
            "models": [
                {"id": "model-a", "status": {"value": "loaded"}},
                {"id": "<model> & status", "status": {"value": "unloaded"}},
            ],
            "resident": [{
                "id": "model-a",
                "model": {"id": "model-a", "status": {"value": "loaded"}},
                "scalars": {
                    "prompt_tokens_total": 1000, "prompt_tokens_cached_total": 500,
                    "tokens_predicted_total": 2000, "prompt_seconds_total": 10,
                    "tokens_predicted_seconds_total": 20, "n_tokens_max": 2000,
                    "requests_processing": 1, "requests_deferred": 0,
                    "spec_decode_num_draft_tokens_total": 100,
                    "spec_decode_num_accepted_tokens_total": 80,
                    "spec_decode_num_drafts_total": 40,
                },
                "series": {
                    ("spec_decode_num_accepted_tokens_per_pos_total",
                     frozenset({("position", "0")})): 20,
                    ("spec_decode_num_accepted_tokens_per_pos_total",
                     frozenset({("position", "1")})): 10,
                },
                "slots": [{
                    "id": 0, "is_processing": True, "n_prompt_tokens": 500, "n_ctx": 1000,
                    "next_token": [{"n_decoded": 10}],
                    "params": {"temperature": 0.7, "top_p": 0.9, "top_k": 40},
                    "speculative": True,
                }],
                "slot_decoded": {(0, None): 10}, "metrics_error": None,
                "cache_k": "q8_0", "cache_v": "f16", "spec_type": "draft",
                "vision": True, "build": "b1234", "engine": "llamacpp",
                "spec_draft_n_max": 2,
            }],
            "hw": {
                "gpus": [{"name": "Test GPU", "busy": 75, "mem_used": 4 * 1024 ** 3,
                          "mem_total": 8 * 1024 ** 3, "power": 250.5, "temp": 65,
                          "sclk": 1500}],
                "cpu_temp": 55, "load": 0.5,
                "ram_used": 16 * 1024 ** 3, "ram_total": 64 * 1024 ** 3,
                "mem_used": 4 * 1024 ** 3, "mem_total": 8 * 1024 ** 3,
            },
            "log": ["starting", "ready"],
        }

    def rates(self, snap):
        return {
            "live_tps": 12.5, "gen_tps": 10.0,
            "per_model": {"model-a": {"live_tps": 12.5, "gen_tps": 10.0, "pp_tps": 100.0}},
        }

    def hints(self, snap, rates):
        return [("warn", "context is nearly full")]


@unittest.skipUnless(FLASK_AVAILABLE, "Flask is an optional web-mode dependency")
class TestWebInterface(unittest.TestCase):
    def test_route_displays_structured_dashboard_and_escapes_html(self):
        web = lt.create_web_app(RichDashboard())
        response = web.test_client().get("/")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("Runtime overview", page)
        self.assertIn("model-a", page)
        self.assertIn("&lt;model&gt; &amp; status", page)
        self.assertNotIn("<model>", page)
        self.assertNotIn("<pre>", page)
        self.assertIn("<main", page)
        self.assertIn('class="model-card"', page)
        self.assertIn("Max tokens", page)
        self.assertNotIn("max None", page)
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_fragment_route_returns_only_dynamic_dashboard_regions(self):
        web = lt.create_web_app(RichDashboard())
        response = web.test_client().get("/dashboard/fragment")
        self.assertEqual(response.status_code, 200)
        fragment = response.get_data(as_text=True)
        self.assertIn('id="dashboard-main"', fragment)
        self.assertIn('id="connection-status"', fragment)
        self.assertNotIn("<html", fragment)
        self.assertNotIn("<script", fragment)
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_concurrent_requests_do_not_poll_the_dashboard_at_the_same_time(self):
        class ConcurrentDashboard(FakeDashboard):
            def __init__(self):
                self.active = 0
                self.max_active = 0
                self.lock = threading.Lock()

            def poll(self):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                time.sleep(0.05)
                with self.lock:
                    self.active -= 1
                return super().poll()

        dashboard = ConcurrentDashboard()
        web = lt.create_web_app(dashboard)
        barrier = threading.Barrier(2)

        def request():
            client = web.test_client()
            barrier.wait()
            self.assertEqual(client.get("/").status_code, 200)

        threads = [threading.Thread(target=request) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(dashboard.max_active, 1)

    def test_web_page_does_not_need_a_terminal_frame(self):
        dashboard = FakeDashboard()
        web = lt.create_web_app(dashboard)
        page = web.test_client().get("/").get_data(as_text=True)
        self.assertNotIn("<pre>", page)
        self.assertIn('name="viewport"', page)

    def test_page_refreshes_in_place_without_full_page_reload(self):
        web = lt.create_web_app(RichDashboard())
        page = web.test_client().get("/").get_data(as_text=True)
        self.assertNotIn('http-equiv="refresh"', page)
        self.assertNotIn("setInterval", page)
        self.assertIn("fetch(", page)
        self.assertIn("setTimeout", page)
        self.assertIn("/dashboard/fragment", page)
        self.assertIn("replaceWith", page)
        self.assertIn("Refresh", page)
        self.assertIn('type="submit"', page)


class TestServerValidation(unittest.TestCase):
    def test_url_userinfo_is_rejected_without_leaking_the_password(self):
        with self.assertRaises(lt.ServerError) as cm:
            lt.Server("https://user:secret@example")
        self.assertNotIn("secret", str(cm.exception))

    def test_url_parse_errors_do_not_leak_credentials(self):
        host = "https://user:secret@example／com"
        with self.assertRaises(lt.ServerError) as cm:
            lt.Server(host)
        self.assertNotIn("secret", str(cm.exception))

    def test_non_text_host_is_rejected_without_leaking_credentials(self):
        with self.assertRaises(lt.ServerError) as cm:
            lt.Server(b"https://user:secret@example")
        self.assertNotIn("secret", str(cm.exception))

    def test_at_sign_in_url_path_and_query_is_allowed(self):
        for host, expected_base in (
            ("https://example.com/path@segment", "https://example.com/path@segment"),
            ("https://example.com/path?next=@home", "https://example.com/path"),
        ):
            with self.subTest(host=host):
                server = lt.Server(host)
                self.assertEqual(server.base, expected_base)

    def test_legacy_userinfo_is_rejected_without_leaking_the_password(self):
        for host in ("user:secret@example", "user:secret@example:8080"):
            with self.subTest(host=host):
                with self.assertRaises(lt.ServerError) as cm:
                    lt.Server(host)
                self.assertNotIn("secret", str(cm.exception))

    def test_http_urls_without_hosts_are_clean_server_and_cli_errors(self):
        cases = (
            ("http://", "host"),
            ("http:///path", "host"),
            ("http://:8080", "host"),
            ("https://user:secret@", "userinfo"),
        )
        for host, message_text in cases:
            with self.subTest(interface="Server", host=host):
                with self.assertRaises(lt.ServerError) as cm:
                    lt.Server(host)
                self.assertIn(message_text, str(cm.exception).lower())
                self.assertNotIn("secret", str(cm.exception))
            with self.subTest(interface="CLI", host=host):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    result = lt.main(["--host", host, "--once"])
                self.assertEqual(result, 1)
                self.assertIn(message_text, stderr.getvalue().lower())
                self.assertNotIn("secret", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())

    def test_malformed_url_ports_are_server_errors(self):
        for host in ("https://example:bad", "https://example:70000", "https://example:"):
            with self.subTest(host=host):
                with self.assertRaises(lt.ServerError) as cm:
                    lt.Server(host)
                self.assertIn("port", str(cm.exception).lower())

    def test_api_port_range_is_validated(self):
        for port in (0, -1, 65536):
            with self.subTest(port=port), self.assertRaises(lt.ServerError):
                lt.Server("127.0.0.1", port)

    def test_main_reports_a_malformed_url_without_a_traceback(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = lt.main(["--host", "https://example:bad", "--once"])
        self.assertEqual(result, 1)
        self.assertIn("error:", stderr.getvalue())
        self.assertIn("port", stderr.getvalue().lower())
        self.assertNotIn("Traceback", stderr.getvalue())


class TestNonFiniteMetrics(unittest.TestCase):
    def test_cache_ratio_is_unknown_when_a_required_counter_is_non_finite(self):
        app = real_app_with_metrics(
            "llamacpp:prompt_tokens_total NaN\n"
            "llamacpp:prompt_tokens_cached_total 500\n"
            "llamacpp:prompt_seconds_total 10\n"
            "llamacpp:tokens_predicted_total 2000\n"
            "llamacpp:tokens_predicted_seconds_total 20\n")
        snap = app.poll()
        rates = app.rates(snap)
        terminal = app.render(snap, rates)
        cache_line = next(line for line in terminal.splitlines()
                          if "cache" in line.lower() and "prompt tokens" in line)
        self.assertIn("—", cache_line)
        self.assertNotIn("100.0%", cache_line)
        web = lt.render_web_dashboard(app, snap, rates)
        self.assertIn('<span class="metric-label">Cache hit</span>'
                      '<strong class="metric-value">—</strong>', web)

    def test_speculation_ratio_is_unknown_when_accepted_counter_is_missing(self):
        app = real_app_with_metrics(
            "llamacpp:prompt_tokens_total 1000\n"
            "llamacpp:prompt_tokens_cached_total 500\n"
            "llamacpp:prompt_seconds_total 10\n"
            "llamacpp:tokens_predicted_total 2000\n"
            "llamacpp:tokens_predicted_seconds_total 20\n"
            "llamacpp:spec_decode_num_draft_tokens_total 40\n"
            "llamacpp:spec_decode_num_drafts_total 10\n",
            model_args=["--spec-type", "draft"])
        snap = app.poll()
        rates = app.rates(snap)
        model = snap["resident"][0]
        spec = app.spec_breakdown(model["scalars"], model["series"], model["spec_draft_n_max"])
        self.assertIsNone(spec["overall_pct"])
        terminal = app.render(snap, rates)
        accepted_line = next(line for line in terminal.splitlines() if "accepted" in line)
        self.assertIn("—", accepted_line)
        self.assertNotIn("0.0%", accepted_line)
        web = lt.render_web_dashboard(app, snap, rates)
        self.assertIn('<span class="metric-label">Draft acceptance</span>'
                      '<strong class="metric-value">—</strong>', web)

    def test_finite_counter_overflow_makes_derived_ratios_unknown(self):
        metrics = (
            "llamacpp:prompt_tokens_total 1.7976931348623157e308\n"
            "llamacpp:prompt_tokens_cached_total 1e306\n"
            "llamacpp:prompt_seconds_total 1\n"
            "llamacpp:tokens_predicted_total 1\n"
            "llamacpp:tokens_predicted_seconds_total 1\n"
            "llamacpp:spec_decode_num_draft_tokens_total 1e308\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 1e308\n"
            "llamacpp:spec_decode_num_drafts_total 1e308\n"
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 1e308\n'
        )
        app = real_app_with_metrics(metrics, model_args=["--spec-type", "draft"])
        snap = app.poll()
        rates = app.rates(snap)
        model = snap["resident"][0]
        spec = app.spec_breakdown(model["scalars"], model["series"], model["spec_draft_n_max"])
        self.assertIsNone(spec["overall_pct"])
        self.assertTrue(all(value is None for _, value in spec["per_pos"]))
        terminal = app.render(snap, rates)
        self.assertNotIn("nan%", terminal.lower())
        self.assertNotIn("inf%", terminal.lower())
        web = lt.render_web_dashboard(app, snap, rates)
        self.assertIn('<span class="metric-label">Cache hit</span>'
                      '<strong class="metric-value">—</strong>', web)

    def test_interval_acceptance_is_unknown_when_a_counter_is_missing(self):
        metric_values = iter((
            "llamacpp:tokens_predicted_total 100\n"
            "llamacpp:tokens_predicted_seconds_total 10\n"
            "llamacpp:prompt_tokens_total 100\n"
            "llamacpp:prompt_seconds_total 10\n"
            "llamacpp:spec_decode_num_draft_tokens_total 40\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 0\n"
            "llamacpp:spec_decode_num_drafts_total 10\n",
            "llamacpp:tokens_predicted_total 200\n"
            "llamacpp:tokens_predicted_seconds_total 20\n"
            "llamacpp:prompt_tokens_total 200\n"
            "llamacpp:prompt_seconds_total 20\n"
            "llamacpp:spec_decode_num_draft_tokens_total 80\n"
            "llamacpp:spec_decode_num_accepted_tokens_total NaN\n"
            "llamacpp:spec_decode_num_drafts_total 20\n",
        ))
        app = real_app_with_metrics("", model_args=["--spec-type", "draft"])
        app.srv.metrics = lambda model=None: next(metric_values)
        first = app.poll()
        first["ts"] = 1000.0
        app.rates(first)
        second = app.poll()
        second["ts"] = 1001.0
        rates = app.rates(second)
        self.assertIsNone(rates["interval_accept_pct"])
        self.assertIsNone(rates["per_model"]["model-a"]["interval_accept_pct"])
        self.assertIsNone(rates["per_model"]["model-a"]["interval_accept"])

    def test_infinite_slot_top_k_is_unknown_in_terminal_and_web(self):
        slots = [{
            "id": 0, "is_processing": True, "n_prompt_tokens": 100, "n_ctx": 1000,
            "next_token": [{"n_decoded": 10}],
            "params": {
                "temperature": 0.7, "top_p": 0.9, "top_k": json.loads("1e999"),
                "min_p": 0.1, "repeat_penalty": 1.1, "max_tokens": 100,
            },
            "speculative": True,
        }]
        app = real_app_with_metrics(
            "llamacpp:prompt_tokens_total 1000\n"
            "llamacpp:prompt_tokens_cached_total 500\n"
            "llamacpp:prompt_seconds_total 10\n"
            "llamacpp:tokens_predicted_total 2000\n"
            "llamacpp:tokens_predicted_seconds_total 20\n",
            slots=slots)
        snap = app.poll()
        rates = app.rates(snap)
        try:
            terminal = app.render(snap, rates)
        except OverflowError as e:
            self.fail("infinite top_k crashed terminal rendering: %s" % e)
        self.assertIn("top_k —", terminal)
        self.assertNotIn("top_k inf", terminal)
        web = lt.render_web_dashboard(app, snap, rates)
        self.assertIn("<small>Top K</small><strong>—</strong>", web)
        self.assertNotIn("<small>Top K</small><strong>inf</strong>", web)

    def test_overflowing_rate_divisions_are_unknown(self):
        metrics = (
            "llamacpp:prompt_tokens_total 1e308\n"
            "llamacpp:prompt_tokens_cached_total 1\n"
            "llamacpp:prompt_seconds_total 1e-308\n"
            "llamacpp:tokens_predicted_total 1e308\n"
            "llamacpp:tokens_predicted_seconds_total 1e-308\n"
            "llamacpp:spec_decode_num_draft_tokens_total 1e-308\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 1e308\n"
            "llamacpp:spec_decode_num_drafts_total 1e-308\n"
        )
        app = real_app_with_metrics(metrics, model_args=["--spec-type", "draft"])
        snap = app.poll()
        rates = app.rates(snap)
        terminal = app.render(snap, rates)
        self.assertNotIn("inf tok/s", terminal.lower())
        self.assertNotIn("inf accepted tokens per draft round", terminal.lower())

    def test_extreme_finite_sparklines_do_not_produce_non_finite_output(self):
        values = [1e308, -1e308]
        self.assertTrue(lt.spark(values))
        web = lt._web_sparkline(values, "extreme")
        self.assertNotIn("nan", web.lower())
        self.assertNotIn("inf", web.lower())

    def test_prometheus_skips_nan_and_infinity(self):
        scalars, series = lt.parse_prometheus(
            "llamacpp:nan_metric NaN\n"
            "llamacpp:positive_inf +Inf\n"
            "llamacpp:negative_inf -Inf\n"
            'llamacpp:labelled{position="0"} NaN\n'
            "llamacpp:finite_metric 1.5\n")
        self.assertEqual(scalars, {"finite_metric": 1.5})
        self.assertEqual(series, {})

    def test_web_numeric_helpers_use_missing_for_non_finite_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(lt._web_number(value), "—")
                self.assertEqual(lt._web_gib_pair(value, 1), "—")
                self.assertIn('aria-valuenow="0"', lt._web_meter("x", value, "—"))
                self.assertEqual(lt._web_sparkline([value, value], "x"), "")

    @unittest.skipUnless(FLASK_AVAILABLE, "Flask is an optional web-mode dependency")
    def test_full_and_fragment_routes_tolerate_non_finite_metrics(self):
        class NonFiniteDashboard(RichDashboard):
            def hints(self, snap, rates):
                return lt.App.hints(snap, rates)

            def poll(self):
                snap = super().poll()
                resident = snap["resident"][0]
                resident["scalars"]["requests_deferred"] = float("nan")
                resident["slots"][0]["n_prompt_tokens"] = float("inf")
                snap["hw"]["gpus"][0]["busy"] = float("-inf")
                return snap

            def rates(self, snap):
                rates = super().rates(snap)
                rates["live_tps"] = float("nan")
                rates["per_model"]["model-a"]["live_tps"] = float("inf")
                return rates

        web = lt.create_web_app(NonFiniteDashboard())
        for path in ("/", "/dashboard/fragment"):
            with self.subTest(path=path):
                response = web.test_client().get(path)
                self.assertEqual(response.status_code, 200)


class TestOneShotJSON(unittest.TestCase):
    def test_once_json_recursively_removes_non_finite_numbers(self):
        slots = [{
            "id": 0, "is_processing": True, "n_prompt_tokens": 100, "n_ctx": 1000,
            "next_token": [{"n_decoded": 10}],
            "params": {"top_k": float("inf"), "finite": 1.25},
            "nested": {"values": [float("nan"), 2.5]},
        }]
        app = real_app_with_metrics(
            "llamacpp:prompt_tokens_total 1000\n"
            "llamacpp:prompt_tokens_cached_total 500\n"
            "llamacpp:prompt_seconds_total 10\n"
            "llamacpp:tokens_predicted_total 2000\n"
            "llamacpp:tokens_predicted_seconds_total 20\n",
            slots=slots, extra=["--once", "--json"])

        class FakeHardware:
            def sample(self):
                return {
                    "gpus": [{
                        "name": "gpu", "busy": float("inf"), "power": float("nan"),
                        "mem_used": 1024, "mem_total": 2048,
                        "nested": {"temp": float("-inf")},
                    }],
                    "load": 0.25,
                }

        app.hw = FakeHardware()
        real_rates = app.rates

        def rates_with_nonfinite(snap):
            rates = real_rates(snap)
            rates["nested"] = {"infinite": float("inf"), "finite": 7}
            return rates

        app.rates = rates_with_nonfinite
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):
                result = app.run()
        except TypeError as e:
            self.fail("one-shot JSON could not serialize the real snapshot: %s" % e)
        self.assertEqual(result, 0)

        def reject_constant(constant):
            raise ValueError("non-finite JSON constant: " + constant)

        try:
            decoded = json.loads(stdout.getvalue(), parse_constant=reject_constant)
        except ValueError as e:
            self.fail("one-shot JSON was not strict JSON: %s" % e)
        slot = decoded["resident"][0]["slots"][0]
        self.assertIsNone(slot["params"]["top_k"])
        self.assertEqual(slot["params"]["finite"], 1.25)
        self.assertEqual(slot["nested"]["values"], [None, 2.5])
        gpu = decoded["hw"]["gpus"][0]
        self.assertIsNone(gpu["busy"])
        self.assertIsNone(gpu["power"])
        self.assertIsNone(gpu["nested"]["temp"])
        self.assertEqual(gpu["mem_used"], 1024)
        self.assertEqual(decoded["hw"]["load"], 0.25)
        self.assertEqual(decoded["rates"]["nested"], {"infinite": None, "finite": 7})


@unittest.skipUnless(shutil.which("node"), "Node.js is needed to execute the browser script")
class TestWebRefreshScript(unittest.TestCase):
    def test_manual_refresh_replaces_the_pending_timer_without_overlap(self):
        harness = r"""
const assert = require("assert");
const timers = new Map();
let nextTimer = 1;
let submit;
let requests = 0;
const pending = [];
const form = {addEventListener: (name, fn) => {
  if (name === "submit") submit = fn;
}};
global.window = {
  setTimeout(fn, ms) {
    const id = nextTimer++;
    timers.set(id, {fn, ms});
    return id;
  },
  clearTimeout(id) { timers.delete(id); },
  fetch: null,
  DOMParser: function () {}
};
global.document = {
  querySelector(selector) { return selector === ".refresh-form" ? form : null; },
  getElementById(id) { return null; }
};
global.DOMParser = function () {};
global.DOMParser.prototype.parseFromString = function () {
  return {getElementById() { return null; }};
};
global.AbortController = class {
  constructor() {
    this.signal = {
      aborted: false,
      listeners: [],
      addEventListener: (name, fn) => this.signal.listeners.push(fn)
    };
  }
  abort() {
    this.signal.aborted = true;
    this.signal.listeners.forEach(fn => fn());
  }
};
global.fetch = function (url, options) {
  requests += 1;
  return new Promise((resolve, reject) => {
    pending.push({resolve, reject});
    if (options && options.signal) {
      options.signal.addEventListener("abort", () => reject(new Error("aborted")));
    }
  });
};
window.fetch = global.fetch;
eval(__WEB_SCRIPT__);
function settle() { return new Promise(resolve => setImmediate(resolve)); }
function respond() {
  assert(pending.length);
  pending.shift().resolve({ok: true, text: () => Promise.resolve("")});
}
(async () => {
  assert.strictEqual(timers.size, 1);
  submit({preventDefault() {}});
  assert.strictEqual(requests, 1);
  respond();
  await settle();
  assert.strictEqual(timers.size, 1,
    "manual refresh must replace the pending poll timer");
  const [id, timer] = timers.entries().next().value;
  timers.delete(id);
  timer.fn();
  assert.strictEqual(requests, 2);
  submit({preventDefault() {}});
  assert.strictEqual(requests, 2, "an in-flight request must not overlap");
  respond();
  await settle();
  assert.strictEqual(timers.size, 1);

  const [pollId, pollTimer] = timers.entries().next().value;
  timers.delete(pollId);
  pollTimer.fn();
  assert.strictEqual(requests, 3);
  assert(timers.size > 0, "a hung request must have a timeout");
  for (const [timeoutId, timeout] of [...timers.entries()]) {
    timers.delete(timeoutId);
    timeout.fn();
  }
  await settle();
  assert.strictEqual(timers.size, 1);
})().catch(error => {
  console.error(error.stack);
  process.exitCode = 1;
});
"""
        script = lt.WEB_SCRIPT.replace("__POLL_MS__", "2000")
        result = subprocess.run(
            ["node", "-e", harness.replace("__WEB_SCRIPT__", json.dumps(script))],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)


class TestServeDispatch(unittest.TestCase):
    def test_serve_dispatches_to_the_web_listener_instead_of_the_terminal(self):
        with mock.patch.object(lt.App, "run", return_value=0), mock.patch.object(
                lt, "serve_web", create=True, return_value=0) as serve:
            result = lt.main([
                "--serve", "--host", "https://gufo.tail5cbee6.ts.net",
                "--serve-host", "0.0.0.0", "--serve-port", "9090",
            ])
        self.assertEqual(result, 0)
        serve.assert_called_once()
        self.assertEqual(serve.call_args.args[1:], ("0.0.0.0", 9090))

    def test_serve_rejects_one_shot_options(self):
        for extra in (["--once"], ["--raw"], ["--json"], ["--frames", "1"]):
            with self.subTest(extra=extra), mock.patch.object(lt, "App") as app, mock.patch.object(
                    lt, "serve_web", return_value=0) as serve:
                with self.assertRaises(SystemExit) as cm:
                    lt.main(["--serve"] + extra)
                self.assertEqual(cm.exception.code, 2)
                app.assert_not_called()
                serve.assert_not_called()

    def test_invalid_serve_port_is_a_clean_cli_error(self):
        stderr = io.StringIO()
        with mock.patch.object(lt, "App"):
            with contextlib.redirect_stderr(stderr):
                result = lt.main(["--serve", "--serve-port", "70000"])
        self.assertEqual(result, 1)
        self.assertIn("error:", stderr.getvalue())
        self.assertIn("port", stderr.getvalue().lower())
        self.assertNotIn("Traceback", stderr.getvalue())


@unittest.skipUnless(FLASK_AVAILABLE and importlib.util.find_spec("waitress"),
                     "Flask and Waitress are optional web-mode dependencies")
class TestWebServer(unittest.TestCase):
    def test_waitress_receives_the_requested_listener(self):
        fake_web = object()
        with mock.patch.object(lt, "create_web_app", return_value=fake_web), mock.patch(
                "waitress.serve") as serve:
            result = lt.serve_web(FakeDashboard(), "127.0.0.1", 9091)
        self.assertEqual(result, 0)
        serve.assert_called_once()
        self.assertIs(serve.call_args.args[0], fake_web)
        self.assertEqual(serve.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(serve.call_args.kwargs["port"], 9091)

    def test_listener_oserror_is_reported_as_a_server_error(self):
        with mock.patch.object(lt, "create_web_app", return_value=object()), mock.patch(
                "waitress.serve", side_effect=OSError("address already in use")):
            with self.assertRaises(lt.ServerError) as cm:
                lt.serve_web(FakeDashboard(), "127.0.0.1", 8080)
        self.assertIn("address already in use", str(cm.exception))

    def test_invalid_listener_ports_are_server_errors(self):
        for port in (0, -1, 65536, "bad"):
            with self.subTest(port=port), mock.patch.object(
                    lt, "create_web_app", return_value=object()), mock.patch("waitress.serve"):
                with self.assertRaises(lt.ServerError) as cm:
                    lt.serve_web(FakeDashboard(), "127.0.0.1", port)
                self.assertIn("port", str(cm.exception).lower())


if __name__ == "__main__":
    unittest.main()
