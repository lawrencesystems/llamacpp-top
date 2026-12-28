#!/usr/bin/env python3
"""Tests for llamacpp-top.

Standard library only, and none of them need a running llama-server: the pure helpers
carry the logic worth protecting, because the derived rates and the log-age maths both
fail *silently* when they are wrong. The CLI tests drive the real program against a dead
port, which is enough to check that failure paths stay actionable.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = ROOT / "llamacpp_top.py"


def load():
    spec = importlib.util.spec_from_file_location("llamacpp_top", MODULE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lt = load()


def make_app(*extra):
    return lt.App(lt.build_parser().parse_args(["--port", "9999"] + list(extra)))


class TestFormatting(unittest.TestCase):
    def test_human_groups_thousands(self):
        self.assertEqual(lt.human(183517), "183,517")
        self.assertEqual(lt.human(0), "0")

    def test_human_never_raises(self):
        self.assertEqual(lt.human(None), "None")

    def test_gib(self):
        self.assertIn("1.0 GiB", lt.gib(1073741824))

    def test_gib_degrades_instead_of_raising(self):
        self.assertIn("GiB", lt.gib(None))

    def test_dur(self):
        self.assertEqual(lt.dur(0), "0m")
        self.assertEqual(lt.dur(3700), "1h 1m")
        self.assertEqual(lt.dur(90000), "1d 1h 0m")

    def test_dur_rejects_nonsense(self):
        self.assertEqual(lt.dur("nonsense"), "?")

    def test_bar_is_always_exactly_the_requested_width(self):
        for frac in (None, -1, 0, 0.5, 1, 2):
            self.assertEqual(len(lt.bar(frac, 18)), 18)

    def test_bar_rejects_non_finite_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(lt.bar(value, 10), lt.bar(None, 10))

    def test_bar_emits_no_escapes_when_colour_is_off(self):
        pal = lt.Palette(False)
        self.assertNotIn("\033", lt.bar(0.5, 10, pal, pal.red))

    def test_spark(self):
        self.assertEqual(lt.spark([]), "")
        self.assertEqual(lt.spark([1, 1, 1]), "\u2581\u2581\u2581")   # flat: no divide by zero
        self.assertEqual(len(lt.spark([1, 2, 3, 4, 5], width=3)), 3)

    def test_spark_rejects_non_finite_values(self):
        self.assertEqual(
            lt.spark([1, float("inf"), 2, float("nan"), float("-inf")]), "▁█")
        self.assertEqual(lt.spark([float("nan"), float("inf")]), "")


class TestHistoryFinite(unittest.TestCase):
    def test_push_history_stores_missing_for_non_finite_values(self):
        app = make_app("--no-log")
        snap = {
            "hw": {"power": float("inf"), "mem_used": float("nan"), "temp": float("-inf")},
            "resident": [{"id": "m", "slots": []}],
        }
        rates = {
            "live_tps": float("inf"), "gen_tps": float("nan"),
            "per_model": {"m": {"live_tps": float("-inf"), "gen_tps": float("inf")}},
        }
        app.push_history(snap, rates)
        self.assertEqual(list(app.hist["tps"]), [None])
        self.assertEqual(list(app.hist["power"]), [None])
        self.assertEqual(list(app.hist["mem"]), [None])
        self.assertEqual(list(app.hist["temp"]), [None])
        self.assertEqual(list(app.hist_pm["m"]), [None])


class TestNonFiniteSlotRates(unittest.TestCase):
    def test_two_polls_reject_non_finite_slots_and_keep_finite_rates(self):
        def run_two_polls(second_decoded):
            app = make_app("--no-log")

            class Fake:
                def __init__(self):
                    self.calls = 0

                def models(self):
                    return [{"id": "m", "status": {"value": "loaded"}}]

                def metrics(self, model=None):
                    return ""

                def slots(self, model=None):
                    self.calls += 1
                    decoded = "10" if self.calls == 1 else second_decoded
                    return json.loads(
                        '[{"id": 0, "n_ctx": 100, "n_prompt_tokens": 0, '
                        '"is_processing": true, "next_token": '
                        '[{"n_decoded": %s}]}]' % decoded)

            app.srv = Fake()
            first = app.poll()
            first["ts"] = 1000.0
            first_rates = app.rates(first)
            app.push_history(first, first_rates)
            second = app.poll()
            second["ts"] = 1001.0
            second_rates = app.rates(second)
            app.push_history(second, second_rates)
            return app, second, second_rates

        finite_app, _, finite_rates = run_two_polls("15")
        self.assertEqual(finite_rates["live_tps"], 5.0)
        self.assertEqual(finite_rates["per_model"]["m"]["live_tps"], 5.0)
        self.assertEqual(list(finite_app.hist["tps"]), [None, 5.0])

        app, second, rates = run_two_polls("1e999")
        self.assertIsNone(rates.get("live_tps"))
        self.assertIsNone(rates["per_model"]["m"].get("live_tps"))
        self.assertEqual(second["resident"][0]["slot_decoded"], {})
        self.assertEqual(list(app.hist["tps"]), [None, None])
        self.assertEqual(list(app.hist_pm["m"]), [None, None])
        self.assertEqual(lt.spark(list(app.hist["tps"])), "")


class TestServerAddress(unittest.TestCase):
    def test_url_host_preserves_https_and_uses_its_default_port(self):
        srv = lt.Server("https://gufo.tail5cbee6.ts.net", 8080)
        self.assertEqual(srv.base, "https://gufo.tail5cbee6.ts.net")

    def test_explicit_port_is_used_when_url_has_no_port(self):
        args = lt.build_parser().parse_args(
            ["--host", "https://example", "--port", "8443"])
        app = lt.App(args)
        self.assertEqual(app.srv.base, "https://example:8443")

    def test_environment_port_is_explicit_for_url_host(self):
        for value in ("8443", "8080"):
            with self.subTest(port=value), mock.patch.dict(
                    os.environ, {"LLAMACPP_TOP_PORT": value}):
                args = lt.build_parser().parse_args(["--host", "https://example"])
                app = lt.App(args)
                self.assertEqual(app.srv.base, "https://example:" + value)


class TestLogAge(unittest.TestCase):
    """The maths that stops a stale error from looking live."""

    def test_real_lines_from_a_live_server(self):
        # stamps and uptimes taken from the journal of a running server
        self.assertEqual(lt.log_age("31.17.256.878 W srv operator(): unauthorized", 32 * 60), 43)
        self.assertEqual(lt.log_age("24.39.658.408 I slot release: id 0", 34 * 60), 561)
        self.assertEqual(lt.fmt_age(561), "9m")

    def test_child_pid_prefix_is_handled(self):
        self.assertEqual(lt.log_age("[45589] 24.37.386.364 I slot print_timing", 34 * 60),
                         lt.log_age("24.37.386.364 I slot print_timing", 34 * 60))

    def test_no_stamp_is_unknown_not_zero(self):
        self.assertIsNone(lt.log_age("no timestamp here", 100))

    def test_unknown_uptime_is_unknown(self):
        self.assertIsNone(lt.log_age("31.17.256.878 I x", None))

    def test_never_negative(self):
        self.assertEqual(lt.log_age("60.00.000.000 I x", 10), 0)

    def test_fmt_age_units(self):
        self.assertEqual(lt.fmt_age(5), "5s")
        self.assertEqual(lt.fmt_age(59), "59s")
        self.assertEqual(lt.fmt_age(60), "1m")
        self.assertEqual(lt.fmt_age(3599), "59m")
        self.assertEqual(lt.fmt_age(3600), "1h")


class TestModelWeights(unittest.TestCase):
    def test_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            with open(p, "wb") as f:
                f.write(b"x" * 1234)
            self.assertEqual(lt.model_weights_bytes(p), 1234)

    def test_shards_are_summed(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(1, 4):
                with open(os.path.join(d, "m-%05d-of-%05d.gguf" % (i, 3)), "wb") as f:
                    f.write(b"x" * 100)
            self.assertEqual(lt.model_weights_bytes(os.path.join(d, "m-00001-of-00003.gguf")), 300)

    def test_missing_is_none_not_an_exception(self):
        self.assertIsNone(lt.model_weights_bytes(None))
        self.assertIsNone(lt.model_weights_bytes("/nonexistent/x.gguf"))
        self.assertIsNone(lt.model_weights_bytes("/nonexistent/m-00001-of-00003.gguf"))


class TestSlotShape(unittest.TestCase):
    """next_token is an ARRAY in llama.cpp; guessing wrong silently kills every rate."""

    def test_list(self):
        self.assertEqual(lt.slot_next_token({"next_token": [{"n_decoded": 7}]}), {"n_decoded": 7})

    def test_dict(self):
        self.assertEqual(lt.slot_next_token({"next_token": {"n_decoded": 7}}), {"n_decoded": 7})

    def test_null_missing_and_empty(self):
        self.assertEqual(lt.slot_next_token({"next_token": None}), {})
        self.assertEqual(lt.slot_next_token({"next_token": []}), {})
        self.assertEqual(lt.slot_next_token({}), {})


class TestPrometheus(unittest.TestCase):
    SAMPLE = (
        "# HELP llamacpp:requests_processing current\n"
        "# TYPE llamacpp:requests_processing gauge\n"
        "llamacpp:requests_processing 3\n"
        "llamacpp:tokens_predicted_total 42\n"
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 100\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 50\n'
    )

    def test_scalars(self):
        scalars, _ = lt.parse_prometheus(self.SAMPLE)
        self.assertEqual(scalars["requests_processing"], 3.0)
        self.assertEqual(scalars["tokens_predicted_total"], 42.0)

    def test_labelled_series(self):
        _, series = lt.parse_prometheus(self.SAMPLE)
        key = ("spec_decode_num_accepted_tokens_per_pos_total", frozenset({("position", "0")}))
        self.assertEqual(series[key], 100.0)

    def test_empty_input(self):
        self.assertEqual(lt.parse_prometheus(""), ({}, {}))


class TestKeyDiscovery(unittest.TestCase):
    def test_explicit_key_wins(self):
        self.assertEqual(lt.discover_key("abc", None), ("abc", "--key"))

    def test_key_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "key")
            with open(p, "w") as f:
                f.write("secret123\n")
            self.assertEqual(lt.discover_key(None, p), ("secret123", p))

    def test_only_the_first_token_of_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "key")
            with open(p, "w") as f:
                f.write("secret123\n# trailing comment\n")
            self.assertEqual(lt.discover_key(None, p)[0], "secret123")

    def test_a_box_with_no_key_is_not_an_error(self):
        saved = lt.KEY_CANDIDATES
        try:
            setattr(lt, "KEY_CANDIDATES", ["/nonexistent/definitely-not-here"])
            self.assertEqual(lt.discover_key(None, None), (None, None))
        finally:
            setattr(lt, "KEY_CANDIDATES", saved)


class TestErrorClassification(unittest.TestCase):
    """A 401 is an authentication problem and must never be called 'unreachable'."""

    def setUp(self):
        self.app = make_app()

    def test_401_says_authentication_and_how_to_fix_it(self):
        msg, hint = self.app._explain(lt.ServerError("HTTP 401 from /v1/models", code=401))
        self.assertIn("authentication failed", msg)
        self.assertNotIn("unreachable", msg)
        self.assertIn("--key-file", hint)

    def test_403_is_also_authentication(self):
        self.assertIn("authentication", self.app._explain(lt.ServerError("x", code=403))[0])

    def test_404_is_not_authentication(self):
        self.assertIn("404", self.app._explain(lt.ServerError("HTTP 404", code=404))[0])

    def test_timeout_is_reported_as_a_timeout(self):
        self.assertIn("timed out", self.app._explain(lt.ServerError("URLError: timed out"))[0])

    def test_refused_connection_is_the_unreachable_case(self):
        msg, hint = self.app._explain(lt.ServerError("URLError: [Errno 111] Connection refused"))
        self.assertIn("cannot reach", msg)
        self.assertIn("systemctl", hint)

    def test_status_code_survives_the_wrap(self):
        self.assertEqual(lt.ServerError("x", code=401).code, 401)
        self.assertIsNone(lt.ServerError("x").code)


class TestCli(unittest.TestCase):
    def test_defaults(self):
        a = lt.build_parser().parse_args([])
        self.assertEqual(a.port, 8080)
        self.assertEqual(a.unit, "llama-server")
        self.assertEqual(a.log_lines, 6)
        self.assertEqual(a.frames, 0)
        self.assertFalse(a.once)
        self.assertFalse(a.no_log)

    def test_serve_defaults_and_listener_options(self):
        a = lt.build_parser().parse_args([])
        self.assertFalse(a.serve)
        self.assertEqual(a.port, 8080)
        self.assertEqual(a.serve_host, "127.0.0.1")
        self.assertEqual(a.serve_port, 8081)

        help_text = " ".join(lt.build_parser().format_help().split())
        self.assertIn("API server port (default 8080;", help_text)
        self.assertIn("web interface port (default 8081)", help_text)
        with mock.patch.dict(os.environ, {"LLAMACPP_TOP_SERVE_PORT": "9092"}):
            a = lt.build_parser().parse_args([])
            self.assertEqual(a.serve_port, 9092)

        a = lt.build_parser().parse_args(
            ["--serve", "--serve-host", "0.0.0.0", "--serve-port", "9090"])
        self.assertTrue(a.serve)
        self.assertEqual(a.serve_host, "0.0.0.0")
        self.assertEqual(a.serve_port, 9090)

    def test_version_and_help_exit_zero(self):
        for flag in ("--version", "--help"):
            with self.assertRaises(SystemExit) as cm:
                lt.build_parser().parse_args([flag])
            self.assertEqual(cm.exception.code, 0)


class TestCliSmoke(unittest.TestCase):
    """Drive the real program. Port 9 is the discard port: nothing listens there."""

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(MODULE)] + list(args),
                              capture_output=True, text=True, timeout=60)

    def test_help(self):
        r = self.run_cli("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("--once", r.stdout)

    def test_refuses_to_stream_into_a_pipe(self):
        r = self.run_cli()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--once", r.stdout + r.stderr)

    def test_dead_port_gives_an_actionable_message(self):
        r = self.run_cli("--once", "--port", "9", "--width", "80", "--no-color", "--no-log")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("cannot reach", r.stdout)
        self.assertIn("systemctl", r.stdout)


class TestNeverOrdersALoad(unittest.TestCase):
    """A read-only monitor must never name a model that is not already loaded.

    In router mode /metrics?model=<id> and /slots?model=<id> make llama-server LOAD
    that model, so naming an idle one evicts whatever is resident (routers commonly
    run --models-max 1). Falling back to the first entry of /v1/models did exactly
    that: the list is alphabetical, so the monitor ordered a load of an unrelated
    model every time it caught the server mid-swap. These tests keep it from coming
    back.
    """

    def _server(self, models):
        """A Server with a supplied model list and no HTTP involved."""
        srv = lt.Server("127.0.0.1", 9, None)
        srv.models = lambda: models
        return srv

    @staticmethod
    def _m(mid, status):
        return {"id": mid, "status": {"value": status}}

    def test_active_model_is_none_when_nothing_is_loaded(self):
        srv = self._server([self._m("gpt-oss-120b-mxfp4", "unloaded"),
                            self._m("qwen3.6-35b-a3b-q8", "unloaded")])
        self.assertIsNone(srv.active_model())

    def test_active_model_is_none_for_an_empty_list(self):
        self.assertIsNone(self._server([]).active_model())

    def test_active_model_returns_the_loaded_one(self):
        srv = self._server([self._m("gpt-oss-120b-mxfp4", "unloaded"),
                            self._m("qwen3.6-35b-a3b-q8", "loaded")])
        self.assertEqual(srv.active_model()["id"], "qwen3.6-35b-a3b-q8")

    def test_poll_names_no_model_when_nothing_is_loaded(self):
        """The load-order itself: poll() must not pass an id to metrics/slots."""
        app = make_app("--no-log")
        named = []

        class Fake:
            def models(self):
                return [TestNeverOrdersALoad._m("gpt-oss-120b-mxfp4", "unloaded")]

            def metrics(self, model=None, raw=False):
                named.append(model)
                return ""

            def slots(self, model=None):
                named.append(model)
                return []

        app.srv = Fake()
        out = app.poll()
        self.assertIsNone(out["active"])
        self.assertEqual([m for m in named if m], [],
                         "poll() must never name a model that is not already loaded")

    def test_the_fallback_is_gone_from_the_source(self):
        """Static guard, so the fallback cannot return in another form.

        The comments explaining the fix deliberately name ms[0], so this checks the
        code shapes rather than the bare token.
        """
        src = MODULE.read_text()
        self.assertNotIn("return ms[0] if ms else None", src)
        self.assertNotIn("(ms[0] if ms else None)", src)


class TestSlotContextAccounting(unittest.TestCase):
    """The slots panel must show how full a slot IS, not how full it would be.

    n_prompt_tokens is published as prompt.tokens.size() -- the slot's whole
    sequence, generation included. Adding next_token.n_decoded on top of it
    double counts the generation, which is how a slot came to read 269,954 /
    262,144 on a 256K window. Every figure below was captured live from
    llama.cpp b12981 on the A9 on 2026-12-07, so these are regressions against
    the real server rather than synthetic cases.
    """

    @staticmethod
    def _slot(prompt_tokens, n_ctx=262144, decoded=None, processed=None, processing=True):
        s = {"id": 2, "n_ctx": n_ctx, "n_prompt_tokens": prompt_tokens,
             "n_prompt_tokens_processed": processed or 0, "is_processing": processing}
        # next_token arrives as a LIST holding one dict from the real server.
        s["next_token"] = [{"n_decoded": decoded}] if decoded is not None else []
        return s

    def test_the_generated_tokens_are_already_included(self):
        """255,236 at n_decoded 679 was prompt 254,557 + 679 -- not 255,236 + 679."""
        s = self._slot(255236, decoded=679, processed=254558)
        self.assertEqual(lt.slot_context_used(s), 255236)
        self.assertLess(lt.slot_context_used(s) / s["n_ctx"], 1.0)

    def test_the_second_live_sample(self):
        s = self._slot(255859, decoded=1299, processed=254558)
        self.assertEqual(lt.slot_context_used(s), 255859)
        self.assertEqual(lt.slot_context_used(s) - 1299, 254560)

    def test_the_truncation_point_is_not_over_100_percent(self):
        """The last live sample before release. The old sum rendered it as 103%."""
        during = self._slot(262101, decoded=7541, processed=254558)
        self.assertLessEqual(lt.slot_context_used(during), during["n_ctx"])
        self.assertLess((262101 + 7541) / during["n_ctx"], 2.0)  # what the old code did

    def test_release_value_is_capped_one_below_n_ctx(self):
        """The server truncates at n_ctx - 1; an idle slot keeps that total."""
        s = self._slot(262143, decoded=None, processing=False)
        self.assertEqual(lt.slot_context_used(s), s["n_ctx"] - 1)

    def test_an_idle_slot_keeps_the_last_turns_total(self):
        s = self._slot(151709, decoded=None, processing=False)
        self.assertEqual(lt.slot_context_used(s), 151709)

    def test_every_shape_of_next_token_is_tolerated(self):
        for nt in ([], None, {}, [None], [{"n_decoded": 5}], {"n_decoded": 5}):
            s = self._slot(1000)
            s["next_token"] = nt
            self.assertEqual(lt.slot_context_used(s), 1000)

    def test_phase_is_gen_once_tokens_are_decoded(self):
        self.assertEqual(lt.slot_phase(self._slot(760, decoded=724, processed=21)), "gen")

    def test_phase_is_prefill_before_any_token_is_decoded(self):
        self.assertEqual(lt.slot_phase(self._slot(254558, decoded=0, processed=254558)), "prefill")

    def test_a_cached_prompt_is_still_labelled_gen(self):
        """n_prompt_tokens_processed counts only freshly processed tokens, so it
        read 21 against a 760-token prompt that had generated 724. Comparing it
        with n_prompt_tokens called that 'prefill'."""
        s = self._slot(760, decoded=724, processed=21)
        self.assertLess(s["n_prompt_tokens_processed"], s["n_prompt_tokens"])
        self.assertEqual(lt.slot_phase(s), "gen")

    def test_the_double_count_is_gone_from_the_source(self):
        """Static guard: the sum cannot come back in either shape."""
        src = MODULE.read_text()
        self.assertNotIn('n_prompt_tokens") or 0) + ', src)
        self.assertNotIn('(nt.get("n_decoded", 0) or 0)', src)


class TestSmallTerminals(unittest.TestCase):
    """A terminal shorter than the frame must not leave you at the bottom of it.

    The live loop wrote the whole frame after \\033[H\\033[2J, so a frame taller
    than the terminal scrolled the screen: the top went off and what you were left
    looking at was the bottom, with no way back up. htop anchors at the top and
    lets you scroll down, so these cover the arithmetic that does that.
    """

    L = [str(i) for i in range(50)]

    # --- viewport

    def test_a_frame_that_fits_is_shown_whole(self):
        vis, off, above, below = lt.viewport(self.L[:10], 24, 0)
        self.assertEqual(vis, self.L[:10])
        self.assertEqual((off, above, below), (0, 0, 0))

    def test_the_top_is_shown_first(self):
        vis, off, above, below = lt.viewport(self.L, 10, 0)
        self.assertEqual(vis, self.L[:10])
        self.assertEqual((off, above, below), (0, 0, 40))

    def test_scrolling_down_moves_the_window(self):
        vis, off, above, below = lt.viewport(self.L, 10, 5)
        self.assertEqual(vis, self.L[5:15])
        self.assertEqual((above, below), (5, 35))

    def test_scrolling_past_the_end_clamps(self):
        vis, off, above, below = lt.viewport(self.L, 10, 999)
        self.assertEqual(off, 40)
        self.assertEqual(vis, self.L[40:50])
        self.assertEqual(below, 0)

    def test_scrolling_above_the_top_clamps(self):
        vis, off, above, _ = lt.viewport(self.L, 10, -7)
        self.assertEqual((off, above), (0, 0))
        self.assertEqual(vis, self.L[:10])

    def test_a_none_offset_is_the_top(self):
        self.assertEqual(lt.viewport(self.L, 10, None)[1], 0)

    def test_a_degenerate_height_shows_everything(self):
        for h in (0, -3):
            vis, off, _, _ = lt.viewport(self.L, h, 5)
            self.assertEqual(vis, self.L)
            self.assertEqual(off, 0)

    def test_every_line_is_reachable_by_scrolling(self):
        seen, off = set(), 0
        while True:
            vis, off, _, below = lt.viewport(self.L, 10, off)
            seen.update(vis)
            if not below:
                break
            off += 1
        self.assertEqual(len(seen), len(self.L))

    # --- frame_width

    def test_a_wide_terminal_keeps_the_floor_and_the_cap(self):
        self.assertEqual(lt.frame_width(200), 160)

    def test_a_narrow_terminal_is_never_exceeded(self):
        """Wider than the terminal means wrapping, and a wrapped line costs an
        extra ROW -- which makes a short terminal worse, not better."""
        for cols in (20, 40, 60, 71):
            self.assertLessEqual(lt.frame_width(cols), cols)

    def test_a_requested_width_is_capped_at_the_terminal(self):
        self.assertLessEqual(lt.frame_width(50, requested=120), 50)

    def test_a_requested_width_still_meets_the_floor_when_there_is_room(self):
        self.assertEqual(lt.frame_width(200, requested=80), 80)

    def test_the_ordinary_case(self):
        self.assertEqual(lt.frame_width(100), 100)

    # --- scroll_delta (the key map)

    def test_scroll_keys(self):
        self.assertEqual(lt.scroll_delta("j", 10), 1)
        self.assertEqual(lt.scroll_delta("\033[B", 10), 1)
        self.assertEqual(lt.scroll_delta("k", 10), -1)
        self.assertEqual(lt.scroll_delta("\033[A", 10), -1)
        self.assertEqual(lt.scroll_delta(" ", 10), 10)
        self.assertEqual(lt.scroll_delta("\033[6~", 10), 10)
        self.assertEqual(lt.scroll_delta("b", 10), -10)
        self.assertEqual(lt.scroll_delta("\033[5~", 10), -10)
        self.assertEqual(lt.scroll_delta("g", 10), "top")
        self.assertEqual(lt.scroll_delta("G", 10), "bottom")

    def test_other_keys_do_not_scroll(self):
        for k in ("q", "p", "r", "x", None, "\033"):
            self.assertIsNone(lt.scroll_delta(k, 10))


class TestMultiModel(unittest.TestCase):
    """A router can hold SEVERAL models at once (--models-max N), each with its OWN
    slots. Reporting only the first one hid the second model and all of its slots,
    which is exactly what a two-model box looked like. These tests pin the
    multi-model collection, the per-model rates, and the fact that each resident
    model is queried (and no unloaded model ever is).
    """

    MODELS = [
        {"id": "small", "status": {"value": "loaded",
                                   "args": ["--ctx-size", "524288", "--parallel", "2"]}},
        {"id": "big", "status": {"value": "loaded",
                                 "args": ["--ctx-size", "1048576", "--parallel", "2",
                                          "--spec-type", "draft-mtp"]}},
        {"id": "idle", "status": {"value": "unloaded"}},
    ]
    SLOTS = {
        "small": [{"id": 0, "n_ctx": 262144, "n_prompt_tokens": 100, "is_processing": False,
                   "next_token": []}],
        "big": [{"id": 0, "n_ctx": 524288, "n_prompt_tokens": 200, "is_processing": True,
                 "next_token": [{"n_decoded": 5}]}],
    }
    METRICS = {
        "small": "llamacpp:tokens_predicted_total 10\nllamacpp:tokens_predicted_seconds_total 1\n",
        "big": ("llamacpp:spec_decode_num_draft_tokens_total 100\n"
                "llamacpp:spec_decode_num_accepted_tokens_total 80\n"
                "llamacpp:spec_decode_num_drafts_total 50\n"),
    }

    class Fake:
        def __init__(self, models, slots, metrics):
            self._m, self._s, self._x = models, slots, metrics
            self.named = []

        def models(self):
            return self._m

        def metrics(self, model=None):
            self.named.append(("metrics", model))
            return self._x.get(model, "")

        def slots(self, model=None):
            self.named.append(("slots", model))
            return self._s.get(model, [])

    def _app(self, *extra):
        app = make_app("--no-log", *extra)
        app.srv = self.Fake(self.MODELS, self.SLOTS, self.METRICS)
        return app

    def test_both_resident_models_are_collected(self):
        out = self._app().poll()
        self.assertEqual([m["id"] for m in out["resident"]], ["small", "big"])

    def test_each_resident_model_has_its_own_slots(self):
        out = self._app().poll()
        by_id = {m["id"]: m for m in out["resident"]}
        self.assertEqual(by_id["small"]["slots"][0]["n_ctx"], 262144)
        self.assertEqual(by_id["big"]["slots"][0]["n_ctx"], 524288)

    def test_every_resident_model_is_queried_and_no_unloaded_one_is(self):
        """Naming an idle model orders a LOAD, so 'idle' must never be asked for."""
        app = self._app()
        app.poll()
        named = set(app.srv.named)
        self.assertIn(("metrics", "small"), named)
        self.assertIn(("slots", "small"), named)
        self.assertIn(("metrics", "big"), named)
        self.assertIn(("slots", "big"), named)
        self.assertEqual([m for _, m in named if m == "idle"], [])

    def test_single_model_compat_keys_point_at_the_first_resident(self):
        out = self._app().poll()
        self.assertEqual(out["active"]["id"], "small")
        self.assertEqual(out["slots"][0]["n_ctx"], 262144)   # the first resident's slots

    def test_rates_are_computed_per_model(self):
        app = self._app()
        app.rates(app.poll())            # prime self.prev
        out = app.poll()
        app.prev["resident"][1]["scalars"]["tokens_predicted_total"] = 5   # big advanced
        r = app.rates(out)
        self.assertIn("small", r["per_model"])
        self.assertIn("big", r["per_model"])

    def test_loaded_models_lists_every_resident(self):
        srv = lt.Server("127.0.0.1", 9, None)
        srv.models = lambda: self.MODELS
        self.assertEqual([m["id"] for m in srv.loaded_models()], ["small", "big"])

    def test_render_names_every_resident_model_and_its_slots(self):
        app = self._app()
        out = app.poll()
        text = app.render(out, app.rates(out))
        self.assertIn("Models (2 resident)", text)
        self.assertIn("small", text)
        self.assertIn("big", text)
        # One Slots panel PER resident model, tagged with the model id.
        self.assertIn("Slots - small", text)
        self.assertIn("Slots - big", text)
        # ...and the unloaded preset is shown but never drawn a panel.
        self.assertNotIn("Slots - idle", text)

    def test_a_single_resident_model_keeps_the_plain_titles(self):
        app = self._app("--model", "small")
        out = app.poll()
        text = app.render(out, app.rates(out))
        self.assertIn("Slots", text)
        self.assertNotIn("Slots - small", text)      # no tag when only one model
        self.assertNotIn("Models (2 resident)", text)

    def test_unloaded_model_filter_refuses_instead_of_loading(self):
        app = self._app("--model", "idle")
        out = app.poll()
        self.assertIn("not resident", out["error"])
        self.assertEqual([m for _, m in app.srv.named if m], [],
                         "an unloaded --model must not be named to metrics/slots")

    def test_hints_are_tagged_with_the_model_they_are_about(self):
        out = self._app().poll()
        # force big's slot over 90% of its window
        for m in out["resident"]:
            if m["id"] == "big":
                m["slots"][0]["n_prompt_tokens"] = int(0.95 * m["slots"][0]["n_ctx"])
        hints = lt.App.hints(out, {"per_model": {}})
        joined = " ".join(msg for _, msg in hints)
        self.assertIn("big: ", joined)
        self.assertNotIn("small: ", joined)


class TestSpecBreakdownTakesOneModel(unittest.TestCase):
    """spec_breakdown now takes scalars+series of ONE model, so it works per model."""

    def test_with_scalars_and_series(self):
        scalars = {"spec_decode_num_draft_tokens_total": 100,
                   "spec_decode_num_accepted_tokens_total": 80,
                   "spec_decode_num_drafts_total": 50}
        series = {("spec_decode_num_accepted_tokens_per_pos_total",
                   frozenset({("position", "0")})): 40}
        spec = lt.App.spec_breakdown(scalars, series)
        self.assertEqual(spec["overall_pct"], 80.0)
        self.assertEqual(spec["per_pos"], [(0, 80.0)])

    def test_scalars_only_is_valid(self):
        spec = lt.App.spec_breakdown({"spec_decode_num_draft_tokens_total": 0})
        self.assertIsNone(spec["overall_pct"])

    def test_empty_is_none_not_an_exception(self):
        self.assertIsNone(lt.App.spec_breakdown({}, {})["overall_pct"])

    def test_draft_depth_gives_the_real_ceiling(self):
        """The ceiling comes from the child's own --spec-draft-n-max, not a constant. A
        round can yield depth+1, because the target model contributes its own token."""
        scalars = {"spec_decode_num_draft_tokens_total": 100,
                   "spec_decode_num_accepted_tokens_total": 80,
                   "spec_decode_num_drafts_total": 50}
        self.assertEqual(lt.App.spec_breakdown(scalars, {}, 3)["ceiling"], 4)
        self.assertEqual(lt.App.spec_breakdown(scalars, {}, 2)["ceiling"], 3)
        self.assertEqual(lt.App.spec_breakdown(scalars, {}, 1)["ceiling"], 2)

    def test_no_reported_depth_is_no_ceiling_rather_than_a_guess(self):
        """A server that does not report a depth must not have one invented for it."""
        spec = lt.App.spec_breakdown({}, {}, None)
        self.assertIsNone(spec["draft_depth"])
        self.assertIsNone(spec["ceiling"])


class TestMouse(unittest.TestCase):
    """The SGR (1006) mouse encoding -- easy to get subtly wrong, so it is pinned."""

    def test_wheel_down_and_up(self):
        self.assertEqual(lt.parse_mouse("\033[<65;12;4M"), ("wheeldown", 12, 4))
        self.assertEqual(lt.parse_mouse("\033[<64;12;4M"), ("wheelup", 12, 4))

    def test_wheel_horizontal(self):
        self.assertEqual(lt.parse_mouse("\033[<66;1;1M")[0], "wheelleft")
        self.assertEqual(lt.parse_mouse("\033[<67;1;1M")[0], "wheelright")

    def test_button_press_and_release(self):
        self.assertEqual(lt.parse_mouse("\033[<0;5;5M"), ("press", 5, 5))
        self.assertEqual(lt.parse_mouse("\033[<0;5;5m"), ("release", 5, 5))

    def test_modifiers_do_not_confuse_the_wheel(self):
        # shift(4) / alt(8) / ctrl(16) are OR-ed into the button code
        self.assertEqual(lt.parse_mouse("\033[<68;1;1M")[0], "wheelup")      # 64 | 4
        self.assertEqual(lt.parse_mouse("\033[<81;1;1M")[0], "wheeldown")    # 65 | 16

    def test_non_mouse_sequences_are_none(self):
        for s in ("\033[A", "\033[5~", "q", "", None, "\033[<not;a;mouse>"):
            self.assertIsNone(lt.parse_mouse(s))

    def test_wheel_scrolls_three_rows(self):
        self.assertEqual(lt.scroll_delta_mouse("wheelup"), -3)
        self.assertEqual(lt.scroll_delta_mouse("wheeldown"), 3)
        self.assertIsNone(lt.scroll_delta_mouse("press"))
        self.assertIsNone(lt.scroll_delta_mouse(None))


class TestFixedFrame(unittest.TestCase):
    """render_parts splits the frame so ONLY the body scrolls (htop-style)."""

    @staticmethod
    def _app():
        app = TestMultiModel()._app()
        return app

    def _parts(self):
        app = self._app()
        snap = app.poll()
        return app, snap, app.render_parts(snap, app.rates(snap))

    def test_three_parts_each_a_list(self):
        _, _, (H, B, F) = self._parts()
        self.assertIsInstance(H, list)
        self.assertIsInstance(B, list)
        self.assertIsInstance(F, list)

    def test_header_holds_the_title_and_the_models_summary(self):
        _, _, (H, B, F) = self._parts()
        self.assertTrue(H[0].startswith("llamacpp-top"))
        self.assertIn("Models", "\n".join(H))
        # the summary must NOT be in the scrolling body, or it would scroll away
        self.assertNotIn("Models (2 resident)", "\n".join(B))

    def test_body_holds_the_scrolling_panels(self):
        _, _, (H, B, F) = self._parts()
        self.assertTrue(any("Slots" in ln for ln in B))
        self.assertTrue(any("Hardware" in ln for ln in B))

    def test_footer_holds_the_key_hints(self):
        _, _, (H, B, F) = self._parts()
        self.assertTrue(any("q quit" in ln for ln in F))

    def test_render_lines_is_header_plus_body_plus_footer(self):
        app, snap, (H, B, F) = self._parts()
        rates = app.rates(snap)
        self.assertEqual(app.render_lines(snap, rates), H + B + F)


# --------------------------------------------------------------------------------------
# Gufo (added 2026-12-25)
#
# Every fixture below is a real capture from a running gufo 0.45.0 on Strix Halo -- the
# GEEKOM A9 at 172.16.16.192:8081 -- not an invention. A fixture built from the actual
# bytes that got misread makes the test a regression against the engine; one built from a
# guess at the shape only tests the guess.
# --------------------------------------------------------------------------------------

GUFO_MODELS = {"object": "list", "data": [
    {"id": "qwen4-35b-a3b-ud-q4", "object": "model", "created": 1798202454,
     "owned_by": "gufo", "context_length": 1048576,
     "architecture": {"input_modalities": ["text", "image"]}},
    {"id": "qwen", "object": "model", "created": 1798202454, "owned_by": "gufo",
     "context_length": 1048576, "architecture": {"input_modalities": ["text", "image"]}},
]}

GUFO_PROPS = {"model": "qwen4-35b-a3b-ud-q4", "model_alias": "qwen4-35b-a3b-ud-q4",
              "template": "", "model_info": {},
              "model_path": "/srv/models/gufo/qwen4-35b-a3b-q4/UD-Q4_K_XL/"
                            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
              "build_info": "0.45.0 (3b440f2)", "total_slots": 1,
              "default_generation_settings": {"n_ctx": 1048576, "params": {
                  "temperature": 1, "top_k": 20, "top_p": 0.949999988079071, "min_p": 0,
                  "seed": -1, "repeat_penalty": 1, "repeat_last_n": 64,
                  "frequency_penalty": 0, "presence_penalty": 0,
                  "max_tokens": -1, "n_predict": -1}},
              "modalities": {"vision": True, "video": False, "audio": False}}

GUFO_SLOTS = [{"id": 0, "n_ctx": 1048576, "speculative": True, "is_processing": False,
               "id_task": -1, "task_id": -1, "state": 0, "n_prompt_tokens": 0,
               "n_prompt_tokens_cache": 0, "n_prompt_tokens_processed": 0, "prompt_ms": 0,
               "predicted_ms": 0, "draft_rounds": 0, "draft_proposed": 0,
               "draft_accepted": 0, "prompt": "",
               "next_token": [{"has_next_token": False, "has_new_line": False,
                               "n_remain": -1, "n_decoded": 0}],
               "model": "qwen4-35b-a3b-ud-q4"}]

GUFO_METRICS = '''# HELP gufo_device_lost_total Confirmed GPU context losses
# TYPE gufo_device_lost_total counter
gufo_device_lost_total 0
# HELP llamacpp:prompt_tokens_total Total prompt tokens processed, excluding cache hits
llamacpp:prompt_tokens_total 25847
llamacpp:prompt_tokens_cached_total 91432
llamacpp:prompt_seconds_total 7.1331379579999989
llamacpp:tokens_predicted_total 1969
llamacpp:tokens_predicted_seconds_total 13.981337781000001
llamacpp:n_tokens_max 27267
llamacpp:spec_decode_num_drafts_total 521
llamacpp:spec_decode_num_draft_tokens_total 1934
llamacpp:spec_decode_num_accepted_tokens_total 1424
gufo_spec_lookup_tokens_total 49
gufo_spec_lookup_accepted_tokens_total 28
llamacpp:prompt_tokens_seconds 2285.0224750310504
llamacpp:predicted_tokens_seconds 140.78668421580872
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0
'''

GUFO_LOAD_LINE = (
    "2026-12-25 12:19:59 [INFO] [loader] event=load_completed kind=text elapsed_ms=21102 "
    "model=qwen4-35b-a3b-ud-q4 sessions=1 context_tokens=1048576 speculative=dflash2 "
    "draft_limit=7 disk_cache=enabled served_names=qwen4-35b-a3b-ud-q4,qwen rss_mib=607")


class GufoServer(lt.Server):
    '''The real Server with its HTTP layer replaced by those captures.'''

    def __init__(self, metrics=GUFO_METRICS, **kw):
        super().__init__("127.0.0.1", 8081, None, **kw)
        self.asked = []
        self._metrics_body = metrics

    def get(self, path, params=None, raw=False, timeout=None):
        self.asked.append((path, params))
        if path == "/metrics":
            if self._metrics_body is None:
                raise lt.ServerError("HTTP 404 from /metrics", code=404)
            return self._metrics_body
        body = {"/v1/models": GUFO_MODELS, "/props": GUFO_PROPS,
                "/slots": GUFO_SLOTS}.get(path)
        if body is None:
            raise lt.ServerError("HTTP 404 from " + path, code=404)
        return body


def gufo_app(*extra):
    app = lt.App(lt.build_parser().parse_args(["--port", "8081", "--no-log"] + list(extra)))
    app.srv = GufoServer()
    return app


class TestGufoDetection(unittest.TestCase):

    def test_a_double_without_engine_kind_still_reads_as_llamacpp(self):
        '''A test fake, or any older caller, must behave exactly as it did before.'''
        class Old(object):
            pass
        self.assertEqual(lt.engine_of(Old()), lt.LLAMACPP)

    def test_gufo_own_metric_prefix_identifies_it(self):
        self.assertEqual(GufoServer().engine_kind(), lt.GUFO)

    def test_build_info_identifies_gufo_when_the_metrics_are_unavailable(self):
        '''/metrics needs the server started with --metrics; /props always answers.'''
        self.assertEqual(GufoServer(metrics=None).engine_kind(), lt.GUFO)

    def test_a_llamacpp_build_tag_is_not_mistaken_for_gufo(self):
        srv = GufoServer(metrics="# TYPE x counter\nx 1\n")
        srv._props = dict(GUFO_PROPS, build_info="b13662-532f04bf6")
        self.assertEqual(srv.engine_kind(), lt.LLAMACPP)

    def test_an_unknown_build_tag_is_not_mistaken_for_gufo(self):
        srv = GufoServer(metrics="")
        srv._props = dict(GUFO_PROPS, build_info="(unknown)")
        self.assertEqual(srv.engine_kind(), lt.LLAMACPP)

    def test_an_explicit_engine_is_trusted_without_asking_anything(self):
        srv = GufoServer(engine="gufo")
        self.assertEqual(srv.engine_kind(), lt.GUFO)
        self.assertEqual(srv.asked, [])

    def test_detection_asks_only_for_a_nameless_metrics(self):
        '''A bare /metrics is the safe probe: it names no model, and naming one is the
        only request that can order a LOAD on llama.cpp.'''
        srv = GufoServer()
        srv.engine_kind()
        self.assertEqual(srv.asked, [("/metrics", None)])


class TestGufoIsOneModelNotTwo(unittest.TestCase):

    def test_the_served_names_fold_into_one_model(self):
        '''--served-model-name is repeatable, so /v1/models lists one model twice. Drawing
        it twice would double every rate, every panel and the resident count.'''
        ms = GufoServer().models()
        self.assertEqual(len(ms), 1)
        self.assertEqual(ms[0]["id"], "qwen4-35b-a3b-ud-q4")

    def test_the_other_served_names_are_kept_as_aliases(self):
        self.assertEqual(GufoServer().models()[0]["aliases"], ["qwen"])

    def test_the_folded_model_reports_as_loaded(self):
        srv = GufoServer()
        self.assertEqual(srv.loaded(), ["qwen4-35b-a3b-ud-q4"])
        self.assertEqual(srv.active_model()["id"], "qwen4-35b-a3b-ud-q4")

    def test_an_alias_selects_the_model(self):
        '''--model qwen addresses that same model and must not read as missing.'''
        out = gufo_app("--model", "qwen").poll()
        self.assertIsNone(out["error"])
        self.assertEqual([m["id"] for m in out["resident"]], ["qwen4-35b-a3b-ud-q4"])

    def test_an_unknown_model_is_refused_and_the_hint_lists_the_aliases(self):
        out = gufo_app("--model", "nope").poll()
        self.assertIn("not resident", out["error"])
        self.assertIn("qwen", out["hint"])

    def test_no_request_ever_carries_a_model_parameter(self):
        app = gufo_app()
        app.poll()
        sent = [p for p in app.srv.asked if p[1]]
        self.assertEqual(sent, [], "Gufo must never be asked with ?model=")


class TestGufoCapabilities(unittest.TestCase):

    def test_the_load_line_gives_the_speculative_settings(self):
        self.assertEqual(lt.spec_from_journal_line(GUFO_LOAD_LINE),
                         {"spec_type": "dflash2", "draft_limit": 7})

    def test_a_line_that_is_not_a_load_gives_nothing(self):
        '''So a caller keeps the last load's values instead of blanking them.'''
        self.assertEqual(lt.spec_from_journal_line(
            "2026-12-25 12:20:15 [INFO] [http] request=r5 event=completed status=200"), {})

    def test_caps_come_from_props_and_the_log_line(self):
        caps = lt.EngineCaps.from_props(GUFO_PROPS,
                                        {"spec_type": "dflash2", "draft_limit": 7})
        self.assertEqual(caps.spec_type, "dflash2")
        self.assertEqual(caps.draft_limit, 7)
        self.assertTrue(caps.vision)
        self.assertTrue(caps.weights_path.endswith(
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"))
        self.assertEqual(caps.build, "0.45.0 (3b440f2)")

    def test_caps_do_not_invent_a_cache_quant_or_a_draft_depth(self):
        '''Neither is published anywhere on Gufo's HTTP API, and putting an assumed f16 or
        0 in front of the user would be reporting a number no engine reported.'''
        caps = lt.EngineCaps.from_props(GUFO_PROPS, {})
        self.assertIsNone(caps.cache_k)
        self.assertIsNone(caps.cache_v)
        self.assertIsNone(caps.draft_limit)
        self.assertIsNone(caps.spec_type)

    def test_caps_with_no_props_at_all_do_not_raise(self):
        self.assertIsNone(lt.EngineCaps.from_props(None, None).vision)

    def test_llamacpp_caps_still_come_from_the_child_argv(self):
        '''The existing source has to keep working: this is not a Gufo-only path.'''
        caps = lt.EngineCaps.from_argv(["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                                        "--mmproj", "/x/mmproj.gguf",
                                        "--cache-type-k", "q8_0"])
        self.assertEqual(caps.spec_type, "draft-mtp")
        self.assertEqual(caps.draft_limit, 3)
        self.assertTrue(caps.vision)
        self.assertEqual(caps.cache_k, "q8_0")

    def test_the_poll_records_gufo_engine_and_capabilities(self):
        app = gufo_app()
        app.gufo_journal_facts = lambda: {"spec_type": "dflash2", "draft_limit": 7}
        out = app.poll()
        self.assertEqual(out["engine"], lt.GUFO)
        self.assertEqual(len(out["resident"]), 1)
        m = out["resident"][0]
        self.assertEqual(m["spec_draft_n_max"], 7)
        self.assertEqual(m["spec_type"], "dflash2")
        self.assertTrue(m["vision"])
        self.assertIsNone(m["cache_k"])
        self.assertEqual(m["slots"][0]["n_ctx"], 1048576)

    def test_the_poll_degrades_to_not_reported_without_the_log_line(self):
        app = gufo_app()
        app.gufo_journal_facts = lambda: {}
        m = app.poll()["resident"][0]
        self.assertIsNone(m["spec_draft_n_max"])
        self.assertIsNone(m["spec_type"])


class TestHintNamesTheMonitoredUnit(unittest.TestCase):

    def test_the_recovery_hint_names_the_unit_being_watched(self):
        app = gufo_app("--unit", "gufo")
        app.srv.base = "http://127.0.0.1:9"          # refused, so the reach advice is used
        what, what_to_do = app._explain(lt.ServerError("URLError: refused"))
        self.assertIn("cannot reach", what)
        self.assertIn("systemctl status gufo", what_to_do)

    def test_the_default_hint_is_still_llama_server(self):
        app = gufo_app()
        _, what_to_do = app._explain(lt.ServerError("URLError: refused"))
        self.assertIn("systemctl status llama-server", what_to_do)

    def test_a_404_does_not_claim_the_other_server_is_running(self):
        app = gufo_app()
        what, _ = app._explain(lt.ServerError("HTTP 404", code=404))
        self.assertIn("404", what)


class TestGufoMetricsAndRender(unittest.TestCase):

    def _app(self, facts=None):
        app = gufo_app()
        if facts is None:
            facts = {"spec_type": "dflash2", "draft_limit": 7}
        app.gufo_journal_facts = lambda: facts
        return app

    def test_the_llamacpp_metric_names_gufo_publishes_are_parsed(self):
        scalars, _ = lt.parse_prometheus(GUFO_METRICS)
        self.assertEqual(scalars["tokens_predicted_total"], 1969)
        self.assertEqual(scalars["spec_decode_num_accepted_tokens_total"], 1424)
        self.assertEqual(scalars["spec_decode_num_draft_tokens_total"], 1934)
        self.assertEqual(scalars["requests_deferred"], 0)

    def test_acceptance_is_computed_from_gufos_real_totals(self):
        scalars, series = lt.parse_prometheus(GUFO_METRICS)
        spec = lt.App.spec_breakdown(scalars, series, 7)
        self.assertEqual(round(spec["overall_pct"], 1), 73.6)      # 1424 / 1934
        self.assertEqual(spec["ceiling"], 8)
        self.assertEqual(spec["per_pos"], [], "Gufo publishes no per-position series")

    def test_the_spec_panel_says_the_position_breakdown_is_absent(self):
        '''It exists to be tuned against, so its absence is stated, not left blank.'''
        app = self._app()
        out = app.poll()
        self.assertIn("by draft position: not published by this engine",
                      app.render(out, app.rates(out)))

    def test_the_cache_line_is_not_asserted_when_the_engine_does_not_say(self):
        app = self._app()
        out = app.poll()
        text = app.render(out, app.rates(out))
        self.assertIn("KV cache  type not published by this engine", text)
        self.assertNotIn("full precision", text)

    def test_the_title_bar_names_gufo_and_its_build(self):
        app = self._app()
        out = app.poll()
        head = app.render_parts(out, app.rates(out))[0][0]
        self.assertIn("gufo 0.45.0 (3b440f2)", head)

    def test_vision_is_taken_from_the_props_not_from_an_argv(self):
        app = gufo_app("--width", "200")
        app.gufo_journal_facts = lambda: {"spec_type": "dflash2", "draft_limit": 7}
        out = app.poll()
        text = app.render(out, app.rates(out))
        self.assertIn("VISION", text)
        self.assertIn("ctx 1 x 1,048,576", text)

    def test_the_spec_column_names_what_the_engine_says(self):
        app = self._app()
        out = app.poll()
        self.assertIn("spec dflash2", app.render(out, app.rates(out)))

    def test_an_unreported_spec_type_reads_as_not_reported_not_as_none(self):
        '''"none" claims speculation is off. Unknown is not that claim. The frame is widened
        because this text is the last thing on the Models row and a narrow terminal
        truncates it, which is a separate concern from what the row says.'''
        app = gufo_app("--width", "200")
        app.gufo_journal_facts = lambda: {}
        out = app.poll()
        text = app.render(out, app.rates(out))
        self.assertIn("spec not reported", text)
        self.assertNotIn("spec none", text)

    def test_a_lost_gpu_context_is_raised_as_a_hint(self):
        '''llama.cpp publishes no equivalent, and only a restart recovers from one.'''
        app = self._app()
        out = app.poll()
        out["resident"][0]["scalars"]["gufo_device_lost_total"] = 2
        hints = " ".join(msg for _, msg in lt.App.hints(out, {"per_model": {}}))
        self.assertIn("lost GPU context", hints)

    def test_no_hint_when_no_context_was_ever_lost(self):
        app = self._app()
        out = app.poll()
        hints = " ".join(msg for _, msg in lt.App.hints(out, {"per_model": {}}))
        self.assertNotIn("lost GPU context", hints)


class TestLogAgeAcceptsGufoTimestamps(unittest.TestCase):
    '''llama.cpp stamps minutes.seconds since start; Gufo stamps a wall-clock date. A log
    panel that cannot age a line shows nothing useful, or shows it as live forever.'''

    ISO = "2026-12-25 12:19:59 [INFO] [loader] event=load_completed model=x"

    @staticmethod
    def _stamp():
        '''The same local-time conversion the implementation uses, so the test does not
        depend on the machine's timezone (CI runs UTC, the boxes do not).'''
        return time.mktime((2026, 12, 25, 12, 19, 59, 0, 0, -1))

    def test_a_iso_stamp_is_aged_against_now(self):
        self.assertEqual(lt.log_age(self.ISO, None, now=self._stamp() + 90), 90)

    def test_an_iso_line_does_not_need_the_service_uptime(self):
        '''svc_up=0 would make the llama.cpp branch return None, so 5 proves the ISO one
        produced it.'''
        self.assertEqual(lt.log_age(self.ISO, 0, now=self._stamp() + 5), 5)

    def test_the_llamacpp_path_is_unchanged(self):
        self.assertEqual(lt.log_age("31.17.256.878 W srv unauthorized", 32 * 60), 43)
        self.assertIsNone(lt.log_age("no timestamp here", 100))


# --------------------------------------------------------------------------------------
# single-model servers (issue #1, fixed 2026-12-27)
# --------------------------------------------------------------------------------------

class TestSingleModelServer(unittest.TestCase):
    """A plain `llama-server -m model.gguf` publishes NO status on /v1/models.

    The field is something the ROUTER adds: llama.cpp's single-model handler builds
    id/aliases/tags/object/architecture/created/owned_by/meta and nothing else, while
    the router's handler always emits status. Reading that absence as "unloaded" gated
    off the Slots and Throughput panels on every single-model server.
    """

    # exactly the fields the single-model handler emits -- no status key
    ONE = {"id": "Qwen4-35B-A3B-UD-Q4_K_XL", "object": "model", "created": 1798364900,
           "owned_by": "llamacpp", "architecture": {"input_modalities": ["text"]},
           "meta": {"n_ctx": 262144}}

    def test_a_model_with_no_status_is_running(self):
        self.assertTrue(lt.is_loaded(lt.LLAMACPP, self.ONE))

    def test_the_router_states_still_decide(self):
        self.assertTrue(lt.is_loaded(lt.LLAMACPP, {"id": "m", "status": {"value": "loaded"}}))
        self.assertFalse(lt.is_loaded(lt.LLAMACPP, {"id": "m", "status": {"value": "unloaded"}}))
        self.assertFalse(lt.is_loaded(lt.LLAMACPP, {"id": "m", "status": {"value": "loading"}}))

    def test_gufo_is_unaffected(self):
        self.assertTrue(lt.is_loaded(lt.GUFO, {"id": "m"}))

    def test_poll_collects_the_single_model_and_its_slots(self):
        """The whole point: the panels must come back for a status-less server."""
        app = make_app("--no-log")

        class Fake:
            def models(self):
                return [TestSingleModelServer.ONE]

            def metrics(self, model=None):
                return "llamacpp:tokens_predicted_total 10\n"

            def slots(self, model=None):
                return [{"id": 0, "n_ctx": 262144, "n_prompt_tokens": 5,
                         "is_processing": False, "next_token": []}]

        app.srv = Fake()
        out = app.poll()
        self.assertIsNone(out["error"])
        self.assertEqual([m["id"] for m in out["resident"]], ["Qwen4-35B-A3B-UD-Q4_K_XL"])
        self.assertEqual(out["slots"][0]["n_ctx"], 262144)
        self.assertIn("Slots", app.render(out, app.rates(out)))


# --------------------------------------------------------------------------------------
# the build in the header (issue #3, fixed 2026-12-27)
# --------------------------------------------------------------------------------------

class TestBuildVersion(unittest.TestCase):
    """The header's build comes from the SERVER when it reports one.

    /props build_info is right for a remote box; /opt/llama.cpp/VERSION and
    `llama-server --version` describe the LOCAL binary, so they may only stand in when
    the server IS this machine.
    """

    class Fake:
        def __init__(self, build):
            self._b = build

        def models(self):
            return [{"id": "m", "status": {"value": "loaded"}}]

        def metrics(self, model=None):
            return ""

        def slots(self, model=None):
            return []

        def props(self):
            return {"build_info": self._b} if self._b else {}

    def _app(self, build, *extra):
        app = make_app("--no-log", *extra)
        app.srv = self.Fake(build)
        return app

    def test_poll_records_the_servers_own_build(self):
        self.assertEqual(self._app("b13713-abcdef").poll()["build"], "b13713-abcdef")

    def test_the_header_shows_the_servers_build(self):
        app = self._app("b13713-abcdef")
        out = app.poll()
        self.assertIn("llama.cpp b13713-abcdef",
                      app.render_parts(out, app.rates(out))[0][0])

    def test_a_remote_host_never_borrows_the_local_binary(self):
        app = self._app("", "--host", "10.0.0.5")
        out = app.poll()
        self.assertFalse(app._local_target())
        self.assertNotIn("llama.cpp", app.render_parts(out, app.rates(out))[0][0])

    def test_a_local_host_falls_back_to_the_local_binary(self):
        app = self._app("")
        out = app.poll()
        self.assertTrue(app._local_target())
        old = lt.local_llama_build
        lt.local_llama_build = lambda: "b99999-local"
        try:
            head = app.render_parts(out, app.rates(out))[0][0]
        finally:
            lt.local_llama_build = old
        self.assertIn("llama.cpp b99999-local", head)

    def test_local_build_prefers_the_version_file(self):
        old_rd, old_cache = lt._rd, lt._LOCAL_BUILD
        lt._rd = lambda path, cast, default: "b12345-from-file"
        lt._LOCAL_BUILD = None
        try:
            self.assertEqual(lt.local_llama_build(), "b12345-from-file")
        finally:
            lt._rd, lt._LOCAL_BUILD = old_rd, old_cache

    def test_local_build_falls_back_to_llama_server_version(self):
        """The reporter's case: no /opt/llama.cpp/VERSION, binary under /usr/local/bin."""
        old_rd, old_cache = lt._rd, lt._LOCAL_BUILD
        old_sh, old_sp = lt.shutil, lt.subprocess

        class _Sh:
            @staticmethod
            def which(name):
                return "/usr/local/bin/llama-server"

        class _R:
            # llama_print_build_info() writes to STDERR -- verified against a real
            # llama-server b13729, whose --version prints nothing at all on stdout.
            stdout = ""
            stderr = "version: 1.2.0-dev (build 13713, abcdef)\n"

        class _Sp:
            @staticmethod
            def run(*a, **k):
                return _R()

        lt._rd = lambda path, cast, default: ""
        lt._LOCAL_BUILD = None
        lt.shutil, lt.subprocess = _Sh, _Sp
        try:
            self.assertEqual(lt.local_llama_build(), "1.2.0-dev (build 13713, abcdef)")
        finally:
            lt._rd, lt._LOCAL_BUILD, lt.shutil, lt.subprocess = old_rd, old_cache, old_sh, old_sp

    def test_no_binary_and_no_file_is_unknown_not_an_error(self):
        old_rd, old_cache = lt._rd, lt._LOCAL_BUILD
        old_sh = lt.shutil

        class _Sh:
            @staticmethod
            def which(name):
                return None

        lt._rd = lambda path, cast, default: ""
        lt._LOCAL_BUILD = None
        lt.shutil = _Sh
        try:
            self.assertEqual(lt.local_llama_build(), "")
        finally:
            lt._rd, lt._LOCAL_BUILD, lt.shutil = old_rd, old_cache, old_sh


# --------------------------------------------------------------------------------------
# multi-GPU NVIDIA (issue #1, fixed 2026-12-27)
# --------------------------------------------------------------------------------------

class TestMultiGpuNvidia(unittest.TestCase):
    """A two-GPU box must show BOTH cards, and one [N/A] must not blank the panel.

    nvidia-smi returns one CSV line per card. The old code read splitlines()[0] and did
    int(float(f[i])) across every field at once, so a second card was invisible and a
    single [N/A] -- routine on CMP mining cards for power.draw / clocks.sm -- raised,
    the bare except swallowed it, and the whole GPU panel went empty.
    """

    NAMES = "NVIDIA CMP 70HX\nNVIDIA CMP 40HX\n"
    CSV = ("42, 3060, 8192, 118.4, 61, 1410\n"
           "0, 200, 8192, [N/A], 38, [N/A]\n")

    def test_nv_num_reads_numbers_and_rejects_na(self):
        self.assertEqual(lt._nv_num("42"), 42.0)
        self.assertEqual(lt._nv_num(" 118.4 "), 118.4)
        self.assertIsNone(lt._nv_num("[N/A]"))
        self.assertIsNone(lt._nv_num("N/A"))
        self.assertIsNone(lt._nv_num(""))
        self.assertIsNone(lt._nv_num(None))

    @unittest.skipIf(bool(lt.glob.glob("/sys/class/drm/card[0-9]*/device/gpu_busy_percent")),
                     "this host has an AMD GPU, so _detect() would take the AMD path")
    def test_detect_keeps_every_card(self):
        old_sh, old_sp = lt.shutil, lt.subprocess

        class _Sh:
            @staticmethod
            def which(name):
                return "/usr/bin/nvidia-smi"

        class _R:
            stdout = self.NAMES

        class _Sp:
            @staticmethod
            def run(*a, **k):
                return _R()

        lt.shutil, lt.subprocess = _Sh, _Sp
        try:
            hw = lt.Hardware()
        finally:
            lt.shutil, lt.subprocess = old_sh, old_sp
        self.assertEqual(hw.vendor, "nvidia")
        self.assertEqual(hw.gpu_names, ["NVIDIA CMP 70HX", "NVIDIA CMP 40HX"])
        self.assertEqual(hw.gpu_name, "NVIDIA CMP 70HX")     # first card, for compat

    def _hw(self, names):
        hw = lt.Hardware.__new__(lt.Hardware)                # skip __init__'s probing
        hw.vendor, hw.gpu_names, hw.gpu_name = "nvidia", names, names[0]
        hw.card, hw.nv, hw.cpu_hwmon = None, None, None
        return hw

    def _sample(self, names, csv):
        hw = self._hw(names)
        old_sp = lt.subprocess

        class _R:
            stdout = csv

        class _Sp:
            @staticmethod
            def run(*a, **k):
                return _R()

        lt.subprocess = _Sp
        try:
            return hw.sample()
        finally:
            lt.subprocess = old_sp

    def test_sample_parses_every_card_and_survives_na(self):
        d = self._sample(["NVIDIA CMP 70HX", "NVIDIA CMP 40HX"], self.CSV)
        self.assertEqual([g["name"] for g in d["gpus"]],
                         ["NVIDIA CMP 70HX", "NVIDIA CMP 40HX"])
        self.assertEqual(d["gpus"][0]["busy"], 42)
        self.assertEqual(d["gpus"][0]["power"], 118.4)
        self.assertEqual(d["gpus"][0]["sclk"], 1410)
        # card 1's unreadable fields are None -- not a blank panel
        self.assertIsNone(d["gpus"][1]["power"])
        self.assertIsNone(d["gpus"][1]["sclk"])
        self.assertEqual(d["gpus"][1]["temp"], 38.0)
        self.assertEqual(d["gpus"][1]["mem_total"], 8192 * 1048576)
        # the single-GPU keys still describe card 0
        self.assertEqual(d["busy"], 42)
        self.assertEqual(d["mem_label"], "VRAM")

    def test_a_card_with_no_name_is_not_an_exception(self):
        d = self._sample(["NVIDIA CMP 70HX"], self.CSV)       # 2 lines, 1 known name
        self.assertEqual(len(d["gpus"]), 2)
        self.assertIsNone(d["gpus"][1]["name"])

    def _render(self, gpus):
        app = make_app("--no-log")

        class Fake:
            def models(self):
                return [{"id": "m", "status": {"value": "loaded"}}]

            def metrics(self, model=None):
                return ""

            def slots(self, model=None):
                return []

            def props(self):
                return {}

        app.srv = Fake()
        out = app.poll()
        out["hw"]["gpus"] = gpus
        out["hw"]["gpu_name"] = gpus[0].get("name") if gpus else None
        return app.render(out, app.rates(out))

    def test_the_panel_draws_one_block_per_card(self):
        text = self._render([
            {"name": "NVIDIA CMP 70HX", "busy": 42, "mem_used": 3060 * 1048576,
             "mem_total": 8192 * 1048576, "power": 118.4, "temp": 61, "sclk": 1410},
            {"name": "NVIDIA CMP 40HX", "busy": 0, "mem_used": 200 * 1048576,
             "mem_total": 8192 * 1048576, "power": None, "temp": 38, "sclk": None},
        ])
        self.assertIn("GPU0 NVIDIA CMP 70HX", text)
        self.assertIn("GPU1 NVIDIA CMP 40HX", text)
        self.assertIn("118.4 W", text)
        self.assertIn("61", text)

    def test_one_card_keeps_the_plain_single_gpu_layout(self):
        text = self._render([
            {"name": "NVIDIA CMP 70HX", "busy": 42, "mem_used": 3060 * 1048576,
             "mem_total": 8192 * 1048576, "power": 118.4, "temp": 61, "sclk": 1410},
        ])
        self.assertIn("GPU   NVIDIA CMP 70HX", text)
        self.assertNotIn("GPU0", text)

    def test_the_panel_is_never_blank_when_a_field_is_missing(self):
        """The regression: one [N/A] used to empty the whole panel."""
        text = self._render([
            {"name": "NVIDIA CMP 70HX", "busy": None, "mem_used": None,
             "mem_total": None, "power": None, "temp": 38, "sclk": None},
            {"name": "NVIDIA CMP 40HX", "busy": None, "mem_used": None,
             "mem_total": None, "power": None, "temp": None, "sclk": None},
        ])
        self.assertIn("NVIDIA CMP 70HX", text)
        self.assertNotIn("no GPU telemetry found", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
