# Changelog

## Unreleased

### Added
- **Optional browser dashboard with `--serve`.** The existing dashboard is also available
  as a responsive, structured web interface using Flask and Waitress, with in-place
  background refresh via `fetch()` and a manual **Refresh** button. It binds to
  `127.0.0.1:8081` by default; `--serve-host` and `--serve-port` (plus their
  `LLAMACPP_TOP_SERVE_HOST` / `LLAMACPP_TOP_SERVE_PORT` environment variables) change the
  listener. The API `--port` remains `8080`, so a local API already using `8080` and the
  web listener can coexist without a collision; terminal use remains standard-library-only.
  Install the optional `serve` extra for web mode.
- **HTTP(S) API URL targets.** `--host` accepts a complete `http://` or `https://` URL,
  preserving its scheme and an explicit URL port. Explicit `--port` or
  `LLAMACPP_TOP_PORT` values fill a missing URL port.

### Fixed
- Web listener failures and invalid API/listener ports now produce clean command-line
  errors instead of tracebacks. `--serve` rejects incompatible one-shot modes.
- Manual Refresh cancels the pending poll timer. Non-finite Prometheus samples and
  `/slots` JSON counters, including derived rates and terminal history values, are treated
  as missing instead of crashing dashboard rendering. Non-finite ratios and sampling
  parameters remain unknown, including when finite counters overflow during ratio arithmetic,
  and `--once --json` emits strict JSON with non-finite values replaced by `null`.
- URL userinfo and malformed HTTP(S) targets are rejected with clean errors that do not
  expose embedded credentials, including errors raised during URL parsing.
- Environment-supplied API ports retain their explicit meaning for URL hosts, including
  `LLAMACPP_TOP_PORT=8080`.

### Tests
- 190 tests with the optional web dependencies; web tests are skipped when they are not
  installed. Added coverage for browser rendering, in-place fragment refreshes, concurrent
  requests, URL/port handling, listener options, listener failures, timer behavior,
  non-finite metrics, credential-safe URL validation, and strict JSON output.

## 0.4.4

### Fixed
- **The `llama-server --version` fallback actually works now.** `llama_print_build_info()`
  writes its `version: <build> (...)` line to **stderr**, not stdout, so the probe added in
  0.4.1 read an empty string and reported no build at all. It now reads both streams. Found
  by running the probe against a real llama-server (b13729) instead of a fixture: with the
  binary on `PATH` and no `/opt/llama.cpp/VERSION`, the old code returned `''`.

## 0.4.3

### Added
- **NVIDIA multi-GPU telemetry.** A box with more than one card now gets a block per GPU in
  the Hardware panel -- load, VRAM, power, temperature and SM clock for each -- instead of
  only the first card's figures. `nvidia-smi` returns one CSV line per card and the tool
  read `splitlines()[0]`, so every card after the first was invisible. A single card keeps
  the previous single-GPU layout, and the memory-trend sparkline still tracks card 0.
  (Reported in #1.)

### Fixed
- **One `[N/A]` field no longer blanks the whole GPU panel.** Mining and compute cards (the
  CMP series especially) return `[N/A]` for values the driver does not expose -- `power.draw`
  and `clocks.sm` above all. The parser did `int(float(f[i]))` across every field at once, so
  a single unreadable field raised, the bare `except` swallowed it, and the panel went empty
  rather than showing the fields it *could* read. Each field is now parsed on its own and an
  unreadable one is omitted. (Reported in #1.)

### Tests
- 150 tests (was 143): the two-card CSV shape, per-field `[N/A]` tolerance, the per-GPU
  rendering, and the single-card layout staying exactly as it was.

## 0.4.2

### Fixed
- **A single-model `llama-server` is no longer shown as unloaded.** A plain
  `llama-server -m model.gguf` (no `--models-preset`) publishes **no `status` key** on
  `/v1/models` -- that field is something the ROUTER adds -- and `is_loaded()` read its
  absence as "unloaded". The model was then folded into the dim "unloaded" line and the
  **Slots, Throughput and Speculative-decoding panels never appeared at all**. Absence of
  `status` now means "not a router preset", i.e. the one model the process serves, which
  is running by definition. Router behaviour is unchanged: every router model carries a
  `status`, so those still decide. (Reported in #1.)
- **The header shows the server's build again.** It read `/opt/llama.cpp/VERSION` only, so
  an install anywhere else -- a distro package, `/usr/local/bin/llama-server` -- left the
  build blank. It now prefers the server's own `/props` `build_info`, which is correct for
  a remote `--host` too, and falls back to a LOCAL source (`/opt/llama.cpp/VERSION`, then
  `llama-server --version`) only when the server IS this machine, so a remote box can
  never be labelled with the local binary's build. (Reported in #1.)

### Tests
- 143 tests (was 132): the single-model `/v1/models` shape exactly as llama.cpp emits it,
  and the build-resolution order, including the remote-host case.

## 0.4.0

### Added
- **Gufo is watched like a llama.cpp server.** [Gufo](https://gufo.blog/) is an AMD-tuned
  engine for Ryzen AI machines, and it publishes llama.cpp's own Prometheus metric names on
  `/metrics` (`llamacpp:prompt_tokens_total`, `llamacpp:predicted_tokens_seconds`, the
  spec-decode counters) and answers `/props` and `/slots` in llama.cpp's shapes, so the
  metric panels, sparklines and slot rendering already work against it unchanged. The engine
  is detected from those metrics (a `gufo_` prefix) with `/props` `build_info` as the
  fallback — Gufo's is a semver, llama.cpp's a build tag — and `--engine` forces it.
- **The two engines differ in two places, and this release keeps them in one place each**
  rather than assuming a router. Gufo serves **one model per process**: what `/v1/models`
  lists is what is running, its extra ids are `--served-model-name` aliases of that same
  model (folded into one, because drawing one model twice would double every rate, panel and
  the resident count), and no request carries `?model=`, which on llama.cpp is the one
  request that can order a LOAD. `--model` accepts any of the served names.
- **A lost GPU context is raised as a hint** (`gufo_device_lost_total`) — a health signal
  llama.cpp has no equivalent of, and one only a restart recovers from.

### Changed
- **Gufo has no per-draft-position acceptance**, so that breakdown now says so on the row
  instead of drawing nothing. Gufo publishes `spec_decode_num_accepted_tokens_total` and no
  per-position series, and this breakdown exists precisely to be tuned against, so its
  absence is stated rather than left blank.
- **Gufo's speculative settings come from its load log.** It exposes no draft ceiling on any
  HTTP route — `/props` carries none and the metrics carry none — but logs both once per
  load, so `--unit gufo` reads `speculative=dflash2 draft_limit=7` from the journal the log
  panel already tails. Without the right `--unit` the depth stays **not reported**, which is
  the honest answer rather than a guess at it.
- **Log ageing handles both timestamp formats.** llama.cpp stamps minutes.seconds since
  start and Gufo stamps a wall-clock date; only the former was parsed, so on Gufo every line
  in the log panel would have shown as unaged.
- The speculative column reads `not reported` where an engine publishes no spec type, rather
  than `none`, which was a claim that speculation was off.
- The KV-cache line says the type is not published rather than defaulting to "full
  precision"; a Gufo server reports no cache quantisation, and assuming one would put a
  quality claim on screen that no engine made.
- The offline hint names the unit actually being watched (`--unit`) instead of hardcoding
  `systemctl status llama-server`.

## 0.3.3

### Fixed
- **The speculative-decoding ceiling was a hardcoded string, and it had gone stale.** The
  `rate` line printed "(a draft of 2 can yield at most 3)" as a literal, which was true on the
  machine it was written on and stops being true the moment `--spec-draft-n-max` changes. On a
  server running depth 3 a round can yield **4**, so a rate of 1.74 is 43% of the maximum, not
  the 58% that string implies. The depth is now read per model from the child's own argv, which
  the router publishes under `status.args` on `/v1/models`, so the ceiling follows the
  configuration instead of the machine. When a server does not report a depth the parenthetical
  is omitted rather than guessed, on the principle that the tool never invents a reading it
  cannot get.

## 0.3.2

### Fixed
- **Scrolling only repainted on the refresh tick.** A keypress changed the scroll
  offset, but the frame was not redrawn until the next poll — so a wheel notch or arrow
  press could take up to `-i` seconds to appear, which reads as dropped/laggy input.
  The live loop now draws from the **current snapshot immediately** on any key that
  changes the view (scroll, pause, focus, reset), with no re-poll and no extra sparkline
  sample. `--frames` still counts refresh cycles, not repaints.

## 0.3.1

### Fixed
- **Arrow keys (and PageUp / PageDown) never scrolled.** `_readkey` read through
  Python's buffered `sys.stdin`, whose first `read(1)` slurps a whole escape sequence
  into the buffer; the following `select()` on the fd then reports "not readable" while
  the rest sits in the buffer, so `\033[A` arrived as a lone ESC plus phantom presses.
  Only single-byte keys (`j` / `k` / `G`) ever worked. Keys are now read with `os.read`
  on the **raw fd**, so `select` and the read agree — which is also what makes mouse
  reports possible.

### Added
- **Mouse-wheel scrolling** — the loop enables `\033[?1000h` + SGR `\033[?1006h` and
  scrolls three rows per notch. `--no-mouse` disables it, leaving click-drag free for
  text selection.
- **An htop-style fixed frame.** The header (title bar + the `Models` summary) and the
  footer (key hints + position indicator) are now **pinned**; only the body scrolls, so
  the top and bottom of the frame never move. `↑`/`↓` scroll a row, `space` / `b` a page,
  `g` / `G` to the ends, and the wheel scrolls three rows.

## 0.3.0

### Added
- **Several resident models at once (`--models-max N`).** A router can keep more than
  one model loaded, and each has its **own** slot set. The dashboard previously
  collected data for `loaded[0]` only, so on a two-model box the second model and all
  of its context slots were simply invisible — even though `/v1/models` reported both
  as `loaded` and `/slots?model=<id>` returned each model's own slots. It now:
  - collects `/metrics?model=` and `/slots?model=` for **every** resident model
    (and still for **no** unloaded one, because naming an idle model orders a load);
  - renders a **`Models` panel** — one row per resident model with its slot shape
    (`2 x 524,288`), how many slots are busy, its live rate and its spec-decoding
    state, plus the unloaded presets folded into a single dim line;
  - draws a **Slots panel per resident model** (titled `Slots - <id>`) plus
    per-model `Throughput` and `Speculative decoding` panels, so each model's
    context slots and rates are shown separately;
  - computes throughput, prompt-cache reuse and spec acceptance **per model**, and
    tags hints with the model id when more than one is resident.
- **`--model <id>`** watches a single model (also `$LLAMACPP_TOP_MODEL`). It refuses
  an id that is not already resident rather than loading it, so it can never evict a
  running model.
- **`m`** cycles the detail panels through the resident models (all → one → next →
  all), for a compact view when two models share the frame.

### Changed
- `--json` now includes a `resident` array (one entry per model, each with its own
  `scalars`/`slots`) and a `spec` map keyed by model id. The single-model keys
  (`scalars`, `slots`, `active`) are kept, pointing at the first resident, so existing
  scripts keep working.
- Throughput sparklines are now per model, so a model's trend is not the box total.

## 0.2.3

### Fixed
- **A terminal shorter than the dashboard dumped you at the bottom of it.** The live loop
  cleared the screen and then wrote the whole frame, so a frame taller than the terminal
  scrolled it: the header went off the top and what you were left looking at was the last
  few panels, with no way back up. It now anchors at the **top**, like `htop`, and spends
  one row on a `lines N-M of T` position indicator while there is more to see. It also no
  longer emits a trailing newline after the frame, which would scroll by one row when the
  frame filled the screen exactly and put every subsequent row in the wrong place.

### Added
- **Scrolling**: `j`/`↓` and `k`/`↑` a row, `space`/`PgDn` and `b`/`PgUp` a page, `g`/`G`
  to the top/bottom. Arrow and page keys arrive as escape sequences, so the key reader now
  consumes the whole sequence instead of seeing a lone ESC plus two phantom presses.
- **The frame is never drawn wider than the terminal.** It was floored at 72 columns
  regardless, which made a narrower terminal wrap every line — and each wrapped line costs
  an extra row, so drawing too wide made the vertical problem worse. The floor now applies
  only when there is room for it (`frame_width`).
- `viewport`, `frame_width` and `scroll_delta` are pure helpers, so the whole layout and
  key map is testable without a terminal (`TestSmallTerminals`, 15 cases). Verified end to
  end in an 18-row pty: 18 content lines drawn (no scroll), `lines 1-17 of 53 · 36 below`
  by default, `j` moves the window, `G` lands on `lines 37-53 of 53 · 36 above`.

## 0.2.2

### Fixed
- **The slots panel double counted generated tokens.** `n_prompt_tokens` is published as
  `prompt.tokens.size()` — the slot's **whole sequence, generation included** — and the
  panel added `next_token.n_decoded` on top of it. So a slot showed more context than it
  had: a live capture on a 256K window read 269,954 / 262,144 (103%) while the server was
  enforcing the limit correctly. Measured exactly against llama.cpp b12981:

  | sample | n_prompt_tokens | n_decoded | prompt + n_decoded |
  |---|---|---|---|
  | mid-generation | 255,236 | 679 | 254,557 + 679 = **255,236** ✓ |
  | mid-generation | 255,859 | 1,299 | 254,557 + 1,299 = **255,856** ✓ |
  | at release | 262,143 | — | **n_ctx − 1**, `truncated = 1` |

  The panel now reports the slot's context fill directly (`slot_context_used`), so it
  cannot read past the window. It also says plainly when an idle slot is showing the
  *last* turn's total rather than live occupancy.

- **Generating slots were labelled "prefill".** The phase came from
  `n_prompt_tokens_processed < n_prompt_tokens`, but `n_prompt_tokens_processed` counts
  only tokens **not served from cache** — reset to zero when the prompt is set up and
  incremented just for freshly processed ones (`server-context.cpp` 4299 / 4423). It read
  **21** against a 760-token prompt that had already generated **724** tokens, so nearly
  every cached-prompt request was mislabelled. Phase now comes from `n_decoded`, which is
  zero until generation actually starts (`slot_phase`).

### Added
- Regression tests (`TestSlotContextAccounting`, 10 cases) built from the live captures
  above, plus a static guard so the sum cannot return in either shape.
- An advisory warning if a slot ever reports more than its `n_ctx`. It should be
  unreachable — with context shifting off the server truncates at `n_ctx − 1` — so if it
  fires, the accounting is at fault rather than the server overrunning.

## 0.2.1

### Fixed
- **A monitor must never order a load.** In router mode `/metrics?model=<id>` and
  `/slots?model=<id>` make llama-server **load** that model, so naming one that is not
  already resident evicts whatever is. When nothing was loaded, `active_model()` and the
  poll fell back to the **first entry of `/v1/models`** — which is alphabetical, not
  preferred — so the dashboard ordered a load of an unrelated model every time it caught
  the server mid-swap. On a router running `--models-max 1` that means it silently evicted
  the production model, repeatedly, for as long as it was left running. Both now report
  "nothing loaded" and name nothing.
- Regression tests cover it (`TestNeverOrdersALoad`), including a guard that the fallback
  cannot return in either of its former shapes.

## 0.2.0

Borrowed the best ideas from the monitors that already existed (see the Prior art table
in the README) and fixed two things that were actively misleading.

### Added
- Per-slot **phase**: idle / prefill / generating, not just busy-or-not
- **Accepted tokens per draft round** — the real speedup, against its ceiling
- The **KV cache quantisation in force** (K/V), which on a unified-memory box is often
  the largest single consumer of the pool
- **Memory split**: weights vs KV + buffers vs free
- **Log tail** of the server's journal, severity-coloured
- **The age of every log line**, with anything older than two minutes dimmed
- Keyboard controls: `p` pause, `r` reset history, `q` quit
- `--unit`, `--log-lines`, `--no-log`

### Fixed
- **A 401 was reported as "unreachable"**, which sends you to check systemd for a server
  that is running fine. Failures are now classified by HTTP status, and a 401 explains how
  to supply a key.
- **The API key had to be passed explicitly**, so the first run against a server with auth
  always failed. Conventional paths are now searched automatically, and the footer names
  the file that was used.
- **The log panel showed no timestamps**, so an error from eight minutes ago looked
  identical to one happening now.

## 0.1.0

First release. Router mode as the primary case (`?model=` on `/metrics` and `/slots`),
per-draft-position speculative acceptance, vendor-agnostic hardware readings that degrade
to "unavailable" rather than lying, and `--once` / `--json` / `--raw` / `--frames`.
