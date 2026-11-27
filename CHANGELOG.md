# Changelog

All notable changes to neuromz-server. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The server is 0.x
until the web stack (through the PHP client) has used it; the protocol it speaks has its own
version ([neuromz-protocol](https://github.com/mzprog/neuromz-protocol)).

## [0.2.0] — 2026-11-27

The server of the NeuroMZ protocol **2.0** (neuromz-protocol 2.0.0), on
the NeuroMZ library 2.2.0. **HTTP is removed completely**: the server's
only listener is protocol 2, a binary protocol of its own over TCP; it
answers an HTTP client with a protocol error and closes. Clients must speak
protocol 2 (`neuromz` 2.3.0 or later). Design: [`docs/DESIGN.md`](docs/DESIGN.md)
S1–S21.

### Added
- **The protocol 2.0, all of it**: the greeting (magic, version, nonce,
  capabilities), the HELLO checked by its HMAC-SHA256 proof against the
  tokens file's SHA-256 keys, and the server's own proof in WELCOME;
  frames read and checked from their header; a thread per request, so a
  connection carries several requests at once and gets their answers in
  any order; uploads collected from DATA frames and checked against their
  END (size and SHA-256), the size refused before the first byte when it is
  too large; downloads and traces in DATA frames with their END;
  subscriptions to jobs (numbered events replayed with `after`, live batch
  events, PING when quiet, ABORT to unsubscribe); ABORT of uploads and
  downloads; PING and PONG; idle and handshake timeouts; errors with the
  protocol's numeric codes.
- Inputs as raw float32 (`bin`) for `models.predict` and `models.trace`;
  outputs as float32 with their shape.
- Configuration: `[network] max_connections`, `idle_timeout_s`,
  `handshake_timeout_s`; `[limits] max_frame_mb`,
  `max_inflight_per_connection`.
- Tests: the integration test drives the server with protocol 2 —
  malformed frames, HTTP, a slow handshake, a 4 GiB frame, eight requests
  in flight on one connection, a 0.1 store's metadata, mutated frames;
  the conformance suite (25 areas) runs against it.

### Changed
- The tokens file is unchanged, but it is now the secret of the handshake
  (its hashes are the keys): keep it readable by the server only.
- Times in answers are ints (seconds since 1970); the store's metadata
  keeps the model descriptions encoded (`desc_mp`); a 0.1 store is
  described afresh once at the first start.
- `[network] max_clients` is now `max_connections` (the old name still
  works).
- The log has a line per connection (its session, user, permissions,
  client, or why it was refused) and request lines with the operation and
  its result.

### Removed
- HTTP/1.1, CORS, Server-Sent Events, bearer tokens on requests.
- `[network] keep_alive_s`, `cors_origins`, `[limits] max_json_kb`,
  `header_timeout_s`, `body_timeout_s` (reported and ignored when a 0.1
  file still has them).

## [0.1.0] — 2026-11-27

The first version: the reference server of the NeuroMZ protocol 1.0.0, on
the NeuroMZ library 2.2.0. Design: [`docs/DESIGN.md`](docs/DESIGN.md)
S1–S19.

### Added
- **The protocol 1.0.0, all of it**:
  - server information, health and capabilities (devices, GPU memory,
    presets, save policy, limits);
  - models: built from the program's description, uploaded and downloaded
    as files, listed and deleted;
  - datasets: uploaded, or registered under allowed roots;
  - training jobs with progress as Server-Sent Events and cancellation;
  - predict, test, generate and trace;
  - `save=server|client` within the configured policy.
- **An embedded HTTP/1.1 server** on the protocol's own parser, with no
  third-party code: keep-alive, chunked bodies, CORS for configured
  origins, a time limit for heads and bodies, and `max_clients`.
- **Jobs**:
  - a queue (`queue_size`) with `max_concurrent` worker threads, each on
    its job's device (CPU or CUDA);
  - GPU memory shared under `max_vram_mb`: a job that runs out beside
    others runs again alone, and fails cleanly if it still does not fit;
  - a cancel stops a job after its current batch;
  - finished jobs are kept for `keep_finished_hours` (in memory only).
- **Storage**: models and datasets on disk with metadata and atomic
  writes. Models survive restarts. Client models are temporary. Quotas per
  user.
- **Configuration**:
  - an INI file with environment variables and flags on top
    (defaults < file < environment < flags);
  - the default paths of each system, including systemd's StateDirectory;
  - `--print-config`, which shows where every value came from;
  - `--example-config` and [`dist/server.conf.example`](dist/server.conf.example).
- **Security**:
  - bearer tokens stored as SHA-256 hashes and compared in constant time;
    permissions `read`, `train` and `admin`;
  - `--new-token`; a first admin token is created only on a terminal;
  - strict size and time limits, including `max_layer_size` and
    `max_model_mb` for model descriptions;
  - names checked before they become file names;
  - binds to 127.0.0.1 by default; TLS through a reverse proxy, as
    documented.
- **Running it**: a foreground mode; a systemd unit
  ([`dist/neuromz-server.service`](dist/neuromz-server.service)); a native
  Windows service (`--install-service`, `--uninstall-service`).
- **Logs**: logfmt, with one line per request and one per job event.
- **Tests**:
  - unit tests;
  - an integration test that runs the protocol's conformance suite against
    the live server, plus malformed HTTP, oversized models, concurrent
    clients and jobs, cancellation, the save policy, restart persistence,
    the log and a fuzz phase;
  - GPU jobs (ctest label `gpu`).
- **CI**: GCC, Clang and MSVC with warnings as errors; ASan + UBSan on
  Linux; CUDA builds on Linux and Windows.

[0.2.0]: https://github.com/mzprog/neuromz-server/releases/tag/v0.2.0
[0.1.0]: https://github.com/mzprog/neuromz-server/releases/tag/v0.1.0
