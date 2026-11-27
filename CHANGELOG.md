# Changelog

All notable changes to neuromz-server. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The server is 0.x
until the web client has used it; the protocol it speaks has its own
version ([neuromz-protocol](https://github.com/mzprog/neuromz-protocol)).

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

[0.1.0]: https://github.com/mzprog/neuromz-server/releases/tag/v0.1.0
