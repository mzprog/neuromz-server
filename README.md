# neuromz-server

[![CI](https://github.com/mzprog/neuromz-server/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/mzprog/neuromz-server/actions/workflows/ci.yml?query=branch%3Amaster)

The server of [NeuroMZ](https://github.com/mzprog/neuromz), a neural network manager system in
C: a daemon that hosts NeuroMZ models
and runs training and inference jobs for clients over the network — in the
spirit of a database server: start it once, on a machine with a GPU or
without, and point clients at it. It speaks the
[NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol) **1**: a
binary protocol of its own over TCP (length-prefixed frames, a MessagePack
subset, an HMAC-SHA256 challenge so tokens never travel, several requests
at once, progress pushed on the same connection) — **not HTTP**: the
server has no HTTP at all. It listens on port 6769 by default (N-R-M-Z on
a phone keypad). Written in C11 like the library, with no other
dependencies.

This is neuromz-server 2.2.0, released on 2026-12-21 (2.1.0 was released
on 2026-12-13, 2.0.0 on 2026-12-02; development continues on the `2.3.0-dev` branch).

The NeuroMZ repositories:
[`neuromz`](https://github.com/mzprog/neuromz) (the library) ·
[`neuromz-cli`](https://github.com/mzprog/neuromz-cli) (the `neuromz`
program, with a remote mode for this server) ·
[`neuromz-protocol`](https://github.com/mzprog/neuromz-protocol) (the
protocol, its C library `nmzp`, the test vectors and the conformance suite)
· **neuromz-server** (this one) · `neuromz-php` (planned: a PHP client
library, through which a web application will use this server).

* **Models**: built from the program's own description (`new 2 4 1`,
  `new text 128 32:embed 32:heads=4 32:heads=4 75:out`, …; a program sends
  a preset's arguments) with the explanation of every default; uploaded
  and downloaded as `.nmz` files (in chunks, with their SHA-256); stored on
  disk and kept across restarts.
* **Datasets**: CSV, text and MNIST IDX files, uploaded once (by content
  hash) or registered from directories the configuration allows.
* **Jobs**: training with every option of the program, on the CPU or an
  NVIDIA GPU, several at once (`max_concurrent`), a queue behind them,
  progress pushed per epoch and per batch, cancel after the current batch.
  GPU jobs share the GPU within a memory cap; a job that does not fit waits
  for the others, and fails cleanly if it still does not fit alone.
* **Inference**: predict (numbers or raw float32 in, float32 out), test
  (accuracy, confusion matrix, perplexity), generate, and traces of one
  sample forward and backward for a viewer.
* **Operations**: one configuration file with environment variables and
  flags on top (`--print-config` says where every value came from); tokens
  with `read`, `train` and `admin`, proved in the handshake and never sent;
  one log line per connection, request and job event; a systemd unit on
  Linux and a native service on Windows.

A longer guide with real commands and outputs — configuration, accounts
and tokens, the queue and batches, remote training, the caches, GPU
settings, services and troubleshooting — is
[SERVER.md](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/SERVER.md) in neuromz-cli.

## Quick start

Requirements: CMake ≥ 3.21, a C11 compiler (GCC, Clang, or MSVC — Windows
natively, no WSL) and git (the library and the protocol are fetched at
pinned commits). For the GPU: the CUDA Toolkit to build the CUDA module, an
NVIDIA driver to run (see the [library's README](https://github.com/mzprog/neuromz#on-an-nvidia-gpu-cuda)).
The server links nothing of CUDA: it loads the module (`neuromz_cuda.dll`,
`libneuromz_cuda.so`) at run time from next to itself or from `[compute]
cuda_module`, and computes on the CPU where there is none, saying why.

```sh
git clone https://github.com/mzprog/neuromz-server && cd neuromz-server
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release          # add -DNMZ_CUDA=ON to build the CUDA module too
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure   # unit + integration (the conformance suite)
./build/neuromz-server                                  # Windows: build\Release\neuromz-server.exe
```

On its first start in a terminal, the server creates its tokens file with
one admin token and shows the token once (it stores only its SHA-256):

```
neuromz-server: created /home/me/.config/neuromz/tokens.conf with one admin token (it is stored hashed; keep it now):
  nmz_3f6c…
ts=2026-11-27T14:00:00Z level=info event=accounts mode=tokens users=0 tokens=0 projects=1 file=/home/me/.local/share/neuromz/accounts.json
ts=2026-11-27T14:00:00Z level=info event=store models=0 datasets=0 models_dir=/home/me/.local/share/neuromz/models datasets_dir=…
ts=2026-11-27T14:00:00Z level=info event=start version=2.1.0 build="…" protocol=1.1 library=2.1.0 library_build="…" device=cuda ...
ts=2026-11-27T14:00:00Z level=info event=listen address=127.0.0.1 port=6769 protocol=1.0
```

Then, from the [`neuromz` program](https://github.com/mzprog/neuromz-cli#remote-mode):

```sh
neuromz --host 127.0.0.1 --token nmz_3f6c… show device
neuromz --host 127.0.0.1 --token nmz_3f6c… new --preset mnist-cnn --name digits
neuromz --host 127.0.0.1 --token nmz_3f6c… -m digits train mnist --epochs 2   # uploads data/train-*-ubyte once
```

`nmz-conformance --host 127.0.0.1:6769 --token …` (from
[neuromz-protocol](https://github.com/mzprog/neuromz-protocol)) checks a
running server against the protocol.

Build options: `-DNMZ_CUDA=ON` (the CUDA module for GPU jobs, written next to
the server; the server itself is the same file), `-DNMZ_LIBRARY_REF=…` and
`-DNMZP_REF=…` (the library and the protocol are pinned to full commit SHAs
on their `2.3.0-dev` branches in `CMakeLists.txt`; another commit, branch or
tag to try one), `-DNMZ_LOCAL_PATH=../neuromz` and
`-DNMZP_LOCAL_PATH=../neuromz-protocol` (local checkouts instead),
`-DNMZS_WERROR=OFF`, `-DNMZS_SANITIZE=ON` (ASan + UBSan, GCC/Clang).

## Configuration

One INI file, read from `--config PATH`, else:

| system | file(s) |
|---|---|
| Linux | `/etc/neuromz/server.conf`, then `~/.config/neuromz/server.conf` (its values win) |
| Windows | `%ProgramData%\NeuroMZ\server.conf` |

Precedence: **defaults < file < environment < flags**. Every key has an
environment variable `NEUROMZ_SERVER_<SECTION>_<KEY>`
(`NEUROMZ_SERVER_NETWORK_PORT=9000`) and a flag `--set section.key=value`;
the common ones have short flags (`--port`, `--bind`, `--backend`,
`--models-dir`, `--datasets-dir`, `--tokens-file`, `--log-file`,
`--log-level`, `--no-auth`). [`dist/server.conf.example`](dist/server.conf.example)
is the complete file with every key, its default, its range and what it
does (`neuromz-server --example-config` prints it). A server on a GPU
machine that other machines use might say:

```ini
[network]
bind = 0.0.0.0              # every interface (no TLS yet: see "On a network")
port = 6769
max_connections = 64
idle_timeout_s = 300        # a silent connection with nothing in flight is closed
handshake_timeout_s = 10

[auth]
enabled = true
tokens_file = /etc/neuromz/tokens.conf

[compute]
backend = auto              # the GPU if usable, else the CPU
cuda_device = 0
max_vram_mb = 5000          # what all GPU jobs together may hold

[storage]
models_dir = /srv/neuromz/models
datasets_dir = /srv/neuromz/datasets
dataset_roots = /srv/data   # files under it can be registered by path
default_save = server
allowed_save = server,client
quota_per_user_mb = 2048

[jobs]
max_concurrent = 2
queue_size = 16
max_held = 1000             # a batch's jobs past the queue's limits wait, held (0 = queue_full)
max_held_per_user = 100     # held jobs per user; they count against max_queued_jobs outside a batch
keep_finished_hours = 0     # finished jobs stay until `jobs delete` (or after N hours)

[limits]
max_frame_mb = 4                     # the largest frame a client may send (files go in chunks)
max_message_mb = 256                 # a larger request or answer goes as a stream, up to this (0 = none)
max_inflight_per_connection = 8      # requests at once on one connection
max_epochs = 10000

[logging]
level = info
file = /var/log/neuromz/server.log
```

`neuromz-server --print-config` shows the effective values and where each
came from:

```
# neuromz-server: the effective configuration (defaults < file < environment < flags)
# file read: /etc/neuromz/server.conf

[network]
bind = 0.0.0.0                                   # /etc/neuromz/server.conf:2
port = 9000                                      # env NEUROMZ_SERVER_NETWORK_PORT
max_connections = 64                             # /etc/neuromz/server.conf:4
idle_timeout_s = 300                             # /etc/neuromz/server.conf:5
handshake_timeout_s = 10                         # /etc/neuromz/server.conf:6
heartbeat_s = 5                                  # default
...
```

The sections: `[network]` bind, port, max_connections, idle_timeout_s,
handshake_timeout_s, heartbeat_s, listen_backlog, shutdown_wait_s · `[auth]` enabled, mode, accounts_file,
password_iterations, max_failures, lockout_s, ip_max_failures, max_lockout_s, failure_records, tokens_file ·
`[compute]` backend, cpu_kernels, gpu_driver, cudnn_path, cuda_device,
cpu_threads, max_vram_mb, gpu_reserve_mb, gpu_uncounted_mb, idle_check_s, gpu_idle_release_minutes, max_keep_alive_minutes,
model_cache_mb, model_cache_idle_minutes · `[storage]` models_dir,
datasets_dir, cache_dir, dataset_cache_mb, dataset_roots, default_save,
allowed_save, quota_per_user_mb,
dataset_retention, model_retention, client_model_retention, sweep_s, partial_upload_hours,
version_optimizer_state · `[jobs]`
max_concurrent, queue_size, max_held, max_held_per_user, keep_finished_hours, dir, stop_wait_s,
kept_samples, batch_reserve_s, resume_interrupted, gpu_minutes_per_day · `[limits]` max_frame_mb,
max_message_mb, max_inflight_per_connection, upload_zstd_window_mb,
max_epochs, max_page, max_payload_values, max_payload_depth, generate_attempts · `[trace]` enabled,
max_events · `[logging]` level, file, audit_file. Comments start with `#` or
`;` at the start of a line; after a value only `#` (after a space) starts
one.

`[limits] max_page`, the most items in one page of a list, is 1 or more
(default 1000). A list request that asks for more gets a page of
`max_page` items and `next` for the rest, which the clients follow;
`server.info` says it (`limits.max_page`). A client of round 4a or older
asks for 1000 items in one request, and some of its lists read one page
only, so it keeps a page of up to 1000 whatever `max_page` is.
`[limits] max_payload_values` (262144) and `max_payload_depth` (32): the
most values, and the deepest nesting, of one request. An answer never
holds more than the client says it reads (those numbers unless its HELLO
says more).

`[storage] version_optimizer_state`: `newest` (the default) keeps the
optimizer's state (three times the weights with Adam) only in a model, its
newest saved version and `MODEL@checkpoint`; when a newer version is saved,
the older ones are rewritten with their weights only, unless a waiting or
running job names one. `every` keeps every version's state. A plan's parts
(`jobs.split_rows`, `split_mb`) are cut when their stage runs and deleted
after it read them: a split dataset takes its size and one part on the
disk.

**Upgrading from the HTTP stage of early development**: its HTTP-only keys
(`keep_alive_s`, `cors_origins`, `max_json_kb`, `header_timeout_s`,
`body_timeout_s`) are reported at start and ignored; `max_clients` still
works and sets `max_connections`. The size limits `[storage] max_model_mb`,
`[limits] max_upload_mb` and `max_import_mb` are gone too (the storage
quota is the only limit on what is stored), and so are `max_layer_size`
and `max_dataset_memory_mb` (models and datasets are measured against the
memory available): a file that sets them starts, with one line each
saying so. The tokens file, the models and the
datasets are used as they are (an older store's model descriptions are
rebuilt once from the `.nmz` files at the first start). Clients must speak
the NeuroMZ protocol (the `neuromz` program's remote mode does).

## Tokens and permissions

The tokens file has one line per token: `NAME PERMISSIONS TOKEN`, with
the permissions `read` (look, download, predict, test, generate, trace,
follow jobs), `train` (also create, upload, train and delete one's own
models, datasets and jobs) or `admin` (everything, on everyone's
resources), and the token as `sha256:HEX` (preferred) or in plain text.

```sh
neuromz-server --new-token alice read,train
# token (give it to the user; it is not stored): nmz_…
# line for the tokens file:
# alice            read,train       sha256:9b1f…
```

The server reads the file at start. A token never crosses the network:
the client proves it knows it with HMAC-SHA256 over the server's random
nonce and its own, keyed by the token's SHA-256 — the hash the file
keeps — and the server proves the same back
([PROTOCOL §6](https://github.com/mzprog/neuromz-protocol/blob/v1.1.0/PROTOCOL.md#6-authentication)).
That makes **the tokens file itself the secret**: whoever reads it can
authenticate as its users. **The server keeps its files to itself**:
everything it creates — the tokens file, `accounts.json`,
the audit log and the log, job files, models, datasets and the cache — is
mode 600 (directories 700) on Linux and macOS, and on Windows has a
protected access list for the server's account, SYSTEM and the
Administrators only. A rewrite or an atomic replace keeps that. At start-up
it makes private again what an older server, a copy or an editor left
readable by others, and logs a warning for each
(`message="a private file was readable by others: ..."`). A file it does
not own (a `root:neuromz` tokens file with mode 640 under systemd) is left
as the administrator set it; only when every user can read it does the log
say it is not private. On Windows that is the same as this PowerShell line
(the SIDs are SYSTEM's and the Administrators', in any language), which a
server of 2026-12-01 or later no longer needs:

```powershell
icacls C:\ProgramData\NeuroMZ\tokens.conf /inheritance:r /grant:r "$($env:USERNAME):(F)" "*S-1-5-18:(F)" "*S-1-5-32-544:(F)"
```

`--no-auth` (or `[auth]
enabled = false`) turns authentication off — only for a server nobody else
can reach; it warns if it listens beyond 127.0.0.1, and clients that hold a
token refuse such a server unless told otherwise.

## Users and projects (an admin's guide)

With `[auth] mode = users` (or `both`) the server has **user accounts**:
people log in with a name and a password, scripts with API tokens of
their own, and their models, datasets and jobs live in **projects**.

**The first admin**, on the server's machine (it reads the same
configuration as the server):

```sh
neuromz-server --create-admin root          # asks for the password twice, without echo
printf '%s\n' "$PW" | neuromz-server --create-admin root   # or one line of standard input
```

The password is never on the command line, never in a file of the
server's: the accounts file (`[auth] accounts_file`, `accounts.json` in the
state directory) keeps a salt and two keys derived with PBKDF2 (600 000
iterations, `[auth] password_iterations`). Logging in, the password never
crosses the network either (the client derives the keys and answers a
challenge, PROTOCOL §6.2). Users mode refuses to start without an admin.

**Everyday administration** is from the `neuromz` program, logged in as an
admin (a profile with `user = root`, see the program's guide):

```sh
neuromz user create alice                  # her password, twice; she gets a project "alice"
neuromz user list
neuromz project create forecasts --owner alice
neuromz grant bob trainer --project forecasts   # reader | trainer | owner
neuromz revoke bob --project forecasts
neuromz user passwd alice                  # a new password for her (she can change her own)
neuromz token create ci --scope read --user alice   # an API token, shown once
neuromz user delete bob                    # his projects and their data pass to you
```

**Roles**, per project: a *reader* lists, describes, predicts, tests,
generates, traces and downloads; a *trainer* also uploads, creates and
trains, and deletes what is their own; an *owner* does everything in the
project, sets its settings and its members. An admin is owner of every
project. A token's scope caps the role (a `read` token reads, even in its
owner's project). A project you are not a member of does not exist for
you (`not_found`).

**API tokens** belong to a user, with a scope (`read`, `train`, `admin`
for admins) and an optional expiry (`--expires-hours`); the program draws
the token and sends only its hash. They are what a script, CI or a web
application uses; a password is for people.

## Quotas, limits and retention

Settings come in three levels, **system → user → project**: the system
level is this file's values; an admin may tighten them for a user, a
project's owner for the project — never loosen them. `neuromz settings
show` prints each value and the level it comes from:

| setting | system key | |
|---|---|---|
| `quota_mb` | `[storage] quota_per_user_mb` | MiB of everything stored (a project's, and all a user stores): models with every version, client models, uploaded datasets, jobs' files, unfinished uploads, files kept for an import; 0 = no quota (the disk is the limit). The only limit on what is stored |
| `max_concurrent_jobs` | `[jobs] max_concurrent` | jobs training at once (per user, per project; the system: the workers) |
| `max_queued_jobs` | `[jobs] queue_size` | jobs waiting (per user, per project; the system: the whole queue) |
| `max_epochs` | `[limits] max_epochs` | epochs of one job |
| — | `[limits] upload_zstd_window_mb` | compressed dataset uploads: the largest zstd window, MiB (128; 0 = plain only) |
| `gpu_minutes_per_day` | `[jobs] gpu_minutes_per_day` | GPU time per user and per project per day (UTC); over it `auto` runs on the CPU and `cuda` waits; 0 = no budget |
| `max_keep_alive_minutes` | `[compute] max_keep_alive_minutes` | the longest `keep_alive` a request may ask (240; 0 = unlimited) |
| `dataset_retention` | `[storage] dataset_retention` | when datasets go |
| `model_retention` | `[storage] model_retention` | when stored models go |
| `client_model_retention` | `[storage] client_model_retention` | when `save=client` models go (default `keep`) |

```sh
neuromz quota set 2048 --user alice           # admin: alice's own limit
neuromz quota set 500 --project forecasts     # the project's owner: tighter still
neuromz settings set max_concurrent_jobs 1 --project forecasts
neuromz retention set datasets delete_after_training,ttl:168 --project forecasts
neuromz retention set client-models downloaded,ttl:12   # the project default's client models
neuromz settings set quota_mb inherit --project forecasts      # back to the level above
```

**Retention** is `keep`, or conditions any of which deletes:
`ttl:HOURS` (unused that long), `downloaded` (models: after a whole
download, with the optimizer state — `save --no-optimizer` does not count), `delete_after_training` (datasets: once a job trained on it and
none will read it). A lower level must keep every condition of the level
above (with a `ttl` as short or shorter). Nothing in use is deleted; the
server applies retention once a minute. Client models now **survive a
restart**; their retention decides when they go.

## Devices and GPU memory

`[compute] backend` is the device for requests that do not name one
(`auto`: the GPU when this build has CUDA and one is usable). Every job and
inference request may ask for `cpu`, `cuda` or `auto`;
`server.capabilities` lists the devices, their memory and why one is
unavailable. Each worker thread selects its job's device for itself, so CPU
and GPU jobs run side by side; each GPU job gets its own CUDA stream.

`max_vram_mb` caps the GPU memory all jobs together may hold (0: what was
free when the GPU started). A job that runs out of GPU memory while other
GPU jobs run goes back to the queue and runs again when it has the GPU to
itself; out of memory alone, it fails with `out_of_memory` and a message
that suggests a smaller batch. A training job is checked before it trains:
one that does not fit with other training jobs waiting behind it on its
model (the rest of a plan) waits paused instead, saying what it needs and
what is available, and the jobs after it wait (`jobs resume` runs it again,
`jobs cancel` cancels it and them). The log gives each training job's
estimate by part (`message=memory`) and, after a GPU job, what it held
(`message=memory_used`). `gpu_reserve_mb` (64) is the GPU memory kept free;
`gpu_uncounted_mb` (0) the least to count for what the driver takes beyond
the library's count (the CUDA context, cuBLAS's and cuDNN's handles): set it
from the `uncounted_peak_mb` of a measured job. `cuda_device` picks the GPU,
`cpu_threads` the threads of a CPU job (0: OpenMP's default, `OMP_NUM_THREADS` or every core), `cpu_kernels` the CPU code (`fast`, the default: the library's packed, vectorised kernels; `reference`: its reference loops, bit for bit).
`gpu_driver` the GPU code of requests that name none (`native`, the default; `cudnn`: NVIDIA's cuDNN 9
for the convolutions, 2–4× faster on large ones — the library's docs/DESIGN.md has the guide — where
cuDNN is installed, `cudnn_path` naming its directory if it is not on the search path); a request or
job chooses with `gpu_driver` (`neuromz --gpu-driver cudnn ...`), and `neuromz show device` tells
which is the default and whether cuDNN is there.

**The GPU is given back when idle**, as Ollama's `keep_alive` does:
after `[compute] gpu_idle_release_minutes` (default 5; 0 = never) without
a GPU job, request or chat session (a chat session on the GPU keeps its
model there until it ends), the server releases what it holds on the card — the
CUDA context, every worker's stream, cuBLAS handle and buffers — and the
next GPU job starts them again (a second or so). A request's `keep_alive`
(`neuromz --keep-alive 30m ...`) keeps the GPU loaded that long after it
ends, for a series of jobs; the setting `max_keep_alive_minutes` (system
`[compute] max_keep_alive_minutes`, default 240; users and projects may
lower it) bounds it. `neuromz release` (an admin) releases it now
(refused while chat sessions hold it); `neuromz show device` says what
the server holds, how long it has been idle and when it will be released.

**Models stay loaded for inference**: `predict`, `test` and
`generate` take a recently used model from memory instead of reading its
file again, so GPT-2 small's first token comes in a fraction of a second
instead of after ~5 s. `[compute] model_cache_mb` (default 2048; 0 = off)
bounds the memory (the least recently used go first; a cached model keeps
its parameters only, 482.6 MiB for GPT-2 small) and
`model_cache_idle_minutes` (default 30) frees a model nobody used for that
long (a request's `keep_alive` keeps it longer). A model is read again
after any write — an upload, an overwrite, a training job — so no request
sees an old version, and a cached model is only handed to a request that
may read it. The GPU's idle release gives back the cached models' GPU
copies too. `neuromz show server` prints the cache (models held, MiB,
hits); a remote `generate` says whether the model came from memory.

**What the server keeps idle never causes a refusal**: before a request or
job is refused for memory, the server gives back what nothing uses — on the
GPU the per-thread states of requests that ended and the cached models' GPU
copies, on the host the cached models no request uses — and the check
looks again; the log says so (`event=memory message=reclaimed`). An open
chat session's model and cache, a running job and a request in progress
keep theirs: a pass that does not fit beside them is still refused.

Every thread that computes on the GPU (each request runs on a thread of
its own) uses a *per-thread GPU state*: a CUDA stream, a cuBLAS handle and
buffers, ~8 MiB. They are as many as threads compute at once and are
reused by the next threads (from a pool in the library); `show device`
prints their number and memory, and the log has a line
`event=gpu message=held ... thread_states=N ... held_mb=X` after every GPU
job and whenever the number changes. A number that keeps growing with the
requests is a leak: on Windows, a state left on the card by every
finished request fills it until Windows pages the card to system memory
("shared GPU memory" in the Task Manager) and training crawls.

## Datasets parsed once, columns and windows

A CSV dataset is parsed **once**: the first job that reads it turns it
into a table and writes it to `[storage] cache_dir` (default
`datasets_dir/.cache`) as `SHA256.f64.nmzd`, named by the content, so the
same file uploaded twice, or into two projects, is parsed once. Tables
stay in memory up to `dataset_cache_mb` (default 1024; least recently
used first out; 0 = read the `.nmzd` copy for each job); after a restart
the copy is read in binary. The copy goes with the last dataset of its
content. On a dataset of 3,500 rows × 2,005 columns (60 MB),
a whole call on a known dataset (`train FILE --epochs 1`, a tiny model)
went from 1.35 s to 0.08–0.09 s against a server on the same machine, of
which 0.07 s is the epoch itself: the job spends 5–13 ms on its data. The
log's `event=job message=timing` line splits every training job's time
(since 2.3.0 with `evaluating_s` and `validating_s`, the passes that
measure its epochs, and `train_host_mb`, the training's memory), and the
program's `NEUROMZ_TIMING=1` splits the client's side. A job of one epoch,
such as each stage of a long plan, measures its loss and accuracy as it
trains, so it makes no evaluating pass (`measured_in_training` in its
result).

Clients may also upload `.nmzd` themselves (`neuromz pack`, format
`nmzd`, checked whole before it is stored), version 2 too: columns kept
as float64 (`pack --f64-columns`, capability `nmzd-f64`). A CSV's numbers
that float32 cannot hold exactly (prices such as 2650.123) stay in double
precision in the parsed copy, and windows are scaled from the double
values, so a CSV and its float64 `.nmzd` give the same windows. For large
series, `.nmzd` is the better upload: the server reads it without parsing,
and it is smaller. 864,000 rows of six price columns: 45 MB of CSV parsed
in 1.0 s, 41 MB of `.nmzd` (`pack --f64-columns auto`) read in 0.09 s on
the same machine. Jobs and `models.test` choose
**columns** by name, index or range (`inputs`, `targets`) and cut
**windows** from a series on the server (`window`: size, stride, horizon,
a series column, per-window `minmax`, `zscore` or `last` scaling), so one
uploaded series serves every experiment. Windows are cut from one copy of
the series when each batch needs them: memory is the series and one
batch, not the windows. A dataset is measured before it is made (for
windows: the series and their targets) against the memory available, and
`show server` reports that with the datasets the jobs hold now.

## Jobs, storage and the save policy

**One run over several datasets** (`jobs.train` with `datasets`: the
program's `train a.csv b.csv` or `train @months.txt`), in a new order each
epoch with `shuffle_files` and `seed`, with one schedule (`lr_steps`), one
validation and one early stopping over the whole run; `normalize_from`
fits the input normalization on a dataset you choose. **Predict and
importance jobs** run in the same queue: `jobs.predict` writes every row's
predictions (and with `with_targets`, the targets, loss and accuracy) to a
CSV that `jobs.output` downloads — on the GPU when it has one — and
`jobs.importance` measures permutation importance. They read the model,
never write it.

Jobs wait in a queue (`queue_size`, and each user's and project's
`max_queued_jobs`; more get `queue_full`, but a **batch is accepted
whole**: its jobs past the limits are `held` and join the queue in order
as places free, up to `max_held_per_user` per user and `max_held`
server-wide; `batches.create` with `jobs` refuses a batch that would not
fit whole) and run up to `max_concurrent`
at once, taken **round robin between users** within each user's and
project's `max_concurrent_jobs`. A cancel stops a running job after its
current batch. Clients follow a job with `jobs.subscribe` (numbered events
kept with the job, live batch events) and read the queue a page at a time
(`neuromz jobs list`, `show progress-status`); jobs can be grouped in
**batches** (one per file, say) whose progress adds up.

**The queue survives restarts** (`[jobs] dir`, one file per job): queued
jobs are queued again; a job that was running — the server crashed, or
stopped — is queued again by itself when its model and data are unchanged
since it started (the run gives what it would have given), and otherwise
waits as `interrupted` for `neuromz jobs retry ID`. A clean stop
(SIGTERM, the service's stop) interrupts running jobs after their batch
and writes nothing for them, so they resume. Finished jobs stay listed
until they are deleted (`neuromz jobs delete ID`, `neuromz batch delete
B`; a project's trainers delete their own, its owners every one), or for
`keep_finished_hours` when that is set above 0. A job is `preparing` while it reads its model and data
(the time so far is in `jobs show`), then `running`; a GPU budget counts
from there. Predict jobs report rows done, importance jobs passes.

**The jobs folder** holds, for each job, `ID.json` (its record), `ID.events`,
a predict job's `ID.out.csv`, and while a training job runs `ID.progress`:
its record as each epoch left it, written without waiting for the disk
(2.3.0). A clean stop removes `ID.progress`; after a sudden stop (a crash,
a power cut) the server reads the newer of the two at its next start.
**Going back to an older server** (2.2, or a 2.3.0-dev one from before
`ID.progress`): stop this one, then delete the jobs folder's `*.progress`
files before the older server starts. The folder is `[jobs] dir`, by
default `jobs` in the state folder: `rm /var/lib/neuromz/jobs/*.progress`
for the service on Linux, `del "%ProgramData%\NeuroMZ\jobs\*.progress"` on
Windows.
An older server never reads them, so nothing is lost but the progress of a
job running at a sudden stop since its last synced write, which the older
server cannot see anyway: the job goes on from its checkpoint. Without the
step, an older server that deletes such a job leaves its `ID.progress`
behind for good. This server ignores and removes an `ID.progress` that is
not of the job of its `ID.json`, so one left behind is never read as a later
job of the same id.
Jobs on one model run in the order they were submitted: a later one waits
(`jobs show`: "waiting for j124"), and when an earlier training job fails or is
cancelled the same owner's later training jobs on that model are cancelled, saying which job (other
users' jobs, and predict, test and importance jobs, run on the model as it is).

**Uploads resume.** The bytes of an upload the client marks resumable (the
program does, against a server with `upload-resume`) are written to
`datasets_dir/.partial/` as they arrive; after a dropped link the next
upload of the same file starts where the server is
(`datasets.upload_offset`), and the whole file is checked against its
SHA-256 at the end. Unfinished uploads are deleted after 24 hours
(`[storage] partial_upload_hours`).

Models live in `models_dir` as `NAME.nmz` with `NAME.meta.json` (owner,
version, times, the description) and survive restarts; datasets in
`datasets_dir`. Writes go to a temporary file that is renamed into place,
so a crash never leaves half a model. Each request says where a trained
model goes, within `allowed_save`: `save=server` keeps it in the store
(counted in the project's and the owner's `quota_mb`), `save=client` keeps
it for the client to download (apart from the store, until its retention
deletes it; it survives restarts). Training always updates the model it
trains, as a new version; a stored model stays in the store. A request with
`output_model` trains a copy under that name instead (kept as `save` says)
and leaves the model as it was. Each project has its own directories (`.projects/NAME/`); the
project `default` is the directories themselves.

## From tokens mode to users mode, without losing data

A server in tokens mode (the tokens file, as until now) moves to users
mode in place; its models, datasets and tokens stay. With the server's
own account (on Windows, an administrator's console with the service's
configuration):

1. **Back up** the state directory (models, datasets, the tokens file,
   `server.conf`). Nothing below deletes anything, but this is the moment.
2. **Stop the server** (`systemctl stop neuromz-server`, or `sc.exe stop
   NeuroMZServer` / the Services console). Running jobs are interrupted
   and resume after the start.
3. **Set the mode** in `server.conf`: `[auth] mode = users` (only
   accounts and their API tokens) or `mode = both` (accounts, and the
   tokens file as it is). `both` is the gentler step: nothing that works
   today stops working.
4. **Create the first admin** with the same configuration:
   `neuromz-server --config PATH --create-admin NAME` (the password is
   asked twice). It owns the project `default`, which is the existing
   store.
5. **Start the server.** At the first start in users or both mode, every
   token of the tokens file becomes a user of the same name (an admin if
   the token was), its token one of that user's API tokens — the **same
   token, which keeps working** — and a member of `default` with the role
   its permissions gave (train → trainer, read → reader). The log says
   `imported from the tokens file` for each; the audit log has
   `token_imported`. Models and datasets stay where they were, in the
   project `default`, owned as before.
6. **Check** from a client: the old profile (`token = ...`) still works
   and `neuromz models list` shows the models; `neuromz --user NAME show
   server` logs the admin in.
7. **Give people passwords**: `neuromz user passwd laptop` (as the admin)
   gives the imported user a password; then their profile can say
   `user = laptop` instead of `token = ...`. Delete the imported token
   (`neuromz token delete imported --user laptop`) once no profile uses it.

Going back is `mode = tokens`: the tokens file works as before and the
store is untouched (data made in other projects stays in their
`.projects/` directories until users mode comes back).

## Running as a service

**Foreground** (the default, also what the services run): logs to stderr
or `[logging] file`; Ctrl+C or SIGTERM stops it cleanly (running jobs stop
after their current batch; connected clients get `shutting_down`).

**Linux, systemd**: [`dist/neuromz-server.service`](dist/neuromz-server.service)
runs it as the user `neuromz`, with models and datasets under
`/var/lib/neuromz` (systemd's StateDirectory) and the tokens file in
`/etc/neuromz`. The file's header has the full installation; in short:

```sh
sudo install -m 755 build/neuromz-server /usr/local/bin/
sudo useradd --system --no-create-home --shell /usr/sbin/nologin neuromz
sudo install -D -m 644 dist/server.conf.example /etc/neuromz/server.conf
neuromz-server --new-token admin admin          # put its line into /etc/neuromz/tokens.conf (mode 640, group neuromz)
sudo install -m 644 dist/neuromz-server.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now neuromz-server
journalctl -u neuromz-server -f
```

At a stop the server waits for the running jobs' current mini-batch (and their save), then up to
`[jobs] stop_wait_s` for subscriptions and `[network] shutdown_wait_s` for connections; systemd kills it
after the unit's `TimeoutStopSec` (60 s). When server.conf makes those waits longer, or a mini-batch
takes long, give systemd more than their sum in a drop-in (an update of the unit file keeps it):
`sudo systemctl edit neuromz-server`, then `[Service]` and `TimeoutStopSec=300`. A job killed in
the middle resumes from its last checkpoint at the next start.

**Windows, a native service** (from an administrator's PowerShell):

```powershell
.\neuromz-server.exe --new-token admin admin        # put its line into C:\ProgramData\NeuroMZ\tokens.conf
.\neuromz-server.exe --install-service              # NeuroMZServer, starts with Windows (LocalSystem)
sc.exe start NeuroMZServer
.\neuromz-server.exe --uninstall-service            # stops and removes it
```

The service reads `%ProgramData%\NeuroMZ\server.conf` (or the file given
with `--config` at installation) and logs to
`%ProgramData%\NeuroMZ\server.log` unless `[logging] file` says otherwise.
A service has no console to show a new token on, so it needs the tokens
file to exist (`--new-token` prints the line to put in it).

## On a network

The protocol has no TLS yet (it is planned as STARTTLS in the handshake):
tokens never travel, but models, data and answers are readable — and
alterable — by anyone on the path. The server listens on 127.0.0.1 by
default. To serve other machines:

* **On a trusted network** (a home or lab LAN): `bind = 0.0.0.0` and a
  firewall rule for the port, e.g. on Windows (Private networks only):

  ```powershell
  New-NetFirewallRule -DisplayName "NeuroMZ server" -Direction Inbound -Protocol TCP -LocalPort 6769 -Action Allow -Profile Private
  ```

  on Linux with ufw: `sudo ufw allow from 192.168.1.0/24 to any port 6769 proto tcp`.

* **Anywhere else, through an SSH tunnel or a VPN**: keep `bind =
  127.0.0.1` and reach the port through the tunnel:

  ```sh
  ssh -N -L 6769:127.0.0.1:6769 user@gpu-box        # then: neuromz --host 127.0.0.1 ...
  ```

  or put the machines on a WireGuard or Tailscale network and bind to its
  address. A reverse proxy for HTTP (nginx, Caddy) does not apply: there
  is no HTTP; a TCP-level TLS terminator (stunnel, HAProxy in `mode tcp`)
  works with a client that tunnels the same way.

## Security

* Tokens: never sent (an HMAC challenge with fresh nonces from both sides;
  no replay; the server proves the key back), hashed at rest, compared in
  constant time against every entry, never logged, created and shown only
  on a terminal. The tokens file is what to protect (see above).
* Passwords (users mode): never sent and never stored. The client runs
  PBKDF2-HMAC-SHA256 and answers a challenge; the server keeps a salt,
  StoredKey and ServerKey (SCRAM's design), which do **not** log anyone in
  if the accounts file is read (unlike the tokens file) — but let the
  reader guess passwords offline at PBKDF2's cost, and, with a recorded
  login, log in as that user: keep `accounts.json` readable by the
  server's account only. An unknown user name gets the same kind of answer
  as a wrong password, with a salt of its own that never changes, so names
  cannot be found out; five failures lock a name (existing or not), twenty
  an address, for `lockout_s` doubling each time, at most `max_lockout_s`
  (a day; locks are in memory, for `failure_records` names and addresses).
  Logins and admin actions are in the audit log (`audit_file`).
* **What is not protected**: there is still no TLS. After the handshake
  the traffic (models, data, answers, a password's *verifier* when an
  admin sets it) is readable and can be changed on the path. Use the
  server on a trusted LAN, through an SSH tunnel or a VPN; set passwords
  over the tunnel, or with `--create-admin` on the machine itself.
* Strict limits, checked before memory is committed: frames (from their
  header, before the payload is read: 64 KiB in the handshake,
  `max_frame_mb` after), requests and answers larger than a frame, as
  streams (`max_message_mb`; a request's size against it and the memory
  available before its first byte), payloads (the protocol's MessagePack
  subset, at most 262 144 values, 32 levels), uploads (their `size` against the
  quotas and the disk before the first byte, written to disk as they come,
  their SHA-256 at the end),
  connections (`max_connections`), requests in flight per connection,
  the handshake and idle timeouts, epochs, trace events, storage per user
  and per project (`quota_mb`: the only limit on what is stored). Memory
  has no fixed limits: the library measures a model from its description
  or file, training and a dataset before anything is allocated, against
  the memory available (MemAvailable, the available physical memory, the
  GPU's free memory), and refuses what does not fit with what it needs and
  what is available; an absurd description is refused, never wrapped.
* Names of models and datasets are checked before they become file names:
  `[A-Za-z0-9._-]`, no separators, no `..`, no Windows device names — so no
  path traversal. Datasets registered by path must lie under a
  `dataset_roots` directory after resolving links.
* Every input is validated before it reaches the library; the frame and
  payload parsers (the protocol's `nmzp`) are fuzzed under ASan + UBSan in
  CI, the conformance suite sends malformed, truncated and hostile frames,
  and the integration test fuzzes the live server with mutated frames.
* Users with `train` can make the server compute (that is what it is for):
  give it to people you would let use the machine.

## Logs

logfmt, one line per connection, request and job event (`level=info`),
flushed at once:

```
ts=2026-11-27T14:02:00Z level=info event=connection session=c3 ip=192.168.1.30:52144 user=alice permissions=read,train auth=hmac-sha256 project=default client=neuromz-cli/2.0.0
ts=2026-11-27T14:02:00Z level=info event=request session=c3 id=4 user=alice op=jobs.train result=ok bytes=612 ms=1.8
ts=2026-11-27T14:02:00Z level=info event=job id=j7 state=running project=default model=digits dataset=mnist-train device=cuda save=server user=alice attempt=1
ts=2026-11-27T14:02:31Z level=info event=job id=j7 state=succeeded project=default model=digits dataset=mnist-train device=cuda save=server user=alice attempt=1
ts=2026-11-27T14:05:12Z level=warn event=connection session=c4 ip=10.0.0.9:40118 error=unauthorized message="the token is not valid"
```

The client sees its `session` in the handshake's WELCOME.

## The protocol

[PROTOCOL.md](https://github.com/mzprog/neuromz-protocol/blob/v1.1.0/PROTOCOL.md)
specifies it byte by byte. In short: a 12-byte frame header (`length,
type, flags, reserved, request id`, little-endian), MessagePack payloads,
the greeting / hello / welcome handshake with HMAC-SHA256 proofs, then
requests — `health`, `server.info`, `server.capabilities`, `server.release`;
`models.create`, `list`, `describe`, `delete`, `upload`, `download` (whole, or the structure alone), `parameters`,
`predict`, `test`, `generate`, `generate_stream`, `trace`;
`datasets.upload`, `upload_offset`, `register`, `list`, `describe`,
`delete`; `jobs.train`, `predict`, `importance`, `list`, `status`,
`cancel`, `delete`, `retry`, `subscribe`, `model`, `output`;
`batches.*`, `users.*`, `tokens.*`, `projects.*`, `settings.show`, `set` —
answered in any order, files in DATA frames closed by END with their
SHA-256, errors with stable numeric codes.

Sizes of data are 64-bit (2.3.0, capability `wide-sizes`, PROTOCOL.md
§4.5): a shape, a count of rows, samples, parameters or mini-batches, an
index, in a request or in what the server keeps, is read and kept whole.
A NeuroMZ 2.2 program (or an older 2.3.0-dev one) keeps some of them in 32
bits, so the server sends such a size past 2^31 − 1 only to a client whose
HELLO says `"wide_sizes": true`; to any other, the request that would carry
one is refused with `payload_too_large` ("the answer's "batch" is
4294967301, past 2^31-1 (2147483647), which this client cannot read: the
client's HELLO did not say wide_sizes"), and a subscription or a stream ends
with it. A request that changes something is refused before it changes
anything ("… nothing was changed; …"), when it carries such a size itself
or when its answer would: the server is left as it was. That covers a model's description (`models.list`, `describe`,
`create`, `set`, …: its parameters, input shape, outputs, image sizes,
training steps, a layer's parameters, the mini-batch and sequence length),
predictions' shapes and classes, a test's samples and confusion counts, a
generation's window, attempts, a chat turn's `reused` and `cached`, the
counts of `models.gates`, `attention` and `survival`, a trace's events and
its lines' steps and shapes, `models.parameters`' shapes, a step's and a
gradient check's counts, and a job's mini-batches, rows, samples and
warnings (its status, a list, a batch's progress, its events and live
progress). Byte sizes of files and streams and times are not sizes in this
sense: every 2.x reads them in 64 bits. `models.parameters`' stream and `models.survival`'s
`n_keep` keep their 32-bit layout while every number fits; past that they
carry 64-bit numbers and say `"wide": true`, for a client with `wide_sizes`.

## Tests

* `unit` — the configuration parser and its precedence, the HTTP stage's
  keys, tokens, key ids and proofs, names and paths; settings inheritance
  and tightening, the retention grammar and every retention condition,
  quotas per project and per user, the queue's state machine across an
  in-process restart (117 checks).
* `integration` — the server as a separate process on a random port: the
  protocol's conformance suite against it (48 areas, among them bad magic,
  versions, HTTP, wrong tokens, replayed proofs, oversized, truncated and
  unknown frames, interleaved requests, aborts, upload integrity,
  disconnects in streams, the idle timeout), then malformed input (bytes
  that are not frames, HTTP, a slow handshake, a 4 GiB frame, random
  bytes), oversized models, many clients at once, eight requests in flight
  on one connection, jobs at once (never more than `max_concurrent`),
  cancelling, a restart (server and client models and datasets survive, an
  older store's metadata is rebuilt), the log, and a fuzz phase of mutated
  frames (`NMZS_FUZZ`, default 300) after which the server must still
  answer (293 checks, the suite's 48 areas among them).
* `accounts` — users mode: a tokens-mode store migrated, password logins,
  fake salts for unknown names, the lockout, isolation between users,
  roles, settings and quotas, API tokens, a password change, the audit
  log, batches, 2 000 jobs read in pages, a crash and a clean stop in the
  middle of the queue, `jobs.retry`, a silent server noticed by the
  heartbeat, the conformance suite with a password login, and a fuzz phase
  of the new handshake and operations (`NMZS_IT_JOBS` sets the number of
  jobs; 111 checks).
* `gpu` (label `gpu`; skipped without a GPU) — jobs on the GPU, a CPU and a
  GPU job at once, GPU memory reported, generation on the GPU.
* `example_config` — the server reads `dist/server.conf.example` without an
  error (`--print-config --config dist/server.conf.example`); the unit test
  checks that what `--example-config` prints parses and gives the defaults.
* `tests/downgrade.sh NEW_SERVER OLD_SERVER CLI DIR EXAMPLES` (by hand: it
  needs an older server) — a job stopped suddenly and cleanly on this
  server, deleted on an older one: what it leaves in the jobs folder, a
  later job of the same id read back as itself, and the step above for a
  downgrade leaving nothing behind.

CI (GitHub Actions) builds with warnings as errors on GCC, Clang and MSVC,
runs everything under ASan + UBSan on Linux (with a longer fuzz phase and
the protocol's fuzzer), compiles the CUDA build on Linux and Windows, and
the protocol's CI runs its conformance suite against this server.

## Layout

```
src/main.c      flags, start-up, shutdown       src/conn.c    the listener: handshake, frames, uploads, a thread per request
src/config.c    the configuration schema        src/api.c     the operations of the protocol
src/auth.c      tokens and their proofs         src/jobs.c    the job queue: states, scheduling, the API
                                                src/jobs_files.c   the job and batch files on disk
                                                src/jobs_run.c     one job run by a worker
                                                src/jobs_batches.c batches, subscriptions to events
src/accounts.c  users, API tokens, projects,    src/settings.c settings: system -> user -> project, retention
                logins, locks, the audit log
src/store.c     models and datasets on disk     src/work.c    every call into the library
src/plat.c      threads, files (Win32 / POSIX)  src/service.c the Windows service, the port file
src/build.c     the build id
src/log.c       logfmt lines                    src/dcache.c  datasets parsed once
src/mcache.c    models kept loaded              tests/        unit, integration (+ conformance, fuzz), accounts, gpu
dist/           the example configuration, the systemd unit
docs/DESIGN.md  the principles behind it, and why
```

Changes: [`CHANGELOG.md`](CHANGELOG.md). License: MIT — see [`LICENSE`](LICENSE).
