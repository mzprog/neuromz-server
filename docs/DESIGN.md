# neuromz-server — design

How the reference server of the [NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol)
is built, and why. Each rule is stated once, in its topic. The protocol's rules are in
neuromz-protocol's `PROTOCOL.md` and `docs/DESIGN.md`, the library's in
[neuromz](https://github.com/mzprog/neuromz)'s `docs/DESIGN.md`, the program's in neuromz-cli's
`docs/DESIGN.md`. "The protocol" is protocol 1.

Contents: [Shape](#shape) · [Process, threads and connections](#process-threads-and-connections)
· [Configuration](#configuration) · [Authentication and private files](#authentication-and-private-files)
· [Accounts, projects, roles and settings](#accounts-projects-roles-and-settings)
· [Validation and limits](#validation-and-limits) · [The store: models](#the-store-models)
· [The store: datasets and uploads](#the-store-datasets-and-uploads)
· [Retention and quotas](#retention-and-quotas) · [Jobs](#jobs)
· [Inference, the model cache and generation](#inference-the-model-cache-and-generation)
· [Devices and GPU memory](#devices-and-gpu-memory)
· [Logging, audit and the build id](#logging-audit-and-the-build-id)
· [Services and platforms](#services-and-platforms) · [Tests](#tests)
· [Versions, branches, pins and checks](#versions-branches-pins-and-checks)
· [Not yet done](#not-yet-done)

## Shape

```
          clients (neuromz --profile, neuromz-php, nmz-conformance)
                    │  the protocol: frames on one TCP connection
   ┌────────────────▼─────────────────────────────────────────────┐
   │ conn.c    listener; a thread per connection: handshake       │
   │           (HMAC proofs), frames, uploads; a thread per       │
   │           request (max_inflight_per_connection)              │
   │ api.c     the operations: validate → run → answer            │
   │   ├─ store.c    models_dir / datasets_dir (atomic files)     │
   │   ├─ dcache.c   parsed datasets   mcache.c  loaded models    │
   │   ├─ work.c     every library call; a net per job/request    │
   │   ├─ derive.c   datasets.derive (a textual CSV join)         │
   │   └─ jobs*.c    queue → max_concurrent workers → events      │
   │ accounts.c  settings.c  auth.c  private.c  build.c           │
   │ config.c  schema: defaults < file < env < flags              │
   │ log.c  plat.c (Win32 / POSIX)  service.c (Windows)           │
   └────────────────┬─────────────────────────────────────────────┘
                    │  libneuromz (CPU; CUDA as a module loaded at run time)
```

Sources stay flat in `src/`; the queue is `jobs.c` (state, scheduling, start-up, API),
`jobs_files.c` (files), `jobs_run.c` (a worker's run), `jobs_batches.c` (batches, subscriptions),
sharing `jobs_internal.h`.

## Process, threads and connections

- **One process, threads, the library linked in.** Jobs and requests run in threads, each with its
  own `nmz_net` (nets are never shared between threads: the library's DESIGN, threads). One process
  shares the CUDA context and its memory cap, and makes queue, progress and cancel plain memory
  operations. The price: a library crash takes the server down (the service manager restarts it;
  models on disk are safe). Worker processes would need IPC, a CUDA context each (hundreds of MiB
  per job on a 6 GB card) and a second progress and cancel.
- **Our own listener on the protocol's library:** `nmzp_frame_next` and `nmzp_decode`, one parser
  for server, program and conformance suite, fuzzed once; no third-party code, no HTTP.
- **A thread per connection, a thread per request, both bounded.** Only the connection's thread
  reads its frames (no input locks). Each REQUEST runs in its own thread, so answers go out in any
  order (PROTOCOL.md, requests). An upload's DATA is collected by the reader and the request starts
  once END checks out (resumable and compressed uploads write as they come). A frame holds the
  reader while it is handled: a disk that holds back a write (seconds, while another large file is
  written) holds it too, so a connection that uploads has a thread that sends PING every second
  while the reader is held (PROTOCOL.md §10), and the client waits. Frames go out whole
  under the send lock (interleaved, never mixed); a request's last frame frees its id before it is
  sent. `max_connections` (more get `too_many_connections` instead of a greeting) and
  `max_inflight_per_connection` (more get `too_many_requests`). No event loop: a server has tens of
  clients, not thousands. A closing connection aborts its requests (subscriptions and downloads at
  once, a computation runs to its end) and waits for them before the socket goes.
- **Lock order.** Store and jobs locks before the accounts lock; settings are read before the
  store's lock, never under it; the device lock `g_devmu` before the model cache's lock.

## Configuration

- **One schema, four layers, provenance.** Every key is a table row (section, key, type, default,
  range or choices, help) read by the INI parser, the environment
  (`NEUROMZ_SERVER_<SECTION>_<KEY>`), the flags (`--set section.key=v` and short ones), validation,
  `--print-config` and `--example-config`, so they cannot disagree. Precedence defaults < file <
  environment < flags; each value remembers its source. `dist/server.conf.example` is the printed
  example, regenerated when a key is added; tests check it loads and gives the defaults.
- **Default paths.** Linux `/etc/neuromz/server.conf`, then `~/.config/neuromz/server.conf`; Windows
  `%ProgramData%\NeuroMZ\server.conf`. State in `~/.local/share/neuromz` (root: `/var/lib/neuromz`;
  systemd's StateDirectory when set) or `%ProgramData%\NeuroMZ`.
- **Network keys.** `[network] max_connections` (`max_clients` accepted), `idle_timeout_s`,
  `handshake_timeout_s`; `[limits] max_frame_mb` (one frame; files travel in chunks),
  `max_message_mb` (a larger request or answer as a stream of its map) and
  `max_inflight_per_connection`. Durations end in `_s`. Keys of the old HTTP server
  (`keep_alive_s`, `cors_origins`, `max_json_kb`, `header_timeout_s`, `body_timeout_s`) are reported
  at start and by `--print-config`, then ignored, so old files keep working.
- **Compute keys**, process-wide, set before any job or request:
  - `cpu_kernels = fast | reference` (fast) for every CPU job and request; `server.capabilities` says
    which. The teaching views (`models.trace`, `models.step`, `models.gradcheck`, `models.survival`,
    flagged `OP_REFERENCE` in `api.c`'s table) always run on the reference loops, on the request's
    thread only, as the program's do.
  - `cpu_threads` (0 = OpenMP's default: `OMP_NUM_THREADS` if set at start, else every core) goes to
    `nmz_threads_set` and wins over `OMP_NUM_THREADS` (setting that in `main` is too late: the
    OpenMP runtime read it at load). Reported as the cpu backend's `threads`. Built with OpenMP when
    available (`NMZ_OPENMP`, ON). With several CPU jobs, set it to cores / `max_concurrent`.
  - `gpu_driver = native | cudnn` (native; `cudnn_path` for cuDNN's directory): the server's jobs
    (MLPs, recurrent nets, Transformers) have no convolution, and cuDNN is a 1 GB dependency.
  - `max_ram_mb`: the host memory the library may hold for all jobs (its own count of tensors and
    work space); training that needs more is `out_of_memory` before its first step.
  - `cuda_module`, `max_vram_mb`, `gpu_reserve_mb`, `gpu_uncounted_mb`, `gpu_idle_release_minutes`, `max_keep_alive_minutes`,
    `model_cache_mb`, `model_cache_idle_minutes`: see their topics.

## Authentication and private files

- **No TLS yet; 127.0.0.1 by default.** The token never travels, but the rest is readable and a
  reverse proxy cannot help (no HTTP): the README shows an SSH tunnel and a VPN. The server warns
  when authentication is off on an address other machines can reach.
- **The tokens file:** `NAME PERMISSIONS TOKEN` lines, the token as `sha256:HEX` or plain (hashed
  when read), read at start (changes need a restart). Started in a terminal without one, the server
  creates it with an admin token shown once; a service, systemd (whose journal would keep it) or
  redirected stderr gets an error saying how (`--new-token` prints a token and its line).
- **Its hashes are the handshake keys:** `SHA-256(token)` is the HMAC key `K`, so the server never
  sees a token. A HELLO's key id is matched against every entry and the proof compared in constant
  time, never stopping at the first difference or match; unknown key id and wrong proof get the same
  `unauthorized`; the server proves the key back (`proof_s`). The file is token-equivalent.
- **Passwords:** users have verifiers (salt, iterations, StoredKey, ServerKey: PROTOCOL.md, password
  login). The server never runs PBKDF2 at login; `--create-admin` does, once, with the password from
  the terminal (twice, no echo) or a stdin line, never the command line (`ps` shows it). Unknown
  names get fake salts from a secret in the accounts file.
- **Lockout** in memory per name and address (`max_failures` 5, `ip_max_failures` 20) for
  `lockout_s`, doubling per lockout in a row, at most `max_lockout_s` (a day); a restart clears it, the
  trade for not writing a file on every failure. `failure_records` (1024) names and addresses are
  remembered at once, the one unused longest forgotten first.
- **The server's files are its own** (token hashes authenticate). POSIX: umask 077 at start, so
  files are 0600 and directories 0700 (the library's writes included); `plat_fopen` for writing sets
  0600 on the open file, so rewrites, appends and atomic replaces are private even if the old file
  was not. Windows (`win_private`): a protected DACL with full control for the process's user
  (LocalSystem for the service), SYSTEM and Administrators, inherited inside directories, set on
  every directory and file the server creates and on a replace's temporary file (an existing file
  keeps its entries); otherwise Windows inherits the parent's (`BUILTIN\Users:(RX)`, `Authenticated
  Users:(M)`).
- **Start-up fix** (`private_files_fix`): configured directories (models, datasets, cache, jobs; not
  the state directory, which a test's server must not touch) and files (tokens, accounts, audit,
  log) readable by others are made private, with a warning per file and a count per directory. A
  file owned by another user (`root:neuromz` 640) is left alone, and reported only when every user
  can read it.

## Accounts, projects, roles and settings

- **Three modes** (`[auth] mode`): `tokens` (the tokens file only), `users` (accounts with passwords
  and API tokens), `both`. Users mode does not start without an admin.
- **One accounts file** (`accounts_file`, JSON, rewritten whole and atomically on every change):
  users, verifiers, API tokens (SHA-256, scope, expiry), projects, members, settings, the fake-salt
  secret. Tens of users; one file to back up and protect.
- **Projects are directories:** `.projects/NAME/` under the models and datasets directories (client
  models under `.client/`); `"default"` is the directories themselves, so a pre-project store needs
  no file moved and tokens mode still reads it. Names cannot start with `.`.
- **Importing the tokens file** in users or both mode, once (names remembered): each entry becomes a
  password-less user (admin for an admin token) whose API token has the same key (it keeps working),
  member of `"default"` (train → trainer, read → reader, admin → owner). The first admin owns
  `"default"`. In tokens mode every token is a member of `"default"` by its permission.
- **Each new user gets a default project**; a deleted user's projects and data pass to the admin who
  deleted them, so deleting a user never deletes data.
- **Every request in a project, checked once:** `api_project()` takes the request's `"project"`,
  else the session's default; `not_found` for a non-member, `forbidden` below the role (reader to
  read, trainer to write); it sets a per-thread project for dataset lookups. Changing or deleting a
  thing needs its owner, the project's owner or an admin. Job errors carry `details.job`.
- **`server.info`** adds `role` (in the request's or default project, `role_project`) and `usage`
  (bytes owned) beside `admin`, for the program's short `show server`; the full limits and
  capabilities are for `--full` or an admin.
- **Settings: three levels, the strictest wins.** One table in `settings.c` (quota, concurrent and
  queued jobs, epochs, GPU minutes, longest `keep_alive`, three retention policies).
  The system level is the configuration (`quota_per_user_mb`, `max_concurrent`, `queue_size`,
  `max_epochs`, `gpu_minutes_per_day`, `max_keep_alive_minutes`, retention keys);
  users and projects store theirs in the accounts file, accepted only within the level above. A
  project's chain runs through its owner; a request obeys the stricter of project and user. A stored
  value above a later, stricter configuration is ignored, not rejected, so a start never breaks.

## Validation and limits

- **Validate before the library:** frame sizes (from the header, before the payload), payloads (the
  protocol's subset, 262 144 values, depth 32), an upload's size before its first byte and its
  SHA-256 at END, types, names, permissions, ownership, ranges (epochs ≤ `max_epochs`, a
  non-negative seed, sample indices, float32 inputs in whole samples, generation counts and lengths,
  trace events ≤ `[trace] max_events`), a dataset's format at upload (content when loaded). The
  library's own checks remain and their messages pass through.
- **No fixed limits (2.3.0).** Text the server keeps or sends (messages, job texts, names of columns,
  option values, lines of its files) has memory of its own and is never cut: the only bound is a
  failed allocation (`out of memory`), and an `ERROR` larger than the frame the client takes is
  shortened to fit it (`...`), as it could not be sent otherwise. What stays fixed is the protocol's
  (PROTOCOL.md's numbers for the reference server) or a format's (a 32-bit frame length:
  `max_frame_mb` ≤ 4095; zstd's window ≤ 2^31: `upload_zstd_window_mb` ≤ 2048), and a path's
  length, the system's (4096 bytes, Linux's `PATH_MAX`). Timings and table sizes that are a choice
  are keys: `listen_backlog`, `shutdown_wait_s`, `idle_check_s`, `sweep_s`, `partial_upload_hours`,
  `stop_wait_s`, `max_lockout_s`, `failure_records`. The other keys have no upper bound but an int's;
  the keys that are sizes (MiB, rows, mini-batches, events: `T_I64` in `config.c`) are 64-bit and
  have none but an int64's (`max_message_mb` was at most 4096).
- **Sizes are 64-bit (2.3.0, PROTOCOL.md §4.5, capability `wide-sizes`).** Every size of data the
  server keeps, reads or computes is `int64_t` (shapes, rows, samples, parameters, mini-batches,
  indexes) or `size_t` (bytes), never `long` (32-bit on Windows); an `int` stays for ranks, kinds,
  flags, epochs and counts of layers, heads or files. A request's sizes are read whole (past an
  int64, or negative where none is allowed: refused as before); a tensor's shape is checked against
  the bytes sent before anything is allocated for it, so `[1, 2^31+2]` with 8 bytes is a bad request,
  never a tensor of 2^31 values. Sizes leave through `api_size` and `api_size_item` (beside
  `nmzp_mw_kint`), which note on the request's thread the first past 2^31 − 1 (or below −2^31);
  maps kept encoded (a model's description, a job's result, an event's data) are scanned as they go
  (`api_size_scan`; a job's times, byte sizes, seeds and codes are not sizes: `k_not_sizes`). Before
  an answer, a stream's head or a generation's END goes out, the note is checked against the
  connection's HELLO (`conn_wide_sizes`): a client without `wide_sizes` gets `payload_too_large`
  naming the size instead. A request that changes something (`OP_CHANGES` in the table of
  operations) from such a client is checked before it does: `api_run` scans its arguments (byte
  sizes, offsets, seeds, times and settings' values are not sizes: `k_request_not_sizes`), and the
  places that commit check what the answer will carry first (`api_commit_check`: a model's
  description in `put_model`, a renamed model's, a job's before it is cancelled, paused, resumed,
  moved or retried, a plan's rows before its jobs, a derived dataset's rows, the length `models.set`
  and the events `models.step` answer), so a refused request leaves the server as it was. A
  subscription checks its head, each event (scanned) and each live batch
  event, and ends with the refusal at the first that does not fit. Work that notes sizes for an
  answer of another thread (a model described for the store, a job's state event) keeps the
  request's own note aside (`api_size_take`, `api_size_again`). The files keep their format —
  numbers as they are — so an older 2.x server reads what this one writes while the sizes fit.
  Two answers hold 32-bit sizes in their bytes: `models.parameters`' stream (u32 rank, shape and
  columns kept) and `models.survival`'s `n_keep` (int32). They keep that layout while every number
  fits; past it, 64-bit numbers and `"wide": true` in the answer (`api_param_head`, `api_keep_bin`),
  which only a client with `wide_sizes` gets, the size note refusing the rest first.
- **One storage limit: the quota.** Nothing else bounds what is stored: no largest model, upload or
  imported file. Everything a user stores counts against their `quota_mb` and the project's
  (`store_use_of`: models with every version, client models, uploaded datasets, jobs' files,
  unfinished uploads, files kept for an import), each file once; with no quota the disk is the
  limit. A transfer of known size is refused before its first byte (`store_room`), and a write is
  checked again when it is stored; the error gives the size, the use and what is free. Uploads go to
  disk as they arrive (an upload's own file, or a resumable one's), never whole into memory.
- **The machine's limits are measured, not configured.** The library measures before it allocates:
  a model from its description or file (its layers shaped, nothing allocated), training (gradients,
  the optimizer's state, a batch's activations) before the first step, a model's first pass on a
  GPU, a dataset before its arrays, each against the memory available where it runs (MemAvailable,
  the available physical memory, the GPU's free memory from CUDA); what does not fit is
  `out_of_memory` with what it needs and what is available. `server.info`'s limits give
  `memory_available_mb`; `server.capabilities`' `datasets` (`held`, `mb`, `peak_mb`, `available_mb`,
  `windows: "lazy"`) is printed by `show server`.

## The store: models

- **Names are file names, writes are atomic.** `models_dir/NAME.nmz` plus `NAME.meta.json` (owner,
  storage, version, times, description, `write_seq`, `job`, `upload_sha256`). Names pass
  `nmzp_name_valid` before joining a directory (no traversal by construction). Files are written to
  a temporary name and renamed under the store's lock: readers see old or new, never half.
  (2.3.0, `no-fixed-limits`) A name has no fixed length: `store_name_check` bounds one by the file
  system's limit for a file name in its folder (`plat_name_max`: `pathconf(_PC_NAME_MAX)`, 255 on
  Windows) less the longest suffix the store adds (a model's `@checkpoint.meta.json`, 21; a
  dataset's or a version's `.meta.json`, 10; a project or a user: the smaller of the models' and the
  datasets' room), `invalid_name` saying both lengths. Name buffers are `NAME_N` (the system's
  `NAME_MAX` + 1). A temporary file whose name would be too long takes a short one (`.PID.K.tmp`,
  the store's `.HEX.tmp`); an upload's partial file names `#SHA` of the name when project, user and
  name do not fit together. Tags, token names and the HELLO's client and version are text of any
  length.
- **Client models** (`save=client`) live in `models_dir/.client/` per project, keep metadata and
  survive restarts (a restart must not lose a user's models); retention deletes them.
- **Metadata is JSON**, for people too; the description is kept as MessagePack (`desc_mp`, hex) and
  spliced into answers, so a listing loads no model. JSON-text descriptions of an older store are
  rebuilt from the `.nmz` files once, at start-up.
- **Writers claim.** A job writing its model (`save=server` training, or training a client model)
  claims it (see the model queue); a claimed model cannot be deleted or overwritten. A training job
  always writes the model it trains (2.2.0): `save` never turns it into another model. To train from
  one model into another, `output_model` copies it at submission, and the job trains the copy.
- **`upload_sha256`** is the SHA-256 of the bytes `models.upload` received, kept with that version;
  every other write clears it. Clients skip uploading an unchanged file (capability `model-dedupe`).
- **An upload is checked as it is read, then kept as sent**: the library reads the whole file
  without holding its values (`nmz_net_load_structure`: layout, every length, the CRC), the
  description comes from that structure, and the file is moved into place (copied by
  `nmz_file_copy` when the rename crosses file systems); it is loaded when a request uses it.
  Uploading GPT-2 small peaks at 8 MB (1.9 GB when it was loaded and re-saved).
- **`job`** is the training job that wrote the current version (a `save=server` result or a
  `save=client` copy); an upload, `new` or `reinit` clears it; a step or `set` keeps it.
- **Saved versions are records `MODEL@LABEL`.** A training job given `as` also stores the net under
  `MODEL@LABEL` (replacing that label) as its own record and file, so every reader (describe,
  download, the cache, predict/test/importance jobs) works unchanged and, the model queue being
  keyed by name, `abc@stage1` never waits behind `abc`'s training. Operations that change a model
  refuse `@` (`jobs.train` as its model too); `@` is valid in file names on Linux and Windows.
  Versions count against the quota.
- **Renaming a model renames its versions:** `models.rename NAME NEW` moves `NAME` and every
  `NAME@*` to `NEW` and `NEW@*`, all or nothing under the store's lock: every record is checked
  first (owner, claim, no model of a new name), the files are moved (`rename`, or copy and remove
  across file systems), each moved back if a later one fails, then the metadata is written under
  the new names and the old names' cached copies are dropped. `save` places them (`server` moves a
  client model into the store). A job that uses any of them makes it `conflict`, as for a delete.
- **Deleting a model deletes its versions:** `models.delete NAME` removes it and every `NAME@*`, all
  or nothing (owner and claims checked under the store's lock first); `NAME@LABEL` removes one.
  `latest` stores the newest version (by `updated`, then `write_seq`, a store write counter, so
  same-second versions keep their order across restarts) as a new version of `NAME` (quota, cache
  and claim checks; its `job` kept); with no version left NAME is deleted. A queued, held, preparing
  or running job of any type naming what would go makes it `conflict`, naming the job.
- **Model operations** (capability `model-ops`). `models.step` loads the file (not the cache: it
  changes the model), runs the program's step (a training-mode pass, gradients, clipping as
  configured, one update, the loss again in evaluation mode, the update's size; events only when
  asked) and writes in place: same version number, new cache stamp, `upload_sha256` and `downloaded`
  cleared. A step is not a version; the saved optimizer state lets the next continue. `models.set`
  (training settings, normalization as `jobs.train` reads them; `length`, `temperature`, `end`) is
  in place too; `models.reinit` is a new version. These writers refuse with `conflict` while a
  training job of the model waits or runs, then claim the model (`step-…`, `set-…`, `reinit-…`) for
  the request, so nothing races the write. `models.gradcheck` and `models.trace` (`last_only` for
  the program's `compare`) only read.
- **Work runs where the model is** (capability `model-inspect`): `models.gates` and
  `models.attention` compute the library's statistics of a character model over a text
  (`nmz_net_gate_stats`, `nmz_net_attention_stats`) on the request's device and answer the numbers,
  never the model, so the program's `show gates` and `show attention` of a server's model print
  what they print for a model of its own. Without a text they read the model's training data:
  the dataset of the job that wrote its current version (`store_model_job`, `jobs_dataset`), the
  first characters as the program takes of its file. Only `models.download` sends a model.
  Traces too (capability `trace-views`): `models.trace` and `models.step` with `view` make the
  program's pass from its sample (`nmz_net_trace_pass`) and send the lines its views print
  (`nmz_explain_trace`), `models.survival` a comparison's numbers; every value goes only to `--out`.
- **`models.create`:** `--data NAME` takes a CSV's vocabulary from its fields (the library knows
  rows by their header, as datasets are stored as `NAME.data`); the structured form takes `length`,
  `temperature`, `end` and `dataset` (the vocabulary's, `--vocab`) and answers `line` for a text
  model.
- **Structure without weights** (capability `model-structure`): `models.download` with
  `"parameters": false` sends the structure (`NMZ_SAVE_STRUCTURE`) from a temporary file, not a
  whole download for retention (GPT-2 small: 1.1 MiB instead of 476); the file is copied without
  its values (`nmz_file_copy`), never loaded: 5 MB at most for GPT-2 small, as for `"optimizer":
  false`, describing stored files and restoring a version; `models.parameters` streams
  chosen layers (whole, or the first `max_columns` per row); an unknown layer is `bad_request`.
- **Resumable downloads:** `models.download`, `jobs.model` and `jobs.output` start at `offset`; the
  head has the whole file's SHA-256.

## The store: datasets and uploads

- **Files and paths:** `datasets_dir/NAME.data` plus metadata, or metadata alone for a registered
  path (resolved, links included, kept under a `dataset_roots` entry). Formats include `nmzd`.
  `datasets.list` `sha256` filters by content hash.
- **Parsed once, keyed by content** (re-reading a 70 MB CSV cost 2.4 s against 0.03 s of training).
  The first job on a CSV writes the library's table to `cache_dir` as `SHA256.f64.nmzd` (`.nmzd`
  version 2); tables stay in memory (LRU within `dataset_cache_mb`, one in use never dropped) and
  each job builds its own dataset from the shared table. One copy serves every name and project with
  that content. It stays undecided (first row also as text), so a job decides its header as the CSV
  loader would, with the same floats. It is derived data: outside quotas, removed with its content's
  last dataset. `cache_dir` defaults to `datasets_dir/.cache`, so a test naming its datasets
  directory stays out of the state directory.
- **Float64 columns:** numeric columns float32 cannot hold exactly (prices like 2650.123) stay
  double and windows scale from them, also from the parsed copy. A float32-only copy (`SHA.nmzd`) is
  not read and is removed. Uploaded version-2 files are checked whole. Capability `nmzd-f64`.
- **Resumable uploads** go to `datasets_dir/.partial/` as they arrive, one file per project, user,
  name, SHA-256 and size joined by `+` (no name has it), so a dropped link loses nothing, even
  before the keepalive (about 25 s) notices. A resume takes the file over: a claim under one lock
  names the writer; the old request's next DATA ends in `conflict`; the new one truncates to its
  `offset` and appends. `datasets.upload_offset` reports held bytes. At END the file is read back,
  checked and stored; a wrong hash is `integrity_error` and drops the bytes, as ABORT does; files
  not resumed within `partial_upload_hours` (24) are swept. On Windows partial files open with `FILE_SHARE_DELETE`, so
  a takeover can remove a file the old connection holds. Without `resume`, uploads stay in memory.
- **Compressed uploads** (`"encoding": "zstd"`, capability `upload-zstd`) are decoded per DATA frame
  into the request's data or partial file; END checks the wire's SHA-256 (a whole upload naming
  `sha256`, the decoded bytes'). Bounds: `size - offset` decoded bytes (`integrity_error`), a window
  of `[limits] upload_zstd_window_mb` (128, rounded down to a power of 2; `payload_too_large`),
  zstd's worst case of compressed bytes, one frame ending at the size. A decoder holds the window or
  the file, whichever is smaller. `0` takes plain uploads only and drops the capability.
- **Derived datasets** (`datasets.derive`): a new name, `from` (a CSV dataset) and a column file.
  The join is textual: both need a header; each column replaces the same-named one or is appended;
  fields are written as read; row counts must match. Stored like an upload (own file and SHA-256, so
  caches and resume checks see a new dataset; quota and retention apply). The source is never
  written, so queued jobs, resumes and hashes stay valid. CSV only (`.nmzd` would need its binary
  columns rewritten).
- **Windows of a series are cut per batch:** materialised windows let 4096 MiB hold only ~74,000
  windows of 200 bars × 72 features, and real series have millions of bars. Lazy windows (one copy
  of the columns, window starts, targets) serve everything: training (one or several files),
  validation, test, `test --out`, predict jobs, importance (permuting while cutting), single samples
  (`predict --sample`, `trace`), bit for bit as materialised ones. GPU jobs cut on the GPU (about
  15× faster per epoch); a lazy dataset is never resident on the device.
- **`window.val_rows`** names the validation dataset's window-end column (default `window.rows`), so
  one bar file with two masks is both data and `--val-file`. Capability `val-window-rows`.
- **A text model's `csv` dataset is rows:** `inputs` and `targets` name the columns; the model's
  context limits a row.

## Retention and quotas

- **Nothing is deleted by itself unless configured.** A policy is `keep`, or conditions any of which
  deletes: `ttl:HOURS` since last use, `downloaded` (a whole download of the current version), for
  datasets `delete_after_training` (a training job used it, none will read it). Nothing in use goes.
  `dataset_retention`, `model_retention`, `client_model_retention` default to `keep`, written
  out (one way: `ttl:24` for a day; no hidden hours) and checked when the server starts, as a
  policy that could not be read would act as `keep`. `downloaded` is never the client
  default: a client model trained per shard and saved between shards must not vanish at its first
  download. Users and projects may only make policies stricter.
- **The sweep** runs once a minute (`[storage] sweep_s`). Objects say when they go (`expires`, `deleted_when_downloaded`,
  `deleted_after_training`). Partial uploads go after 24 hours (`partial_upload_hours`; nothing a user can see or use).
- **Quotas:** `quota_mb` (system `quota_per_user_mb`; per user with `settings.set user`), checked
  per project and per user. `storage.usage` sums a user's model and dataset records and their jobs'
  files (record, events, predicted rows; read from disk when asked). Versions count, parsed copies
  do not.

## Jobs

- **Types:** `jobs.train`, `jobs.predict`, `jobs.importance` share queue, scheduling, limits,
  devices, persistence and events: a million-row evaluation cannot be one synchronous request and
  belongs where the model and GPU are. Predict and importance claim no model. Predicted rows are a
  CSV in the jobs directory (`jobs.output`, removed with the job); an importance result is a map in
  the job. A multi-dataset training job keeps the names in its request.
- **Validation datasets:** `validations` (read like `datasets`, also after a restart; `validation`
  is the first, for older clients), each held against deletion while the job lives, read as a single
  validation set (own `val_rows`, own windows) and joined into the job's copy; `validation_sha` is
  the hash of their hashes.
- **One file per job** in `[jobs] dir`: `ID.json` (job and request, rewritten and synced at each
  state change and checkpoint), `ID.progress` (2.3.0: the same record as a running job's epochs and
  sample texts change it, written whole and renamed into place without a sync, so that short
  epochs do not wait for the disk; both carry `writes`, and at start-up the newer is read, an
  `ID.json` without `writes` alone; it goes when the job stops running), `ID.events` (numbered
  events, appended, so a long job never rewrites a growing file), `ID.batch.json`. Ids keep counting across restarts. Finished jobs stay until `jobs.delete`, or
  `keep_finished_hours` when positive (default 0); a batch goes with its last job.
- **Restarts:** queued jobs reclaim their models and datasets. A job found running (a crash) or
  interrupted by a stop is re-queued when its model version and dataset SHA-256s (a hash of hashes
  for several) are unchanged (`resume_interrupted` turns it off). Otherwise it is `interrupted`,
  reason in its error, until `jobs.retry`. A training job re-queued so goes on from
  `MODEL@checkpoint` when that checkpoint is its own (`store_model_job`): the epoch after a whole
  epoch's checkpoint, else the checkpoint's epoch at its batch (`resume_epoch`, `resume_batch`; the
  library skips the batches done and puts the schedule where it was); without one it runs from the
  start. `resumed` (times, epoch, batch) is in the job; `jobs.retry` always starts again.
- **Cancel:** a flag makes `on_batch` return non-zero and the library stops after the batch. A
  queued or held job ends `cancelled` at once. A cancelled training job writes its finished batches
  by the save rules (PROTOCOL.md, jobs). A running or preparing job asked to stop shows `cancelling`
  (stored state unchanged). Setup checks for a cancel after the model, between datasets and before
  validation; one big dataset is read to the end (the parser cannot stop). An importance job stops
  between passes and ends `cancelled` with its whole repeats (`stopped`).
- **Stop:** a server stop (SIGTERM, service stop) interrupts running jobs after their batch and
  writes nothing, so it takes at most a batch and they resume (importance reruns); queued jobs stay
  queued. A job preparing at a stop also ends `interrupted`, never `failed`.
- **Preparing, then running:** `preparing` (event and log line) while model and data are read;
  `running` at the first computation, with `setup_s` in the record. Every "started, not finished"
  check (cancel, concurrency, stop, restart, deletion, project deletion) counts both.
- **The model queue:** a job waits behind earlier unfinished jobs on the same project and model
  (`model_ahead`), saying "for jN (an earlier job on model M)", while other models' jobs run. A
  writer claims the model at submit if free (readers hold none); else the ending writer hands the
  claim straight to the next (one step under the store's lock); a job reaching the front unclaimed
  claims it or fails with the reason. A failed or cancelled training job cancels the model's next
  waiting training job ("job jN, ahead of it on model M, failed: ..."), and so on down the queue: a
  curriculum's next stage depends on it. Predict, test and importance jobs only read and still run.
- **Stages back to back** (`train --stages`, or any training jobs queued on one model): a training
  job that saved its model keeps the net, on the GPU with its device copies, for the model's next
  waiting job when that is a training job for the same device, not paused and not to run alone. Its
  worker reserves that job (other workers pass it by) and takes it next; if the model's current
  version is still the one saved, the job starts from the kept net without reading the file or
  uploading the weights again (logged `the model as job jN left it, still in memory`, timing
  `model=memory`). Anything else (a version saved since, another job taken first, a stop) frees it.
  The net is the one the file holds (weights, the optimizer's state, the random state), so the
  result is that of stages run one at a time. While a job trains, the next training job's tables
  (CSV or `.nmzd`: datasets, validations, the normalization source) are read into the dataset cache
  on a thread of its own, looked for again every 0.5 s while the job trains; then that thread makes
  the job's datasets from them, as the job's own read would (its request: columns, windows, limit,
  header), with a windowed dataset's per-window scales (`nmz_dataset_window_scales`), held and
  counted like a job's, each when it fits in the memory available. When the job ends, they go to its
  worker if it runs the next job (a kept net's stage), else they are freed; that job's reads take
  them by dataset, content hash, limit, header and kind (timing `data=prepared`), and the rest are
  freed after its setup. Between three stages of a windowed forecaster on a GTX 1660 Ti the GPU's
  idle time went from about 1.3 s to 0.14–0.22 s with the tables read ahead, then to 34 ms with the
  datasets made ahead (the series' upload and the job's setup).
- **Order and pause:** a waiting job's place is `order`, its sequence number until `jobs.move` puts
  it halfway between the job it goes before and the one ahead (or below all for `first`), so ids,
  listings and files keep creation order. The model queue, the fair turn's tie-break and the cascade
  read `order`; a started job stays ahead of its model's waiting jobs, so a move never runs two jobs
  of one model. `paused` keeps a waiting job (and its model's later jobs) from starting. Both
  persist. A running job cannot be paused (that is `jobs.cancel`).
- **Fair scheduling:** next is the oldest job of the user who waited longest since one of theirs
  started (round robin), among jobs whose user and project are below `max_concurrent_jobs`; on the
  GPU a job that ran out of memory beside others runs alone. A queued job says why it waits
  (`waiting`). Queue limits: `queue_size`, the project's and the user's `max_queued_jobs`.
- **GPU minutes** per UTC day, per user and project (`gpu_usage.json` in the jobs directory): over
  `gpu_minutes_per_day`, `auto` runs on the CPU and `cuda` waits for the next day (a `cuda` request
  is `budget_exceeded`). The clock starts at `running`, so reading files (once 191 s for 66 CSVs) is
  never charged; a job failing while preparing costs nothing.
- **Held jobs** (capability `queue-hold`): a batch is accepted whole; its jobs past the queue limits
  are `held` (persisted), `waiting` naming the limit, and do not count as queued. `promote()` moves
  them into the queue, oldest first, as room allows, wherever room may appear or a job is placed:
  before every scheduling pass, when a job starts preparing, after a cancel (all workers may be
  busy), in the minute sweep (raised limits), at the end of a restart's restore (logged `the queue
  after the restart`, `promoted=`), and before placing a job, so a later job never passes a held one
  of the same user and project. An owner and project whose oldest held job does not fit is skipped.
- **Held limits:** `[jobs] max_held` (1000) server-wide and `max_held_per_user` (100), so one sweep
  cannot take every place; held jobs count against `max_queued_jobs` for jobs outside a batch, so
  holding never makes room for plain jobs. Past them, or without a batch, `queue_full`; `max_held =
  0` turns holding and the capability off. To refuse a batch whole, `batches.create` takes `jobs`:
  if queue room plus hold room (less other batches' reservations) is smaller, it is `queue_full`,
  naming how many fit; otherwise hold room is reserved for 10 minutes (time to submit) and its jobs
  within that number skip the per-user and server-wide checks (`expected`).
- **A held job is a waiting job:** `jobs.cancel` ends it (with its owner's later training jobs on its model);
  `batches.cancel` ends the batch's queued and held jobs in one step under the lock and wakes the
  workers; deleting is `conflict`; `jobs.retry` places the same way; it keeps its place in the model
  queue and may be handed the claim. A server without holding reads `held` as `failed`: cancel held
  jobs before downgrading.
- **Deleting finished jobs and batches** (`jobs.delete`, `batches.delete`), so finished work does
  not crowd listings: an admin, or a trainer of the project who owns the job or the project (never a
  reader). Unfinished or subscribed jobs are `conflict`; a batch goes only when all its jobs
  finished and the caller may delete each (else `forbidden`, naming an owner). Files go too.
- **Events:** `state`, `epoch` and `end` events are encoded once (MessagePack), numbered and
  replayed to late subscribers (`after`); `batch` events are live, at most four a second per
  subscription. A subscription ends with `end`, or `cancelled` on ABORT; a quiet one gets a PING
  every 30 s. At shutdown jobs are freed after their subscribers leave (`[jobs] stop_wait_s`, 10 s at most). `jobs.status` `history`
  copies the stored epoch events.
- **Counts are real:** an epoch's mini-batches are counted before the run (`0/N`, not `0/?`);
  `batches_done` and totals are 64-bit (a 32-bit `long` overflows on Windows); a batch's total
  includes predict and importance. Predict is the library's `nmz_net_predict_dataset` (passes of
  256 rows, so numbers match one call; on a GPU the inputs stay there), reports rows (`unit` `rows`)
  and checks for cancel and stop every 16,384 rows; importance reports passes.
- **A training result** has `early_stopped`, `target_loss`, `norm_fit_rows`, `train_samples`,
  `val_samples` (lazy windows too) and `val_random` (item validation rows are random), and
  `measured_in_training` (2.3.0): a job of one epoch measures loss and accuracy as it trains, with
  no pass over the training data after it and no copy of its weights as the best epoch's (the
  library's). The job file has the key only when it is true, so every other job is written as
  before and a file without it (any older one) is a job that made the pass.
- **Plans** (`jobs_plan.c`, capability `train-plans`): a `jobs.train` with `stages` (one stage per
  dataset) or `split` becomes one batch of training jobs on the model, each from the one before.
  With `split`, a dataset larger than `[jobs] split_mb` (10) or, for a CSV, `split_rows` (10 000;
  the "tensor too large" failure was past that) is cut into stored datasets `NAME.p01` ...: text
  at line ends, CSV rows with the header repeated in each (a part whose SHA-256 is stored already
  is reused). The stages share one schedule: each gets `schedule_from` and `schedule_span`, its
  share of the plan by bytes, so the warmup happens once and the decay runs to the end of the
  last stage (`nmz_train_opts.schedule_from/span`). Labels are `stageN`, N going on from the
  largest stored `@stageN` of the model and of its queued jobs (plans are serialized by their own
  lock), or the request's `labels` / `as` (the last stage's). A stage that cannot be queued cancels
  the ones queued before it. The answer is the plan (stages, how each dataset was cut) and the jobs.
- **Samples:** `sample` (a prime) makes a training job of a text model generate `sample_length`
  (200; 2.3.0: any number, it was at most 4000) characters with seed 1 after each epoch, or at the end of a plan's stage,
  outside the lock; the newest 10 are kept in the job (`sample`) and sent as `sample` events. A
  failed generation is logged and training goes on.
- **Checkpoints:** every `checkpoint_every` epochs (the request's, else `[jobs]`, default 0), and
  every `checkpoint_minutes` (the request's, else `[jobs] checkpoint_minutes`, default 30; 0 none),
  also between an epoch's batches, the callback, outside the lock, stores `MODEL@checkpoint` (a
  read-only version); a failed save is logged and training goes on (`checkpoint_epoch`,
  `checkpoint_batch`, `checkpoint`). `checkpoint_batches` (2.3.0) adds one every N mini-batches.
  By the clock or the mini-batches none after the last epoch (the job's own save follows);
  `checkpoint_every` writes one there too, as protocol 1.2 says.
- **Checkpoints hold their position** (2.3.0). Inside an epoch the batch callback asks the
  library (`nmz_train_checkpoint_request`), which calls `on_checkpoint` at the update's end with
  the queue drained. The callback sets the net's program data (`nmz_net_set_app_data`) to
  `{"job","epoch","batch","batches"}` and stores the file, so the weights, the library's own
  position (the `resume` section) and the job's are one file, replaced in one rename. At an
  epoch's end the batch is the epoch's last (the next epoch from its start). The job's file keeps
  `checkpoint_epoch`/`checkpoint_batch` too, for a checkpoint of 2.2 (no program data). After a
  restart (`restore`, `resume_point`) a working job with a checkpoint resumes at epoch 1 and
  `resume_batch` -1 unless its file names it with a position; `run_job` then reads the
  checkpoint's program data (`checkpoint_position`): this job's, it goes on there; another job's,
  it runs from the start; none (2.2), the job file's position when the checkpoint's metadata
  names this job, else from the start.
- **A stage's result in its file** (2.3.0). The job's final save sets the program data to
  `{"job","done":true,...}` with its result (17 digits). A train job found working at a restart is
  `restarted` (persisted); its run first reads the model's file (`found_result`): when the file
  names this job as done, the job ends succeeded with that result (and its `as` version is made
  if it is missing), without training again. `resume_unsafe` lets a model changed by the job
  itself (its metadata names the job) resume.
- **Writes on the disk** (2.3.0, `[storage] sync_writes`): `plat_write_file` fsyncs (Windows
  `_commit`) before its rename and syncs the folder after it (POSIX); the store syncs a model's
  temporary file before its rename and the folder after. The metadata keeps the model file's size
  and time in µs (`file_size`, `file_stamp`); at start-up a file that differs is described again
  (`repair_meta`): a new structure, or program data naming another job, makes the next version,
  that job's; else (a copy of the folder) the same version. Temporary files of cut writes
  (`NAME.PID.K.tmp`, the store's `.NAME.HEX.tmp`) go at start-up.
- **A failed stage pauses** (2.3.0, `pause_failed` in `fail_job`): a train job that fails, not
  being cancelled, with a later train job on its model, goes back to queued and paused with
  `refused` = "it failed (CODE): MESSAGE", its resume point from its checkpoint, `restarted` set
  (a result saved before the failure ends it). `jobs.resume` runs it; `jobs.cancel` cancels it and
  the later ones (`finish`).
- **Test points** (tests only): `NMZS_TEST_CRASH=POINT:N` ends the process (`_exit`) the Nth time
  at POINT (`ckpt_begin`, `ckpt_partial` (the temporary file cut to half first), `ckpt_tmp`,
  `ckpt_renamed`, `ckpt_meta`, `ckpt_end`, `final_partial`, `final_tmp`, `final_renamed`,
  `final_end`, `model_*`, `job_sync`: a running job's synced write of `ID.json`);
  `NMZS_TEST_FAIL=train_batch:N` fails a training run at its Nth batch; `NMZS_TEST_PAUSE=POINT:MS`
  waits there (`rename_record`, `plan_stage`: after each stage of a plan is made).
- **A plan is queued whole** (2.3.0): its stages are made with `plan_making` set (not in the file)
  and none starts until all are queued (`jobs_plan_made`), so a first stage refused for memory
  finds the stages after it and waits paused, rather than failing alone.
- **Metrics:** jobs train with `output_metrics` on: bce outputs' AUC on epoch events (one extra
  validation pass, only with bce heads and a validation split).
- **Collapse checks:** the program's checks and thresholds (dead relu units, constant outputs, a
  pre-activation above 1000) run after the first epoch and every tenth of the run, on the first rows
  (batch size, at most 256) of the first dataset, outside the queue's lock. Each warning appears
  once per run, in the epoch event (`warnings`: code, epoch, numbers, message) and the job's object
  and file, so it survives restarts.
- **Tags:** one comma-separated field (2.3.0: any number of names of any length; it was at most 4
  names, 104 bytes), persisted; `jobs.list` matches exactly.

## Inference, the model cache and generation

- **Inference uses the model cache** (`mcache.c`, capability `model-cache`): `models.predict`,
  `models.test`, `models.generate`, `models.generate_stream`; a hit saves reading the file (~5 s
  before GPT-2 small's first token). Jobs, `models.trace` (reference path, a trace on the net) and
  model operations load their own net. The file is the single source of truth.
- **Entries** are keyed by project, model name, the store's *stamp* and device. The stamp is a
  process-wide counter given at first use and at every write (upload, overwrite, a job's save, a
  step or set; a recreated model gets a new one), so a stale net never matches; writes and deletes
  free idle entries at once (`mcache_forget`). A request started before a write finishes on its net,
  which is then freed, not kept.
- **Exclusive use.** A request checks an entry out and back; a second request for a busy model reads
  the file; at most one copy per model and device stays. A net that failed while computing is
  dropped; one refused for its arguments (`bad_request`, `invalid_argument`) is unchanged and kept
  (the program's stream-then-generate fallback must hit).
- **One device per entry**, so a CPU request never moves a net's GPU memory (on the host thread,
  possibly during a release).
- **Inference only:** cached nets drop gradients and optimizer state (`nmz_net_drop_training_state`;
  GPT-2 small 482.6 MiB instead of 1.9 GiB), same output.
- **Bounds:** `[compute] model_cache_mb` (2048; 0 = off) of host memory (`nmz_net_host_bytes` on
  return, activations included), least recently used first, a net larger than the bound not kept;
  `model_cache_idle_minutes` (30; 0 = bound only) checked every 10 s (`[compute] idle_check_s`); a request's `keep_alive` keeps
  its entry at least that long.
- **Access:** lookup comes after `api_project` (reader) and the store's lookup, so a cached net only
  serves a request that may read that model; `server.capabilities` shows counts and MiB, never
  names.
- **Reporting:** answers (and a stream's head) carry `model_cache` (`hit`, `miss`, `off`) and
  `load_s`; `server.capabilities` → `model_cache` has `limit_mb`, `idle_minutes`, `models`,
  `in_use`, `mb`, `hits`, `misses`, `evicted` (`show server`).
- **Generation:** options parsed once (`gen_options`); BPE models accepted; `top_p`, `stop` (str or
  list), `repetition_penalty`, `end` (str). The model's stored length, temperature and end
  (`nmz_net_gen_opts`) apply unless the request overrides them; no length anywhere is
  `invalid_argument` (no default length). Capability `generate-settings`.
- **`models.generate_stream`:** the head (`kind`, `device`) rides with the first piece; each
  `on_text` piece is a DATA frame; END carries total size and SHA-256. ABORT or a lost connection
  makes `on_text` return non-zero and ends it at once. An error before the first piece is an ERROR,
  after it the stream ends without END. `count` above 1 is `bad_request`; a model of items is
  `invalid_argument`.

## Devices and GPU memory

- **No CUDA linked:** the CUDA backend is a run-time module (`neuromz_cuda.dll`,
  `libneuromz_cuda.so`; `-DNMZ_CUDA=ON` builds it beside the server), so one server file serves CPU
  and GPU. It is looked for next to the server, then in `[compute] cuda_module` (file or folder;
  empty = `NMZ_CUDA_MODULE`), before the first GPU probe. Without it the server runs on the CPU and
  `show device` and the start line (`cuda="no CUDA module: …"`) say what is missing and how to add
  it.
- **A shared cap, a second chance alone:** `max_vram_mb` (0 = free at start) covers all jobs. Peaks
  are not predictable (workspaces depend on batch and model), so a GPU job out of memory beside
  others is re-queued to run alone; alone, it fails `out_of_memory` with a hint to shrink the batch.
- **Checked before it trains, paused not failed** (2.3.0): the job calls `nmz_net_train_check`
  (the library's own check, which the run repeats) after its model and data are read and
  before its first step, and logs the parts (`message=memory`). Refused (or out of memory
  while it trains) with training jobs waiting behind it on its model, it goes back to the
  queue paused, its reason kept (`refused`, in its file only when set) and shown in `waiting`; it keeps its
  hold on the model, so `model_ahead` keeps the rest of the plan waiting behind it, and
  `finish()`'s cancelling of the model's later jobs does not happen. A failure there would
  cancel a whole overnight plan for one stage. With nothing behind it, it fails as before
  (a client waiting for it gets the answer). A restart keeps the pause and the reason (the
  `paused` key was written but not read before 2.3.0, so every pause was lost at a restart),
  and the first waiting job of each model claims it before the later ones. `gpu_reserve_mb` and `gpu_uncounted_mb` go to the library at start
  (`nmz_backend_memory_reserve`, `nmz_backend_memory_uncounted`); `message=memory_used`
  after each GPU job gives `uncounted_peak_mb`, from which `gpu_uncounted_mb` is set.
  `gpu_memory_peak_mb` is the job's own (the per-thread peak, reset at its start), not the
  process-wide peak that repeated earlier jobs' figures.
- **A GPU job has the card:** before it runs, idle cached nets give their device copies back
  (parameters to the host, caches dropped), logged as `message="the model cache gave back the GPU
  copies of N cached model(s), M MiB, before the job (their host copies stay)"`; until it ends a
  returned net keeps no device copy. Always, because a job's need is unknown before it allocates and
  an unused cached model (GPT-2 small holds ~480 MiB) must not make it fail; the cost is one
  parameter upload, no file read, at the next GPU request.
- **A pass short of memory gets the idle memory back first** (`work.c`'s `memory_reclaim`,
  registered with `nmz_memory_set_reclaim`): the library, before it refuses, tears down the
  per-thread GPU states no thread holds, then calls it on the pass's thread; on the GPU the cached
  nets no request uses give their device copies back (`mcache_release_device_unused`, as for a
  job), on the host they are freed (`mcache_free_unused`); the check looks again. Chat sessions'
  and jobs' nets are never the cache's, and a busy entry is skipped, so nothing in use goes. Lock
  order as everywhere: `g_devmu`, then the cache's lock; no code holds either while it calls a
  check (loads run outside them). Logged `event=memory message=reclaimed`.
- **Idle release:** a shared card should not stay occupied by an idle server. Every 10 s (`idle_check_s`) the
  listener checks; after `gpu_idle_release_minutes` (5; 0 = never) with nothing on the GPU and no
  `keep_alive` pending it releases the GPU under the lock, cached device copies first. A chat
  session on the GPU keeps its model and attention cache there between turns, so it counts as use
  until it ends (`holding.sessions`): the idle time starts when the last one ends, and
  `server.release` answers `conflict` meanwhile; ending a conversation to free memory is its
  user's `chat.close` or the session's idle timeout, not the release's. `keep_alive`
  is capped by `max_keep_alive_minutes` (240; 0 = unlimited), a setting in the hierarchy: holding a
  shared GPU is a policy. Requests return nets before their GPU count drops, so a release never
  meets a net in use.
- **A release frees the context:** the library resets the device only when no tensor holds device
  memory, so nothing cached may keep any (a stray 0.2 MiB bias once kept the ~69 MiB context).
  `freed_mb` includes the cached copies, the log line has `cached_mb`, and leftovers warn
  (`message="released, but tensors still hold GPU memory: …"`).
- **A released device is not asked** (that would recreate the context): `show device` shows the last
  snapshot (`memory_free_mb` nil) with total memory, compute capability, the driver in force (the
  server's; a request's lasts while it computes) and cuDNN's version or reason and call count
  (loaded once per process); without a snapshot the reason says so. `holding` has `release_reason`
  (`"idle"`, `"request"`) and `released_s`.
- **GPU driver per request** (capability `gpu-driver`): `gpu_driver` applies on the request's
  thread, checked at submit. The cuda backend reports `gpu_driver`, `cudnn` or `cudnn_reason`, and
  `cudnn_convs`. cudnn where cuDNN is missing runs native code, and the device info says so.
- **Per-thread GPU state is visible**, so its leak cannot return unseen (each request thread once
  left 8.5 MiB on the card until it filled and epochs ran 28× slower): `thread_states`,
  `thread_states_busy`, `thread_states_mb` per GPU in `server.capabilities`, and `event=gpu
  message=held` (count, library memory, free memory) after every GPU job and when the count changes
  (not per request, which would drown the log).

## Logging, audit and the build id

- **logfmt, one line per event:** `ts=… level=… event=… message=… key=value …`, flushed at once
  under a lock, for people, `grep` and shippers. Connections: session (`c12`, also in WELCOME),
  peer, user, permissions, client, and why a refused one ended. Requests: session, request id, user,
  operation, result (`ok` or the error), bytes, time. Jobs: every state change with model, dataset,
  device, save and user. Tokens never appear (they never arrive).
- **Timing:** one line per training job, `event=job message=timing model_s model=... data_s
  data=... train_s evaluating_s validating_s save_s cleanup_s train_host_mb`, `model` saying where
  the net came from (`file`, or `memory`: left by the stage before), `data` naming the first
  table's source (`memory`, `disk` = parsed copy, `parsed`, `nmzd` = uploaded, `prepared` = the
  dataset made while the stage before trained), `train_s` the whole training, and since 2.3.0
  `evaluating_s` and `validating_s` its passes that measure the epochs (inside `train_s`; a job of
  one epoch has no evaluating pass) and `train_host_mb` the library's host memory the training took
  at its peak beyond what it held before (the job's own, since 2.3.0: what other jobs and requests
  take at the same time does not count), so with the program's `NEUROMZ_TIMING=1` a slow call splits end to end without
  a profiler.
- **Audit:** logins (ok, failed, locked) and admin actions go to `audit_file` and the log.
- **Build id** in every version line: `cmake/build_id.cmake` writes a header only when the id
  changes: git short SHA, `-dirty`, UTC build date (`SOURCE_DATE_EPOCH` for reproducible builds);
  `unknown` outside a checkout or in a tree that is not its checkout's top. `--version` prints the
  server's, the library's (`nmz_build_id`) and the protocol's (`nmzp_build_id`); the start line has
  `build=`, `library_build=`; `server.info` `build`, `library_build`, `protocol_build`;
  `server.capabilities` `version`, `build`, `library_build`. Only `src/build.c` includes the header
  (one file recompiles). The greeting omits it: an unauthenticated peer learns only the version.

## Services and platforms

- **Portability layer** `plat.c`: threads, locks, condition variables, UTF-8 file paths (UTF-16 on
  Windows), atomic replace, listing, `plat_rmdir`, signals; sockets are `nmzp`'s. No `#ifdef`
  outside it and `service.c`.
- **Long Windows paths.** Partial upload names (`project+user+name+sha256+size.part`) exceed 100
  characters, so deep directories passed the 260 limit (248 for directories). `wpath()` makes a path
  of 240 characters or more absolute (`GetFullPathNameW`, `/` to `\`) with the `\\?\` prefix
  (`\\?\UNC\` on shares). The library's own short names reach the limit only in ~170-character
  directories.
- **Services.** Linux: systemd (`dist/neuromz-server.service`: own user, StateDirectory, hardening,
  SIGTERM). Windows: a real service (`--install-service` registers `NeuroMZServer`, auto-start,
  LocalSystem; started with `--service`), not a wrapper like NSSM, so nothing else needs installing.
  Both read the same configuration; a stop is the clean shutdown above.

## Tests

The tests (in `tests/`) drive the real program. Unit tests cover configuration, tokens and proofs,
names and paths, settings, retention, quotas, the queue's state machine across a restart, private
file modes and long Windows paths. The integration test runs the protocol's conformance suite
against a server on a random port, then malformed and fuzzed input, limits, concurrency,
cancellation, restarts, the log, private files, the queue, held jobs, uploads, generation and the
cache; the accounts test covers migration, logins and lockout, roles, quotas, audit and recovery;
the GPU test (`server_it --gpu`, label `gpu`, skipped without a GPU) covers GPU jobs, bounded
per-thread state under many requests, the idle release and the cache's give-back, and training
stages queued on one model (the next one starts from the net left on the GPU and the datasets
made while the stage before trained, rows and windows, with the weights of stages run one at a
time). CI runs them under ASan + UBSan with a longer fuzz phase, and the
protocol's CI runs its conformance suite against this server. Each test keeps its accounts, jobs and
audit files in its own directory, never in the state directory.

## Versions, branches, pins and checks

The same in every NeuroMZ repository.

- **Releases** are tagged, released and pushed only with the maintainer's approval; the NeuroMZ 1
  code keeps its tags (`v1-legacy`, `v1.0` in the library).
- **Lockstep MAJOR:** neuromz, neuromz-cli and neuromz-server (and new repositories) share MAJOR 2;
  MINOR and PATCH are each one's own. Any 2.x works with any 2.x: features are negotiated by
  handshake capabilities, a missing one is a clear error, never a crash. A breaking change (a new
  protocol among them) is 3.0.0 for all three. neuromz-protocol's MAJOR is the handshake's protocol
  number (1, minor 0), changed only by incompatible wire changes.
- **Version strings** end in `-dev` on development branches (`2.1.0-dev`; protocol `1.1.0-dev`);
  CMake's `project(VERSION)` holds numbers, the full string is a variable beside it and a macro in
  code. `--version` names program, library and protocol versions.
- **Branches:** development on a branch named after the next release (the GitHub default); `master`
  moves only at release.
- **Pins by full commit SHA:** every FetchContent between repositories and every default CI ref
  names a 40-digit SHA on the dependency's development branch, never a tag or branch.
  `-DNMZ_LOCAL_PATH`, `-DNMZP_LOCAL_PATH` and CI inputs `protocol_ref`, `server_ref` serve
  cross-repository work; one program CI job builds against the library's development branch to show
  breakage early. A dependency change moves the dependents' pins in the same work, tested against
  those commits; CI- or docs-only commits need no new pin (ending the protocol → server → protocol
  cycle).
- **Portability layers:** OS-specific code lives only in the library's `src/platform/platform.c`
  (file names, process-wide lock, loading shared libraries such as cuBLAS), the program's
  `src/platform.c`, the protocol's `src/sock.c` (sockets, randomness, sleep, clocks), the server's
  `src/plat.c` and `src/service.c`, and one test helper each. The rest is plain C11 with no OS
  `#if`; only compiler attributes, strict-C11 feature macros and device backends behind the
  library's ops table are conditional.
- **No Python** to build, test or run; only local experiments use it, in their own venv.
- **Checks run locally; warnings are errors:** MSVC `/W4 /WX` on Windows (plain, OpenMP, CUDA), GCC
  and Clang on Linux. CI files stay for the badge; a change is done when local checks pass.
- **`scripts/linux-check.sh`** (library repository) passes before any push: the four repositories
  side by side, GCC and Clang, Release and ASan + UBSan, warnings as errors everywhere (library and
  protocol are lenient only as dependencies), every suite (protocol units, vectors, fuzzer; library
  tests plain and OpenMP; server unit, integration, conformance; the program's smoke test against
  the server just built). Built on local checkouts, so pins move only to commits that passed with
  their dependents. A skipped GPU test is not a failure. It never reads the user's `client.conf`, so
  no check reaches a real server.

## Not yet done

TLS (an SSH tunnel or VPN meanwhile); lockouts kept across restarts; per-model access lists; reloading the tokens file without a
restart; several GPUs; macOS as a tested platform (it should build: POSIX); a cached model
structure (a remote `show` of GPT-2 small spends most of its time reading the file); `.nmzd`
sources for `datasets.derive`.
