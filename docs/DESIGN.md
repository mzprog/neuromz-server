# neuromz-server — design

Why the reference server of the
[NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol) is built the
way it is. The protocol's own decisions are P1–P17 in
[its DESIGN](https://github.com/mzprog/neuromz-protocol/blob/master/docs/DESIGN.md);
the library's are 1–165 in
[neuromz/docs/DESIGN.md](https://github.com/mzprog/neuromz/blob/master/docs/DESIGN.md)
(158: threads; 159: models described in words; 160: stopping). Decisions
here are S1, S2, …; the code refers to them.

## Shape

```
          clients (neuromz --profile, neuromz-web, curl)
                    │  HTTP/1.1 + JSON, SSE
   ┌────────────────▼─────────────────────────────────────────────┐
   │ httpd.c   listener, one thread per connection (max_clients)  │
   │ api.c     auth → route → validate → answer (one error shape) │
   │   ├─ store.c   models_dir / datasets_dir (atomic files)      │
   │   ├─ work.c    every library call; a net per request        │
   │   └─ jobs.c    queue → max_concurrent workers → SSE events   │
   │ config.c  schema: defaults < file < env < flags              │
   │ auth.c  log.c  plat.c (Win32 / POSIX)  service.c (Windows)   │
   └────────────────┬─────────────────────────────────────────────┘
                    │  libneuromz (CPU, CUDA: a device per thread)
```

## Decisions

S1. **One process, threads, the library linked in.** Jobs and requests run
    in threads of one process, each with its own `nmz_net` (library
    decision 158). One process shares the CUDA context and its memory cap
    between jobs and makes the queue, progress and cancellation plain
    memory operations. The price is isolation: a crash in the library
    takes the server down (and the service manager restarts it); models on
    disk are safe (S9). Worker processes would isolate jobs, but would need
    an IPC protocol, one CUDA context each (hundreds of MiB per job on a
    6 GB card) and a second implementation of progress and cancel.

S2. **Our own HTTP/1.1 server, on the protocol's parser.** The server needs
    little of HTTP: request heads, sized and chunked bodies, keep-alive,
    long responses for SSE. Candidates were weighed against the
    requirement of a permissive licence: mongoose (GPLv2 or commercial)
    and libmicrohttpd (LGPL) are excluded; civetweb (MIT) is large and
    brings its own threading and configuration; cpp-httplib is C++.
    Writing it on `nmzp` (protocol decision P15) gives one parser for the
    server, the program and the conformance suite, fuzzed once for all of
    them, and no third-party code at all (about 300 lines in `httpd.c`).

S3. **One thread per connection, bounded.** A connection is served by its
    own thread, requests one after another (keep-alive, pipelining), up to
    `max_clients` connections (more get `503` at once). It is the same
    code on Windows and POSIX, with no event loop, and a progress stream
    is just a thread that writes events. It is not built for ten thousand
    clients; a NeuroMZ server has tens.

S4. **A thin portability layer.** `plat.c`: threads, locks, condition
    variables, files with UTF-8 paths (UTF-16 underneath on Windows),
    atomic replace, directory listing, signals; sockets are `nmzp`'s
    (Winsock / POSIX). No `#ifdef` outside these files and `service.c`.

S5. **Configuration: one schema, four layers, provenance.** Every key is
    one row of a table (section, key, type, default, range or choices,
    help). The INI parser, the environment variables
    (`NEUROMZ_SERVER_<SECTION>_<KEY>`), the flags (`--set section.key=v`
    and the short ones), the validation, `--print-config` and
    `--example-config` all read that table, so they cannot disagree; the
    committed `dist/server.conf.example` is tested to be what the program
    prints. Precedence defaults < file < environment < flags, as in most
    daemons; each value remembers where it came from. Default paths:
    Linux `/etc/neuromz/server.conf`, then `~/.config/neuromz/server.conf`;
    Windows `%ProgramData%\NeuroMZ\server.conf`; state under
    `~/.local/share/neuromz` (root: `/var/lib/neuromz`; systemd's
    StateDirectory when set) or `%ProgramData%\NeuroMZ`.

S6. **No TLS; 127.0.0.1 by default.** Protocol decision P2. The README
    shows nginx and Caddy in front, and the server warns when
    authentication is off on an address other machines can reach.

S7. **A tokens file, hashed, created once on a terminal.** `NAME
    PERMISSIONS TOKEN` lines, the token as `sha256:HEX` or plain text
    (hashed when read). A server started in a terminal without a tokens
    file creates one with an admin token and shows that token once; a
    service, systemd (whose journal would keep it) or a redirected stderr
    gets an error that says how to make one (`--new-token` prints a token
    and its line). Tokens are read at start; changing them is a restart.

S8. **Constant-time token checks.** The presented token is hashed and the
    hash compared with every entry's hash, with a comparison that does not
    stop at the first difference and a loop that does not stop at a match,
    so neither the prefix of a guess nor the position of an entry shows in
    the timing. Hashing first also makes the comparison length-independent.

S9. **The store: names are file names, writes are atomic.** A model is
    `models_dir/NAME.nmz` plus `NAME.meta.json` (owner, storage, version,
    times, description); a dataset `datasets_dir/NAME.data` plus its
    metadata, or metadata alone for a registered path. Names pass
    `nmzp_name_valid` (protocol decision P8) before they are joined to a
    directory, so traversal is impossible by construction. Files are
    written to a temporary name and renamed into place under the store's
    lock: readers see the old or the new model, never half. Client models
    (`save=client`) live in `models_dir/.client/`, indexed in memory only;
    the directory is emptied at start. Registered paths are resolved
    (links included) and must stay under a `dataset_roots` entry.

S10. **Validate before the library.** The API checks everything it can
    before a library call: content types, sizes (head, body, JSON depth),
    names, permissions and ownership, numbers and their ranges (epochs ≤
    `max_epochs`, a seed below 2⁵³, sample indices, counts and lengths of
    generation, trace events), a dataset's format at upload (its content
    when a job or request loads it), and every number in a model
    description against `max_layer_size` — before
    `nmz_model_new` allocates anything. A built model whose weights exceed
    `max_model_mb` is freed and refused. What remains is the library's own
    checks, whose messages are passed on (protocol decision P5). The limit
    is coarse: a model's memory is only known once it is built, and a
    precise budget needs a hook in the library (deferred).

S11. **A net per request.** Inference loads the model file into a net of
    its own for each request; a job loads its own. Nets are never shared
    between threads (library decision 158 makes that the rule), the stored
    file is the single source of truth, and a job writing a new version
    cannot disturb a prediction in flight. Loading costs milliseconds for
    the models NeuroMZ trains; a cache is deferred until it matters.

S12. **GPU memory: a shared cap, and a second chance alone.** The
    library's GPU memory limit (`max_vram_mb`, or what was free at start)
    is shared by all jobs. Predicting a job's peak memory is not exact
    (the library's workspaces depend on the batch and the model), so the
    server does not guess: a GPU job runs; if it runs out of memory while
    other GPU jobs run, it goes back to the queue marked to run alone and
    starts again when the GPU is free; out of memory alone, it fails with
    `out_of_memory` and a message to try a smaller batch. Every job
    reports its peak (`gpu_memory_peak_mb`).

S13. **Jobs live in memory.** The queue, running jobs and finished jobs
    (for `keep_finished_hours`) are kept in memory only; a restart forgets
    them. Their results that matter — trained models — are on disk
    already (S9), and a persistent job history would need a format,
    migration and clean-up for little gain in 0.x. Recorded as the choice
    the brief left open; a history file can come later without a protocol
    change.

S14. **Cancel through the library's callback.** A cancel sets a flag; the
    job's `on_batch` callback returns non-zero, and the library stops
    after the current batch (library decision 160). A queued job is
    removed at once. A cancelled job writes the batches it finished by the
    save rules (protocol decision P7). On shutdown every running job is
    cancelled the same way, so a SIGTERM or a service stop takes at most a
    batch.

S15. **Services: systemd and a native Windows service.** Linux runs the
    foreground mode under systemd (`dist/neuromz-server.service`: its own
    user, StateDirectory, hardening, SIGTERM for a clean stop). Windows
    has a real service (`--install-service` registers `NeuroMZServer`
    with the service manager, auto-start, LocalSystem; the manager starts
    `--service`; its stop control is the same clean shutdown) rather than
    a wrapper such as NSSM, so nothing else needs installing. Both read
    the same configuration.

S16. **Logs: logfmt, a line per request and per job event.** `ts=…
    level=… event=… key=value …`, one line each, flushed at once under a
    lock: readable by people, `grep` and log shippers. Requests log their
    id (also `X-Request-Id`), peer, user, method, path (without the
    query), status, bytes and time; jobs log every state change with the
    model, dataset, device, save and user. Tokens never appear.

S17. **Progress events: numbered history, live batches.** Each job keeps
    its `state` and `epoch` events (numbered, replayed to late and
    reconnecting clients, protocol decision P3); `batch` events are sent
    live, at most four a second per stream. A stream ends with `end`;
    keep-alive comments every 15 s.

S18. **One writer per model.** A job that will write its model
    (`save=server`, or a client model) claims it when it is submitted;
    while it is queued or running, the model cannot be deleted or
    overwritten and a second writing job is refused (`409 conflict`). A
    `save=client` job on a stored model writes a new model (`NAME.jID`), so
    several may train from the same model at once. Inference keeps reading
    the last written version (S11).

S19. **Tests drive the real program.** Unit tests cover the parts with
    rules (configuration and precedence, tokens, names and paths); the
    integration test starts the real server on a random port with known
    tokens and runs the protocol's conformance suite against it, then
    malformed HTTP, oversized models, concurrency, cancellation, the save
    policy, a restart, the log, and a fuzz phase of mutated API requests;
    the GPU test (label `gpu`, skipped without one) runs jobs on the GPU.
    CI runs them under ASan + UBSan with a longer fuzz phase, and the
    protocol's own CI runs its conformance suite against this server.

## Deferred

TLS (a reverse proxy for now); a persistent job history; a model cache for
inference; a precise memory budget while building a model (a library
hook); per-model access lists; reloading the tokens file without a restart;
several GPUs; macOS as a tested platform (it should build: POSIX).
