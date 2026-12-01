# neuromz-server — design

Why the reference server of the
[NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol) is built the
way it is. The protocol's own decisions are P1–P79 in
[its DESIGN](https://github.com/mzprog/neuromz-protocol/blob/1.0.0-dev/docs/DESIGN.md)
(P1–P17: the HTTP stage, replaced or carried over; from P18 on, the NeuroMZ
protocol, protocol 1, which this server speaks; there is no HTTP any more);
the library's are 1–219 in
[neuromz/docs/DESIGN.md](https://github.com/mzprog/neuromz/blob/2.0.0-dev/docs/DESIGN.md)
(158: threads; 159: models described in words; 160: stopping). Decisions
here are S1, S2, …; the code refers to them. S22–S27 are shared by every NeuroMZ
repository; S28–S35 are users, projects, settings and the queue. Records here that say "protocol 2" mean the NeuroMZ protocol,
which is protocol 1 (the HTTP stage of early development never counts as a
protocol version).

## Shape

```
          clients (neuromz --profile, neuromz-php, nmz-conformance)
                    │  the protocol: frames on one TCP connection
   ┌────────────────▼─────────────────────────────────────────────┐
   │ conn.c    listener; a thread per connection: handshake       │
   │           (HMAC proofs), frames, uploads; a thread per       │
   │           request (max_inflight_per_connection)              │
   │ api.c     the operations: validate → run → answer            │
   │   ├─ store.c   models_dir / datasets_dir (atomic files)      │
   │   ├─ work.c    every library call; a net per request        │
   │   └─ jobs*.c   queue → max_concurrent workers → events       │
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

S2. **Our own listener, on the protocol's library.** The server once had
    its own HTTP/1.1 server; it speaks protocol 2 only (protocol decision P18),
    so `httpd.c`, CORS and SSE are gone and `conn.c` reads frames with
    `nmzp_frame_next` and payloads with `nmzp_decode` — one parser for the
    server, the program and the conformance suite, fuzzed once for all of
    them, and still no third-party code.

S3. **A thread per connection, a thread per request, both bounded.**
    A connection's thread reads its frames (and only it does: no locks on
    the input); each REQUEST runs in a thread of its own, so answers go out
    as they are ready, in any order (protocol decision P26); an upload's
    DATA frames are collected by the reader and the request starts once its
    END has checked out. Frames go out whole under the connection's send
    lock, so frames of several requests interleave but never mix; a
    request's last frame frees its id before it is sent. Up to
    `max_connections` connections (more get `too_many_connections` instead
    of a greeting) and `max_inflight_per_connection` requests each (more
    get `too_many_requests`). The same code on Windows and POSIX, no event
    loop; not built for ten thousand clients — a NeuroMZ server has tens.
    When a connection ends, its requests are aborted (subscriptions and
    downloads stop at once, a computation runs to its end) and the thread
    waits for them before the socket goes.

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
    committed `dist/server.conf.example` is what the program prints, and
    the tests check that it loads and that the printed file gives the
    defaults. Precedence defaults < file < environment < flags, as in most
    daemons; each value remembers where it came from. Default paths:
    Linux `/etc/neuromz/server.conf`, then `~/.config/neuromz/server.conf`;
    Windows `%ProgramData%\NeuroMZ\server.conf`; state under
    `~/.local/share/neuromz` (root: `/var/lib/neuromz`; systemd's
    StateDirectory when set) or `%ProgramData%\NeuroMZ`.

S6. **No TLS yet; 127.0.0.1 by default.** Protocol decision P25: the
    token never travels, but the rest is readable on the path, and a
    reverse proxy no longer helps (no HTTP). The README shows an SSH tunnel
    and a VPN for other machines, and the server warns when authentication
    is off on an address other machines can reach.

S7. **A tokens file, hashed, created once on a terminal.** `NAME
    PERMISSIONS TOKEN` lines, the token as `sha256:HEX` or plain text
    (hashed when read). A server started in a terminal without a tokens
    file creates one with an admin token and shows that token once; a
    service, systemd (whose journal would keep it) or a redirected stderr
    gets an error that says how to make one (`--new-token` prints a token
    and its line). Tokens are read at start; changing them is a restart.

S8. **The tokens file's hashes are the keys of the handshake.** The
    file keeps `SHA-256(token)` (S7); that is exactly the key `K` of
    protocol 2's HMAC challenge (protocol decision P24), so files and
    tokens of the HTTP server work unchanged and the server still never
    sees a token.
    At load each entry gets its key id; a HELLO's key id is compared with
    every entry's, and for a match the expected proof is computed and
    compared with the client's in constant time, without stopping at the
    first difference or the first match; an unknown key id and a wrong
    proof get the same `unauthorized`. The server then proves the key back
    (`proof_s`). The file is now token-equivalent for this protocol (a
    stolen file lets its reader authenticate): it stays readable by the
    server's account only.

S9. **The store: names are file names, writes are atomic.** A model is
    `models_dir/NAME.nmz` plus `NAME.meta.json` (owner, storage, version,
    times, description); a dataset `datasets_dir/NAME.data` plus its
    metadata, or metadata alone for a registered path. Names pass
    `nmzp_name_valid` (protocol decision P8) before they are joined to a
    directory, so traversal is impossible by construction. Files are
    written to a temporary name and renamed into place under the store's
    lock: readers see the old or the new model, never half. Client models
    (`save=client`) live in `models_dir/.client/`, indexed in memory only;
    the directory is emptied at start. *(Since S29 and S31: by project, and
    client models keep metadata and survive restarts; their retention
    deletes them.)* Registered paths are resolved
    (links included) and must stay under a `dataset_roots` entry.

S10. **Validate before the library.** The server checks everything it
    can before a library call: frame sizes (from the header, before the
    payload is read), payloads (the protocol's subset, 262 144 values, depth
    32), an upload's size before its first byte and its SHA-256 at its END,
    argument types, names, permissions and ownership, numbers and their
    ranges (epochs ≤ `max_epochs`, a non-negative seed, sample indices,
    float32 inputs in whole samples, counts and lengths of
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
    *(Since S55, recently used nets stay loaded for inference.)*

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
    migration and clean-up for little gain yet. Recorded as the choice
    the brief left open; a history file can come later without a protocol
    change. *(Superseded by S32: jobs are kept on disk.)*

S14. **Cancel through the library's callback.** A cancel sets a flag; the
    job's `on_batch` callback returns non-zero, and the library stops
    after the current batch (library decision 160). A queued job is
    removed at once. A cancelled job writes the batches it finished by the
    save rules (protocol decision P7). On shutdown every running job is
    cancelled the same way, so a SIGTERM or a service stop takes at most a
    batch. *(Since S32 a shutdown interrupts instead: the job stops after
    its batch the same way but writes nothing, and resumes after the
    restart.)*

S15. **Services: systemd and a native Windows service.** Linux runs the
    foreground mode under systemd (`dist/neuromz-server.service`: its own
    user, StateDirectory, hardening, SIGTERM for a clean stop). Windows
    has a real service (`--install-service` registers `NeuroMZServer`
    with the service manager, auto-start, LocalSystem; the manager starts
    `--service`; its stop control is the same clean shutdown) rather than
    a wrapper such as NSSM, so nothing else needs installing. Both read
    the same configuration.

S16. **Logs: logfmt, a line per connection, request and job event.**
    `ts=… level=… event=… key=value …`, one line each, flushed at once
    under a lock: readable by people, `grep` and log shippers. Connections
    log their session (`c12`, also in WELCOME), peer, user, permissions and
    client, and why they ended when they were refused; requests log the
    session, request id, user, operation, result (`ok` or the error's name),
    bytes and time; jobs log every state change with the model, dataset,
    device, save and user. Tokens never appear (they never arrive).

S17. **Progress events: numbered history, live batches.** Each job keeps
    its `state`, `epoch` and `end` events, encoded once (MessagePack) and
    numbered, replayed to late and returning subscribers (`after`,
    protocol decision P28); `batch` events are built live, at most four a
    second per subscription. A subscription ends with `end`, or with
    `cancelled` on ABORT; a quiet one gets a PING every 30 s. Jobs are
    freed at shutdown only after their subscribers have left.

S18. **One writer per model.** A job that will write its model
    (`save=server`, or a client model) claims it when it is submitted;
    while it is queued or running, the model cannot be deleted or
    overwritten and a second writing job is refused (`conflict`). A
    `save=client` job on a stored model writes a new model (`NAME.jID`), so
    several may train from the same model at once. Inference keeps reading
    the last written version (S11).

S19. **Tests drive the real program.** Unit tests cover the parts with
    rules (configuration and precedence, the HTTP server's keys, tokens and proofs,
    names and paths); the integration test starts the real server on a
    random port with known tokens and runs the protocol's conformance suite
    against it (the protocol's own refusals included), then malformed
    input (bytes that are not frames, HTTP, a slow handshake, a 4 GiB
    frame, random bytes), oversized models, many clients, many requests in
    flight on one connection, concurrent jobs, cancellation, a restart
    (with an older store's metadata), the log, and a fuzz phase of mutated
    frames;
    the GPU test (label `gpu`, skipped without one) runs jobs on the GPU.
    CI runs them under ASan + UBSan with a longer fuzz phase, and the
    protocol's own CI runs its conformance suite against this server.

S20. **Protocol keys, and the HTTP server's keys kept readable.** `[network]
    max_connections` (formerly `max_clients`, still accepted), `idle_timeout_s`
    and `handshake_timeout_s`; `[limits] max_frame_mb` (the largest frame a
    client may send; files travel in chunks, so it bounds a request's
    arguments, not an upload) and `max_inflight_per_connection`. Durations
    keep the `_s` suffix of the other keys. The HTTP-only keys
    (`keep_alive_s`, `cors_origins`, `max_json_kb`, `header_timeout_s`,
    `body_timeout_s`) are reported at start (and by `--print-config`) and
    ignored, so an older configuration file keeps working.

S21. **The store's metadata stays JSON; descriptions are encoded once.**
    `NAME.meta.json` is the server's own file, for people too, so it stays
    JSON (`nmzp_json.h`). The model's description (the members of its
    model object: layers, configuration, …) is kept encoded in MessagePack
    (`desc_mp`, hex) and spliced into answers as it is
    (`nmzp_mw_members`), so a listing of many models loads none of them. An
    older store (descriptions as JSON text) is described afresh from its
    `.nmz` files once, at start-up, and its metadata rewritten.

## Versions, branches, pins and platforms

The owner's decisions of 2026-11-28, in the same words in the DESIGN.md of
every NeuroMZ repository (neuromz, neuromz-cli, neuromz-protocol,
neuromz-server).

S22. **No releases and no version tags until the owner says the project is
    ready.** NeuroMZ is in active development. The version tags and GitHub
    releases published before 2026-11-28 (library 2.0.0 to 2.2.0, program
    2.0.0 to 2.3.0, protocol 1.0.0 and 2.0.0, server 0.1.0 and 0.2.0) were
    development snapshots and are withdrawn; where older decisions and
    changelog entries name those numbers, they name the snapshots. The
    NeuroMZ 1 code keeps its tags (`v1-legacy`, and `v1.0` in the library).
    No tag and no release is made in any repository until the owner says the
    project is ready.

S23. **Versions move in lockstep by MAJOR; neuromz-protocol versions the
    protocol.** neuromz, neuromz-cli and neuromz-server share the same MAJOR
    version: their first release will be 2.0.0, and so will the first
    release of every repository created later, even one that never had a
    1.x. MINOR and PATCH are each repository's own: several repositories may
    move together while others stay on older numbers. Any 2.x repository
    works with any other 2.x repository: newer features are negotiated
    through the capabilities of the protocol's handshake, and a missing
    feature gives a clear error, never a crash. A breaking change, a new
    protocol among them, means 3.0.0 for all three. neuromz-protocol is the
    exception, because it versions the protocol itself: its first release
    will be 1.0.0, for protocol 1, and its MAJOR is the protocol's number in
    the handshake (1; the minor there stays 0), which changes only when the
    bytes on the wire change incompatibly. The HTTP stage of early
    development never counts as a protocol version. Until their first
    release the version strings are `2.0.0-dev`, and `1.0.0-dev` for
    neuromz-protocol: CMake's `project(VERSION)` holds numbers only, so it
    says 2.0.0 (1.0.0), and the full string is carried in a variable next to
    it and in a macro in the code. `neuromz --version` names the program,
    the library and the protocol (`neuromz-cli 2.0.0-dev (library 2.0.0-dev,
    protocol 1.0.0-dev)`), and `neuromz-server --version` the same way.

S24. **Development happens on the `-dev` branches; `master` waits for the
    release; testing is local.** Every repository has a development branch
    named after its next release, created from `master` on 2026-11-28:
    `2.0.0-dev`, and `1.0.0-dev` for neuromz-protocol. It is the default
    branch on GitHub, and all development continues there. `master` stays
    where it was and is updated only at release time (until then the
    program's and the server's `master` pin the withdrawn tags, so they no
    longer build from a fresh clone). All testing is local: Windows with
    MSVC (plain, OpenMP, CUDA), and GCC, Clang and the sanitizers on Linux
    through `linux-check.sh`, which builds the four repositories side by
    side. The CI files stay in the repositories for the public badge; a
    change is done when the local checks pass, not when CI does. Nothing
    reaches GitHub (pushes, branches, tags, releases, settings) without the
    owner's approval.

S25. **The repositories pin each other by full commit SHA.** Every
    FetchContent declaration between the repositories (the program and the
    server fetch the library and the protocol) and every ref that CI checks
    out by default (the program's and the protocol's CI build the server)
    names the full 40-digit SHA of a commit on the dependency's development
    branch, never a tag or a branch, so a build is reproducible. The
    local-path options (`-DNMZ_LOCAL_PATH`, `-DNMZP_LOCAL_PATH`) and the
    manual CI inputs (`protocol_ref`, `server_ref`) stay, for working on
    several repositories at once or trying another commit; one job of the
    program's CI also builds against the library's `2.0.0-dev` as it is, to
    show breakage before a pin moves. **When a dependency changes, the
    pinned SHAs in the dependent repositories are updated in the same piece
    of work**, and the dependents are built and tested against those commits
    (through the local-path options while the commits are not on GitHub yet)
    before the work is done. A pin is a commit on the development branch,
    not necessarily the newest: a commit that changes only a dependency's CI
    or documentation needs no new pins, which also ends the one cycle (the
    protocol's CI builds the server, which pins the protocol).

S26. **Platform code stays in the portability layers; nothing depends on
    Python.** Code that differs between operating systems lives only in each
    repository's portability layer: the library's `src/platform/platform.c` (file
    names, the process-wide lock, loading shared libraries such as cuBLAS),
    the program's `src/platform.c`, the protocol's `src/sock.c` (sockets,
    randomness, sleeping, clocks) and the server's `src/plat.c` (with
    `src/service.c` for the Windows service); the tests keep theirs in one
    helper each. Everything else is plain C11 on top of these layers, with
    no `#if` on the operating system: the only other conditionals are
    compiler attributes (`__attribute__((format))`), the feature macros a
    layer needs for strict C11, and device backends such as CUDA behind the
    library's table of ops. A new platform need is added to the layer, not
    to the code that uses it. No repository needs Python to build, test or
    run: Python is used only in the local experiments, inside their own
    virtual environment.

S27. **Before any push, `linux-check.sh` passes on Linux.** Nothing is
    pushed to any NeuroMZ repository until `scripts/linux-check.sh` (in the
    library's repository; it builds the four repositories side by side)
    has passed on Linux at the commits to be pushed: GCC and Clang, each in
    Release and with ASan + UBSan, warnings as errors in every repository
    (the library and the protocol included, which are lenient only as
    another project's dependency), and every suite — the protocol's unit
    tests, vectors and fuzzer, the library's tests plain and with OpenMP,
    the server's unit, integration and conformance tests, and the
    program's smoke test with its remote section against the server just
    built. The server and the program are built on the local checkouts,
    so a pin only ever moves to commits that passed with their dependents.
    A GPU test that skips without a GPU is not a failure; the Windows
    checks (MSVC plain, OpenMP and CUDA) are still run as the decision on
    local testing says. The script never reads the user's `client.conf`,
    so no check can reach a real server.

## Users, projects, settings and the queue

The phase of 2026-11-29 (protocol decisions P48–P54).

S28. **Three authentication modes; accounts in one file.** `[auth] mode`:
    `tokens` (the tokens file, as before: nothing changes for an existing
    server), `users` (user accounts with passwords and their API tokens),
    `both` (accounts and the tokens file). Users, their verifiers (salt,
    iterations, StoredKey, ServerKey: protocol decision P48), API tokens
    (their SHA-256, scope, expiry), projects, members and the settings of
    users and projects live in one JSON file (`accounts_file`), written
    whole and atomically on every change, readable by people; there are
    tens of users, not thousands, and one file is one thing to back up and
    protect. It also keeps the secret from which unknown names' fake salts
    come (P49). The server never runs PBKDF2 at login; `--create-admin`
    does, once, on the server's machine, with the password from the
    terminal (twice, without echo, in `plat.c`) or a line of standard
    input — never from the command line, where `ps` would show it.
    Users mode does not start without an admin. Failed logins are counted
    in memory per name and per address (5 and 20, `lockout_s` doubling per
    lockout in a row, at most a day); a restart clears the locks, which is
    the trade for not writing a file on every failure. Logins (ok, failed,
    locked) and every admin action go to an audit log (`audit_file`), one
    logfmt line each, and to the log.

S29. **Projects are directories; "default" is the old store.** A project's
    models and datasets live in `.projects/NAME/` under the models and
    datasets directories (client models under `.client/`), and the project
    `"default"` is the directories themselves: a store from before
    projects is the project `"default"` without a file moved, and going
    back to tokens mode leaves it readable. Names starting with `.` are not
    valid names, so a project's directory can never be a model's or a
    dataset's. **Migration**: in users or both mode the tokens file, when
    it exists, is imported once (its names are remembered): each entry
    becomes a user (an admin for an admin token) without a password, its
    token one of that user's API tokens with the same key — so it keeps
    working — and a member of `"default"` with the role its permissions
    gave (train → trainer, read → reader, admin → owner). `"default"` is
    owned by the first admin. In tokens mode every token is a member of
    `"default"` by its permission. Every new user gets a project of their
    own, their default; a deleted user's projects pass, with their data, to
    the admin who deleted them, so deleting a user never deletes data.

S30. **Settings: one table, three levels, the strictest wins.** The keys
    (quota, concurrent and queued jobs, epochs, upload size, GPU minutes,
    three retention policies) are a table in `settings.c`; the system
    level is the configuration's values (`quota_per_user_mb`,
    `max_concurrent`, `queue_size`, `max_epochs`, `max_upload_mb`,
    `gpu_minutes_per_day`, the retention keys), users and projects store
    their own in the accounts file, and a value is accepted only if it is
    within the level above (P51). A project's chain runs through its owner
    (so an admin's limit on a user also limits the user's projects);
    what a request obeys is the stricter of its project's value and the
    acting user's. A stored value that a later, stricter configuration
    exceeds is ignored rather than rejected, so tightening the system never
    breaks a start. Settings are read before the store's lock is taken,
    never under it (the accounts' lock is taken after the store's and the
    jobs' locks, never before them).

S31. **Retention: a small grammar, applied once a minute.** `keep`, or
    conditions any of which deletes: `ttl:HOURS` since the last use,
    `downloaded` (a whole download of the current version), and for
    datasets `delete_after_training` (a job trained on it and none will
    read it). Nothing in use goes. Client models now keep their metadata
    and survive a restart — the field report's lost models after a server
    restart — and their default policy is `ttl:client_model_hours`, the
    old lifetime without the restart; `downloaded` is not the default,
    because a client model updated by a train call per shard and saved
    between them (the field report's loop) must not vanish at its first
    download. A model or dataset object says when it will go (`expires`,
    `deleted_when_downloaded`, `deleted_after_training`).

S32. **The queue is on disk, one file per job.** `[jobs] dir` holds
    `ID.json` (the job and its request, rewritten at each change of state
    and each epoch) and `ID.events` (its numbered events, appended: a
    long job does not rewrite a growing file every epoch), and
    `ID.batch.json`. At start, queued jobs claim their models and datasets
    again; a job found running (a crash) or interrupted by a stop is queued
    again by itself when its model's version and its datasets' SHA-256 are
    what they were when it started (training is deterministic, so the run
    gives what the first would have; `resume_interrupted` turns it off),
    and is otherwise `interrupted`, its reason in its error, until
    `jobs.retry`. A stop interrupts running jobs after their batch and
    writes nothing, so they can resume; queued jobs stay queued. Job ids
    keep counting across restarts. Finished jobs and their files go after
    `keep_finished_hours`; a batch, after its last job.

S33. **Fair scheduling, within the settings and the GPU.** The next job is
    the oldest of the user who waited longest since a job of theirs
    started (round robin between users), among the queued jobs whose user
    and project are below their `max_concurrent_jobs`, and, on the GPU, a
    job that ran out of memory beside others runs alone (S12). A day's GPU
    time (UTC) is counted per user and per project (`gpu_usage.json` in
    the jobs directory); over `gpu_minutes_per_day`, `auto` runs on the
    CPU and `cuda` waits for the next day (a request for `cuda` then is
    `budget_exceeded`). A queued job says why it waits (`waiting`). Queue
    limits hold three times: the server's `queue_size`, the project's and
    the user's `max_queued_jobs`.

S34. **Every request in a project, checked once.** `api_project()` resolves
    a request's project (its `"project"`, else the session's default),
    returns `not_found` for a project the user is not a member of and
    `forbidden` for a role below what the operation needs (reader for
    reading, trainer for writing), and sets the project for `work.c`'s
    dataset lookups (a per-thread project, so the library's helpers keep
    their arguments). Changing or deleting a thing needs its owner, the
    project's owner or an admin. Errors about a job carry it in
    `details.job`.

S35. **Tests run where the brief said they must.** Unit: PBKDF2 against
    RFC vectors (in the protocol), the settings' inheritance and tightening,
    the retention grammar and every condition through the sweep, quotas
    per project and per user, and the queue's state machine across an
    in-process restart (resume when safe, interrupted when the model
    changed, retry, cancel naming the job). Integration (`accounts`): a
    tokens-mode store migrated to users mode, password logins, fake salts,
    the lockout and its end, two users isolated until a grant, readers and
    trainers, quotas and limits refused above the level above, API tokens,
    a password change, the audit log, a batch, 2 000 jobs read in pages of
    1 000, a crash and a clean stop with a job running and others queued,
    `jobs.retry`, a silent server noticed by the heartbeat in seconds, the
    protocol's conformance suite against a users-mode server with a
    password login, and a fuzz phase of mutated password handshakes and
    requests of the new operations. Every test keeps its accounts, jobs and
    audit files in its own directory, never in the state directory.

## Data and jobs for real studies

S36. **Datasets are parsed once, keyed by content.** The field report's
    calls spent 2.4 s re-reading the same 70 MB CSV for 0.03 s of
    training. The first job on a CSV turns it into the library's table
    and writes it to `cache_dir` as `SHA256.nmzd`; tables stay in memory
    (LRU within `dataset_cache_mb`, a table in use never dropped) and
    every job makes its own dataset from the shared, unchanging table.
    Keying by content shares one copy across names and projects; the
    copy is kept undecided (the CSV's first row as text too), so a job
    still decides its header the way the CSV loader would, and a cached
    dataset is the same floats as one read directly. The copy is derived
    data: outside quotas, removed with the last dataset of its content.
    `cache_dir` defaults beside `datasets_dir`, so a test that names its
    datasets directory never writes into the state directory.

S37. **Jobs have types; predict and importance are jobs.** A million-row
    evaluation cannot be one synchronous request, and should run where
    the model and the GPU are. `jobs.predict` and `jobs.importance` use the
    same queue, fair scheduling, limits, devices, persistence and events
    as training; they claim no model (they never write it). A predict
    job's rows are a CSV in the jobs directory, downloaded like a model
    (`jobs.output`) and removed with the job; an importance result is a
    map kept in the job (`result_mp`). A training job over several
    datasets keeps their names in its request; resuming after a restart
    compares a hash of their hashes.

S38. **The GPU is released when idle.** A shared card should not stay
    occupied by a server that does nothing. The worker threads count
    their GPU use as they select their device; the listener's loop checks
    every 10 s and, after `gpu_idle_release_minutes` with nothing on the
    GPU and no `keep_alive` pending, calls `nmz_backend_release_idle`
    with the lock held, so no GPU work starts meanwhile. Asking the
    device would create the context again, so after a release the
    devices list shows the last snapshot. `keep_alive` is bounded by a
    setting in the usual hierarchy (system, user, project): how long one
    request may keep a shared GPU is a policy, like the GPU minutes.

S39. **What the GPU holds per thread is in the log and in `show device`,
    and a test keeps it flat.** Production on Windows became 28 times
    slower per epoch after a few thousand requests: every request thread
    left its CUDA stream, cuBLAS handle and buffers on the card (8.5 MiB),
    5.8 GB filled the card and Windows paged 11 GB more to system memory.
    The library now pools those states (its decision 203); the server
    shows them so that a regression cannot hide again: `thread_states`,
    `thread_states_busy` and `thread_states_mb` per GPU in
    `server.capabilities` (P62), and a log line `event=gpu message=held`
    with the count, the library's memory and the device's free memory
    after every GPU job and whenever the count changes (one line per
    request would drown the log; a change is what matters). The GPU test
    (`server_it --gpu`) sends 500 requests and jobs from separate
    connections and four client threads, and checks that the states stay
    as many as compute at once, the device's free memory within 64 MiB,
    the library's memory within 32 MiB, and an epoch of a fixed workload
    within twice its time at the start of the same run (a reference
    measured on the machine itself: a stored number would be one GPU's).
    The release's log line said `event=gpu event=released`; it is
    `message=released` now, like every other line.

S40. **Every training job logs where its time went.** One line per job,
    after it ended: `event=job message=timing model_s data_s data=...
    train_s save_s cleanup_s`, where `data` says where the first dataset's
    table came from (`memory`, `disk` = its `.nmzd` copy, `parsed`, or
    `nmzd` = an uploaded `.nmzd`), taken per thread from the dataset cache
    (S36). With the program's `NEUROMZ_TIMING=1` (its C19) a slow call can
    be split end to end without a profiler: on the laptop a job on a known
    60 MB dataset spends 5–13 ms on its data, and the per-call figure of
    the changelog includes the epoch itself (it said so nowhere). After a
    release `show device` also keeps the compute capability of the last
    look, as it keeps the total memory.

S41. **A job prepares, then runs; the GPU clock starts when it computes.**
    A worker that takes a job sets it `preparing` (an event, the log line
    `state=preparing`) and reads the model and the datasets; the job is
    `running` only when the first computation starts, with `setup_s`, the
    setup's length, in its record (so far, while it prepares). `gpu_t0`
    started before the model file was read: with `gpu_minutes_per_day` set,
    a first job's 191 s of parsing 66 CSVs would have been charged as GPU
    time. It starts at `running` now (a job that failed while preparing is
    charged nothing). Every check of "a job that has started and not
    finished" (cancelling, the concurrency limits, a stop, a restart,
    deleting, a project's deletion) counts `preparing` with `running`. A
    predict job predicts in chunks of 16,384 rows — whole chunks of the
    library's 256, so the numbers are those of one call — and reports rows
    done of total (`unit` `rows`), checking for a cancel between chunks; an
    importance job reports passes (the library's `on_pass`, decision 206,
    which also stops it on a cancel). A batch's mini-batch total no longer
    counts predict and importance jobs as "not known yet". A training
    job's result says `early_stopped` and `target_loss`, so a client words
    a run that reached its epoch limit as such (the library's decision 205).

S42. **Finished jobs and batches can be deleted** (`jobs.delete`,
    `batches.delete`, PROTOCOL P63). They stayed for `keep_finished_hours`,
    so a study's test runs crowded every listing for three days. Who may:
    an admin; else at least a trainer of the job's project who owns the job
    or owns the project (cancel's rule, with a reader excluded even when it
    submitted a predict job). A queued, preparing or running job is
    `conflict`, as is one a subscriber follows at that moment; a batch goes
    only when every job in it has finished, with its jobs, and only when
    the caller may delete each of them (else `forbidden`, naming an owner).
    The job's files go with it (its record, events and predicted rows).

S43. **An upload survives a dropped link** (PROTOCOL P67). A resumable
    upload's bytes are written to `datasets_dir/.partial/` as they arrive
    (one file per project, user, dataset name, SHA-256 and size; `+`
    separates them, a character no name has), not collected in memory: a
    link that goes loses nothing that arrived, even while the server still
    believes in the connection (its keepalive needs about 25 s to notice).
    So a resumed upload takes the file over from such a connection: a
    claim, under one lock, names the request that writes it; the old one's
    next DATA finds the claim gone and ends with `conflict`, and the new one
    truncates the file to its `offset` and appends. `datasets.upload_offset`
    says how many bytes are held. At END the whole file is read back (an
    upload is in memory there anyway, as before), checked against the named
    SHA-256 and stored; the partial file goes. A wrong hash is
    `integrity_error` and the bytes go too; ABORT gives them up; files not
    resumed within 24 hours are deleted by the sweep (`plat_file_mtime`).
    Without `resume` an upload is as before.

S44. **A queue per model.** `hold()` used to claim the model at submit and
    refuse a second writer. A job's model queue is the set of earlier jobs on
    the same project and model that have not ended (`model_ahead`): the
    scheduler skips a job with one, saying "for jN (an earlier job on model
    M)", and goes on to other jobs, so other models are not held up. A
    writing job claims the model at submit when the claim is free (a reader
    ahead holds none); otherwise the claim is handed straight from the
    writer that ends to the next writer in the queue (`store_model_handover`,
    one step under the store's lock, never released in between), and a job
    that reaches the front unclaimed claims it then or fails with the reason.
    `finish()` of a failed or cancelled job cancels the model's later queued
    jobs, each with "job jN, ahead of it on model M, failed: ..." (which in
    turn cancels the ones after it). After a restart the queue is the same:
    jobs keep their numbers. Tested by `t_fifo` (waiting text, another
    model's job running meanwhile, the cancel cascading, the order of start
    and end, the model free at the end).

S45. **The fast CPU kernels by default** (`[compute] cpu_kernels = fast |
    reference`, the library's decision 208). Set process-wide at start, so
    every job and request on the CPU uses it; traces always run on the
    reference (the library sees to that). `server.capabilities` says which
    (P72). The server is now built with OpenMP when the compiler has it
    (`NMZ_OPENMP`, default ON): a CPU job's products use `[compute]
    cpu_threads` threads (0 = the library's default, every core). With
    several CPU jobs at once (`max_concurrent_jobs`), set `cpu_threads` to
    the cores divided by them, or the jobs share the cores badly. The
    example configuration is generated again (`--example-config`): it had
    missed keys added since it was last written.

### A field report's fixes; the Windows check (2026-11-30)

S46. **A batch is accepted whole; its jobs past the queue's limits are
    held** (PROTOCOL P74, capability `queue-hold`). A 20-job sweep met a
    per-user `max_queued_jobs` of 16: the 17th submission was `queue_full`,
    and the rest had to be fed by hand as jobs finished. A job submitted
    into a batch past the limits (`queue_room`: the system's `queue_size`,
    the project's and the user's `max_queued_jobs`) is placed `held` (a new
    state, written like the others, so a restart keeps it), its `waiting`
    naming the limit. `promote()` moves held jobs into the queue, oldest
    first, while the limits leave room; it runs wherever a place may free
    or a job is placed: before every scheduling pass (the workers'
    `next_job`), right after a job leaves the queue for `preparing`, after
    `jobs.cancel` and `batches.cancel` (every worker may be busy, so
    nothing else would look), once a minute in the sweep (a raised
    `max_queued_jobs`), at the end of a restart's restore (S50), and before a new job is placed (`place()`), so a
    later job never passes a held one of the same user and project. An owner and
    project whose oldest held job does not fit is skipped for the rest of
    a pass (its later jobs cannot fit either). The limits still bound the
    queue itself: held jobs do not count in `queue_room`. `[jobs] max_held`
    (1000) bounds what is held server-wide; past it, and for a job without a
    batch, `queue_full` as before; `max_held = 0` turns holding off (and
    the capability with it). What happens on cancel: a held job is a
    waiting job everywhere — `jobs.cancel` ends it `cancelled` at once,
    never started (and the later jobs on its model with it, S44);
    `batches.cancel` ends every queued and held job of the batch in one
    step under the lock, so none is promoted meanwhile, and wakes the
    workers so the places go to other users' held jobs; `jobs.delete` and
    `batches.delete` are `conflict`; `jobs.retry` places a retried job the
    same way. A held job keeps its place in its model's queue
    (`model_ahead`, `model_next` count it), and a model's claim may be
    handed to it. A server rolled back to before S46 reads a `held` job
    file as `failed` (an unknown state); cancel the held jobs first.
    Tested by `t_held` (6 jobs with `max_queued_jobs` 2: 2 run, 2 queued, 2
    held with their reason; the batch's counts; `queue_full` outside a
    batch; held over a restart; a cancelled queued job's place to the
    oldest held one; a held job cancelled; the batch cancelled; `max_held`
    0 refuses).

S47. **The build in every version line** (PROTOCOL P73). A field report's
    warning that a server was older did not say which build it was. Each
    repository stamps a build id at every build (`cmake/build_id.cmake`, a
    custom target writing a header only when the id changed): the git
    short SHA of the source, `-dirty` for a modified tree, and the build
    date in UTC (`SOURCE_DATE_EPOCH` gives a reproducible one; outside a
    checkout the SHA is `unknown`, and so it is for a tree that is not the
    top of its own checkout, such as an archive unpacked inside another
    repository, rather than that repository's commit). `--version` prints the server's,
    the library's (`nmz_build_id`) and the protocol library's
    (`nmzp_build_id`); the start-up log line has `build=` and
    `library_build=`; `server.info` has `build`, `library_build`,
    `protocol_build`, and `server.capabilities` `version`, `build`,
    `library_build`. Only `src/build.c` includes the generated header, so
    a new id recompiles one file. The greeting does not carry it (an
    unauthenticated peer learns no more than the version).

S48. **The GPU driver: the server's default, a request's choice**
    (PROTOCOL P75, capability `gpu-driver`; the library's decision 210).
    `[compute] gpu_driver = native | cudnn` is set process-wide at start (with
    `cudnn_path`, cuDNN's directory, when given); a request or a job that
    names `gpu_driver` gets it on its own thread (`work_gpu_driver`, next to
    `work_device`, reset by `work_device_done`), checked when a job is
    submitted. The CUDA backend in `server.capabilities` says the default
    (`gpu_driver`), cuDNN's version or why it is missing (`cudnn`,
    `cudnn_reason`) and the convolution calls cuDNN computed
    (`cudnn_convs`). A job that asks for cudnn where cuDNN is missing runs
    the native code, as the library does; the device info says so. Native
    is the default: the jobs here are MLPs, recurrent nets and Transformers,
    which have no convolution (cuDNN changes nothing for them), and cuDNN is
    a 1 GB dependency the server does not need otherwise.

S49. **`cpu_threads` is the library's thread count** (the library's
    decision 214). The server set `OMP_NUM_THREADS` from `[compute]
    cpu_threads` in its own `main`. The OpenMP runtime had already read it
    by then, when it loaded with the program, so the key changed nothing:
    a server configured for 5 threads computed with 6. Found on the
    production machine, whose `show device` said 6. The server now calls
    the library's `nmz_threads_set(cpu_threads)` before any job or
    request runs. Every parallel region of the library uses that count,
    and `server.capabilities` reports it as the cpu backend's `threads`.
    The key wins over `OMP_NUM_THREADS`; with 0, OpenMP's default applies
    (`OMP_NUM_THREADS` if the server was started with it, else every
    core). Tested by `t_cpu_threads` (a restart with `cpu_threads = 3`
    reports 3, 1 in a build without OpenMP, and the default again after).

S50. **Held jobs are promoted as soon as a restart restores the queue.**
    A restart can leave room that was not there before it stopped: a
    raised `queue_size` or `max_queued_jobs`, or queued jobs that fail at
    start because their model is gone. `restore()` now ends with
    `promote()` when it kept held jobs, so they join the queue, oldest
    first, before any worker or request looks; the start-up log line
    `the queue after the restart` counts them (`promoted=`). Measured
    first: with `queue_size` 2 raised to 16 over a restart, the held jobs
    were already queued 0.24 s after the restart began (server start
    included) without the change, because each worker's first scheduling
    pass (`next_job`) calls `promote()` too; the once-a-minute wait the
    field report feared needs every worker busy, which a fresh start never
    has. The change makes the promotion part of the restore itself rather
    than a side effect of the workers' timing, and logs it. Tested by
    `t_held_restart` (2 running, 2 queued, 2 held with `queue_size` 2; after
    a restart with 16 both held jobs leave `held`, and the log says
    `promoted=2`); `t_held`'s restart, with no room, logs `promoted=0` and
    keeps them held.

S51. **Float64 columns: the parsed copy keeps them, windows are scaled
    from them** (PROTOCOL P76, capability `nmzd-f64`; the library's decision
    215). A table now keeps a CSV's numeric columns that float32 cannot
    hold exactly (prices such as 2650.123) in double precision, and a
    `.nmzd` version 2 may store float64 columns; windows are scaled from
    the double values. The server's parsed copy of a CSV (S36) is written
    with those columns (`nmz_table_save_nmzd_f64(..., "auto")`), so a job
    reading the copy from disk gets the same windows as one that parsed the
    CSV. Its name changes to `SHA.f64.nmzd`: a copy written before (float32
    only) is not read again, and is removed when the new one is written or
    the dataset goes. Uploaded version-2 files are checked whole, as any
    `.nmzd`. Tested by `t_nmzd_f64` (a CSV of prices, its float64 `.nmzd`
    and its float32 `.nmzd`, each trained with minmax windows from the same
    stored model: the CSV and the float64 file give the same loss to the
    bit, 0.00093123098632074276, the float32 file another, 0.00093170193;
    the CSV again from its copy the same; the copy is version 2).

S52. **Compressed uploads** (PROTOCOL P77, capability `upload-zstd`). A
    `datasets.upload` with `"encoding": "zstd"` gets a decoder
    (`nmzp_zdec`) with the request: DATA frames are decoded as they come,
    the decoded bytes go where a plain upload's go (the request's data, or
    the partial file of a resumable upload, S43), and the SHA-256 that END
    checks is the wire's. Bounds: at most `size - offset` decoded bytes
    (the output stops there: `integrity_error`), at most a window of
    `[limits] upload_zstd_window_mb` (128; rounded down to a power of 2;
    `payload_too_large`, naming the limit), at most zstd's worst case of
    compressed bytes, and one frame. At END the frame must have ended and
    decoded to the size; a whole (not resumed) upload that names its
    `sha256` is checked against the decoded bytes. Memory: a decoder holds
    the window or the file, whichever is smaller (the frame records its
    content size), per upload being received. `upload_zstd_window_mb = 0`
    takes plain uploads only and does not announce the capability.
    Tested by `t_zstd_upload`: a 3 MiB CSV sent compressed (4.3% on the
    wire) and plain give the same dataset SHA-256; a wrong `sha256`; a
    compressed resumable upload cut halfway holds a prefix of decoded bytes
    and resumes compressed from it; a stream past its size (decoding to 3
    MiB against 1,000 bytes), short of it, garbage, `encoding` gzip; a
    window past a 1 MiB limit; the capability gone with 0.

S53. **Generation streamed** (PROTOCOL P78; the library's decision 216).
    `work_generate`'s options are parsed once (`gen_options`) for both
    ops; models with a BPE tokenizer are accepted (they were refused for
    want of a character vocabulary), with `top_p`, `stop` (a str or a
    list), `repetition_penalty` and `end`. `models.generate_stream` is a
    stream op: the head (`kind`, `device`) goes with the first piece, each
    piece of the library's `on_text` is a DATA frame from the request's
    thread, and END carries the size and SHA-256 of them all; an ABORT, or
    the connection going, makes `on_text` return non-zero, which ends the
    generation at once. An error before the first piece is an ERROR; after
    it, the stream stops without END (the client sees the request end
    without a valid stream). Tested by `t_generate_stream`: the
    capabilities; a character Transformer on prose streamed with top-p, a
    penalty and two stop texts, equal to `models.generate`'s text for the
    same seed and without the stop text; `count` 2 (`bad_request`) and a
    model of items (`invalid_argument`) refused.

S54. **A released GPU still says its driver and cuDNN.** After an idle
    release (S38) `server.capabilities` answered the cuda backend from the
    last look before the release, and that branch wrote no `gpu_driver`,
    `cudnn`, `cudnn_reason` or `cudnn_convs` (S48): `show device` lost its
    driver line whenever the GPU was idle, which on a server with
    `gpu_idle_release_minutes` is most of the time. The released answer now
    has them, still without asking the device anything: the driver is the
    one in force on the answering thread (the server's `[compute]
    gpu_driver`; a request's own lasts only while it computes), and cuDNN's
    version or reason and its call count come from the last look, which
    stays true while released (cuDNN is loaded once per process, and any
    GPU work ends the release). Without a last look (the query before the
    release failed) the reason says so. Tested by `t_gpu_released` (the GPU
    test): after `server.release` the cuda item is the released one
    (`memory_free_mb` nil), its driver, cuDNN and `cudnn_convs` equal the
    live answer's before the release, and a second answer is still the
    released one.

S55. **A model cache for inference** (PROTOCOL P79, capability
    `model-cache`; the library's decision 218). Every `models.predict`,
    `models.test`, `models.generate` and `models.generate_stream` read its
    model file again (S11: each request its own net), about 5 s for GPT-2
    small before its first token. Recently used nets now stay loaded
    (`mcache.c`):
    - **An entry** is one loaded net: the project, the model's name, the
      store's *stamp* of the file it was read from, and the device it
      computes on. The stamp is a process-wide counter the store gives a
      model at its first use and again at every write of its file (an
      upload, an overwrite, a training job's save; a deleted and recreated
      model gets a new one), so a stale net never matches a request: the
      lookup wants the stamp the store has now, and every write and delete
      also frees that model's idle entries at once (`mcache_forget`). A
      request that began before a write finishes on the net it had; a net
      that comes back after its model was written is freed, not kept.
    - **Exclusive use.** A request checks its entry out and gives it back
      (nets are not shared between threads, S11). A second request for a
      busy model reads the file, as before, and computes beside it; when it
      gives its net back, at most one copy per model and device stays (the
      other is freed). A failed request's net is never kept.
    - **One device per entry.** An entry used on the GPU serves only GPU
      requests and a CPU entry only CPU ones, so a CPU request never moves
      a net's GPU memory (which the library would do on the host's thread
      while the GPU might be releasing).
    - **Inference only.** A net the cache keeps drops its gradients and
      optimizer state (`nmz_net_drop_training_state`, decision 218): it
      holds its parameters alone, 482.6 MiB for GPT-2 small instead of
      1.9 GiB, with the same output, bit for bit.
    - **Bounds.** `[compute] model_cache_mb` (default 2048; 0 = no cache):
      the nets' host memory as `nmz_net_host_bytes` measures it when they
      come back (activations included); the least recently used idle
      entries go first, and a net larger than the whole bound is not kept.
      `[compute] model_cache_idle_minutes` (default 30; 0 = only the bound
      frees them): an entry unused that long is freed by the listener's
      periodic check (every 10 s); a request's `keep_alive` (S38) keeps its
      entry at least that long.
    - **The GPU's release** (S38) first gives back the cached nets' device
      copies (`nmz_net_release_device`: parameters to the host, caches
      dropped), so no cached tensor holds the context and the release frees
      it as before; the host copies stay, and the next GPU request uploads
      the parameters again (no file read). Until the release has ended, no
      cached net gives GPU memory back elsewhere (one lock), and a request
      gives its net back before its GPU count drops, so the release never
      meets a net in use.
    - **Access.** The lookup comes after the request's project and role
      checks (`api_project`, reader) and the store's lookup of that project
      and name: a cached net is only handed to a request that may read that
      very model. `server.capabilities` reports counts and MiB only, never
      names (they may be other projects').
    - **What it reports.** Each inference answer (and a stream's head) has
      `model_cache`: `hit`, `miss` or `off`, and `load_s`; the map
      `server.capabilities` → `model_cache` has `limit_mb`, `idle_minutes`,
      `models`, `in_use`, `mb`, `hits`, `misses`, `evicted` (`show server`
      prints it). `models.trace` still loads its own net (it records the
      reference path and sets a trace on the net).
    Measured on the laptop (CPU, 1 thread, GPT-2 small, a streamed
    `generate` of 30 tokens, four in a row): the server before the cache
    (b8acb33) gave its first text after 4.25–4.47 s every time; with the
    cache the first request took 4.47 s and the next three 0.14–0.16 s, the
    same text, the tokens per second unchanged (14–20). Tested by `t_model_cache`: a second generate is a hit with
    the same text, plainly and streamed; 18 concurrent generates on one
    model give the same text and leave one copy, none in use; a retrained
    model and an overwritten one are read again (a miss, the new text); the
    idle release (1 minute: freed 69 s after the last use); the bound (two
    0.6 MiB models in 1 MiB: the older goes; 2.5 MiB is never kept); `off`.
    `accounts_it` checks access: alice's cached model is not found for bob
    (by project or by name), his own `am` is his, and once she grants him
    reader he predicts from her cached entry.

Also on Windows: the partial files of resumable uploads (S43) are opened
with `FILE_SHARE_DELETE` (`plat_fopen_shared`): a taken-over upload could
not remove its file while the old connection held it open, so the file
stayed (and `datasets.upload_offset` still counted it) until the sweep.

### The source layout (2026-12-01)

S56. **The queue in four files.** `jobs.c` had grown to 2,525 lines. It
    keeps the queue's state, the job objects, scheduling, start-up and the
    API (1,367 lines); its sections moved unchanged into `jobs_files.c`
    (the job and batch files on disk), `jobs_run.c` (one job run by a
    worker: training, predict, importance, the progress callbacks) and
    `jobs_batches.c` (batches and the subscriptions to a job's events).
    `jobs_internal.h` holds what they share: the job and batch records,
    the state names, the queue's globals (declared `extern` there, defined
    in `jobs.c`) and the 27 functions another of the four files calls,
    which lost their `static` and nothing else. No logic changed; the
    other files keep the flat `src/` (the library's layout is its
    decision 219). Tested: GCC and Clang, every server suite.

### The model cache on the GPU, checked on Windows (2026-12-01)

S57. **A job on the GPU has the card: the cached models give their GPU
    copies back when it starts.** S55's cache keeps a net used on the GPU
    there between requests: GPT-2 small holds 482.6 MiB of the card for
    as long as it stays cached (30 minutes by default), and the library
    counts it against `max_vram_mb`. A training job that needs most of the
    card then failed with `out_of_memory` beside a model nobody was using.
    Now a job that runs on the GPU first calls `mcache_gpu_job_begin`: the
    idle cached nets give their device copies back
    (`nmz_net_release_device`, as the GPU's release does, S55), their host
    copies stay, and the job's log line says so (`event=job id=jN
    message="the model cache gave back the GPU copies of N cached
    model(s), M MiB, before the job (their host copies stay)"`). Until the
    job ends (`mcache_gpu_job_end`), a net that a GPU request gives back
    keeps no device copy either (a request computing when the job starts
    gives its copy back when it ends), so a request during a job uploads
    its parameters, computes and frees them, as before S55. Always, rather
    than only when the job's memory needs it: what a job will hold is not
    known before it allocates (its activations, the backward's buffers,
    cuBLAS's and cuDNN's workspaces), and the cost is one upload at the next
    GPU request, without reading the file (GPT-2 small: its first token
    after 0.12 s, against 0.006–0.009 s with its copy on the GPU and 5.2 s
    from the file). The lock order is S55's (`g_devmu`, then the cache's
    lock); a GPU request's give-back now takes `g_devmu` too, which only
    orders it with the other device frees.
    Tested: `t_gpu_cache` (the GPU test, `--gpu`): a cached net's 65 MiB stay
    on the GPU between two requests with the same outputs; a GPU job
    beside it logs the line, the library's GPU memory drops by those 65 MiB,
    the next request is a hit (uploaded again) with the same outputs; a
    release frees them the same way (S55 on a real GPU). Measured on the
    GTX 1660 Ti with `max_vram_mb = 5000`: an MLP 512-4096×4-1 trained at
    batch 15,360 needs 4,769 MiB alone. Beside GPT-2 cached on the GPU
    (488 MiB held) it failed with `out_of_memory` (94.5 MiB of the device
    free); now its line says 483.8 MiB went back, it runs at its 4,769 MiB,
    and GPT-2 stays cached (the next request a hit, the same text). A
    GPT-2 request while a job of 2.9 GB runs: the library held 2,934 MiB
    before it and 2,890 after it (3,417 and 3,421 before this change:
    GPT-2's copy stayed beside the job).

S58. **The GPU's release counts what the cached models gave back, and
    nothing may keep the context.** S55 gives the cached nets' device
    copies back before `nmz_backend_release_idle`, which then counted only
    what was left: with GPT-2 cached, `neuromz release` said "4.0 MiB given
    back" for 487.1. The release now adds what the cached copies gave back
    (the library's `mem_used` before and after them) to `freed_mb`, and its
    log line has `cached_mb`. It also found that the release was not one:
    the library resets the device (and frees the CUDA context) only when
    no tensor holds device memory, and a cached GPT-2 kept 0.2 MiB, its
    head's unused bias (fixed in the library, decision 220). The server
    process kept 68.8 MiB of the card through every "release"; now 0.0. A
    release that leaves anything held logs a warning (`message="released,
    but tensors still hold GPU memory: …"`). Tested: `t_gpu_cache` checks
    that the release's `freed_mb` includes the cached copy and that
    `held_mb` is 0.

S59. **Paths beyond Windows' MAX_PATH.** The build of the guide
    (docs/SERVER.md in the program's repository), run in a fresh clone
    deep in `%TEMP%`, failed the conformance suite: an upload's partial
    file (S43) is named `project+user+name+sha256+size.part`, 100
    characters and more, and in the test's 154-character datasets
    directory the path passed 260 characters (248 for a directory), where
    the plain Win32 calls stop. Every path the server hands the file API
    now goes through `wpath()` (src/plat.c): a path whose full form has 240
    characters or more is made absolute (`GetFullPathNameW`, which also
    turns `/` into `\`) and gets the extended-length prefix (`\\?\`,
    `\\?\UNC\` on a share); shorter paths are passed as before. New
    `plat_rmdir`. The library's own file calls (a job reading a model or a
    data file, a parsed table) are unchanged: their names are short (a
    model's or dataset's name, a SHA-256), so they reach the limit only in
    a directory of about 170 characters. Tested (unit): a 301-character
    directory, a file in it written, read, listed, renamed and removed,
    the directories removed; without the prefix every step fails. The
    integration and accounts tests pass in 144- and 148-character
    directories.

### Private files (2026-12-01)

S60. **The server's files are its own.** The tokens file and
    `accounts.json` were written 0644 (the default umask): any local user
    could read the token hashes, which are what a client proves it knows,
    and the password hashes. Now, on POSIX, the server sets the umask to
    077 first thing (`plat_private_init`), so everything it creates is 0600
    and every directory 0700, the library's own writes of models and
    tables included; `plat_fopen` for writing sets 0600 on the open file,
    so a rewrite, an append (the audit log, a job's events) or the
    temporary file of an atomic replace is private even when the old file
    was not. On Windows (`win_private`, plat.c) a file or directory gets a
    protected DACL with full control for the process's user (the service's
    LocalSystem, or whoever runs it), SYSTEM and the Administrators — what
    the README's `icacls` line did by hand — with inheritance for
    directories; `plat_write_file` gives the temporary file that DACL
    before the replace. At start-up (`private_files_fix`, private.c) the
    configured directories (models, datasets, cache, jobs; not the state
    directory itself, which a test's server must not touch) and files
    (tokens, accounts, audit, log) are made private where others could read
    them, with a warning per file and a count per directory. A file owned
    by another user (an administrator's `root:neuromz` 640) is left alone,
    and reported only when every user can read it. Tested: `test_private_files`
    (modes after create, rewrite, append and replace; a file and a
    directory left open made private once; on Windows the second call finds
    nothing open), and the integration test starts its server with a 0644
    tokens file and audit log, checks the warnings and 0600, and at the end
    walks everything the server wrote (no group or other bit). The Windows
    code was not compiled here (no Windows headers on the laptop): the
    Windows machine builds and checks it.

S61. **A model is described without its weights** (PROTOCOL P80,
    capability `model-structure`). `models.download` takes `"parameters":
    false`: the server loads the model and sends its structure
    (`NMZ_SAVE_STRUCTURE`, the library's decision 221) from a temporary
    file, like the slim download; it is not a whole download for
    retention. `models.parameters` loads the model and sends the values of
    the chosen layers (whole, or the first `max_columns` of every row) as
    one stream. A remote `show` of GPT-2 small (the program's C42) receives
    1.1 MiB instead of 476; on the laptop its 5.1 s are the server reading
    the model file (4.6 s), which a cached structure could save later.
    `server.capabilities` now lists `nmzd` in `dataset_formats` (an
    oversight: `datasets.upload` has taken it since S44). Tested:
    `t_structure` (the structure is smaller and loads as a structure-only
    net with the file's layers; layer 0's values and every layer's first
    column equal the file's, with read permission; a layer that does not
    exist is `bad_request`).

S62. **A refused request leaves the cached model cached.** The program
    asks `models.generate_stream` first and falls back to
    `models.generate`; for a model of items the stream is refused
    (`invalid_argument`) after the request had checked the cached net
    out, and S55's rule dropped the net of every failed request, so the
    generate that followed read the file again: a model of items always
    missed the cache. A request refused for its arguments
    (`bad_request`, `invalid_argument`) never changed the net, so it now
    goes back to the cache like a successful one; a failure while
    computing still drops it. Tested in `t_model_cache` (a refused stream,
    then a generate: a hit).

S63. **A job's GPU memory is its own.** The job's "GPU memory at most"
    (`gpu_memory_peak_mb`) was the library's `mem_peak`, the process's
    highest use since it started: every job after a large one reported
    the large one's figure. The job's thread now resets the library's
    per-thread peak (decision 222) when it starts on the GPU (after the
    cached models gave their copies back, S57) and reads it at the end:
    its own tensors and resident data at most, other jobs and the
    backend's workspaces not included. GPU only: checked on the Windows
    machine.

S64. **A released GPU says why.** After an explicit `release`, the
    program's `show device` said "released after 5 idle minutes": it only
    knew `released`. `holding` now has `release_reason` (`"idle"` or
    `"request"`) and `released_s` (PROTOCOL P81), and the program words
    each case; an older server's is just "released". Tested in
    `t_gpu_released` (GPU test).

S65. **Windows are cut per batch, not kept** (the library's decision 223;
    PROTOCOL P82). Every window of a run was built in memory, so
    `max_dataset_memory_mb` (4096 MiB) allowed about 74,000 windows of
    200 bars × 72 features, and a real series (an M5 series has millions
    of bars) failed. `work_data_ex` now asks the library for lazy windows:
    one copy of the series' columns, the window starts, the targets; each
    mini-batch's windows are cut when the batch is needed. Everything that
    reads windows goes through it: training (one file or several),
    validation, test, `test --out` and `predict --data` (predict jobs, in
    chunks of whole library chunks), `show importance` (the permutation is
    applied while cutting) and the single samples of `predict --sample` and
    `trace`. The numbers are those of windows made at once, bit for bit
    (the library's tests; the program's smoke test compares a run here and
    on the server). `max_dataset_memory_mb` now bounds what a job holds:
    for windows, the series and the targets. `server.capabilities` has
    `limits.max_dataset_memory_mb` and `datasets` (`held`, `mb`,
    `peak_mb`, `limit_mb`, `windows: "lazy"`): the datasets jobs and
    requests hold now, which `show server` prints. On a GPU the windows are
    cut on the host and uploaded per batch through the existing path (a
    lazy dataset is never resident on the device): checked on the Windows
    machine, with any faster gather on the device as later work.

S66. **A validation file's own window ends** (PROTOCOL P82, the
    program's C43). `window.val_rows` names the validation dataset's
    column of window ends (default: `window.rows`), so one bar file with a
    training mask and a validation mask is both the data and the
    `--val-file`. Capability `val-window-rows`.

### The Windows check of the last 2.0.0 items; one server for the CPU and the GPU (2026-12-01)

S67. **The server links nothing of CUDA** (the library's decision 224).
    The library's CUDA backend is a module loaded at run time
    (`neuromz_cuda.dll`, `libneuromz_cuda.so`), so `neuromz-server` is the
    same file with or without the GPU: `-DNMZ_CUDA=ON` builds the module
    too, next to the server (the server's target depends on it). The
    module is looked for next to the server, then in `[compute]
    cuda_module` (its file or its folder; empty = `NMZ_CUDA_MODULE`), which
    `compute_setup` hands to the library before the GPU is first probed.
    Without it the server computes on the CPU, and `server.capabilities`'
    cuda backend (so `show device`) says what is missing and how to add it.
    Checked on Windows: a server alone in its folder starts on the CPU, its
    log's start line has `cuda="no CUDA module: neuromz_cuda.dll is not next
    to the program (FOLDER); unzip the CUDA package next to the program or
    set cuda_module to its folder"`, and a client's `show device` shows the
    same reason; the same file with the module beside it starts on the GPU.
    `neuromz-server.exe` imports no CUDA library (`dumpbin /dependents`). A
    GPU job's lazy windows (S65) are now cut on the GPU (the library's
    decision 225): an epoch of 29,801 windows of 200 × 72 on the GTX 1660 Ti
    takes 0.29 s instead of 4.29 s, the same weights.

S68. **What the server creates on Windows is its own from the start**
    (S60's Windows half). S60's `win_private` compiled under MSVC `/W4 /WX`
    and protected what it was given: the tokens file, `accounts.json`, the
    log and the audit log at start-up, and every atomic replace. But on
    Windows nothing played the part of POSIX's umask 077: a directory the
    server created (models, datasets, `.cache`, `.partial`, jobs,
    `models\.client`) inherited its parent's entries, and so did everything
    made in it (models, uploaded data, parsed tables, job events) and a
    file `plat_fopen` created after the start-up fix (the audit log). In a
    fresh state under `C:\dev`, `icacls` showed `BUILTIN\Users:(RX)` and
    `NT AUTHORITY\Authenticated Users:(M)` on all of them until the next
    restart's fix. Now `mkdir1` gives a directory it creates the protected
    DACL at once (what is made in it inherits the three entries, the
    library's own files included), and `plat_fopen` and
    `plat_fopen_shared` give it to a file they create; a file that existed
    keeps what it has. Tested: the integration test now checks Windows too
    (it was POSIX only): the tokens file and the audit log start as plain
    copies with the test folder's inherited entries, the start-up warns for
    both, and every file and directory the server wrote is read with
    `GetNamedSecurityInfoW` (only the three; the fixed files and the
    directories protected). By hand with `icacls`: the 19 files and
    directories of a training run in a fresh state, none with another entry
    (before the fix, all but the tokens file, `accounts.json`, the log and
    the files written by an atomic replace let every local user read them).

## Deferred

TLS (protocol decision P25: an SSH tunnel or a VPN for now); locks kept across restarts; a precise memory
budget while building a model (a library hook); per-model access lists; reloading the tokens file without a restart;
several GPUs; macOS as a tested platform (it should build: POSIX).
