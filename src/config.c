/* config.c — the configuration schema and its three sources. One table
 * (k_keys) defines every key: its section, type, default, limits and
 * help; the parser, the environment, the flags, --print-config and the
 * example file all come from it. */
#include "config.h"
#include "server.h" /* retention_parse */

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "plat.h"

typedef enum { T_STR, T_INT, T_BOOL, T_ENUM, T_LIST } ktype;

typedef struct key {
    const char *section, *name;
    ktype type;
    const char *def;     /* default; "@models" etc. = computed from the state directory */
    long lo, hi;         /* T_INT */
    const char *choices; /* T_ENUM, T_LIST: "a|b|c" */
    size_t off, size;    /* the field in server_config */
    const char *help;
} key;

#define F(field) offsetof(server_config, field), sizeof(((server_config *)0)->field)

static const key k_keys[] = {
    {"network", "bind", T_STR, "127.0.0.1", 0, 0, NULL, F(bind),
     "Address to listen on. 127.0.0.1 (the default) accepts this machine only; 0.0.0.0 every\n"
     "IPv4 interface. Tokens never travel (a challenge and response), but the rest of the\n"
     "protocol is not encrypted: on an untrusted network use an SSH tunnel or a VPN (README)."},
    {"network", "port", T_INT, "6769", 0, 65535, NULL, F(port), "TCP port (0 = any free port)."},
    {"network", "max_connections", T_INT, "64", 1, 100000, NULL, F(max_connections),
     "Connections at once; more get too_many_connections at once (a client keeps one\n"
     "connection for all its requests and subscriptions)."},
    {"network", "idle_timeout_s", T_INT, "300", 10, 86400, NULL, F(idle_timeout_s),
     "Seconds a connection with nothing in flight may stay silent before it is closed (clients\n"
     "that want to stay send PING)."},
    {"network", "handshake_timeout_s", T_INT, "10", 1, 3600, NULL, F(handshake_timeout_s),
     "Seconds a client has to send its HELLO after the greeting."},
    {"network", "heartbeat_s", T_INT, "5", 1, 300, NULL, F(heartbeat_s),
     "Told to clients in WELCOME: the server answers a PING within this many seconds while the\n"
     "connection lives, so a client that hears nothing for a few times as long knows the\n"
     "connection is lost (TCP keepalive is on as well)."},
    {"auth", "enabled", T_BOOL, "true", 0, 0, NULL, F(auth_enabled),
     "Require a token: the client proves it holds one in the handshake (HMAC-SHA256 over the\n"
     "server's nonce), without sending it. If the tokens file does not exist and the server\n"
     "runs in a console, it creates the file with one admin token and prints the token once."},
    {"auth", "mode", T_ENUM, "tokens", 0, 0, "tokens|users|both", F(mode),
     "tokens: the tokens file only (as before). users: user accounts with passwords (the password\n"
     "never travels: PBKDF2 and a challenge and response) and their API tokens; the tokens file\n"
     "is imported once (each token becomes a user of the project \"default\", see the README).\n"
     "both: accounts, their API tokens and the tokens file. users and both need an admin first:\n"
     "`neuromz-server --create-admin NAME`."},
    {"auth", "accounts_file", T_STR, "@accounts", 0, 0, NULL, F(accounts_file),
     "Users (salts and verifiers, never passwords), API tokens (hashed), projects, members and\n"
     "their settings: JSON, written atomically. Readable by the server's account only."},
    {"auth", "password_iterations", T_INT, "600000", 4096, 10000000, NULL, F(password_iterations),
     "PBKDF2-HMAC-SHA256 iterations for new and changed passwords (clients derive the key; the\n"
     "server never runs PBKDF2 at login). 600000 is OWASP's 2023 figure for this hash."},
    {"auth", "max_failures", T_INT, "5", 1, 1000, NULL, F(max_failures),
     "Failed logins for one user name (existing or not) before it is locked for lockout_s."},
    {"auth", "lockout_s", T_INT, "300", 1, 86400, NULL, F(lockout_s),
     "How long a user name, or an address, stays locked after too many failures (doubling\n"
     "for each lockout in a row, at most a day). Locks live in memory: a restart clears them."},
    {"auth", "ip_max_failures", T_INT, "20", 1, 100000, NULL, F(ip_max_failures),
     "Failed handshakes from one address (any user, any token) before it is locked too."},
    {"auth", "tokens_file", T_STR, "@tokens", 0, 0, NULL, F(tokens_file),
     "One token per line: NAME PERMISSIONS TOKEN, permissions read, train or admin (comma-\n"
     "separated), the token as sha256:HEX (preferred) or plain text. `neuromz-server\n"
     "--new-token NAME PERMISSIONS` prints a new line to add."},
    {"compute", "backend", T_ENUM, "auto", 0, 0, "auto|cpu|cuda", F(backend),
     "The device for jobs and inference that do not ask for one: auto = the GPU if usable."},
    {"compute", "cpu_kernels", T_ENUM, "fast", 0, 0, "fast|reference", F(cpu_kernels),
     "The CPU code of jobs and inference on the CPU: fast (packed GEMM with AVX2/FMA when the CPU has it,\n"
     "threads, vectorised element-wise kernels; deterministic, within the library's documented tolerances of\n"
     "the reference) or reference (the library's reference loops, bit for bit). Traces always use the reference."},
    {"compute", "gpu_driver", T_ENUM, "native", 0, 0, "native|cudnn", F(gpu_driver),
     "The GPU code of jobs and inference that do not ask for one (a request's gpu_driver): native (the\n"
     "library's kernels and cuBLAS) or cudnn (NVIDIA's cuDNN 9 for the convolutions, where it is installed;\n"
     "elsewhere the native code runs). The library's docs/DESIGN.md says when each is faster."},
    {"compute", "cudnn_path", T_STR, "", 0, 0, NULL, F(cudnn_path),
     "The directory of cuDNN's libraries (cudnn64_9.dll / libcudnn.so.9); empty = NMZ_CUDNN_PATH, else the\n"
     "system's search path."},
    {"compute", "cuda_module", T_STR, "", 0, 0, NULL, F(cuda_module),
     "Where the CUDA module is when it is not next to neuromz-server: its file (neuromz_cuda.dll /\n"
     "libneuromz_cuda.so) or its folder; empty = NMZ_CUDA_MODULE, else next to the program only (where the\n"
     "NeuroMZ package puts it). Without the module, or without a usable GPU, the server computes on the CPU\n"
     "(and says why in its log)."},
    {"compute", "cuda_device", T_INT, "0", 0, 63, NULL, F(cuda_device),
     "Which NVIDIA GPU (sets CUDA_VISIBLE_DEVICES before CUDA starts, unless already set)."},
    {"compute", "cpu_threads", T_INT, "0", 0, 1024, NULL, F(cpu_threads),
     "Threads for one CPU job (OpenMP builds: the library's nmz_threads_set); 0 = OpenMP's default\n"
     "(OMP_NUM_THREADS when the server was started with it, else every core)."},
    {"compute", "max_ram_mb", T_INT, "0", 0, 100000000, NULL, F(max_ram_mb),
     "Host memory the library may hold for all jobs together (tensors, work space), in MiB; 0 = what the\n"
     "system has available. Work that needs more is refused with out_of_memory before it starts."},
    {"compute", "max_vram_mb", T_INT, "0", 0, 10000000, NULL, F(max_vram_mb),
     "GPU memory all jobs together may hold, in MiB; 0 = what was free when the GPU started.\n"
     "A training job that does not fit waits for the others, then is paused if it still does not\n"
     "(the jobs after it on its model wait; `jobs resume` runs it again)."},
    {"compute", "gpu_reserve_mb", T_INT, "64", 0, 1000000, NULL, F(gpu_reserve_mb),
     "GPU memory left free whatever the cap, in MiB, so that the driver does not page GPU memory out\n"
     "to the host: an allocation that would leave less fails, and the check before a job counts it as\n"
     "taken. 0 = the library's default (64, or NMZ_CUDA_RESERVE_MB)."},
    {"compute", "gpu_uncounted_mb", T_INT, "0", 0, 1000000, NULL, F(gpu_uncounted_mb),
     "GPU memory the driver takes beyond what the library counts, at the least, in MiB (the CUDA\n"
     "context's code as it loads, cuBLAS's and cuDNN's handles, the graphs, the allocator's rounding):\n"
     "the check before a training job adds it, less what the GPU has lost so far. Once the GPU has\n"
     "shown more (the most it lost since it started), that counts. The log's message=memory_used\n"
     "lines give the device's uncounted_peak_mb to set it from. 0 = only what the GPU has shown."},
    {"compute", "gpu_idle_release_minutes", T_INT, "5", 0, 100000, NULL, F(gpu_idle_release_minutes),
     "After this many minutes without a GPU job or request, the server gives back all the GPU\n"
     "memory it holds (cached memory, per-thread CUDA and cuBLAS state), as Ollama's keep_alive\n"
     "does; a request's keep_alive keeps it longer. 0 = never (the memory stays until exit)."},
    {"compute", "max_keep_alive_minutes", T_INT, "240", 0, 100000, NULL, F(max_keep_alive_minutes),
     "The longest keep_alive a request may ask (minutes; 0 = unlimited). Users and projects may\n"
     "lower it (settings max_keep_alive_minutes)."},
    {"compute", "model_cache_mb", T_INT, "2048", 0, 10000000, NULL, F(model_cache_mb),
     "Models kept loaded for predict, test and generate, in MiB of host memory: a request\n"
     "then skips reading the file (GPT-2 small: about 5 s). The least recently used go first.\n"
     "A model is read again after any write (upload, overwrite, training). 0 = no cache."},
    {"compute", "model_cache_idle_minutes", T_INT, "30", 0, 100000, NULL, F(model_cache_idle_minutes),
     "A cached model unused this many minutes is freed (a request's keep_alive keeps it longer);\n"
     "its GPU copy goes earlier, with the GPU's idle release. 0 = only the MiB bound frees them."},
    {"storage", "models_dir", T_STR, "@models", 0, 0, NULL, F(models_dir), "Where the stored models live."},
    {"storage", "datasets_dir", T_STR, "@datasets", 0, 0, NULL, F(datasets_dir), "Where uploaded datasets live."},
    {"storage", "cache_dir", T_STR, "", 0, 0, NULL, F(cache_dir),
     "Where parsed datasets are kept, as .nmzd files named by their SHA-256: a dataset is\n"
     "parsed once, then read in binary (also after a restart). Derived data, not counted in\n"
     "quotas. Empty = datasets_dir/.cache."},
    {"storage", "dataset_cache_mb", T_INT, "1024", 0, 10000000, NULL, F(dataset_cache_mb),
     "Parsed datasets kept in memory (least recently used first out), in MiB; 0 = none (each\n"
     "job reads the parsed copy from cache_dir)."},
    {"storage", "sync_writes", T_BOOL, "true", 0, 0, NULL, F(sync_writes),
     "Each file the server writes (models, checkpoints, jobs, metadata) is flushed to the disk\n"
     "before it replaces the old one, so a power cut or a crash of the system leaves the old file\n"
     "or the new one, never an empty or a torn one. Off: faster writes, safe against a crash of\n"
     "the server alone."},
    {"storage", "dataset_roots", T_STR, "", 0, 0, NULL, F(dataset_roots),
     "Directories whose files may be registered as datasets by path (separated by ;); empty = none."},
    {"storage", "default_save", T_ENUM, "server", 0, 0, "server|client", F(default_save),
     "Where a model goes when a request does not say: server = the model store, client = kept\n"
     "for the client to download, then forgotten."},
    {"storage", "allowed_save", T_LIST, "server,client", 0, 0, "server|client", F(allow_server),
     "The save choices clients may make (one or both)."},
    {"storage", "quota_per_user_mb", T_INT, "0", 0, 100000000, NULL, F(quota_per_user_mb),
     "Storage per user, in MiB: the only limit on what a user stores. Everything counts: models\n"
     "with every version, client models, uploaded datasets, jobs' files, unfinished uploads and the\n"
     "files kept for an import. 0 = no quota: the disk is the limit. A transfer that does not fit\n"
     "is refused before it starts."},
    {"storage", "dataset_retention", T_STR, "keep", 0, 0, NULL, F(dataset_retention),
     "When datasets are deleted: keep, or any of delete_after_training (once no job uses it and\n"
     "one trained on it), ttl:HOURS (since its last use), comma-separated. The server-wide\n"
     "policy: users and projects may only make it stricter (settings.set)."},
    {"storage", "model_retention", T_STR, "keep", 0, 0, NULL, F(model_retention),
     "When stored (save=server) models are deleted: keep, or any of downloaded (after a whole\n"
     "download), ttl:HOURS (since last use)."},
    {"storage", "client_model_retention", T_STR, "keep", 0, 0, NULL, F(client_model_retention),
     "When save=client models are deleted: keep (default: until deleted), downloaded, ttl:HOURS or\n"
     "both (whichever comes first). Client models survive restarts."},
    {"jobs", "max_concurrent", T_INT, "2", 1, 256, NULL, F(max_concurrent), "Jobs that train at the same time."},
    {"jobs", "queue_size", T_INT, "16", 0, 100000, NULL, F(queue_size),
     "Jobs that may wait; more get queue_full."},
    {"jobs", "max_held", T_INT, "1000", 0, 1000000, NULL, F(max_held),
     "Jobs of batches held beyond the queue's limits (queue_size, max_queued_jobs), server-wide:\n"
     "a batch is accepted whole, and its jobs past the limit join the queue in order as room\n"
     "frees. 0 = none held: a job past the limit gets queue_full, batch or not."},
    {"jobs", "max_held_per_user", T_INT, "100", 0, 1000000, NULL, F(max_held_per_user),
     "Jobs of batches one user may have held. A user's held jobs also count against\n"
     "their max_queued_jobs for jobs outside a batch. A batch created with its number of jobs\n"
     "(`batch create --jobs N`) that would not fit is refused whole, saying how many fit."},
    {"jobs", "keep_finished_hours", T_INT, "0", 0, 100000, NULL, F(keep_finished_hours),
     "How long finished jobs (and their results) stay listed; 0 (default) = until `jobs.delete`.\n"
     "Jobs survive restarts (jobs dir)."},
    {"jobs", "checkpoint_every", T_INT, "0", 0, 100000, NULL, F(checkpoint_every),
     "A training job saves its model as MODEL@checkpoint every N epochs (a read-only version that\n"
     "test and predict read while it trains), when the request does not say (checkpoint_every);\n"
     "0 = none unless asked."},
    {"jobs", "checkpoint_minutes", T_INT, "30", 0, 100000, NULL, F(checkpoint_minutes),
     "A training job also saves MODEL@checkpoint every N minutes while it trains, within an epoch\n"
     "too, so that a crash or a stop loses at most N minutes of work, when the request does not say\n"
     "(checkpoint_minutes); 0 = never. The default, 30, costs one model write per half hour."},
    {"jobs", "checkpoint_batches", T_INT, "0", 0, 1000000000, NULL, F(checkpoint_batches),
     "... and every N mini-batches, when the request does not say (checkpoint_batches); 0 = never.\n"
     "A checkpoint holds the job, its epoch and its mini-batch with the weights, in one file: after\n"
     "a crash the job goes on from it as if it had not stopped."},
    {"jobs", "split_mb", T_INT, "10", 0, 1000000, NULL, F(split_mb),
     "A training request that asks for it (split; `train` does for one large file or a folder) is cut\n"
     "into parts of at most this many MiB, trained one after the other as the stages of a plan: data\n"
     "too large for one job (a tensor too large) trains in parts. 0 = no limit by size."},
    {"jobs", "split_rows", T_INT, "10000", 0, 1000000000, NULL, F(split_rows),
     "... and of at most this many rows of a CSV dataset (text is cut by size). 0 = no limit by rows."},
    {"jobs", "dir", T_STR, "@jobs", 0, 0, NULL, F(jobs_dir),
     "Where jobs and batches are kept (one file each), so the queue survives a restart."},
    {"jobs", "resume_interrupted", T_BOOL, "true", 0, 0, NULL, F(resume_interrupted),
     "After a restart, queue a job that was running again by itself when that is safe (its model\n"
     "and data unchanged since it started: the result is the one it would have had). Otherwise\n"
     "it is interrupted, and `jobs.retry` runs it again."},
    {"jobs", "gpu_minutes_per_day", T_INT, "0", 0, 1440000, NULL, F(gpu_minutes_per_day),
     "GPU time each user and each project may use per day (UTC), in minutes; 0 = no budget. Over\n"
     "it, device auto runs on the CPU and device cuda waits for the next day."},
    {"limits", "max_frame_mb", T_INT, "4", 1, 64, NULL, F(max_frame_mb),
     "The largest frame a client may send, in MiB: a request larger than that travels as a\n"
     "stream (max_message_mb); files and datasets travel in chunks, bounded by the storage quota."},
    {"limits", "max_message_mb", T_INT, "256", 0, 4096, NULL, F(max_message_mb),
     "A request or an answer larger than a frame travels as a stream of its map (a long text, a\n"
     "large sample or answer): the largest one, in MiB, each way. One being received is held in\n"
     "memory, and checked against the memory available before its first byte. 0 = every request\n"
     "and answer within a frame (the capability large-messages is not announced)."},
    {"limits", "max_inflight_per_connection", T_INT, "8", 1, 256, NULL, F(max_inflight),
     "Requests one connection may have in flight at once; one more gets too_many_requests."},
    {"limits", "upload_zstd_window_mb", T_INT, "128", 0, 2048, NULL, F(upload_zstd_window_mb),
     "Compressed dataset uploads (zstd): the largest window a stream may ask for, in MiB (a power\n"
     "of 2 is used, rounded down); each compressed upload being received holds at most this much (or\n"
     "its file's size, if smaller) while it decodes. 128 = what `zstd --long=27` writes. 0 = take\n"
     "uncompressed uploads only (the capability upload-zstd is not announced)."},
    {"limits", "max_epochs", T_INT, "10000", 1, 100000000, NULL, F(max_epochs),
     "The most epochs a job may run (its own options and the model's stored configuration)."},
    {"limits", "max_generate_count", T_INT, "64", 1, 10000, NULL, F(max_generate_count),
     "The most texts or images one generate request may ask for (count): they are made while\n"
     "the request waits, on one of the server's threads. A larger count is refused at once."},
    {"chat", "sessions_per_user", T_INT, "4", 0, 1000, NULL, F(chat_sessions_per_user),
     "Chat sessions (chat.open) one user may have open at once: each holds a loaded model and its\n"
     "attention cache between turns on its device (one on the GPU keeps the GPU until it ends).\n"
     "0 = no chat sessions (the capability chat is not announced)."},
    {"chat", "idle_minutes", T_INT, "15", 0, 100000, NULL, F(chat_idle_minutes),
     "A chat session unused this many minutes ends (its connection closing ends it too); 0 = only\n"
     "chat.close or the connection's end."},
    {"trace", "enabled", T_BOOL, "true", 0, 0, NULL, F(trace_enabled), "Allow models.trace (one sample forward and backward, every value)."},
    {"trace", "max_events", T_INT, "2000", 1, 10000000, NULL, F(trace_max_events), "Events per trace at most."},
    {"logging", "level", T_ENUM, "info", 0, 0, "debug|info|warn|error", F(log_level),
     "info logs one line per request and per job event."},
    {"logging", "file", T_STR, "", 0, 0, NULL, F(log_file),
     "Append the log to this file; empty = standard error (the Windows service: server.log in the\n"
     "state directory)."},
    {"logging", "audit_file", T_STR, "@audit", 0, 0, NULL, F(audit_file),
     "Logins (ok, failed, locked) and admin actions (users, tokens, projects, members, settings),\n"
     "one logfmt line each; empty = only in the log."},
};
#define N_KEYS (sizeof k_keys / sizeof k_keys[0])

/* where each value came from, parallel to k_keys */
static char g_source[N_KEYS][CFG_PATH + 32];

/* keys an older file may set: renamed ones still set their new key, removed ones are ignored; both are
 * reported (config_warnings) so an older file keeps working */
#define K_HTTP "it was for HTTP; the server has no HTTP"
#define K_QUOTA "the storage quota is the only limit on what is stored (quota_mb, [storage] quota_per_user_mb)"
#define K_MEMORY "a model and a dataset are measured before they are made, against the memory available"
static const struct {
    const char *section, *name, *now, *why; /* now: the key it is; why: why it went */
} k_old[] = {{"network", "max_clients", "max_connections", NULL},
             {"limits", "header_timeout_s", NULL, K_HTTP},
             {"network", "keep_alive_s", NULL, K_HTTP},
             {"network", "cors_origins", NULL, K_HTTP},
             {"limits", "max_json_kb", NULL, K_HTTP},
             {"limits", "body_timeout_s", NULL, K_HTTP},
             {"storage", "client_model_hours", NULL, "client_model_retention = ttl:HOURS says it"},
             {"storage", "max_model_mb", NULL, K_QUOTA},
             {"limits", "max_upload_mb", NULL, K_QUOTA},
             {"limits", "max_import_mb", NULL, K_QUOTA},
             {"limits", "max_layer_size", NULL, K_MEMORY},
             {"limits", "max_dataset_memory_mb", NULL, K_MEMORY}};
static char g_warnings[4096]; /* a line for each old key a file sets */

const char *config_warnings(void) { return g_warnings; }

static void warn_old(const char *file, int line, int k) {
    size_t used = strlen(g_warnings);
    if (k_old[k].now)
        snprintf(g_warnings + used, sizeof g_warnings - used, "%s:%d: [%s] %s is now [%s] %s\n", file, line,
                 k_old[k].section, k_old[k].name, k_old[k].section, k_old[k].now);
    else
        snprintf(g_warnings + used, sizeof g_warnings - used, "%s:%d: [%s] %s is gone (%s): ignored\n", file, line,
                 k_old[k].section, k_old[k].name, k_old[k].why);
}

void config_state_dir(char *out, size_t n) { plat_state_dir(out, n); }

static void computed_default(const char *def, char *out, size_t n) {
    char st[CFG_PATH];
    config_state_dir(st, sizeof st);
    if (!strcmp(def, "@models")) plat_join(out, n, st, "models");
    else if (!strcmp(def, "@datasets")) plat_join(out, n, st, "datasets");
    else if (!strcmp(def, "@jobs")) plat_join(out, n, st, "jobs");
    else if (!strcmp(def, "@accounts")) plat_join(out, n, st, "accounts.json");
    else if (!strcmp(def, "@audit")) plat_join(out, n, st, "audit.log");
    else if (!strcmp(def, "@tokens"))
        plat_tokens_file(out, n, st);
    else
        snprintf(out, n, "%s", def);
}

static int choice_ok(const char *choices, const char *v, size_t vl) {
    const char *p = choices;
    while (p && *p) {
        const char *bar = strchr(p, '|');
        size_t l = bar ? (size_t)(bar - p) : strlen(p);
        if (l == vl && !strncmp(p, v, l)) return 1;
        p = bar ? bar + 1 : NULL;
    }
    return 0;
}

/* set key k from text; 0 = ok, else a message */
static int set_value(server_config *c, size_t k, const char *v, char *err, size_t errn) {
    const key *K = &k_keys[k];
    char *field = (char *)c + K->off;
    switch (K->type) {
    case T_STR:
    case T_ENUM:
        if (K->type == T_ENUM && !choice_ok(K->choices, v, strlen(v))) {
            snprintf(err, errn, "[%s] %s: must be one of %s, got '%s'", K->section, K->name, K->choices, v);
            return -1;
        }
        if (strlen(v) >= K->size) {
            snprintf(err, errn, "[%s] %s: too long", K->section, K->name);
            return -1;
        }
        memcpy(field, v, strlen(v) + 1);
        return 0;
    case T_INT: {
        char *end;
        long n = strtol(v, &end, 10);
        if (!*v || *end || n < K->lo || n > K->hi) {
            snprintf(err, errn, "[%s] %s: must be an integer in %ld..%ld, got '%s'", K->section, K->name, K->lo, K->hi, v);
            return -1;
        }
        *(int *)field = (int)n;
        return 0;
    }
    case T_BOOL:
        if (!strcmp(v, "true") || !strcmp(v, "yes") || !strcmp(v, "on") || !strcmp(v, "1")) *(int *)field = 1;
        else if (!strcmp(v, "false") || !strcmp(v, "no") || !strcmp(v, "off") || !strcmp(v, "0")) *(int *)field = 0;
        else {
            snprintf(err, errn, "[%s] %s: must be true or false, got '%s'", K->section, K->name, v);
            return -1;
        }
        return 0;
    case T_LIST: { /* allowed_save: the two flags that follow allow_server */
        const char *p = v;
        int srv = 0, cli = 0;
        while (*p) {
            const char *comma = strchr(p, ',');
            size_t l = comma ? (size_t)(comma - p) : strlen(p);
            while (l && (*p == ' ')) p++, l--;
            while (l && p[l - 1] == ' ') l--;
            if (!choice_ok(K->choices, p, l)) {
                snprintf(err, errn, "[%s] %s: items must be %s, got '%s'", K->section, K->name, K->choices, v);
                return -1;
            }
            if (l == 6 && !strncmp(p, "server", 6)) srv = 1;
            if (l == 6 && !strncmp(p, "client", 6)) cli = 1;
            if (!comma) break;
            p = comma + 1;
        }
        if (!srv && !cli) {
            snprintf(err, errn, "[%s] %s: allow at least one of server, client", K->section, K->name);
            return -1;
        }
        c->allow_server = srv;
        c->allow_client = cli;
        return 0;
    }
    }
    return -1;
}

static long find_key(const char *section, const char *name) {
    size_t k;
    for (k = 0; k < N_KEYS; k++)
        if (!strcmp(k_keys[k].section, section) && !strcmp(k_keys[k].name, name)) return (long)k;
    return -1;
}

static char *trim(char *s) {
    char *e;
    while (*s == ' ' || *s == '\t') s++;
    e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = '\0';
    return s;
}

int config_parse_text(server_config *c, const char *text, const char *name, char *err, size_t errn) {
    char section[32] = "";
    const char *p = text;
    int line_no = 0;
    if (!strncmp(p, "\xEF\xBB\xBF", 3)) p += 3; /* a UTF-8 BOM */
    while (*p) {
        char line[4096], *s, *eq, *v;
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        long k;
        line_no++;
        if (len >= sizeof line) {
            snprintf(err, errn, "%s:%d: the line is too long", name, line_no);
            return -1;
        }
        memcpy(line, p, len);
        line[len] = '\0';
        p = nl ? nl + 1 : p + len;
        s = trim(line);
        if (!*s || *s == '#' || *s == ';') continue;
        if (*s == '[') {
            char *close = strchr(s, ']');
            if (!close || close[1] || close - s - 1 >= (long)sizeof section || close == s + 1) {
                snprintf(err, errn, "%s:%d: a bad section header '%s'", name, line_no, s);
                return -1;
            }
            memcpy(section, s + 1, (size_t)(close - s - 1));
            section[close - s - 1] = '\0';
            {
                size_t q;
                int known = 0;
                for (q = 0; q < N_KEYS; q++) known |= !strcmp(k_keys[q].section, section);
                if (!known) {
                    snprintf(err, errn, "%s:%d: unknown section [%s]", name, line_no, section);
                    return -1;
                }
            }
            continue;
        }
        eq = strchr(s, '=');
        if (!eq) {
            snprintf(err, errn, "%s:%d: expected KEY = VALUE, got '%s'", name, line_no, s);
            return -1;
        }
        *eq = '\0';
        v = trim(eq + 1);
        s = trim(s);
        if (!section[0]) {
            snprintf(err, errn, "%s:%d: '%s' before any [section]", name, line_no, s);
            return -1;
        }
        if (*v == '"') { /* "quoted value" (may hold # and spaces) */
            char *close = strrchr(v + 1, '"');
            if (!close) {
                snprintf(err, errn, "%s:%d: an unterminated quote", name, line_no);
                return -1;
            }
            *close = '\0';
            v++;
        } else { /* an inline comment: " # ..." */
            char *h = v;
            while ((h = strchr(h, '#')) != NULL) {
                if (h > v && (h[-1] == ' ' || h[-1] == '\t')) {
                    *h = '\0';
                    v = trim(v);
                    break;
                }
                h++;
            }
        }
        if ((k = find_key(section, s)) < 0) {
            size_t q;
            for (q = 0; q < sizeof k_old / sizeof k_old[0]; q++)
                if (!strcmp(k_old[q].section, section) && !strcmp(k_old[q].name, s)) break;
            if (q < sizeof k_old / sizeof k_old[0]) {
                warn_old(name, line_no, (int)q);
                if (!k_old[q].now) continue;
                k = find_key(section, k_old[q].now);
            }
        }
        if (k < 0) {
            snprintf(err, errn, "%s:%d: unknown key '%s' in [%s]", name, line_no, s, section);
            return -1;
        }
        {
            char msg[400];
            if (set_value(c, (size_t)k, v, msg, sizeof msg)) {
                snprintf(err, errn, "%s:%d: %s", name, line_no, msg);
                return -1;
            }
        }
        snprintf(g_source[k], sizeof g_source[k], "%s:%d", name, line_no);
    }
    return 0;
}

static int load_file(server_config *c, const char *path, char *err, size_t errn) {
    size_t n;
    char *text = plat_read_file(path, 1 << 20, &n);
    int r;
    if (!text) {
        snprintf(err, errn, "cannot read the configuration file %s", path);
        return -1;
    }
    r = config_parse_text(c, text, path, err, errn);
    free(text);
    if (r == 0 && c->n_files < 2) /* named for --print-config: cut like searched[] */
        snprintf(c->files[c->n_files++], CFG_PATH, "%.1023s", path); /* CFG_PATH - 1 */
    return r;
}

int config_load(server_config *c, const char *explicit_path, const config_flag *flags, int n_flags, char *err,
                size_t errn) {
    size_t k;
    int i;
    memset(c, 0, sizeof *c);
    for (k = 0; k < N_KEYS; k++) {
        char def[CFG_PATH], msg[300];
        computed_default(k_keys[k].def, def, sizeof def);
        if (set_value(c, k, def, msg, sizeof msg)) {
            snprintf(err, errn, "internal: default of %s: %s", k_keys[k].name, msg);
            return -1;
        }
        snprintf(g_source[k], sizeof g_source[k], "default");
    }
    if (explicit_path) {
        if (load_file(c, explicit_path, err, errn)) return -1;
    } else {
        char paths[2][PLAT_CONFIG_PATH], st[CFG_PATH];
        int np;
        config_state_dir(st, sizeof st);
        np = plat_config_files(paths, st);
        for (i = 0; i < np; i++) {
            snprintf(c->searched[c->n_searched++], CFG_PATH, "%.1023s", paths[i]); /* CFG_PATH - 1 */
            if (plat_exists(paths[i]) && load_file(c, paths[i], err, errn)) return -1;
        }
    }
    for (k = 0; k < N_KEYS; k++) { /* NEUROMZ_SERVER_NETWORK_PORT */
        char name[96], msg[400];
        const char *v;
        size_t j;
        snprintf(name, sizeof name, "NEUROMZ_SERVER_%s_%s", k_keys[k].section, k_keys[k].name);
        for (j = 0; name[j]; j++)
            if (name[j] >= 'a' && name[j] <= 'z') name[j] = (char)(name[j] - 32);
        if (!(v = plat_getenv(name))) continue;
        if (set_value(c, k, v, msg, sizeof msg)) {
            snprintf(err, errn, "%s: %s", name, msg);
            return -1;
        }
        snprintf(g_source[k], sizeof g_source[k], "env %s", name);
    }
    for (i = 0; i < n_flags; i++) {
        char sec[32], msg[400];
        const char *dot = strchr(flags[i].key, '.');
        long kk;
        if (!dot || (size_t)(dot - flags[i].key) >= sizeof sec) {
            snprintf(err, errn, "%s: expected SECTION.KEY=VALUE, got '%s'", flags[i].flag, flags[i].key);
            return -1;
        }
        memcpy(sec, flags[i].key, (size_t)(dot - flags[i].key));
        sec[dot - flags[i].key] = '\0';
        if ((kk = find_key(sec, dot + 1)) < 0) {
            snprintf(err, errn, "%s: unknown key %s", flags[i].flag, flags[i].key);
            return -1;
        }
        if (set_value(c, (size_t)kk, flags[i].value, msg, sizeof msg)) {
            snprintf(err, errn, "%s: %s", flags[i].flag, msg);
            return -1;
        }
        snprintf(g_source[kk], sizeof g_source[kk], "flag %s", flags[i].flag);
    }
    { /* the retention policies: checked here, as a bad one would otherwise read as keep */
        static const struct {
            const char *name;
            size_t off;
        } pol[] = {{"dataset_retention", offsetof(server_config, dataset_retention)},
                   {"model_retention", offsetof(server_config, model_retention)},
                   {"client_model_retention", offsetof(server_config, client_model_retention)}};
        size_t p;
        for (p = 0; p < sizeof pol / sizeof pol[0]; p++) {
            retention r;
            char msg[200];
            if (retention_parse((const char *)c + pol[p].off, &r, msg, sizeof msg)) {
                snprintf(err, errn, "[storage] %s: %s", pol[p].name, msg);
                return -1;
            }
        }
    }
    if (strcmp(c->default_save, "server") ? !c->allow_client : !c->allow_server) {
        snprintf(err, errn, "[storage] default_save = %s is not in allowed_save", c->default_save);
        return -1;
    }
    return 0;
}

static void value_text(const server_config *c, size_t k, char *out, size_t n) {
    const key *K = &k_keys[k];
    const char *field = (const char *)c + K->off;
    switch (K->type) {
    case T_STR:
    case T_ENUM: snprintf(out, n, "%s", field); break;
    case T_INT: snprintf(out, n, "%d", *(const int *)field); break;
    case T_BOOL: snprintf(out, n, "%s", *(const int *)field ? "true" : "false"); break;
    case T_LIST:
        snprintf(out, n, "%s%s%s", c->allow_server ? "server" : "", c->allow_server && c->allow_client ? "," : "",
                 c->allow_client ? "client" : "");
        break;
    }
}

static int needs_quotes(const char *v) { return !*v || strchr(v, '#') || v[0] == ' ' || v[strlen(v) - 1] == ' '; }

void config_print(const server_config *c, FILE *f) {
    size_t k;
    int i;
    const char *last = "";
    fprintf(f, "# neuromz-server: the effective configuration (defaults < file < environment < flags)\n");
    for (i = 0; i < c->n_files; i++) fprintf(f, "# file read: %s\n", c->files[i]);
    if (!c->n_files) {
        for (i = 0; i < c->n_searched; i++) fprintf(f, "# not found: %s\n", c->searched[i]);
        if (!c->n_searched) fprintf(f, "# no file read\n");
    }
    for (k = 0; k < N_KEYS; k++) {
        char v[CFG_PATH + 8], line[CFG_PATH + 64];
        if (strcmp(last, k_keys[k].section)) {
            fprintf(f, "\n[%s]\n", k_keys[k].section);
            last = k_keys[k].section;
        }
        value_text(c, k, v, sizeof v);
        snprintf(line, sizeof line, needs_quotes(v) ? "%s = \"%s\"" : "%s = %s", k_keys[k].name, v);
        fprintf(f, "%-48s # %s\n", line, g_source[k]);
    }
}

void config_example(FILE *f) {
    size_t k;
    const char *last = "";
    fprintf(f, "# server.conf — neuromz-server configuration (every key, with its default).\n"
               "#\n"
               "# Read from --config PATH, else Linux: /etc/neuromz/server.conf, then\n"
               "# ~/.config/neuromz/server.conf (its values win); Windows:\n"
               "# %%ProgramData%%\\NeuroMZ\\server.conf. Precedence: defaults < this file <\n"
               "# environment variables NEUROMZ_SERVER_<SECTION>_<KEY> (e.g.\n"
               "# NEUROMZ_SERVER_NETWORK_PORT=9000) < command-line flags (--port 9000, or\n"
               "# --set network.port=9000). `neuromz-server --print-config` shows the\n"
               "# effective values and where each came from.\n"
               "#\n"
               "# Syntax: [section], key = value. A line starting with # or ; is a comment,\n"
               "# and so is the rest of a line after a space and #; quote a value that\n"
               "# contains # (\"a # b\").\n"
               "# Paths marked (state) default to a directory per system: Linux\n"
               "# ~/.local/share/neuromz (root: /var/lib/neuromz; under systemd: its StateDirectory),\n"
               "# Windows %%ProgramData%%\\NeuroMZ.\n");
    for (k = 0; k < N_KEYS; k++) {
        const char *h = k_keys[k].help;
        if (strcmp(last, k_keys[k].section)) {
            fprintf(f, "\n[%s]\n", k_keys[k].section);
            last = k_keys[k].section;
        }
        fprintf(f, "\n");
        while (*h) {
            const char *nl = strchr(h, '\n');
            size_t l = nl ? (size_t)(nl - h) : strlen(h);
            fprintf(f, "# %.*s\n", (int)l, h);
            h = nl ? nl + 1 : h + l;
        }
        if (k_keys[k].type == T_ENUM) fprintf(f, "# one of: %s\n", k_keys[k].choices);
        if (k_keys[k].type == T_INT) fprintf(f, "# %ld..%ld\n", k_keys[k].lo, k_keys[k].hi);
        if (k_keys[k].def[0] == '@')
            fprintf(f, "# default (state): %s\n# %s =\n", k_keys[k].def + 1, k_keys[k].name);
        else
            fprintf(f, needs_quotes(k_keys[k].def) ? "%s = \"%s\"\n" : "%s = %s\n", k_keys[k].name, k_keys[k].def);
    }
}
