/* config.h — the server's configuration: INI files, environment variables
 * and command-line flags, in that order of precedence over the defaults
 * (one schema read by every layer). Every value remembers where it came from, for
 * --print-config. */
#ifndef NMZS_CONFIG_H
#define NMZS_CONFIG_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* (2.3.0) the longest path the server keeps or builds, with its NUL: 4096, Linux's PATH_MAX, the longest path
 * the system's file calls take there (it was 1024). A path that does not fit is refused, never cut. */
#define CFG_PATH 4096
/* a text key's value (CFG_TEXT: "" for none) */
#define CFG_TEXT(s) ((s) ? (const char *)(s) : "")

/* (2.3.0's round 5d) the page a client of round 4a or older (no wide_sizes in its HELLO) asks for in one request
 * (1.2's fixed page limit, PROTOCOL.md §7.5): it keeps it whatever [limits] max_page is (round 5e); a wire constant
 * of older clients */
#define MAX_PAGE_LEAST 1000

typedef struct server_config {
    /* [network] */
    char *bind; /* (2.3.0) any length: it was 63 bytes (a host name has up to 253) */
    int port, max_connections, idle_timeout_s, handshake_timeout_s, heartbeat_s;
    int listen_backlog, shutdown_wait_s; /* (2.3.0) were 128 and 15 s, fixed */
    /* [auth] */
    int auth_enabled;
    char mode[8]; /* tokens | users | both */
    char tokens_file[CFG_PATH], accounts_file[CFG_PATH];
    int password_iterations, max_failures, lockout_s, ip_max_failures;
    int max_lockout_s, failure_records; /* (2.3.0) were a day and 1024, fixed */
    /* [compute] */
    char backend[8], cpu_kernels[12], gpu_driver[8], cudnn_path[CFG_PATH], cuda_module[CFG_PATH];
    int cuda_device, cpu_threads, gpu_idle_release_minutes, max_keep_alive_minutes;
    /* (2.3.0) the sizes of the configuration (MiB, rows, mini-batches, events) are int64_t: they were int */
    int64_t max_ram_mb, max_vram_mb;
    int64_t gpu_reserve_mb, gpu_uncounted_mb; /* (2.3.0) */
    int idle_check_s; /* (2.3.0) was 10 s, fixed */
    /* [storage] */
    char models_dir[CFG_PATH], datasets_dir[CFG_PATH], cache_dir[CFG_PATH];
    char *dataset_roots; /* (2.3.0) any length: it was 2047 bytes */
    int sweep_s, partial_upload_hours; /* (2.3.0) were 60 s and 24 hours, fixed */
    int64_t dataset_cache_mb;
    int sync_writes; /* (2.3.0) a file is on the disk before it replaces the old one */
    char default_save[8];
    int allow_server, allow_client;
    int64_t quota_per_user_mb;
    char *dataset_retention, *model_retention, *client_model_retention; /* (2.3.0) any length, kept in their plain form */
    char version_optimizer_state[8]; /* (round 5e) newest | every: the saved versions that keep the optimizer's state */
    /* [jobs] */
    int max_concurrent, queue_size, max_held, max_held_per_user, keep_finished_hours, resume_interrupted, gpu_minutes_per_day;
    int checkpoint_every; /* a training job saves MODEL@checkpoint every N epochs; 0 = only when asked */
    int checkpoint_minutes; /* ... and every N minutes during an epoch; 0 = never */
    int64_t checkpoint_batches; /* (2.3.0) ... and every N mini-batches; 0 = never */
    int64_t split_mb, split_rows; /* a training request's "split": the most bytes (MiB) and CSV rows of a part; 0 = no limit */
    char jobs_dir[CFG_PATH];
    int stop_wait_s; /* (2.3.0) was 10 s, fixed */
    int64_t health_rows;    /* (round 6a) the rows of a training job's collapse checks (at most a mini-batch): it was 256 */
    int64_t kept_samples;   /* (2.3.0) the --sample texts a job keeps, the newest (0: every one): it was 10, fixed */
    int64_t batch_reserve_s; /* (2.3.0) how long a batch's announced jobs keep their room: it was 600 s, fixed */
    /* [limits] */
    int max_frame_mb, max_inflight, max_epochs, max_generate_count;
    int64_t generate_attempts; /* (2.3.0) the tries for each distinct item asked for: it was 50, fixed */
    int64_t max_message_mb; /* a request or an answer larger than a frame, as a stream (§8.3): at most this; 0 = none
                             * (2.3.0: any size, a stream's is 64-bit; it was at most 4096) */
    int upload_zstd_window_mb; /* the largest window a compressed upload may ask for; 0 = no compressed uploads */
    int64_t max_page; /* (2.3.0) the most items of a list's page (a request's "limit"): it was 1000, fixed; (round
                       * 5e) any from 1, a round-4a client's at least MAX_PAGE_LEAST */
    int64_t max_payload_values, max_payload_depth; /* (round 5e) a request's payload: they were 262144 and 32 */
    /* [compute] the model cache: MiB of loaded models kept for inference (0 = none), minutes unused before one goes */
    int64_t model_cache_mb;
    int model_cache_idle_minutes;
    /* [trace] */
    int trace_enabled;
    int64_t trace_max_events;
    /* (round 6d) [collections]: where they live ("" = datasets_dir/.collections), the HNSW index's and the file's
     * tuning, the chunks a file is cut into, a search's k, minutes an open collection stays open unused */
    char collections_dir[CFG_PATH];
    int64_t coll_hnsw_min_items, coll_hnsw_m, coll_hnsw_efc, coll_hnsw_efs, coll_chunk_tokens, coll_chunk_overlap;
    int64_t coll_search_k, coll_batch_tokens;
    int coll_rebuild_removed, coll_compact_removed, coll_idle_minutes;
    /* [chat] sessions one user may hold (0: none), minutes unused before one ends (0: never) */
    int chat_sessions_per_user, chat_idle_minutes;
    /* [logging] */
    char log_level[8], log_file[CFG_PATH], audit_file[CFG_PATH];
    /* where the values came from */
    char files[2][CFG_PATH]; /* the config files read ("" = none) */
    int n_files;
    char searched[3][CFG_PATH]; /* the default places looked at */
    int n_searched;
} server_config;

/* one command-line override: "section.key" = value, from flag */
typedef struct config_flag {
    const char *key, *value, *flag;
} config_flag;

/* Defaults, then the file(s) (explicit, or the default places), then
 * NEUROMZ_SERVER_<SECTION>_<KEY> variables, then the flags. 0 = ok; else
 * a message ("server.conf:12: [network] port: ...") in err, and whole in config_error(). c is zeroed or loaded
 * before (what it held is freed first, 2.3.0); config_free it after (its text keys have memory of their own). */
int config_load(server_config *c, const char *explicit_path, const config_flag *flags, int n_flags, char *err,
                size_t errn);
void config_free(server_config *c); /* the text keys' memory (c zeroed) */
/* (2.3.0) the last error of config_load and config_parse_text, whole (err holds what fits); "" = none */
const char *config_error(void);
/* one key, "section.key", set from text (as a flag would): 0 = ok */
int config_set(server_config *c, const char *name, const char *value, char *err, size_t errn);
/* MiB as bytes, at most SIZE_MAX (a key of MiB may be as large as an int64_t) */
size_t config_mib(int64_t mb);
/* The effective configuration with the source of every value. */
void config_print(const server_config *c, FILE *f);
/* A complete example file: every key, its default and what it does. */
void config_example(FILE *f);
/* Parse INI text into c (for the tests): 0 = ok. `name` labels messages. */
int config_parse_text(server_config *c, const char *text, const char *name, char *err, size_t errn);
/* keys of the HTTP stage that are renamed or gone, met while loading:
 * one line each ("" = none) */
const char *config_warnings(void);
/* the directory the default state lives in (models, datasets, tokens) */
void config_state_dir(char *out, size_t n);

#endif
