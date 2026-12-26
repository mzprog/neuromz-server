/* config.h — the server's configuration: INI files, environment variables
 * and command-line flags, in that order of precedence over the defaults
 * (one schema read by every layer). Every value remembers where it came from, for
 * --print-config. */
#ifndef NMZS_CONFIG_H
#define NMZS_CONFIG_H

#include <stdio.h>

#define CFG_PATH 1024

typedef struct server_config {
    /* [network] */
    char bind[64];
    int port, max_connections, idle_timeout_s, handshake_timeout_s, heartbeat_s;
    /* [auth] */
    int auth_enabled;
    char mode[8]; /* tokens | users | both */
    char tokens_file[CFG_PATH], accounts_file[CFG_PATH];
    int password_iterations, max_failures, lockout_s, ip_max_failures;
    /* [compute] */
    char backend[8], cpu_kernels[12], gpu_driver[8], cudnn_path[CFG_PATH], cuda_module[CFG_PATH];
    int cuda_device, cpu_threads, max_ram_mb, max_vram_mb, gpu_idle_release_minutes, max_keep_alive_minutes;
    int gpu_reserve_mb, gpu_uncounted_mb; /* (2.3.0) */
    /* [storage] */
    char models_dir[CFG_PATH], datasets_dir[CFG_PATH], cache_dir[CFG_PATH], dataset_roots[2048];
    int dataset_cache_mb;
    int sync_writes; /* (2.3.0) a file is on the disk before it replaces the old one */
    char default_save[8];
    int allow_server, allow_client, quota_per_user_mb;
    char dataset_retention[64], model_retention[64], client_model_retention[64];
    /* [jobs] */
    int max_concurrent, queue_size, max_held, max_held_per_user, keep_finished_hours, resume_interrupted, gpu_minutes_per_day;
    int checkpoint_every; /* a training job saves MODEL@checkpoint every N epochs; 0 = only when asked */
    int checkpoint_minutes; /* ... and every N minutes during an epoch; 0 = never */
    int checkpoint_batches; /* (2.3.0) ... and every N mini-batches; 0 = never */
    int split_mb, split_rows; /* a training request's "split": the most bytes (MiB) and CSV rows of a part; 0 = no limit */
    char jobs_dir[CFG_PATH];
    /* [limits] */
    int max_frame_mb, max_inflight, max_epochs, max_generate_count;
    int max_message_mb; /* a request or an answer larger than a frame, as a stream (§8.3): at most this; 0 = none */
    int upload_zstd_window_mb; /* the largest window a compressed upload may ask for; 0 = no compressed uploads */
    /* [compute] the model cache: MiB of loaded models kept for inference (0 = none), minutes unused before one goes */
    int model_cache_mb, model_cache_idle_minutes;
    /* [trace] */
    int trace_enabled, trace_max_events;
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
 * a message ("server.conf:12: [network] port: ...") in err. */
int config_load(server_config *c, const char *explicit_path, const config_flag *flags, int n_flags, char *err,
                size_t errn);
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
