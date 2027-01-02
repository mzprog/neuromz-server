/* server.h — the parts of neuromz-server and how they meet:
 *
 *   main.c     start-up, flags, --print-config, tokens, the Windows service
 *   conn.c     the listener; one thread per connection reads its frames,
 *              does the handshake, collects uploads and starts a thread
 *              per request (PROTOCOL.md §2–§10)
 *   api.c      the operations of PROTOCOL.md §12: check, run, answer
 *   auth.c     the tokens file, the HMAC proofs, permissions
 *   store.c    models and datasets on disk, names, quotas, client models
 *   jobs.c     the queue, the workers, progress events (with jobs_files.c
 *              on disk, jobs_run.c one run, jobs_batches.c batches and
 *              subscriptions; jobs_internal.h)
 *   work.c     everything that calls the library: build, load, train,
 *              predict, test, generate, trace, describe
 *   config.c   the configuration;  log.c  the log;  plat.c  the system */
#ifndef NMZS_SERVER_H
#define NMZS_SERVER_H

#include "config.h"
#include "log.h"
#include "neuromz.h"
#include "nmzp.h"
#include "plat.h"

#define SERVER_NAME "neuromz-server"
/* "2.0.0-dev" until the first release; the protocol has its
 * own version (NMZP_VERSION) and number (NMZP_PROTOCOL_MAJOR) */
#define SERVER_VERSION "2.3.0-dev"
/* this build: "SHA DATE", the git short SHA of the source ("-dirty": a modified tree) and the build
 * date, UTC; in --version, the start-up log, server.info and server.capabilities */
const char *server_build_id(void);

/* (2.3.0) a name's buffer. User, project, model and dataset names become file names on the server, so the file
 * system's limit for a file name bounds them (PROTOCOL.md §1: store_name_room says how far, with what the server adds
 * to them); a longer one is refused (invalid_name) before it reaches one. Names that become no file name (tags,
 * token names, the client's name in its HELLO) have any length, in memory of their own. It was 65 (64 characters) */
#define NAME_N (PLAT_NAME_MAX + 1)
/* a name with something of the server's around it (NAME.meta.json, NAME@checkpoint, ".projects/NAME", "user:NAME") */
#define NAME_X (NAME_N + 32)

/* ---------------------------------------------------------- the server */

typedef struct server {
    server_config cfg;
    volatile int stop;
    long long started;
    int cuda_usable;
    const char *cuda_reason; /* why CUDA is not usable, whole ("" when it is; 2.3.0: it was cut at 255 bytes) */
    char default_device[8]; /* what "auto" resolves to: cpu or cuda */
} server;

extern server g_srv;

/* ------------------------------------------------------------- errors */

/* an error to answer with: the protocol's code (NMZP_E_...) and a message. (2.3.0) The message is whole, in memory
 * of its own (it was message[700], cut to fit): start each api_error as {0} (or memset), read the message with
 * api_error_text, and free it with api_error_clear. api_fail frees what it had. */
typedef struct api_error {
    int code;
    char *message; /* NULL = none */
    char job[24];       /* the job the error is about ("" = none): sent in details {"job": ...} */
    int64_t retry_after_s; /* > 0: sent in details {"retry_after_s": ...} */
} api_error;

int api_fail(api_error *e, int code, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;
const char *api_error_text(const api_error *e); /* the message, "" if none */
void api_error_clear(api_error *e);            /* the message freed; the error empty again */
/* a text formatted whole, in memory of its own (free it): NULL only when out of memory */
char *str_printf(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
/* the library's last error as invalid_argument (GPU memory: out_of_memory, ...) */
int api_lib_fail(api_error *e, nmz_status s, const char *what);
const char *api_error_name(const api_error *e);

/* (2.3.0) Sizes of data past 2^31-1 (PROTOCOL §4.5, capability wide-sizes): a dimension, a count of rows, samples,
 * elements, parameters, mini-batches or positions, an index. A client whose HELLO did not say "wide_sizes" (one
 * before 2.3) cuts such a size to 32 bits, so none goes to it: each one an answer or an event carries is written
 * with api_size (or api_size_item), which notes the first past 2^31-1 (or below -2^31) on this thread; the request
 * that would send it to such a client is refused with payload_too_large instead (api_run, the streams; a
 * subscription ends with it). Byte sizes of streams and files and times are not sizes of data: they are written as
 * they are. */
typedef struct size_note {
    char *key; /* the size's name: its key, whole (NULL = none; 2.3.0: it was cut at 39 bytes): api_size_note_free */
    long long v;
} size_note;
void api_size_note_free(size_note *n); /* its key (n zeroed); a taken note is the caller's */
void api_size(nmzp_mw *w, const char *key, long long v);       /* key: v, noted */
void api_size_item(nmzp_mw *w, const char *what, long long v); /* v, an array's item, noted as what */
void api_size_seen(const char *what, long long v);            /* noted only (a size inside a text the answer carries) */
void api_size_take(size_note *out);      /* the first size past 2^31-1 noted on this thread since the last take (out:
                                          * the caller's to free; NULL: forgotten) */
void api_size_again(const size_note *n); /* a stored answer's or event's note, noted again where it goes now */
/* the ints of a stored map (an encoded map an answer or event carries as it is: a model's description, a job's
 * result, an event's data), noted as sizes; the members named in skip (NULL-terminated, or NULL), and what they
 * hold, are not sizes of data (times, byte sizes, seeds, codes) */
void api_size_scan(const void *mp, size_t n, const char *const *skip);
/* key: the stored map mp, its ints noted as api_size_scan notes them */
void api_size_raw(nmzp_mw *w, const char *key, const void *mp, size_t n, const char *const *skip);
/* (2.3.0) on (1) while a job of a list goes to a client without wide_sizes: what api_size and api_size_raw would
 * write past 2^31-1 is left out (api_size_item writes nil), and not noted; off (0) after */
void api_size_leave_out(int on);
/* models.parameters: a tensor's head in its stream (PROTOCOL §12.2): u32 layer and parameter, then rank, shape and
 * columns kept as u32, or as u64 when wide (a dimension of 2^32 or more: the head's "wide": true) */
void api_param_head(nmzp_buf *out, int wide, int layer, int param, int rank, const int64_t *shape, int64_t keep);
/* (2.3.0) before a request of a client without wide_sizes changes anything: 0 = it may, else payload_too_large in e
 * ("nothing was changed") when this thread noted a size past 2^31-1 for its answer, or net's description (net: the
 * model to be stored; NULL: what was noted alone) has one. 0 on other threads and for other clients */
int api_commit_check(nmz_net *net, api_error *e);
/* models.survival's "n_keep": T numbers little-endian as int32, or as int64 when one is past the int32 range (*wide
 * = 1: the answer's "wide": true); each noted (api_size_seen). malloc'd, NULL when out of memory */
void *api_keep_bin(const int64_t *n, int64_t T, int *wide);
/* the payload_too_large of a size noted (n->key set) for a client that did not say wide_sizes: -1 */
int api_size_refuse(const size_note *n, api_error *e);

/* --------------------------------------------------------------- auth */

#define PERM_READ 1u
#define PERM_TRAIN 2u
#define PERM_ADMIN 4u

typedef struct user {
    char name[NAME_N];
    unsigned perms;        /* the session's scope: read, train, admin (admin = a system admin) */
    int legacy;            /* 1 = a token of the tokens file (no account) */
    char via[16];          /* "hmac-sha256" (a token), "password", "none" */
    const char *token;     /* an API token's name, when one authenticated (2.3.0: any length; NULL = none) */
    char project[NAME_N];      /* the default project */
} user;

int auth_load(const char *path, int create_if_missing, char *err, size_t errn);
int auth_load_text(const char *text, const char *name, char *err, size_t errn); /* replaces the tokens */
/* the HELLO's proof (PROTOCOL §6): 1 = a known token's (*u filled, key = its K for the server's proof) */
int auth_verify(const unsigned char key_id[8], const unsigned char ns[32], const unsigned char nc[32],
                const unsigned char proof[32], user *u, unsigned char key[32]);
int auth_parse_perms(const char *s, unsigned *out); /* "read,train" -> bits; 0 = ok */
void auth_perms_text(unsigned perms, char *out, size_t n);
/* a new random token and its line for the tokens file */
int auth_new_token(const char *name, const char *perms, char *token, size_t tn, char *line, size_t ln);
void auth_free(void);
int auth_count(void);
/* entry i of the tokens file: its name, permissions and K (the import into accounts); 0 = ok */
int auth_entry(int i, char *name, size_t n, unsigned *perms, unsigned char key[32]);

/* ----------------------------------------------- settings */

enum {
    SET_QUOTA_MB,
    SET_MAX_CONCURRENT,
    SET_MAX_QUEUED,
    SET_MAX_EPOCHS,
    SET_GPU_MINUTES,
    SET_KEEP_ALIVE,
    SET_DATASET_RETENTION,
    SET_MODEL_RETENTION,
    SET_CLIENT_RETENTION,
    SET_N
};
#define RET_AFTER_TRAINING 1
#define RET_DOWNLOADED 2
#define RET_TTL 4
typedef struct retention {
    int conds;      /* RET_* (0 = keep) */
    int ttl_hours;  /* with RET_TTL */
} retention;
typedef struct setting_value {
    char value[64];  /* the effective value */
    char source[NAME_X]; /* "system", "user:NAME", "project:NAME" */
    char here[64];   /* the value set at the level asked about ("" = inherited) */
} setting_value;

int settings_init(char *err, size_t errn); /* checks the configuration's values */
int settings_key(const char *name);       /* SET_*, -1 */
const char *settings_name(int k);
const char *settings_what(int k);
int settings_is_retention(int k);
int settings_check(int k, const char *v, char *err, size_t errn);
/* may target (level 0 = a user, 1 = a project) set k to v: 0 = yes */
int settings_set_allowed(int level, const char *target, int k, const char *v, char *err, size_t errn);
void settings_of_user(const char *user, int k, setting_value *out);
void settings_of_project(const char *project, int k, setting_value *out);
/* the limit enforced for a request in project by user: the stricter of both */
long long settings_int(const char *project, const char *user, int k);
void settings_retention(const char *project, int k, retention *r);
int retention_parse(const char *s, retention *r, char *err, size_t errn);
void retention_text(const retention *r, char *out, size_t n);
/* every setting for level (0 user, 1 project, -1 system), into an open map */
void settings_json(int level, const char *target, nmzp_mw *w);

/* ----------------------------------------------- accounts */

enum { ROLE_NONE, ROLE_READER, ROLE_TRAINER, ROLE_OWNER };
#define DEFAULT_PROJECT "default"

int accounts_init(char *err, size_t errn); /* load or create the accounts file; the first migrations */
void accounts_shutdown(void);
int accounts_users_mode(void);  /* [auth] mode users or both: accounts, passwords, projects */
int accounts_tokens_mode(void); /* tokens or both: the tokens file is read */
/* §5.5: the CHALLENGE for name (an unknown name gets a fake salt, the same every time) */
void accounts_challenge(const char *name, unsigned char salt[16], uint32_t *iterations);
/* the PROOF: 1 = right (u filled; server_key for proof_s) */
int accounts_check_password(const char *name, const unsigned char ns[32], const unsigned char nc[32],
                            const unsigned char proof[32], user *u, unsigned char server_key[32]);
/* a user's API token (hmac-sha256): 1 = right (u, key filled) */
int accounts_check_token(const unsigned char key_id[8], const unsigned char ns[32], const unsigned char nc[32],
                         const unsigned char proof[32], user *u, unsigned char key[32]);
/* failures and locks (name: a user name, or "" for tokens): 1 = locked (*retry_after seconds) */
int accounts_locked(const char *name, const char *ip, int64_t *retry_after);
void accounts_failed(const char *name, const char *ip);
void accounts_succeeded(const char *name, const char *ip);
/* the audit log: logins and admin actions */
void audit_line(const char *event, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
/* --create-admin: a new admin (or a new password for an existing one), offline */
int accounts_create_admin(const char *name, const char *password, char *err, size_t errn);
/* the user's role in project (ROLE_OWNER for an admin; ROLE_NONE: not a member, or no such project) */
int accounts_role(const char *project, const user *u);
const char *accounts_role_name(int role); /* "owner", "trainer", "reader", "none" */
int accounts_project_exists(const char *project);
void accounts_project_owner(const char *project, char *owner, size_t n); /* "" = none */
/* a stored setting: level 0 = user, 1 = project; v = "" when not set */
void accounts_setting_get(int level, const char *target, int k, char *v, size_t n);
/* the projects a user may see (all for an admin), for listings: fn per name */
void accounts_each_project(const user *u, void (*fn)(const char *project, void *ud), void *ud);

/* -------------------------------------------------------------- store */

/* Everything is in a project; "default" is the store from before projects. */
int store_init(char *err, size_t errn); /* after accounts_init: it loads every project */
void store_shutdown(void);
/* models (the model object of PROTOCOL.md §13.1, into w) */
int store_model_json(const char *project, const char *name, int full, nmzp_mw *w, api_error *e);
/* a page of the project's models, sorted by name, after cursor (NULL: the first) */
void store_models_json(const char *project, const char *cursor, int64_t limit, nmzp_mw *w);
/* the model's file (path) and version, for reading; marks it used */
int store_model_file(const char *project, const char *name, char *path, size_t n, int64_t *version, char *storage,
                     api_error *e);
/* a whole download of version: for retention "downloaded" */
void store_model_downloaded(const char *project, const char *name, int64_t version);
/* Store a net under name (a new model, or a new version of it).
 * replace: 0 = it must not exist, 1 = it may (owner or admin), 2 = it must
 * exist (a job's result), 3 = it must exist and its current version is
 * changed in place, no new version (models.step and models.set). For a
 * job, busy_job is the job (or request) that may write a busy model. */
/* upload_sha: the SHA-256 (hex) of the uploaded file the model now is, NULL when training or `new` made it */
/* a checked model file (an upload, a version's copy) stored as it is, moved there; structure: its
 * nmz_net_load_structure, for the description */
int store_put_model_file(const char *project, const char *name, const user *u, const char *storage, const char *from,
                         nmz_net *structure, int replace, const char *upload_sha, int *created, api_error *e);
int store_put_model(const char *project, const char *name, const user *u, const char *storage, nmz_net *net, int replace,
                    const char *busy_job, const char *upload_sha, int *created, api_error *e);
/* name, and with all its saved versions too; w (optional) gets the array of the names deleted */
/* datasets.derive (derive.c): base (a CSV dataset) with the columns of cols added or replaced by name, into out;
 * "replaced" and "added" (arrays of names) written into w's open map; *rows = the data rows */
int derive_csv(const char *base, size_t bn, const char *cols, size_t cn, nmzp_buf *out, nmzp_mw *w, long long *rows,
               api_error *e);
int store_delete_model(const char *project, const char *name, const user *u, int all, nmzp_mw *w, api_error *e);
int store_rename_model(const char *project, const char *name, const char *to, const user *u, const char *storage,
                       nmzp_mw *w, api_error *e);
int store_newest_version(const char *project, const char *name, char *out, size_t n, char storage[8], char upload_sha[65],
                         char job[24], api_error *e);
void store_model_set_job(const char *project, const char *name, const char *job);
int store_model_name_valid(const char *s); /* NAME or NAME@VERSION */
/* (2.3.0) a name by PROTOCOL.md §1's characters, of any length up to the system's limit for a file name (it fits
 * NAME_N): 1 = valid. The protocol's 64 is gone (§1) */
int name_valid(const char *s);
/* (2.3.0) the longest name of a kind the server's file system takes, with what the server adds to it: 'm' a model
 * (NAME@checkpoint.meta.json its longest file), 'v' a saved version NAME@VERSION (NAME@VERSION.meta.json), 'd' a
 * dataset (NAME.meta.json), 'p' a project (a folder of its name; a user's too: every user has a project of theirs) */
int store_name_room(char kind);
/* (2.3.0) invalid_name for s when it is not a name of the kind (§1's characters; a model's NAME or NAME@VERSION) or
 * is longer than store_name_room says, saying how long it is and how long it may be; what: "model", "dataset",
 * "project", "user". 0 = it is one */
int store_name_check(const char *what, const char *s, api_error *e);
/* a job trains the model: 0 = marked busy; -1 = busy already (conflict) or missing */
int store_model_claim(const char *project, const char *name, const char *job, api_error *e);
int store_model_handover(const char *project, const char *name, const char *from, const char *to);
void store_model_unclaim(const char *project, const char *name, const char *job);
int store_model_exists(const char *project, const char *name);
/* (round 6a) how many saved versions (NAME@LABEL) the model has; one: the first's name */
int store_model_versions(const char *project, const char *model, char *one, size_t n);
int store_model_image_output(const char *project, const char *name); /* 1: an image-output model (C:out) that needs noise */
int store_model_stage_max(const char *project, const char *model); /* the largest N of its versions MODEL@stageN, 0 */
/* datasets */
/* the file at `from` (in the partial folder: an upload, or a dataset made from one) becomes the dataset */
int store_put_dataset(const char *project, const char *name, const user *u, const char *format, const char *labels,
                      const char *from, int overwrite, int *created, nmzp_mw *w, api_error *e);
int store_register_dataset(const char *project, const char *name, const user *u, const char *rel_path, const char *format,
                           const char *labels, int overwrite, int *created, nmzp_mw *w, api_error *e);
int store_dataset_json(const char *project, const char *name, nmzp_mw *w, api_error *e);
void store_datasets_json(const char *project, const char *sha, const char *cursor, int64_t limit, nmzp_mw *w);
/* what a project and/or a user (NULL: any) stores, in bytes, by kind; with w, each item as {"kind", "project",
 * "name", "size"} (kinds: model, client_model, dataset, job, upload, import) */
typedef struct store_use {
    long long models, client_models, datasets, jobs, uploads, imports;
    long long collections; /* (round 6d) */
} store_use;
void store_use_of(const char *project, const char *owner, store_use *u, nmzp_mw *w);
long long store_use_total(const store_use *u);
/* (round 6a: project-info) the project's use by kind (u) and when it was last used (returned; 0: never) */
long long store_project_info(const char *project, store_use *u);
/* (round 6a) kept MessagePack made valid UTF-8 (each bad sequence as U+FFFD), *data replaced; else left as it is */
void mp_repair(unsigned char **data, size_t *n);
long long jobs_project_last(const char *project);
long long jobs_usage(const char *project, const char *owner, nmzp_mw *w);
/* the dataset a training job of project trained on (its first): 0, else none (no such job, or it is gone) */
int jobs_dataset(const char *id, const char *project, char out[NAME_N]);
/* (round 5e) the waiting and running jobs that read a dataset (name NULL: every one of the project): "jobs": [id],
 * "batches": [id] */
int jobs_dataset_users(const char *project, const char *name, nmzp_mw *w); /* w NULL: only counted */
int jobs_project_active(const char *project, char id[24]); /* the waiting and running jobs of a project; id: one */
/* the job that wrote the model's current version ("" for an upload, `new` or a request): 0 = the model exists */
int store_model_job(const char *project, const char *name, char job[24]);
/* a transfer of `add` bytes fits the project's quota, the user's and the disk: 0, else the error says the size,
 * the use and what is free */
int store_room(const char *project, const char *owner, long long add, const char *what, api_error *e);
int store_delete_dataset(const char *project, const char *name, const user *u, api_error *e);

/* (round 5e: delete-preview) what a deletion lists and really frees, and why bytes stay ("kept") */
typedef struct store_kept {
    char *what, *why;
    long long bytes;
} store_kept;
typedef struct store_tally {
    long long listed, freed;
    store_kept *k;
    int n, cap;
} store_tally;
void store_tally_kept(store_tally *t, long long bytes, const char *why, const char *fmt, ...);
void store_tally_json(const store_tally *t, nmzp_mw *w); /* "listed", "freed", "kept" */
void store_tally_free(store_tally *t);
long long store_left_bytes(void); /* removals that failed, tried again at every sweep */
int store_delete_model_t(const char *project, const char *name, const user *u, int all, int dry, store_tally *t,
                         nmzp_mw *w, api_error *e);
long long store_model_size(const char *project, const char *name); /* -1: none */
/* (round 5e: weights-only-versions) the versions that may lose their optimizer state: every one but the newest of
 * its model and MODEL@checkpoint, not known to hold its weights only */
typedef struct store_strip {
    char project[NAME_N], name[NAME_N], path[CFG_PATH];
    long long file_stamp, size;
} store_strip;
int store_strip_candidates(store_strip **out, int *n);
/* tmp: the copy without the optimizer state (had_state); 0 = in its place now (or marked weights-only) */
int store_strip_done(const store_strip *c, const char *tmp, int had_state, int failed);

/* (round 5e: datasets-delete-many) the datasets a deletion takes: by name (NAME* a pattern), or by model */
typedef struct store_dsel_item {
    char name[NAME_N];
    long long size;
    char *parts;    /* its parts going with it (comma-separated), NULL none */
    char *models;   /* the models it trained or validated, NULL none known */
    int unlink;     /* 1: kept, only unlinked from drop (models also use it: kept_for) */
    char *drop, *kept_for;
    int in_use;
    long long freed; /* (apply) */
} store_dsel_item;
typedef struct store_dsel_model {
    char name[NAME_N];
    char *datasets;
    int known;
    const char *note;
} store_dsel_model;
typedef struct store_dsel {
    store_dsel_item *it;
    int n, cap;
    store_dsel_model *m;
    int nm;
} store_dsel;
int store_datasets_select(const char *project, const user *u, const char *const *names, int n_names,
                          const char *const *models, int n_models, int truncate, store_dsel *sel, api_error *e);
/* the selection deleted (dry: only counted); 0 = ok, a dataset taken by a job since: conflict */
int store_datasets_apply(const char *project, const user *u, store_dsel *sel, int dry, store_tally *t, api_error *e);
void store_dsel_free(store_dsel *sel);
/* (round 5e) a model trained or validated on the dataset (a stage's part: its dataset; an old part NAME.pNN: NAME
 * too); a model renamed, deleted */
void store_dataset_link(const char *project, const char *name, const char *model);
void store_datasets_relink(const char *project, const char *from, const char *to); /* to NULL: unlinked */
int store_links_backfilled(void); /* 1: the links were made from the kept job records once already */
void store_links_backfill_done(void);

/* (round 5e: split-on-demand) the parts of a plan's stages: each its job's, cut from its dataset just before the
 * job reads it and deleted after; a job's name for one finds it only on a thread reading for that job (the scope) */
typedef struct store_part_spec {
    char name[NAME_N], dataset[NAME_N], sha256[65], source_sha256[65];
    long long offset, bytes, header;
} store_part_spec;
int store_parts_register(const char *project, const char *job, const store_part_spec *p, int n);
void store_parts_forget(const char *project, const char *job);
/* every part of the job cut, when no other part of their datasets is on the disk: 1 = not now (after waiting up to
 * wait_ms for one to go) */
int store_parts_cut(const char *project, const char *job, int wait_ms, api_error *e);
void store_parts_drop(const char *project, const char *job);
/* (round 5e) a part of the scope's job (store_part_scope) not on the disk: cut now (0, or -1 with e); anything else: 0 */
int store_part_ensure(const char *project, const char *name, api_error *e);
void store_parts_on_disk(const char *project, const char *job, const char *name, int *on_disk);
void store_part_scope(const char *job, char saved[24]); /* job NULL or "": none; saved (optional): the one before */
int store_dataset_cut_users(const char *project, const char *name); /* the stages' parts cut from it */
/* the files of a dataset: path, format, and (IDX images) the labels file; marks it used */
int store_dataset_files(const char *project, const char *name, char *path, size_t n, char *format, size_t fn,
                        char *labels_path, size_t ln, api_error *e);
/* jobs that will read a dataset (+1 queued, -1 done; trained = a job trained on it) */
void store_dataset_use(const char *project, const char *name, int delta, int trained);
/* usage in bytes (every kind): of a project, and of what a user stores (every project) */
long long store_project_usage(const char *project);
long long store_owner_usage(const char *owner);
int store_project_count(const char *project); /* models and datasets */
int store_project_purge(const char *project, api_error *e); /* deletes them all */
int store_dataset_sha(const char *project, const char *name, char out[65]);  /* 0 = it exists */
/* a project's images (an image,text CSV names them sha256:HEX): their files by SHA-256 (64 lowercase hex digits; -1:
 * not one), and one stored */
int store_image_path(const char *project, const char *hex, char *out, size_t n);
int store_put_image(const char *project, const char *hex, const void *p, size_t n);
int store_model_version(const char *project, const char *name, int64_t *version); /* 0 = it exists */
/* the model's file and its stamp: a number that changes at every write of the file, in this process */
int store_model_file_stamp(const char *project, const char *name, char *path, size_t n, unsigned long long *stamp,
                           api_error *e);
/* (round 6b) the same with the model's revision (an opaque str that every write of it changes) into rev[rn] */
int store_model_file_revision(const char *project, const char *name, char *path, size_t n, unsigned long long *stamp,
                              char *rev, size_t rn, api_error *e);
int store_model_stamp(const char *project, const char *name, unsigned long long *stamp); /* 0 = it exists */
/* retention: ttl, downloaded, delete_after_training */
void store_sweep(long long now);
/* (round 5e: weights-only-versions, jobs_versions.c) the thread that takes the optimizer state out of older versions */
void versions_start(void);
void versions_poke(void); /* a version was saved */
void versions_stop(void);
/* resumable uploads: the bytes of an interrupted upload, kept by project, user, name (the dataset's, or with
 * model 1 the model's an import makes), the file's SHA-256 and size */
int partial_path(const char *project, const char *who, const char *name, const char *sha, long long size, int model,
                 char *out, size_t n);
long long partial_held(const char *project, const char *who, const char *name, const char *sha, long long size, int model);
/* a resumed (or first) resumable upload writes the file from offset on; it takes the file over
 * from any connection that wrote it before. partial_write: 0 ok, -1 taken over by another, -2 I/O */
FILE *partial_open(const char *project, const char *who, const char *name, const char *sha, long long size, int model,
                   long long offset, const void *owner, char *path, size_t pn);
int partial_write(const char *path, const void *owner, FILE *f, const void *p, size_t n);
void partial_release(const char *path, const void *owner);
void partial_remove(const char *project, const char *who, const char *name, const char *sha, long long size, int model);
/* an upload that cannot be resumed, while it is received: a new file of the user in the partial folder */
int upload_temp_path(const char *project, const char *who, char *out, size_t n);
void partial_sweep(long long now); /* older than 24 h: gone */
/* the SHA-256 (hex) of a file's bytes; 0 = read */
int file_sha256(const char *path, char hex[65]);
/* models.import: the folder the uploaded files are placed in while they are imported */
int import_stage_dir(const char *project, const char *who, const char *name, char *out, size_t n);

/* ------------------------------------------------------------- mcache */

/* models kept loaded for inference */
typedef struct mcache_ref {
    void *entry; /* the cache's entry this request checked out (NULL: a net of its own) */
    char project[NAME_N], name[NAME_N], device[8];
    unsigned long long stamp;
    int hit;       /* 1 = from the cache */
    double load_s; /* the lookup and, on a miss, the file's load */
} mcache_ref;
int mcache_enabled(void);
/* the net for a request (after its access checks): cached, else loaded from path. 0 = ok */
int mcache_load(const char *project, const char *name, const char *path, unsigned long long stamp, const char *device,
                nmz_net **net, mcache_ref *ref, api_error *e);
/* the request is done with net: back to the cache, or freed (always when !ok: a failed request's net);
 * keep_s > 0 = the request's keep_alive */
void mcache_done(mcache_ref *ref, nmz_net *net, int64_t keep_s, int ok);
void mcache_forget(const char *project, const char *name); /* name NULL: the whole project */
void mcache_idle_check(void);
size_t mcache_release_device_begin(void);
void mcache_release_device_end(void);
/* private.c: the private files made private again at start-up; returns how many were open */
int private_files_fix(void);
/* work.c: the datasets jobs and requests hold: held from work_data_ex, freed with work_dataset_free */
#define WORK_DATA_VALIDATION 2 /* work_data_ex's inputs_only: this is the validation dataset (val_rows) */
#define WORK_DATA_TRAIN 4      /* work_data_ex's inputs_only: training data (a new model takes its class labels) */
/* an image-output model without noise ("trains on" / "is tested on"): refused at submission and by the job */
#define WORK_NOISE_NEEDED "an image-output model %s noisy copies of its images: give --noise N (sigma on 0..255, e.g. 25)"
void work_dataset_hold(const nmz_dataset *ds);
void work_dataset_free(nmz_dataset *ds);
void work_datasets_json(nmzp_mw *w);
size_t mcache_gpu_job_begin(double *freed_mb); /* a job starts on the GPU: the cached nets' device copies go */
size_t mcache_release_device_unused(double *freed_mb); /* the same, for a pass short of GPU memory */
size_t mcache_free_unused(double *freed_mb);           /* the idle cached nets, for a pass short of memory */
void mcache_gpu_job_end(void);
void mcache_stats(nmzp_mw *w);
void mcache_shutdown(void);

/* ------------------------------------------------------------- dcache */

/* datasets parsed once: a shared table by content hash; release it */
typedef struct dcache_ref {
    void *entry;
    nmz_table *owned; /* a table not kept in memory: this caller's */
} dcache_ref;
typedef struct dcache_stats_t {
    int tables;
    long long bytes;
    int64_t hits, disk_hits, parses;
} dcache_stats_t;
int dcache_get(const char *sha, const char *path, const char *name, int binary, const nmz_table **out, dcache_ref *ref,
               api_error *e);
void dcache_release(dcache_ref *ref);
void dcache_forget(const char *sha);
int dcache_copy_path(const char *sha, char *out, size_t n); /* (round 5e) where the parsed copy of that content is kept */
void dcache_stats(dcache_stats_t *st);
const char *dcache_last_source(void); /* this thread's last table: memory, disk (the .nmzd copy), parsed, nmzd,
                                         * or prepared (the dataset made ahead: work_data_prepare) */
void dcache_note_source(const char *source);
void dcache_shutdown(void);

/* --------------------------------------------------------- collections */

/* (round 6d, colls.c) collections: texts and their vectors in a project (PROTOCOL §12.11). The library's file
 * (nmz_coll_*) and NAME.meta.json under [collections] dir; an open collection is shared by readers, written by one
 * at a time (colls_take ... colls_give), closed when idle */
typedef struct coll_ref coll_ref;
typedef struct colls_meta {
    char owner[NAME_N], model[NAME_N];
    char *fingerprint; /* the model's when it was made (malloc'd; NULL none) */
    int64_t created, changed, items, removed, next_id, dim, sources, version_oldest, version_newest, indexed;
} colls_meta;
int colls_init(char *err, size_t errn);
void colls_shutdown(void);
void colls_sweep(double now);
nmz_coll_params colls_params(void);
/* invalid_name for a name that is not a collection's (§1's characters, not a plain number, its files' length): 0 ok */
int colls_name_check(const char *s, api_error *e);
int colls_path(const char *project, const char *name, char *out, size_t n); /* NAME.nmzc */
int colls_meta_read(const char *project, const char *name, colls_meta *m); /* 0 = it exists */
void colls_meta_free(colls_meta *m);
int colls_create(const char *project, const char *name, const user *u, const char *model, int64_t version,
                 const char *fingerprint, int64_t dim, api_error *e);
void colls_object(const char *project, const char *name, const colls_meta *m, nmzp_mw *w);
int colls_json(const char *project, const char *name, nmzp_mw *w, api_error *e);
void colls_list_json(const char *project, const char *model, const char *cursor, int64_t limit, nmzp_mw *w);
/* the open collection for reading (shared) or writing (alone): NULL with e set; colls_give ends it (changed: a
 * write changed it: its metadata written) */
nmz_coll *colls_take(const char *project, const char *name, int write, coll_ref **ref, api_error *e);
void colls_give(coll_ref *ref, int changed);
int colls_index_building(const char *project, const char *name); /* its index's builder runs */
long long colls_add_bytes(const nmz_coll_new *items, int64_t n, int64_t dim); /* for the quota */
typedef void (*colls_item_fn)(nmzp_mw *w, const char *kind, const char *project, const char *name, long long size);
/* the bytes of a project's (NULL: every project's) collections of owner (NULL: anyone's), each to item (NULL: none) */
void colls_use(const char *project, const char *owner, long long *bytes, nmzp_mw *w, colls_item_fn item);
int colls_count(const char *project);
/* collections.delete: names or NAME* patterns; dry: only listed */
int colls_delete(const char *project, const user *u, const char *const *pats, int n_pats, int dry, nmzp_mw *w,
                 api_error *e);
int colls_project_purge(const char *project);
/* (jobs.c) the collect job writing a collection (waiting or running): its id, 1; 0 none. users: every one ("jobs":
 * [id] into w, when w) and how many */
int jobs_collection_writer(const char *project, const char *name, char *id, size_t n);
int jobs_collection_users(const char *project, const char *name, nmzp_mw *w);
/* collections.upload: a collect job for the file at `file` (moved into the job's folder), the job's object into w */
int jobs_submit_collect(const char *project, const nmzp_val *req, const user *u, const char *model, const char *file,
                        nmzp_mw *w, api_error *e);

/* --------------------------------------------------------------- work */

/* the project this thread looks datasets up in (a request's, a job's) */
void work_project(const char *project);
void work_abort(const volatile int *flag); /* this thread's request's ABORT flag (NULL: none): generation stops on it */
/* nmz_model_new for the server: explanation lines into w (an array) */
int work_build(char *const *args, int n, const user *u, nmz_net **out, nmzp_mw *lines, api_error *e);
int work_load(const char *path, nmz_net **out, api_error *e);
/* a model file read whole and checked (layout, sizes, checksum) as its structure: no value held, so the memory
 * does not grow with the model (to describe it, to check an upload) */
int work_load_structure(const char *path, nmz_net **out, api_error *e);
/* (round 6a) an nmz_model_env whose data_path maps the request's project's dataset names to their files */
void work_data_env(nmz_model_env *env);
/* load a dataset for a net (CSV inputs from the net, text with its vocabulary) */
int work_data(nmz_net *net, const char *dataset, int64_t limit, int header, int64_t seq_len, nmz_dataset **out,
              api_error *e);
/* the same, with the request's choice of columns and windows (inputs,
 * targets, window: PROTOCOL §12.3) and inputs_only for predictions */
int work_data_ex(nmz_net *net, const char *dataset, int64_t limit, int header, int64_t seq_len, const nmzp_val *sel,
                 int inputs_only, nmz_dataset **out, api_error *e);
/* A job's table dataset made ahead by another thread (a plan's next stage, while the stage before trains), as the
 * job's work_data_ex will make it, a lazy dataset's window scales computed too, and held: added to *list (the
 * library refuses one that does not fit in the memory available). n_inputs: the model's (when the request
 * chooses no columns). 0 = added. */
typedef struct work_prepared work_prepared;
int work_data_prepare(work_prepared **list, const char *project, int64_t n_inputs,
                      const char *dataset, int64_t limit, int header, const nmzp_val *req, int inputs_only);
void work_prepared_free(work_prepared *list);
/* this thread runs job_id next: its work_data_ex takes the datasets of list (this thread's now) that match */
void work_prepared_use(work_prepared *list, const char *job_id);
/* a job starts on this thread: the datasets made for another go; after its setup (job_id NULL): those not taken */
void work_prepared_start(const char *job_id);
int work_prepared_holds(const char *dataset); /* (round 5e) this worker holds a dataset of that name made ahead */
/* the model's description: the members of the model object that come
 * from the net (params, layers, config, ...), written into w */
void work_describe(nmz_net *net, int full, nmzp_mw *w);
/* select the device for this thread: "auto", "cpu", "cuda" -> the one used; work_device_resolve only says which
 * (NULL or "": the server's [compute] backend) */
int work_device(const char *requested, char *used, size_t n, api_error *e);
int work_device_resolve(const char *requested, char *used, size_t n, api_error *e);
int work_gpu_driver(const nmzp_val *req, api_error *e); /* the request's gpu_driver for this thread */
int work_gpu_driver_parse(const nmzp_val *req, int *driver, api_error *e); /* ... as a value, -1: none */
void work_device_done(void);
void work_gpu_note(const char *after, int always); /* the per-thread GPU states in the log */
/* GPU idle release: keep_alive of a request (seconds, -1 none given),
 * this thread's keep_alive, the periodic check, an admin release, the state */
int work_keep_alive(const nmzp_val *req, const char *project, const char *who, int64_t *out, api_error *e);
void work_device_keep(int64_t seconds);
void work_gpu_idle_check(void);
void work_memory_reclaim_init(void);
/* a chat session opened on the GPU (+1) or ended there (-1): while any is open the GPU is not released */
void work_gpu_hold(int delta);
int work_gpu_release(size_t *freed, size_t *held, api_error *e);
void work_gpu_remember_cc(int major, int minor); /* the compute capability, kept across releases */
int work_gpu_state(nmzp_mw *w, nmz_device_info *snap);
/* the inference operations: their members (without the device) into w, an open map */
/* a unit's label as the views show it, and its raw bytes (*len, a 0x00 after them), malloc'd (NULL: no memory) */
char *work_unit_label(const nmz_net *net, int id);
unsigned char *work_unit_bytes(const nmz_net *net, int id, size_t *len);
int work_predict(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
/* (round 6c, explore) models.stage_values: one pass, the asked units' Input, Z and A */
int work_stage_values(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
int work_test(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
int work_generate(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
int work_generate_stream(nmz_net *net, const nmzp_val *req, int (*on_text)(void *, const char *, size_t), void *arg,
                         int64_t *window, api_error *e); /* *window: nmz_gen_window's, before the first piece */
/* chat.turn: one answer of a chat session, each piece to on_text as it is produced; *reused: positions of the
 * prime taken from the session's cache, *cached: positions it holds after */
int work_chat_turn(nmz_net *net, nmz_gen_session *gen, const nmzp_val *req, int (*on_text)(void *, const char *, size_t),
                   void *arg, int64_t *reused, int64_t *cached, api_error *e);

/* chat.c: chat sessions (capability chat): a text model and its generation session kept for one connection, on
 * a device ("cpu", "cuda": chat_device) with a GPU driver (chat_driver, -1: the server's). chat_open takes the net
 * (on success); chat_take marks a session busy and gives its net and session (NULL with the error set),
 * chat_give_back ends the turn; a session ends with chat_close, its connection's end (chat_conn_closed) or
 * [chat] idle_minutes unused (chat_sweep) */
typedef struct chat_session chat_session;
int chat_open(const char *conn, const char *owner, nmz_net *net, const char *device, int driver, char *id, size_t idn,
              api_error *e);
const char *chat_device(const chat_session *s);
int chat_driver(const chat_session *s);
chat_session *chat_take(const char *id, const char *conn, nmz_net **net, nmz_gen_session **gen, api_error *e);
void chat_give_back(chat_session *s);
int chat_close(const char *id, const char *conn, api_error *e);
void chat_conn_closed(const char *conn);
void chat_sweep(double now);

/* the trace as JSON lines into out; *events, *truncated */
int work_trace(nmz_net *net, const nmzp_val *req, nmzp_buf *out, int64_t *events, int *truncated, api_error *e);
/* models.step: one training step on the request's sample, applied to net; the trace's lines into out when
 * "trace" is true; the step's numbers into w (a map's fields) */
int work_step(nmz_net *net, const nmzp_val *req, nmzp_buf *out, int64_t *events, int *truncated, nmzp_mw *w,
              api_error *e);
/* trace and step as the program prints them ("view": its choices; "x", "t": the sample): the pass made here and
 * explained by the library (nmz_explain_trace), its lines into text; "loss", "step", "format", "size" into w */
int work_explain(nmz_net *net, const nmzp_val *req, int apply, nmzp_buf *text, nmzp_mw *w, api_error *e);
/* models.gradcheck: the numerical gradient check of the request's sample, its fields into w */
int work_gradcheck(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
/* (2.3.0) the library's line of a training configuration (nmz_train_describe), and a net's training setting i
 * (nmz_net_train_setting), whole however long (a long lr_steps): malloc'd, NULL when out of memory. They were cut
 * at 511 to 599 bytes, and a setting at 255. */
char *work_train_describe(const nmz_train_opts *o);
char *work_train_setting(const nmz_net *net, int i);
/* training options (`options` or `args`) applied onto o; also validates */
int work_options(const nmzp_val *req, nmz_train_opts *o, api_error *e);
/* (2.3.0) a list of arguments, as many and as long as they come (each in memory of its own): it was at most 256 or
 * 512 of them, of at most 63 or 1023 bytes, and an `options` value of 63 bytes or more (a long lr_steps) was
 * refused. Start it {0}; arg_list_free it. */
typedef struct arg_list {
    char **av;
    int ac, cap;
} arg_list;
int arg_push(arg_list *a, const char *s, api_error *e); /* a copy of s at the end; 0 = ok */
void arg_list_free(arg_list *a);
/* the program's option arguments for an `options` map ({"lr": 0.01} -> "--lr" "0.01"):
 * appended to a; 0 = ok */
int work_option_tokens(const nmzp_val *options, arg_list *a, api_error *e);

/* --------------------------------------------------------------- jobs */

int jobs_start(char *err, size_t errn); /* loads the queue from [jobs] dir; after store_init */
void jobs_stop(void);                   /* running jobs are interrupted (resumed after the restart) */
/* validate and queue in project; the job object into w */
int jobs_submit(const char *project, const nmzp_val *req, const user *u, nmzp_mw *w, api_error *e);
void jobs_model_gone(const char *project, const char *model);
void jobs_model_renamed(const char *project, const char *model, const char *to);
int api_copy_model(const char *project, const char *from, const char *to, const user *u, const char *storage, int replace,
                   const char *sha, api_error *e);
/* train, predict or importance: the same queue, devices and limits */
int jobs_submit_type(const char *project, const char *type, const nmzp_val *req, const user *u, nmzp_mw *w,
                     api_error *e);
/* a predict job's rows, for jobs.output */
int jobs_output_file(const char *id, const user *u, char *path, size_t n, api_error *e);
/* a page, newest first: project NULL = every project u sees; filters may be NULL. narrow: for a client without
 * wide_sizes (PROTOCOL §4.5): a job with a size past 2^31-1 is listed without it */
int jobs_list_json(const char *project, const char *state, const char *batch, const char *owner, const char *tag,
                   const char *cursor, int64_t limit, int narrow, const user *u, nmzp_mw *w, api_error *e);
int jobs_cancel(const char *id, const user *u, nmzp_mw *w, api_error *e);
int jobs_delete(const char *id, const user *u, nmzp_mw *w, api_error *e); /* finished jobs */
/* the finished jobs u may delete (project NULL: in every project u sees), filters NULL or 0 = any */
int jobs_prune(const char *project, const char *model, const char *tag, const char *state, long long older_than_s,
               int dry_run, const user *u, nmzp_mw *w, api_error *e);
int jobs_retry(const char *id, const user *u, nmzp_mw *w, api_error *e);
int jobs_json(const char *id, int history, const user *u, nmzp_mw *w, api_error *e); /* history */
int jobs_pause(const char *id, int pause, const user *u, nmzp_mw *w, api_error *e);
int jobs_move(const char *id, const char *before, const user *u, nmzp_mw *w, api_error *e);
/* the trained model of a job: its project, name, path to read and version */
int jobs_model_file(const char *id, const user *u, char *project, size_t pn, char *name, size_t nn, char *path, size_t n,
                    int64_t *version, api_error *e);
int jobs_active_in(const char *project); /* queued or running jobs */
/* a train job of the model queued, held or running: its id into id; 0 = none */
int jobs_training(const char *project, const char *model, char *id, size_t n);
/* (round 6a) a training job started on the model as it is (its id into id): it has been trained here */
int jobs_trained_model(const char *project, const char *model, char *id, size_t n);
/* a waiting or started job of any type on model (with versions: or on one of its saved versions), its id in id */
int jobs_using_model(const char *project, const char *model, int versions, char *id, size_t n);
void jobs_forget_project(const char *project);
/* batches */
/* jobs: the number of jobs about to be submitted to it, 0 = not said; refused whole when they do not fit */
/* jobs.train with "stages" or "split": a plan of stages (jobs_plan.c) */
int jobs_submit_plan(const char *project, const nmzp_val *req, const user *u, nmzp_mw *w, api_error *e);
int jobs_batch_create(const char *project, const char *label, int64_t jobs, const user *u, nmzp_mw *w, api_error *e);
int jobs_batch_json(const char *id, const user *u, nmzp_mw *w, api_error *e);
int jobs_batches_json(const char *project, const char *cursor, int64_t limit, nmzp_mw *w, api_error *e);
int jobs_batch_cancel(const char *id, const user *u, nmzp_mw *w, api_error *e);
int jobs_batch_pause(const char *id, int pause, const user *u, nmzp_mw *w, api_error *e); /* (round 6a) */
int jobs_batch_delete(const char *id, const user *u, nmzp_mw *w, api_error *e);

/* A subscription (PROTOCOL.md §9) writes its frames through send (type,
 * flags, payload: 0 = sent) and pings through ping when it has been quiet;
 * *abort (an ABORT, or the connection closing) ends it. Returns 0 when
 * its last frame (the end event) went out, 1 when aborted (the caller
 * answers cancelled), -1 when sending failed or the job is unknown (*e). */
typedef struct sub_sink {
    int (*send)(void *ud, int type, int flags, const void *payload, size_t n);
    int (*ping)(void *ud);
    volatile int *abort;
    void *user;
    int wide; /* (2.3.0) the client reads sizes past 2^31-1 (its HELLO's wide_sizes): else what carries one ends the
               * subscription with payload_too_large (§4.5) */
} sub_sink;
int jobs_subscribe(const char *id, long long after, const user *u, sub_sink *s, api_error *e);
void jobs_sweep(long long now);
int jobs_running_on_gpu(void);

/* --------------------------------------------------------- operations */

/* a request in flight (conn.c owns it; api.c answers it) */
typedef struct request {
    uint32_t id;
    char op[48];
    nmzp_val *args;      /* the REQUEST map */
    char file[CFG_PATH]; /* an upload's file (after its END): the operation moves it away or it is deleted after */
    unsigned long long streamed; /* a download's bytes sent so far (the request log's bytes) */
    user u;
    char session[24], peer[64];
    volatile int abort;  /* ABORT, or the connection closing */
    void *conn;
    api_error *sink_err; /* (round 6a) a subscription's: why a frame of it was refused or stopped part way */
} request;

/* 1 = op takes an upload stream (§8.1), 0 = not, -1 = no such op */
int api_takes_stream(const char *op);
/* the permission an operation needs (PERM_READ, PERM_TRAIN) */
unsigned api_permission(const char *op);
/* the capabilities array (greeting, server.capabilities) */
void api_capability_list(nmzp_mw *w);
/* the operations of accounts.c (PROTOCOL.md §12.7-§12.9) */
int op_users_list(request *rq, nmzp_mw *w, api_error *e);
int op_users_describe(request *rq, nmzp_mw *w, api_error *e);
int op_users_create(request *rq, nmzp_mw *w, api_error *e);
int op_users_passwd(request *rq, nmzp_mw *w, api_error *e);
int op_users_delete(request *rq, nmzp_mw *w, api_error *e);
int op_tokens_create(request *rq, nmzp_mw *w, api_error *e);
int op_tokens_list(request *rq, nmzp_mw *w, api_error *e);
int op_tokens_delete(request *rq, nmzp_mw *w, api_error *e);
int op_projects_list(request *rq, nmzp_mw *w, api_error *e);
int op_projects_describe(request *rq, nmzp_mw *w, api_error *e);
int op_projects_create(request *rq, nmzp_mw *w, api_error *e);
int op_projects_delete(request *rq, nmzp_mw *w, api_error *e);
int op_projects_set(request *rq, nmzp_mw *w, api_error *e); /* (round 6a) */
int op_projects_grant(request *rq, nmzp_mw *w, api_error *e);
int op_projects_revoke(request *rq, nmzp_mw *w, api_error *e);
int op_settings_show(request *rq, nmzp_mw *w, api_error *e);
int op_settings_set(request *rq, nmzp_mw *w, api_error *e);
/* the project a request acts in ("project", else the session's default) with at least role: 0 = ok
 * (not a member, or no such project: not_found; a lower role: forbidden) */
int api_project(const request *rq, int role, char project[NAME_N], api_error *e);
/* run one request and send its answer (RESPONSE, a stream, or ERROR) through conn_send */
void api_run(request *rq);
/* the frames of an answer: 0 = sent (conn.c) */
int conn_send(void *conn, int type, int flags, uint32_t id, const void *payload, size_t n);
int conn_send_error(void *conn, uint32_t id, const api_error *e);
uint32_t conn_max_out(void *conn); /* the largest payload the client takes */
const char *conn_protocol(void *conn); /* the protocol version both sides speak on it ("1.1") */
uint64_t conn_max_message_out(void *conn); /* the largest answer it takes as a stream of its map (§8.3); 0 = none */
int conn_wide_sizes(void *conn); /* (2.3.0) its HELLO said "wide_sizes": true (PROTOCOL §4.5) */
int conn_split(void *conn); /* (round 6a) its HELLO said "split": true: it joins split messages (PROTOCOL §8.3) */
/* (round 6a) a structured frame for request id to the client: one frame, or split (§8.3) when it is past the client's
 * limits and the client joins split messages; more_after: more frames of the request follow (a head). 0 = sent, 1 =
 * refused (e: too large for a client that does not split, or nested too deep; nothing sent), 2 = stopped by abort
 * part way (e: cancelled), -1 = the client is gone */
int api_send_message(void *conn, int type, int flags, uint32_t id, const char *op, const void *p, size_t n,
                     const volatile int *abort, api_error *e);
/* (round 5e) what one payload to it may hold: its HELLO's max_values and max_depth, else the defaults */
void conn_payload_limits(void *conn, uint64_t *values, int64_t *depth);

/* ---------------------------------------------------------------- the listener */

int conn_run(char *err, size_t errn); /* until g_srv.stop; 0 = clean stop */
int conn_port(void);                  /* the port actually bound */

#endif
