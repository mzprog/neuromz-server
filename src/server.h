/* server.h — the parts of neuromz-server and how they meet:
 *
 *   main.c     start-up, flags, --print-config, tokens, the Windows service
 *   conn.c     the listener; one thread per connection reads its frames,
 *              does the handshake, collects uploads and starts a thread
 *              per request (PROTOCOL.md §2–§10)
 *   api.c      the operations of PROTOCOL.md §12: check, run, answer
 *   auth.c     the tokens file, the HMAC proofs, permissions
 *   store.c    models and datasets on disk, names, quotas, client models
 *   jobs.c     the queue, the workers, progress events, subscriptions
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
/* "2.0.0-dev" until the first release (DESIGN S23); the protocol has its
 * own version (NMZP_VERSION) and number (NMZP_PROTOCOL_MAJOR) */
#define SERVER_VERSION "2.0.0-dev"

/* ---------------------------------------------------------- the server */

typedef struct server {
    server_config cfg;
    volatile int stop;
    long long started;
    int cuda_usable;
    char cuda_reason[256];
    char default_device[8]; /* what "auto" resolves to: cpu or cuda */
} server;

extern server g_srv;

/* ------------------------------------------------------------- errors */

/* an error to answer with: the protocol's code (NMZP_E_...) and a message */
typedef struct api_error {
    int code;
    char message[700];
} api_error;

int api_fail(api_error *e, int code, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;
/* the library's last error as invalid_argument (GPU memory: out_of_memory, ...) */
int api_lib_fail(api_error *e, nmz_status s, const char *what);
const char *api_error_name(const api_error *e);

/* --------------------------------------------------------------- auth */

#define PERM_READ 1u
#define PERM_TRAIN 2u
#define PERM_ADMIN 4u

typedef struct user {
    char name[64];
    unsigned perms;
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

/* -------------------------------------------------------------- store */

int store_init(char *err, size_t errn);
void store_shutdown(void);
/* models (the model object of PROTOCOL.md §13.1, into w) */
int store_model_json(const char *name, int full, nmzp_mw *w, api_error *e);
void store_models_json(nmzp_mw *w);
/* the model's file (path) and version, for reading; marks it used */
int store_model_file(const char *name, char *path, size_t n, long *version, char *storage, api_error *e);
/* Store a net under name (a new model, or a new version of it).
 * replace: 0 = it must not exist, 1 = it may (owner or admin), 2 = it must
 * exist (a job's result). For a job, busy_job is the job that may write a
 * busy model. */
int store_put_model(const char *name, const user *u, const char *storage, nmz_net *net, int replace,
                    const char *busy_job, int *created, api_error *e);
int store_delete_model(const char *name, const user *u, api_error *e);
/* a job trains the model: 0 = marked busy; -1 = busy already (conflict) or missing */
int store_model_claim(const char *name, const char *job, api_error *e);
void store_model_unclaim(const char *name, const char *job);
int store_model_exists(const char *name);
/* datasets */
int store_put_dataset(const char *name, const user *u, const char *format, const char *labels, const void *data,
                      size_t n, int overwrite, int *created, nmzp_mw *w, api_error *e);
int store_register_dataset(const char *name, const user *u, const char *rel_path, const char *format,
                           const char *labels, int overwrite, int *created, nmzp_mw *w, api_error *e);
int store_dataset_json(const char *name, nmzp_mw *w, api_error *e);
void store_datasets_json(nmzp_mw *w);
int store_delete_dataset(const char *name, const user *u, api_error *e);
/* the files of a dataset: path, format, and (IDX images) the labels file */
int store_dataset_files(const char *name, char *path, size_t n, char *format, size_t fn, char *labels_path,
                        size_t ln, api_error *e);
/* forget expired client models */
void store_sweep(long long now);

/* --------------------------------------------------------------- work */

/* nmz_model_new for the server: explanation lines into w (an array) */
int work_build(char *const *args, int n, const user *u, nmz_net **out, nmzp_mw *lines, api_error *e);
int work_load(const char *path, nmz_net **out, api_error *e);
/* load a dataset for a net (CSV inputs from the net, text with its vocabulary) */
int work_data(nmz_net *net, const char *dataset, int limit, int header, int seq_len, nmz_dataset **out,
              api_error *e);
/* the model's description: the members of the model object that come
 * from the net (params, layers, config, ...), written into w */
void work_describe(nmz_net *net, int full, nmzp_mw *w);
/* select the device for this thread: "auto", "cpu", "cuda" -> the one used */
int work_device(const char *requested, char *used, size_t n, api_error *e);
void work_device_done(void);
/* the inference operations: their members (without the device) into w, an open map */
int work_predict(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
int work_test(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
int work_generate(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);
/* the trace as JSON lines into out; *events, *truncated */
int work_trace(nmz_net *net, const nmzp_val *req, nmzp_buf *out, int *events, int *truncated, api_error *e);
/* training options (`options` or `args`) applied onto o; also validates */
int work_options(const nmzp_val *req, nmz_train_opts *o, api_error *e);
/* the program's option arguments for an `options` map ({"lr": 0.01} -> "--lr" "0.01"):
 * appended to av (strings in store), at most max; 0 = ok */
int work_option_tokens(const nmzp_val *options, char **av, char (*store)[64], int max, int *ac, api_error *e);

/* --------------------------------------------------------------- jobs */

int jobs_start(char *err, size_t errn);
void jobs_stop(void);
/* validate and queue; the job object into w */
int jobs_submit(const nmzp_val *req, const user *u, nmzp_mw *w, api_error *e);
int jobs_json(const char *id, nmzp_mw *w, api_error *e);
void jobs_list_json(const char *state, nmzp_mw *w);
int jobs_cancel(const char *id, const user *u, nmzp_mw *w, api_error *e);
/* the trained model of a job (path to read) */
int jobs_model_file(const char *id, char *path, size_t n, api_error *e);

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
} sub_sink;
int jobs_subscribe(const char *id, long long after, sub_sink *s, api_error *e);
void jobs_sweep(long long now);
int jobs_running_on_gpu(void);

/* --------------------------------------------------------- operations */

/* a request in flight (conn.c owns it; api.c answers it) */
typedef struct request {
    uint32_t id;
    char op[48];
    nmzp_val *args;      /* the REQUEST map */
    nmzp_buf data;       /* an upload's bytes (after its END) */
    user u;
    char session[24], peer[64];
    volatile int abort;  /* ABORT, or the connection closing */
    void *conn;
} request;

/* 1 = op takes an upload stream (§8.1), 0 = not, -1 = no such op */
int api_takes_stream(const char *op);
/* the permission an operation needs (PERM_READ, PERM_TRAIN) */
unsigned api_permission(const char *op);
/* run one request and send its answer (RESPONSE, a stream, or ERROR) through conn_send */
void api_run(request *rq);
/* the frames of an answer: 0 = sent (conn.c) */
int conn_send(void *conn, int type, int flags, uint32_t id, const void *payload, size_t n);
int conn_send_error(void *conn, uint32_t id, const api_error *e);
uint32_t conn_max_out(void *conn); /* the largest payload the client takes */

/* ---------------------------------------------------------------- the listener */

int conn_run(char *err, size_t errn); /* until g_srv.stop; 0 = clean stop */
int conn_port(void);                  /* the port actually bound */

#endif
