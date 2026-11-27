/* server.h — the parts of neuromz-server and how they meet:
 *
 *   main.c     start-up, flags, --print-config, tokens, the Windows service
 *   httpd.c    the listener and one thread per connection (keep-alive)
 *   api.c      the endpoints of PROTOCOL.md: parse, check, answer
 *   auth.c     the tokens file, constant-time checks, permissions
 *   store.c    models and datasets on disk, names, quotas, client models
 *   jobs.c     the queue, the workers, progress events, cancelling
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
#define SERVER_VERSION "0.1.0"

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

/* an error to answer with: status, code, message (PROTOCOL.md §3) */
typedef struct api_error {
    int status;
    char code[32];
    char message[700];
} api_error;

int api_fail(api_error *e, int status, const char *code, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 4, 5)))
#endif
    ;
/* the library's last error as 422 invalid_argument (NOMEM -> 507/out_of_memory, ...) */
int api_lib_fail(api_error *e, nmz_status s, const char *what);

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
/* 1 = a known token (*u filled); constant time in the token's content */
int auth_check(const char *token, user *u);
int auth_parse_perms(const char *s, unsigned *out); /* "read,train" -> bits; 0 = ok */
/* a new random token and its line for the tokens file */
int auth_new_token(const char *name, const char *perms, char *token, size_t tn, char *line, size_t ln);
void auth_free(void);
int auth_count(void);

/* -------------------------------------------------------------- store */

/* a model or dataset as JSON (PROTOCOL.md §5, §6), into w */
int store_init(char *err, size_t errn);
void store_shutdown(void);
/* models */
int store_model_json(const char *name, int full, nmzp_jw *w, api_error *e);
void store_models_json(nmzp_jw *w);
/* the model's file (path) and version, for reading; marks it used */
int store_model_file(const char *name, char *path, size_t n, long *version, char *storage, api_error *e);
/* Store a net under name (a new model, or a new version of it).
 * replace: 0 = it must not exist, 1 = it may (owner or admin), 2 = it must
 * exist (a job's result). For a job, busy_job is the job that may write a
 * busy model. */
int store_put_model(const char *name, const user *u, const char *storage, nmz_net *net, int replace,
                    const char *busy_job, int *created, api_error *e);
int store_delete_model(const char *name, const user *u, api_error *e);
/* a job trains the model: 0 = marked busy; -1 = busy already (409) or missing */
int store_model_claim(const char *name, const char *job, api_error *e);
void store_model_unclaim(const char *name, const char *job);
int store_model_exists(const char *name);
/* datasets */
int store_put_dataset(const char *name, const user *u, const char *format, const char *labels, const void *data,
                      size_t n, int overwrite, int *created, nmzp_jw *w, api_error *e);
int store_register_dataset(const char *name, const user *u, const char *rel_path, const char *format,
                           const char *labels, int overwrite, nmzp_jw *w, api_error *e);
int store_dataset_json(const char *name, nmzp_jw *w, api_error *e);
void store_datasets_json(nmzp_jw *w);
int store_delete_dataset(const char *name, const user *u, api_error *e);
/* the files of a dataset: path, format, and (IDX images) the labels file */
int store_dataset_files(const char *name, char *path, size_t n, char *format, size_t fn, char *labels_path,
                        size_t ln, api_error *e);
/* forget expired client models */
void store_sweep(long long now);

/* --------------------------------------------------------------- work */

/* nmz_model_new for the server: explanation lines into w (an array) */
int work_build(char *const *args, int n, const user *u, nmz_net **out, nmzp_jw *lines, api_error *e);
int work_load(const char *path, nmz_net **out, api_error *e);
/* load a dataset for a net (CSV inputs from the net, text with its vocabulary) */
int work_data(nmz_net *net, const char *dataset, int limit, int header, int seq_len, nmz_dataset **out,
              api_error *e);
/* the model's description: the members of the model object that come
 * from the net (params, layers, config, ...), written into w */
void work_describe(nmz_net *net, int full, nmzp_jw *w);
/* select the device for this thread: "auto", "cpu", "cuda" -> the one used */
int work_device(const char *requested, char *used, size_t n, api_error *e);
void work_device_done(void);
int work_predict(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e);
int work_test(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e);
int work_generate(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e);
/* the trace as JSON lines into out; *events, *truncated */
int work_trace(nmz_net *net, const nmzp_json *req, nmzp_buf *out, int *events, int *truncated, api_error *e);
/* training options from JSON (`options` or `args`) applied onto o; also validates */
int work_options(const nmzp_json *req, nmz_train_opts *o, api_error *e);
/* the program's option arguments for an `options` object ({"lr": 0.01} -> "--lr" "0.01"):
 * appended to av (strings in store), at most max; 0 = ok */
int work_option_tokens(const nmzp_json *options, char **av, char (*store)[64], int max, int *ac, api_error *e);

/* --------------------------------------------------------------- jobs */

int jobs_start(char *err, size_t errn);
void jobs_stop(void);
/* validate and queue; the job object into w */
int jobs_submit(const nmzp_json *req, const user *u, nmzp_jw *w, api_error *e);
int jobs_json(const char *id, nmzp_jw *w, api_error *e);
void jobs_list_json(const char *state, nmzp_jw *w);
int jobs_cancel(const char *id, const user *u, nmzp_jw *w, api_error *e);
/* the trained model of a job (path to read) */
int jobs_model_file(const char *id, char *path, size_t n, api_error *e);
/* stream a job's events to a socket until it ends (SSE) */
int jobs_stream(const char *id, long last_id, nmzp_socket s, const char *headers, api_error *e);
void jobs_sweep(long long now);
int jobs_running_on_gpu(void);

/* ------------------------------------------------------------ the API */

typedef struct request {
    nmzp_http_head *head;
    const char *body;
    size_t body_len;
    user u;
    int authed;
    char id[24];
    char peer[64];
    nmzp_socket sock;
    int streamed; /* the handler wrote the response itself (SSE) */
} request;

typedef struct response {
    int status;
    nmzp_buf body;
    char content_type[64];
    nmzp_buf headers; /* extra "Name: value\r\n" lines */
} response;

/* answer one request (auth, routing, the handlers) */
void api_handle(request *rq, response *rs);
/* the CORS headers for a request's Origin, if allowed */
void api_cors(const nmzp_http_head *h, nmzp_buf *headers);

/* ---------------------------------------------------------------- httpd */

int httpd_run(char *err, size_t errn); /* until g_srv.stop; 0 = clean stop */
int httpd_port(void);                  /* the port actually bound */

#endif
