/* jobs_internal.h — private to the queue's sources (jobs.c, jobs_files.c,
 * jobs_run.c, jobs_batches.c; decision S56): the job and batch records,
 * the queue's state, and the functions they share. */
#ifndef NMZS_JOBS_INTERNAL_H
#define NMZS_JOBS_INTERNAL_H

#include "server.h"

enum { J_QUEUED, J_RUNNING, J_SUCCEEDED, J_FAILED, J_CANCELLED, J_INTERRUPTED, J_PREPARING, J_HELD };
extern const char *const k_state[];
#define N_STATES 8
/* started and not finished: reading the model and the data (preparing, S41), or computing */
#define WORKING(j) ((j)->state == J_RUNNING || (j)->state == J_PREPARING)
/* not started, not finished: in the queue, or a batch's job held until the queue has room (S46) */
#define WAITING(j) ((j)->state == J_QUEUED || (j)->state == J_HELD)

typedef struct jevent {
    long id;
    char type[8];
    unsigned char *data; /* the event's data: an encoded map */
    size_t n;
} jevent;

typedef struct job {
    char id[24], project[65], batch_id[24], owner[65], model[65], dataset[65], validation[65];
    char device_req[8], device[8], save[8], output_model[80], dataset_sha[65], validation_sha[65];
    unsigned owner_perms;
    int owner_legacy;
    long seq, model_version, attempt;
    int state, claimed, retry_alone, watchers, uses_sets, pending_resume; /* interrupted by a stop: decided at the start */
    long long created, started, finished;
    unsigned char *body; /* the request (an encoded map), decoded again by the worker */
    size_t body_n;
    char config[600];
    char type[12];            /* train, predict, importance (DESIGN S37) */
    char (*sets)[65];         /* the training datasets, in order (one, or a multi-file run) */
    int n_sets;
    char norm_from[65];       /* normalize_from: a dataset the job reads too */
    unsigned char *result_mp; /* predict, importance: the result, an encoded map */
    size_t result_n;
    /* progress */
    int epoch, epochs, batch, batches;
    long batches_done;
    long long prog_done, prog_total; /* predict: rows, importance: passes (S41); train counts batches */
    double loss, acc, vloss, vacc, lr, t0, elapsed, setup_s, target_loss; /* setup_s: preparing, until computing (S41) */
    long batch_seq;
    /* result */
    int has_result;
    nmz_train_result res;
    char err_code[32], err_msg[700], waiting[200];
    double gpu_peak_mb;
    volatile int cancel, interrupt;
    jevent *ev;
    int n_ev, cap_ev;
    struct job *next;
} job;

typedef struct batch {
    char id[24], project[65], owner[65], label[129];
    long seq;
    long long created;
    struct batch *next;
} batch;

extern plat_mutex g_mu;
extern plat_cond g_work, g_events;
extern job *g_jobs;
extern batch *g_batches;
extern long g_seq, g_bseq, g_rr_tick;
extern int g_running_gpu, g_nworkers, g_stopping;
extern plat_thread *g_workers;

/* round robin: when each user last had a job started */
typedef struct rr {
    char user[65];
    long tick;
} rr;
extern rr *g_rr;
extern int g_nrr;

/* a day's GPU seconds, per user and per project (usage.json) */
typedef struct gpu_use {
    char kind, name[65]; /* 'u' or 'p' */
    double seconds;
} gpu_use;
extern gpu_use *g_gpu;
extern int g_ngpu;
extern long long g_gpu_day;

/* functions of jobs.c shared between its files */
int job_file(const char *id, const char *ext, char *out, size_t n);
unsigned char *unhex(const char *h, size_t *n);
int request_sets(const nmzp_val *req, char (**out)[65], int *n, api_error *e);
int sets_sha(const char *project, char (*sets)[65], int n, char out[65]);
void fill_from_body(job *j);
void write_job(const job *j);
void append_event(const job *j, const jevent *ev);
void remove_job_files(const char *id);
void write_batch(const batch *b);
void gpu_save(void);
double *gpu_slot(char kind, const char *name);
int gpu_exhausted(const job *j);
void num_or_null(nmzp_mw *w, const char *k, double v, int have);
long steps_total(const job *j);
void job_object(const job *j, nmzp_mw *w);
void push_event(job *j, const char *type, const void *data, size_t n);
void push_state(job *j, const char *type);
job *find(const char *id);
batch *find_batch(const char *id);
void free_job(job *j);
void finish(job *j, int state);
void fail_job(job *j, const api_error *e);
int visible(const job *j, const user *u);
int may_manage(const job *j, const user *u);
void run_job(job *j);
void promote(void);
void worker(void *arg);

#endif
