/* jobs_internal.h — private to the queue's sources (jobs.c, jobs_files.c,
 * jobs_run.c, jobs_batches.c): the job and batch records,
 * the queue's state, and the functions they share. */
#ifndef NMZS_JOBS_INTERNAL_H
#define NMZS_JOBS_INTERNAL_H

#include "server.h"

enum { J_QUEUED, J_RUNNING, J_SUCCEEDED, J_FAILED, J_CANCELLED, J_INTERRUPTED, J_PREPARING, J_HELD };
extern const char *const k_state[];
#define N_STATES 8
/* started and not finished: reading the model and the data (preparing), or computing */
#define WORKING(j) ((j)->state == J_RUNNING || (j)->state == J_PREPARING)
/* not started, not finished: in the queue, or a batch's job held until the queue has room */
#define WAITING(j) ((j)->state == J_QUEUED || (j)->state == J_HELD)

typedef struct jevent {
    int64_t id;
    char type[8];
    unsigned char *data; /* the event's data: an encoded map */
    size_t n;
} jevent;

struct prefetch; /* jobs_run.c: the next training job's datasets, parsed while this one trains */

/* a job's files, by index into job.disk: its record, its events, a predict job's rows, and (2.3.0) its record as a
 * running job's progress made it, written without a sync (write_progress) */
#define JOB_FILE_EXT {".json", ".events", ".out.csv", ".progress", ".in"}
/* (round 6d) JOB_INPUT: a collect job's file, the one uploaded, kept until the job succeeds (a failed or cancelled
 * job retried goes on after the chunks it added) */
enum { JOB_RECORD, JOB_EVENTS, JOB_ROWS, JOB_PROGRESS, JOB_INPUT, JOB_FILES };

#define JOB_SAMPLE_LENGTH 200  /* a sample's characters (tokens) when the request does not say (2.3.0: of any number;
                                * it was at most 4000) */

typedef struct job {
    char id[24], project[NAME_N], batch_id[24], owner[NAME_N], model[NAME_N], dataset[NAME_N], validation[NAME_N];
    char *tags;        /* the job's tags, comma-separated, JT() (2.3.0: any number and length; it was 4 of 24) */
    char as[NAME_N];   /* the version a training job saves as MODEL@as, "" = none (2.3.0: it was 24 at most) */
    double order;   /* waiting jobs start in this order (seq until jobs.move) */
    struct job *ahead; /* (round 6a) model_ahead(), worked out for every job at once (jobs.c: ahead_build) */
    int paused;     /* a waiting job held back by jobs.pause */
    int plan_making; /* (2.3.0) a stage of a plan still being made: it starts when the plan is whole (not in its file) */
    char *refused; /* why the server paused it: refused for memory, or it failed (2.3.0; until jobs.resume); JT() */
    int reserved_by; /* the worker (1 ...) keeping the model's trained net in memory for this training job: only
                      * that worker starts it (for an instant, between the job before it and this one) */
    int ckpt_every, ckpt_epoch; /* MODEL@checkpoint every ckpt_every epochs; the epoch of the last one (0 = none) */
    int ckpt_minutes;   /* ... and every ckpt_minutes during an epoch */
    int64_t ckpt_batch; /* the last one's batch of its epoch (2.3.0: 64-bit, as every count of mini-batches) */
    int64_t ckpt_batches; /* (2.3.0) ... and every ckpt_batches mini-batches (0: never) */
    long long ckpt_at;  /* batches_done at the last checkpoint (or the training's start) */
    int restarted;      /* (2.3.0) found running at a restart: its model's file may already hold its result */
    int test_failed;    /* (2.3.0, tests only: NMZS_TEST_FAIL=train_batch:N) the run stopped to fail */
    int resumes_now;    /* (restore only) queued again by this restart */
    double ckpt_t;                /* when the last checkpoint was written (or the training started)            */
    char phase[12];               /* running: training, evaluating, validating, saving ("" before)             */
    /* a stage of a plan (its request's "stage"): its number in the plan and the plan's stages (0: no plan), and its
     * share of the plan's one schedule (nmz_train_opts schedule_from, schedule_span) */
    int stage_k, stage_n;
    double sched_from, sched_span;
    /* (round 5e: split-on-demand) the parts its stage trains on, cut from their datasets just before it reads them
     * (its request's stage "parts"; none: a plan of the old way, whose parts are datasets) */
    store_part_spec *parts;
    int n_parts;
    /* (round 5e: weights-only-versions) it trains a model whose file holds no optimizer state: it starts from zero */
    int opt_reset;
    /* resumed after a restart from its checkpoint: the epoch it went on in and the batches of it done before (0 = a
     * run from the start); resumes = how many times */
    int resume_epoch, resumes;
    int64_t resume_batch;
    /* --sample: a short text generated from the model after each epoch (each stage: at its end), the last [jobs]
     * kept_samples kept (2.3.0: config; it was 10, fixed) */
    char *sample_prime;
    size_t sample_prime_n; /* (round 6c) its bytes: a 0x00 among them is one (a NUL after them) */
    int64_t sample_length; /* (2.3.0: any; it was at most 4000) */
    struct job_sample {
        int epoch;
        char *text;
        size_t len; /* (round 6b) its bytes: a byte-level model's text may hold a 0x00 byte */
    } *samples;
    size_t n_samples, cap_samples;
    int64_t run_batch;  /* the run's mini-batch (rows) and the mini-batches an update (the result says them) */
    int run_accumulate;
    long long ph_done, ph_total;  /* evaluating, validating: the samples measured of the pass's                */
    double ph_t0, eval_s, val_s;  /* the measuring pass under way since ph_t0; the passes' seconds (the log's)  */
    nmz_net *run_net;           /* the net a training job trains (while it runs; not kept) */
    const nmz_dataset *run_ds;  /* the rows the health checks run on (while it runs; not kept) */
    struct prefetch *run_pf;    /* the model's next training job's datasets, parsed meanwhile (while it runs) */
    int64_t health_rows;
    int health_every;
    /* the collapse warnings found, each once (bits 1 dead units, 2 a constant output, 4 a huge
     * pre-activation), with their numbers; kept in the job's file */
    int warned, wd_layer, wd_epoch, wc_epoch, wp_layer, wp_epoch;
    int64_t wd_units, wd_relu;
    double wp_value;
    const user *run_owner;
    char device_req[8], device[8], save[8], output_model[NAME_N], dataset_sha[65], validation_sha[65];
    char from_model[NAME_N]; /* output_model: the model the job copied into its model at the submission ("" = none) */
    int model_gone;      /* its model was deleted since (or replaced by another of the same name): not that model's job */
    unsigned owner_perms;
    int owner_legacy;
    int64_t seq, model_version, attempt;
    int64_t writes; /* (2.3.0) its record's writes: the newer of ID.json and ID.progress is read at a restart */
    int state, claimed, retry_alone, watchers, uses_sets, pending_resume; /* interrupted by a stop: decided at the start */
    long long created, started, finished;
    unsigned char *body; /* the request (an encoded map), decoded again by the worker */
    size_t body_n;
    char *config; /* the run's configuration, as the library says it; JT() */
    char type[12];            /* train, predict, importance, collect (round 6d) */
    /* (round 6d) a collect job: the collection it adds its file's chunks to, and where it is: the file's byte at
     * which the next chunk is looked for (its line there), the collection's next id when it got there (items of its
     * source added after it, by a run cut short, are removed and added again), what it did so far */
    char collection[NAME_N];
    struct collect_state {
        int64_t at, line, next_id, chunks, added, skipped, tokens, size;
        int64_t (*ranges)[2]; /* the ids added, [first, last] */
        int n_ranges, cap_ranges;
    } co;
    char (*sets)[NAME_N];         /* the training datasets, in order (one, or a multi-file run) */
    int n_sets;
    char (*vsets)[NAME_N];        /* the validation datasets, joined in order (none, one, or several) */
    int n_vsets;
    /* (round 6a: val-per-file) with several validation datasets: each one's rows (while it trains), and each one's
     * loss and accuracy at the last epoch and at the best one (the result's), n_vparts of each (0: none) */
    int64_t *vpart_rows;
    double *vpart_loss, *vpart_acc, *vbest_loss, *vbest_acc;
    int n_vparts;
    char norm_from[NAME_N];       /* normalize_from: a dataset the job reads too */
    unsigned char *result_mp; /* predict, importance: the result, an encoded map */
    size_t result_n;
    unsigned char *groups_mp; /* a running importance job: the groups finished so far ("partial"), an encoded map */
    size_t groups_n;
    /* progress */
    int epoch, epochs;
    int64_t batch, batches; /* (2.3.0: 64-bit) */
    long long batches_done; /* long long: epochs x batches overflows a 32-bit long (Windows) on big jobs */
    long long prog_done, prog_total; /* predict: rows, importance: passes; train counts batches */
    double loss, acc, vloss, vacc, lr, t0, elapsed, setup_s, target_loss; /* setup_s: preparing, until computing */
    int64_t batch_seq;
    /* result */
    int has_result;
    nmz_train_result res;
    char err_code[32];
    char *err_msg, *waiting; /* the error's message; what a waiting job waits for; JT() */
    double gpu_peak_mb;
    long long disk[JOB_FILES]; /* the sizes of its files: set as they are written, read once when loaded */
    volatile int cancel, interrupt;
    jevent *ev;
    int n_ev, cap_ev;
    struct job *next;
} job;

extern const char *const k_opt_reset_note; /* (round 5e) */

typedef struct batch {
    char id[24], project[NAME_N], owner[NAME_N];
    char *label; /* (2.3.0) any length, NULL = none: it was at most 128 bytes */
    int64_t seq;
    int64_t expected; /* the jobs announced at batches.create ("jobs"), room reserved for them; 0 = none */
    long long created;
    struct batch *next;
} batch;

extern plat_mutex g_mu;
extern plat_cond g_work, g_events;
extern job *g_jobs;
extern batch *g_batches;
extern int64_t g_seq, g_bseq, g_rr_tick;
extern int g_running_gpu, g_nworkers, g_stopping;
extern plat_thread *g_workers;

/* round robin: when each user last had a job started */
typedef struct rr {
    char user[NAME_N];
    int64_t tick;
} rr;
extern rr *g_rr;
extern int g_nrr;

/* a day's GPU seconds, per user and per project (usage.json) */
typedef struct gpu_use {
    char kind, name[NAME_N]; /* 'u' or 'p' */
    double seconds;
} gpu_use;
extern gpu_use *g_gpu;
extern int g_ngpu;
extern long long g_gpu_day;

/* functions of jobs.c shared between its files */
int job_file(const char *id, const char *ext, char *out, size_t n);
unsigned char *unhex(const char *h, size_t *n);
/* (2.3.0) MODEL@LABEL, a saved version's name, of any length the file system takes: invalid_name past it */
int version_name_check(const char *model, const char *label, api_error *e);
int request_sets(const nmzp_val *req, char (**out)[NAME_N], int *n, api_error *e);
int request_vsets(const nmzp_val *req, char (**out)[NAME_N], int *n, api_error *e);
int sets_sha(const char *project, char (*sets)[NAME_N], int n, char out[65]);
void fill_from_body(job *j);
void job_extras(job *j, const nmzp_val *req);
void write_job(job *j);
/* (2.3.0) a plan's stages: made with plan_making set on this thread (on), none starting until jobs_plan_made clears it
 * on the n jobs ids once they are all queued, so that a stage refused for memory finds the stages after it */
void jobs_plan_making(int on);
void jobs_plan_made(char (*ids)[32], int n);
/* (2.3.0) the same record as the progress of a running job made it (its epoch, its sample texts): written whole and
 * renamed into place as ID.progress, without waiting for the disk. A crash loses at most that progress: ID.json,
 * synced at every change of state and with every checkpoint, holds what resuming needs */
void write_progress(job *j);
void append_event(job *j, const jevent *ev);
void remove_job_files(const char *id);
void job_files_measure(job *j);
void write_batch(const batch *b);
void gpu_save(void);
double *gpu_slot(char kind, const char *name);
int gpu_exhausted(const job *j);
void num_or_null(nmzp_mw *w, const char *k, double v, int have);
/* (round 6a: val-per-file) "key": [float or nil], n of them (nothing when n is 0 or v NULL) */
void nums_or_null(nmzp_mw *w, const char *k, const double *v, int n);
/* the job's per-file validation numbers: n of each (0: none, freed); best: the best epoch's too */
void job_vparts(job *j, const double *loss, const double *acc, int n, int best);
int64_t steps_total(const job *j); /* (an int64_t since 2.3.0's round 5d: it was a long long) */
void job_object(const job *j, nmzp_mw *w);
void job_phase(const job *j, nmzp_mw *w);
void warning_objects(const job *j, int bits, nmzp_mw *w); /* "warnings": [...] of those bits */
/* (2.3.0) the members of a job's stored maps (its result, its events' data) that are no sizes of data (§4.5) */
extern const char *const k_not_sizes[];
void push_event(job *j, const char *type, const void *data, size_t n);
void push_state(job *j, const char *type);
int model_train_after(const job *j); /* (lock held) */
job *find(const char *id);
job *model_next(const job *j); /* the next waiting job on j's model (lock held) */
int jobs_worker(void);         /* this worker's number (1 ...), 0 outside the workers */
void run_kept_drop(const char *unless); /* the net this worker kept goes, unless it is for job `unless` */
batch *find_batch(const char *id);
void free_job(job *j);
void drop_samples(job *j);
char *job_strdup(const char *s); /* malloc'd copy, NULL when out of memory */
char *job_memdup(const void *p, size_t n); /* n bytes and a NUL after them, malloc'd; NULL when out of memory */
/* (2.3.0) a job's texts (refused, config, err_msg, waiting) are whole, in memory of their own (they were fixed
 * arrays that cut them): JT(text) reads one ("" for NULL), job_text sets one (fmt NULL: none), freeing what it had
 * (after formatting: an argument may be the old text) */
#define JT(text) ((text) ? (const char *)(text) : "")
void job_text(char **text, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
void add_sample(job *j, int epoch, char *text, size_t len); /* text: malloc'd (len bytes, NUL after), the job's now */
void finish(job *j, int state);
void fail_job(job *j, const api_error *e);
int visible(const job *j, const user *u);
int has_tag(const job *j, const char *tag); /* one of its tags */
int may_manage(const job *j, const user *u);
void run_job(job *j);
void promote(void);
void jobs_room_now(const char *project, const char *owner, int64_t *queue, int64_t *hold); /* lock held */
void worker(void *arg);

#endif
