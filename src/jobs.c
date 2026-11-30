/* jobs.c — the training queue (PROTOCOL.md §12.4), batches (§12.10) and
 * the events of jobs (§9), kept on disk (DESIGN S12, S13, S32, S33).
 *
 * Every job is a file in [jobs] dir: ID.json (the job, rewritten at each
 * change of state and each epoch) and ID.events (its numbered events,
 * appended), so the queue survives a restart: a queued job is queued
 * again; one that was running is interrupted, and queued again by itself
 * when that is safe — its model and datasets unchanged since it started,
 * so the run gives what the first one would have (training is
 * deterministic) — or else left for `jobs.retry`. A clean stop interrupts
 * the running jobs after their current batch and writes nothing for them,
 * so they can resume the same way. Batches (ID.batch.json) group jobs and
 * add up their progress.
 *
 * Scheduling: max_concurrent worker threads take the next runnable job,
 * round robin between the users who have one (each user's oldest first),
 * within the limits of settings (S30): jobs running at once per user and
 * per project, and a day's GPU minutes per user and per project (over it,
 * "auto" runs on the CPU and "cuda" waits for the next day). Each worker
 * selects its job's device for itself (nmz_backend_select_thread) and
 * trains its own nmz_net; progress comes from the library's on_epoch /
 * on_batch callbacks; a cancel makes on_batch ask the library to stop after
 * the current batch. A job that runs out of GPU memory while other GPU jobs
 * run goes back to the queue and runs again when it has the GPU to itself;
 * out of memory alone, it fails cleanly (decision S12). */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"

enum { J_QUEUED, J_RUNNING, J_SUCCEEDED, J_FAILED, J_CANCELLED, J_INTERRUPTED, J_PREPARING, J_HELD };
static const char *const k_state[] = {"queued",      "running",   "succeeded", "failed",
                                      "cancelled",   "interrupted", "preparing", "held"};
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

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static plat_cond g_work, g_events;
static job *g_jobs;     /* newest first */
static batch *g_batches; /* newest first */
static long g_seq, g_bseq, g_rr_tick;
static int g_running_gpu, g_nworkers, g_stopping;
static plat_thread *g_workers;

/* round robin: when each user last had a job started */
typedef struct rr {
    char user[65];
    long tick;
} rr;
static rr *g_rr;
static int g_nrr;

/* a day's GPU seconds, per user and per project (usage.json) */
typedef struct gpu_use {
    char kind, name[65]; /* 'u' or 'p' */
    double seconds;
} gpu_use;
static gpu_use *g_gpu;
static int g_ngpu;
static long long g_gpu_day;

/* --------------------------------------------------------------- files */

static int job_file(const char *id, const char *ext, char *out, size_t n) {
    char f[48];
    snprintf(f, sizeof f, "%s%s", id, ext);
    return plat_join(out, n, g_srv.cfg.jobs_dir, f);
}

static void hexs(nmzp_jw *w, const char *k, const unsigned char *p, size_t n) {
    char *h = malloc(n * 2 + 1);
    if (!h) return;
    nmzp_hex(p, n, h);
    nmzp_jw_kstr(w, k, h);
    free(h);
}

static unsigned char *unhex(const char *h, size_t *n) {
    size_t len = h ? strlen(h) : 0, i;
    unsigned char *out;
    *n = 0;
    if (!len || len % 2 || !(out = malloc(len / 2))) return NULL;
    for (i = 0; i < len / 2; i++) {
        int k, v = 0;
        for (k = 0; k < 2; k++) {
            char c = h[2 * i + k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else {
                free(out);
                return NULL;
            }
        }
        out[i] = (unsigned char)v;
    }
    *n = len / 2;
    return out;
}

/* the datasets a request names: "datasets" (an array of names) or "dataset"; 0 = ok */
static int request_sets(const nmzp_val *req, char (**out)[65], int *n, api_error *e) {
    const nmzp_val *a = nmzp_get(req, "datasets");
    const char *one = nmzp_get_str(req, "dataset");
    size_t k;
    *out = NULL;
    *n = 0;
    if (!nmzp_is_nil(a)) {
        if (one) return api_fail(e, NMZP_E_BAD_REQUEST, "\"dataset\" or \"datasets\", not both");
        if (a->type != NMZP_ARRAY || a->n < 1 || a->n > 10000)
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"datasets\" is an array of 1 to 10000 dataset names");
        if (!(*out = calloc(a->n, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        for (k = 0; k < a->n; k++) {
            const char *nm = nmzp_str(nmzp_at(a, k));
            if (!nm || !nmzp_name_valid(nm)) {
                free(*out);
                *out = NULL;
                return api_fail(e, NMZP_E_INVALID_NAME, "datasets[%lu] is not a valid dataset name", (unsigned long)k);
            }
            snprintf((*out)[k], sizeof (*out)[k], "%s", nm);
        }
        *n = (int)a->n;
        return 0;
    }
    if (!one) return api_fail(e, NMZP_E_BAD_REQUEST, "\"dataset\" (or \"datasets\") is required");
    if (!nmzp_name_valid(one)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", one);
    if (!(*out = calloc(1, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf((*out)[0], sizeof (*out)[0], "%s", one);
    *n = 1;
    return 0;
}

/* the content of the training datasets in order: one dataset's SHA-256, or a
 * SHA-256 of theirs; 0 = every one exists */
static int sets_sha(const char *project, char (*sets)[65], int n, char out[65]) {
    char *buf;
    int k;
    out[0] = '\0';
    if (n == 1) return store_dataset_sha(project, sets[0], out);
    if (!(buf = malloc((size_t)n * 64 + 1))) return -1;
    for (k = 0; k < n; k++) {
        char one[65];
        if (store_dataset_sha(project, sets[k], one)) {
            free(buf);
            return -1;
        }
        memcpy(buf + (size_t)k * 64, one, 64);
    }
    nmzp_sha256_hex(buf, (size_t)n * 64, out);
    free(buf);
    return 0;
}

/* the datasets and normalize_from of a job from its request (submit, load) */
static void fill_from_body(job *j) {
    nmzp_val *req = nmzp_decode(j->body, j->body_n, NULL, 0);
    api_error e;
    const char *nf;
    free(j->sets);
    j->sets = NULL;
    j->n_sets = 0;
    if (req && request_sets(req, &j->sets, &j->n_sets, &e) != 0) j->n_sets = 0;
    nf = req ? nmzp_get_str(req, "normalize_from") : NULL;
    snprintf(j->norm_from, sizeof j->norm_from, "%s", nf && nmzp_name_valid(nf) ? nf : "");
    nmzp_val_free(req);
}

static void num_j(nmzp_jw *w, const char *k, double v) {
    if (isfinite(v)) nmzp_jw_knum(w, k, v);
}

static void write_job(const job *j) { /* lock held */
    nmzp_buf b;
    nmzp_jw w;
    char path[CFG_PATH];
    if (job_file(j->id, ".json", path, sizeof path)) return;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "id", j->id);
    nmzp_jw_kstr(&w, "type", j->type);
    nmzp_jw_kint(&w, "seq", j->seq);
    nmzp_jw_kstr(&w, "project", j->project);
    nmzp_jw_kstr(&w, "batch", j->batch_id);
    nmzp_jw_kstr(&w, "owner", j->owner);
    nmzp_jw_kint(&w, "owner_perms", j->owner_perms);
    nmzp_jw_kbool(&w, "owner_legacy", j->owner_legacy);
    nmzp_jw_kstr(&w, "state", k_state[j->state]);
    nmzp_jw_kstr(&w, "model", j->model);
    nmzp_jw_kstr(&w, "dataset", j->dataset);
    nmzp_jw_kstr(&w, "validation", j->validation);
    nmzp_jw_kstr(&w, "dataset_sha", j->dataset_sha);
    nmzp_jw_kstr(&w, "validation_sha", j->validation_sha);
    nmzp_jw_kint(&w, "model_version", j->model_version);
    nmzp_jw_kint(&w, "attempt", j->attempt);
    nmzp_jw_kbool(&w, "pending_resume", j->pending_resume);
    nmzp_jw_kstr(&w, "device_requested", j->device_req);
    nmzp_jw_kstr(&w, "device", j->device);
    nmzp_jw_kstr(&w, "save", j->save);
    nmzp_jw_kstr(&w, "output_model", j->output_model);
    nmzp_jw_kint(&w, "created", j->created);
    nmzp_jw_kint(&w, "started", j->started);
    nmzp_jw_kint(&w, "finished", j->finished);
    nmzp_jw_kstr(&w, "config", j->config);
    nmzp_jw_kint(&w, "epoch", j->epoch);
    nmzp_jw_kint(&w, "epochs", j->epochs);
    nmzp_jw_kint(&w, "batches", j->batches);
    nmzp_jw_kint(&w, "batches_done", j->batches_done);
    nmzp_jw_kint(&w, "progress_done", j->prog_done);
    nmzp_jw_kint(&w, "progress_total", j->prog_total);
    nmzp_jw_knum(&w, "setup_s", j->setup_s);
    num_j(&w, "loss", j->loss);
    num_j(&w, "accuracy", j->acc);
    num_j(&w, "val_loss", j->vloss);
    num_j(&w, "val_accuracy", j->vacc);
    num_j(&w, "learning_rate", j->lr);
    nmzp_jw_knum(&w, "elapsed_s", j->elapsed);
    if (j->has_result) {
        nmzp_jw_key(&w, "result");
        nmzp_jw_obj(&w);
        nmzp_jw_kint(&w, "epochs", j->res.epochs);
        num_j(&w, "loss", j->res.loss);
        num_j(&w, "accuracy", j->res.accuracy);
        num_j(&w, "val_loss", j->res.val_loss);
        num_j(&w, "val_accuracy", j->res.val_accuracy);
        nmzp_jw_kbool(&w, "converged", j->res.converged);
        nmzp_jw_kbool(&w, "stopped", j->res.stopped);
        nmzp_jw_kint(&w, "best_epoch", j->res.best_epoch);
        nmzp_jw_kbool(&w, "early_stopped", j->res.early_stopped);
        nmzp_jw_knum(&w, "target_loss", j->target_loss);
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_kstr(&w, "error", j->err_code);
    nmzp_jw_kstr(&w, "message", j->err_msg);
    nmzp_jw_knum(&w, "gpu_memory_peak_mb", j->gpu_peak_mb);
    if (j->body) hexs(&w, "request_mp", j->body, j->body_n);
    if (j->result_mp) hexs(&w, "result_mp", j->result_mp, j->result_n);
    nmzp_jw_end_obj(&w);
    if (!b.oom && plat_write_file(path, b.data, b.len))
        log_line(LOG_ERROR, "job", "id=%s message=%s", j->id, log_quote("cannot write the job's file"));
    nmzp_buf_free(&b);
}

static void append_event(const job *j, const jevent *ev) { /* lock held */
    char path[CFG_PATH], *h;
    FILE *f;
    if (job_file(j->id, ".events", path, sizeof path) || !(h = malloc(ev->n * 2 + 1))) return;
    nmzp_hex(ev->data, ev->n, h);
    if ((f = plat_fopen(path, "ab")) != NULL) {
        fprintf(f, "%ld %s %s\n", ev->id, ev->type, h);
        fclose(f);
    }
    free(h);
}

static void remove_job_files(const char *id) {
    char p[CFG_PATH];
    if (!job_file(id, ".json", p, sizeof p)) plat_remove(p);
    if (!job_file(id, ".events", p, sizeof p)) plat_remove(p);
    if (!job_file(id, ".out.csv", p, sizeof p)) plat_remove(p); /* a predict job's rows */
}

static void write_batch(const batch *b) { /* lock held */
    nmzp_buf buf;
    nmzp_jw w;
    char path[CFG_PATH];
    if (job_file(b->id, ".batch.json", path, sizeof path)) return;
    nmzp_buf_init(&buf);
    nmzp_jw_init(&w, &buf);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "id", b->id);
    nmzp_jw_kint(&w, "seq", b->seq);
    nmzp_jw_kstr(&w, "project", b->project);
    nmzp_jw_kstr(&w, "owner", b->owner);
    nmzp_jw_kstr(&w, "label", b->label);
    nmzp_jw_kint(&w, "created", b->created);
    nmzp_jw_end_obj(&w);
    if (!buf.oom) plat_write_file(path, buf.data, buf.len);
    nmzp_buf_free(&buf);
}

/* ------------------------------------------------------------ GPU time */

static long long utc_day(long long t) { return t / 86400; }

static void gpu_save(void) { /* lock held */
    nmzp_buf b;
    nmzp_jw w;
    char path[CFG_PATH];
    int i;
    if (plat_join(path, sizeof path, g_srv.cfg.jobs_dir, "gpu_usage.json")) return;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kint(&w, "day", g_gpu_day);
    nmzp_jw_key(&w, "usage");
    nmzp_jw_arr(&w);
    for (i = 0; i < g_ngpu; i++) {
        char k[2] = {g_gpu[i].kind, 0};
        nmzp_jw_obj(&w);
        nmzp_jw_kstr(&w, "kind", k);
        nmzp_jw_kstr(&w, "name", g_gpu[i].name);
        nmzp_jw_knum(&w, "seconds", g_gpu[i].seconds);
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_end_arr(&w);
    nmzp_jw_end_obj(&w);
    if (!b.oom) plat_write_file(path, b.data, b.len);
    nmzp_buf_free(&b);
}

static double *gpu_slot(char kind, const char *name) { /* lock held */
    int i;
    long long today = utc_day(nmzp_now());
    if (today != g_gpu_day) { /* a new day: every budget starts again */
        g_ngpu = 0;
        g_gpu_day = today;
    }
    for (i = 0; i < g_ngpu; i++)
        if (g_gpu[i].kind == kind && !strcmp(g_gpu[i].name, name)) return &g_gpu[i].seconds;
    {
        gpu_use *ng = realloc(g_gpu, (size_t)(g_ngpu + 1) * sizeof *ng);
        if (!ng) return NULL;
        g_gpu = ng;
    }
    g_gpu[g_ngpu].kind = kind;
    snprintf(g_gpu[g_ngpu].name, sizeof g_gpu[g_ngpu].name, "%s", name);
    g_gpu[g_ngpu].seconds = 0;
    return &g_gpu[g_ngpu++].seconds;
}

/* 1 = the job's user or project used up today's GPU minutes (lock held) */
static int gpu_exhausted(const job *j) {
    long limit = settings_int(j->project, j->owner, SET_GPU_MINUTES);
    double *u, *p;
    if (limit <= 0) return 0;
    u = gpu_slot('u', j->owner);
    p = gpu_slot('p', j->project);
    return (u && *u >= limit * 60.0) || (p && *p >= limit * 60.0);
}

/* ------------------------------------------------------------ objects */

static void num_or_null(nmzp_mw *w, const char *k, double v, int have) {
    if (have && isfinite(v)) nmzp_mw_kfloat(w, k, v);
    else nmzp_mw_knil(w, k);
}

static void time_or_nil(nmzp_mw *w, const char *k, long long t) {
    if (t) nmzp_mw_kint(w, k, t);
    else nmzp_mw_knil(w, k);
}

static long steps_total(const job *j) { return j->batches > 0 && j->epochs > 0 ? (long)j->epochs * j->batches : 0; }

static void job_object(const job *j, nmzp_mw *w) { /* lock held */
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "id", j->id);
    nmzp_mw_kstr(w, "type", j->type[0] ? j->type : "train");
    nmzp_mw_kstr(w, "state", k_state[j->state]);
    nmzp_mw_kstr(w, "project", j->project);
    nmzp_mw_kstr(w, "batch", j->batch_id[0] ? j->batch_id : NULL);
    nmzp_mw_kstr(w, "owner", j->owner);
    nmzp_mw_kstr(w, "model", j->model);
    nmzp_mw_kstr(w, "dataset", j->dataset);
    if (j->n_sets > 1) { /* a multi-file run: every dataset, in order */
        int k;
        nmzp_mw_key(w, "datasets");
        nmzp_mw_arr(w);
        for (k = 0; k < j->n_sets; k++) nmzp_mw_str(w, j->sets[k]);
        nmzp_mw_end_arr(w);
    }
    nmzp_mw_kstr(w, "validation", j->validation[0] ? j->validation : NULL);
    nmzp_mw_kstr(w, "device_requested", j->device_req);
    nmzp_mw_kstr(w, "device", j->device[0] ? j->device : NULL);
    nmzp_mw_kstr(w, "save", j->save);
    nmzp_mw_kint(w, "attempt", j->attempt);
    time_or_nil(w, "created", j->created);
    time_or_nil(w, "started", j->started);
    time_or_nil(w, "finished", j->finished);
    if (j->type[0] && strcmp(j->type, "train")) { /* predict: rows, importance: passes over the data (S41) */
        nmzp_mw_kint(w, "done", j->prog_done);
        nmzp_mw_kint(w, "total", j->prog_total);
        nmzp_mw_kstr(w, "unit", !strcmp(j->type, "predict") ? "rows" : "passes");
    } else {
        nmzp_mw_kint(w, "done", j->batches_done);
        nmzp_mw_kint(w, "total", steps_total(j) > j->batches_done ? steps_total(j) : j->state == J_SUCCEEDED ? j->batches_done : steps_total(j));
        nmzp_mw_kstr(w, "unit", "batches");
    }
    if (j->waiting[0] && WAITING(j)) nmzp_mw_kstr(w, "waiting", j->waiting);
    if (j->state == J_PREPARING) nmzp_mw_kfloat(w, "setup_s", nmzp_clock() - j->t0); /* so far */
    else if (j->setup_s > 0) nmzp_mw_kfloat(w, "setup_s", j->setup_s);
    else nmzp_mw_knil(w, "setup_s");
    nmzp_mw_kstr(w, "config", j->config[0] ? j->config : NULL);
    nmzp_mw_key(w, "progress");
    if (j->started) {
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "epoch", j->epoch);
        nmzp_mw_kint(w, "epochs", j->epochs);
        nmzp_mw_kint(w, "batch", j->batch);
        nmzp_mw_kint(w, "batches", j->batches);
        num_or_null(w, "loss", j->loss, j->epoch > 0 || j->batch > 0);
        num_or_null(w, "accuracy", j->acc, j->epoch > 0);
        num_or_null(w, "val_loss", j->vloss, j->epoch > 0);
        num_or_null(w, "val_accuracy", j->vacc, j->epoch > 0);
        nmzp_mw_kfloat(w, "learning_rate", j->lr);
        nmzp_mw_kfloat(w, "elapsed_s", WORKING(j) ? nmzp_clock() - j->t0 : j->elapsed);
        nmzp_mw_end_map(w);
    } else {
        nmzp_mw_nil(w);
    }
    nmzp_mw_key(w, "result");
    if (j->has_result && j->result_mp) { /* predict, importance */
        nmzp_mw_raw(w, j->result_mp, j->result_n);
    } else if (j->has_result) {
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "epochs", j->res.epochs);
        num_or_null(w, "loss", j->res.loss, 1);
        num_or_null(w, "accuracy", j->res.accuracy, 1);
        num_or_null(w, "val_loss", j->res.val_loss, 1);
        num_or_null(w, "val_accuracy", j->res.val_accuracy, 1);
        nmzp_mw_kbool(w, "converged", j->res.converged);
        nmzp_mw_kbool(w, "stopped", j->res.stopped);
        nmzp_mw_kint(w, "best_epoch", j->res.best_epoch);
        nmzp_mw_kbool(w, "early_stopped", j->res.early_stopped); /* patience ended it before max_epochs (S41) */
        nmzp_mw_kfloat(w, "target_loss", j->target_loss);
        nmzp_mw_end_map(w);
    } else {
        nmzp_mw_nil(w);
    }
    nmzp_mw_key(w, "error");
    if (j->err_code[0]) {
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "code", nmzp_error_code(j->err_code) ? nmzp_error_code(j->err_code) : NMZP_E_INTERNAL);
        nmzp_mw_kstr(w, "name", j->err_code);
        nmzp_mw_kstr(w, "message", j->err_msg);
        nmzp_mw_end_map(w);
    } else {
        nmzp_mw_nil(w);
    }
    nmzp_mw_kstr(w, "output_model", j->output_model[0] ? j->output_model : NULL);
    if (j->gpu_peak_mb > 0) nmzp_mw_kfloat(w, "gpu_memory_peak_mb", j->gpu_peak_mb);
    else nmzp_mw_knil(w, "gpu_memory_peak_mb");
    nmzp_mw_end_map(w);
}

/* a numbered event (lock held); data = an encoded map */
static void push_event(job *j, const char *type, const void *data, size_t n) {
    if (j->n_ev == j->cap_ev) {
        int nc = j->cap_ev ? j->cap_ev * 2 : 16;
        jevent *ne = realloc(j->ev, (size_t)nc * sizeof *ne);
        if (!ne) return;
        j->ev = ne;
        j->cap_ev = nc;
    }
    j->ev[j->n_ev].id = j->n_ev + 1;
    snprintf(j->ev[j->n_ev].type, sizeof j->ev[j->n_ev].type, "%s", type);
    if (!(j->ev[j->n_ev].data = malloc(n ? n : 1))) return;
    memcpy(j->ev[j->n_ev].data, data, n);
    j->ev[j->n_ev].n = n;
    append_event(j, &j->ev[j->n_ev]);
    j->n_ev++;
    plat_cond_broadcast(&g_events);
}

static void push_state(job *j, const char *type) { /* lock held */
    nmzp_buf b;
    nmzp_mw w;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    job_object(j, &w);
    if (!nmzp_mw_done(&w)) push_event(j, type, b.data, b.len);
    nmzp_buf_free(&b);
    write_job(j);
    log_line(j->state == J_FAILED ? LOG_WARN : LOG_INFO, "job",
             "id=%s state=%s project=%s model=%s dataset=%s device=%s save=%s user=%s attempt=%ld%s%s", j->id,
             k_state[j->state], j->project, j->model, j->dataset, j->device[0] ? j->device : j->device_req, j->save,
             log_quote(j->owner), j->attempt, j->err_code[0] ? " error=" : "", j->err_code[0] ? log_quote(j->err_msg) : "");
}

static job *find(const char *id) {
    job *j;
    for (j = g_jobs; j; j = j->next)
        if (!strcmp(j->id, id)) return j;
    return NULL;
}

static batch *find_batch(const char *id) {
    batch *b;
    for (b = g_batches; b; b = b->next)
        if (!strcmp(b->id, id)) return b;
    return NULL;
}

static void free_events(job *j) {
    int i;
    for (i = 0; i < j->n_ev; i++) free(j->ev[i].data);
    free(j->ev);
    j->ev = NULL;
    j->n_ev = j->cap_ev = 0;
}

static void free_job(job *j) {
    free_events(j);
    free(j->body);
    free(j->sets);
    free(j->result_mp);
    free(j);
}

/* jobs on one model run in the order they came (S44): the nearest earlier job on j's model that has
 * not finished, or NULL (lock held) */
static job *model_ahead(const job *j) {
    job *k, *best = NULL;
    for (k = g_jobs; k; k = k->next)
        if (k != j && k->seq < j->seq && (WAITING(k) || WORKING(k)) && !strcmp(k->project, j->project) &&
            !strcmp(k->model, j->model) && (!best || k->seq > best->seq))
            best = k;
    return best;
}

/* the next job in j's model's queue: the earliest waiting one after j, queued or held (lock held) */
static job *model_next(const job *j) {
    job *k, *best = NULL;
    for (k = g_jobs; k; k = k->next)
        if (k != j && k->seq > j->seq && WAITING(k) && !strcmp(k->project, j->project) &&
            !strcmp(k->model, j->model) && (!best || k->seq < best->seq))
            best = k;
    return best;
}

static int writes_model(const job *j, const char *storage) {
    return !strcmp(j->type, "train") && (!strcmp(j->save, "server") || !strcmp(storage, "client"));
}

/* what the job held while it waited or ran: the model, its datasets */
static void release(job *j) { /* lock held */
    if (j->claimed) { /* handed to the next writer in the model's queue, or given up */
        job *n = model_next(j);
        char storage[8] = "", path[CFG_PATH];
        long version;
        api_error e;
        memset(&e, 0, sizeof e);
        if (n && !n->claimed && !store_model_file(n->project, n->model, path, sizeof path, &version, storage, &e) &&
            writes_model(n, storage) && !store_model_handover(j->project, j->model, j->id, n->id))
            n->claimed = 1;
        else
            store_model_unclaim(j->project, j->model, j->id);
    }
    j->claimed = 0;
    if (j->uses_sets) {
        int trained = j->state == J_SUCCEEDED || (j->state == J_CANCELLED && j->batches_done > 0), k;
        if (strcmp(j->type, "train")) trained = 0; /* delete_after_training: training only */
        if (j->n_sets)
            for (k = 0; k < j->n_sets; k++) store_dataset_use(j->project, j->sets[k], -1, trained);
        else
            store_dataset_use(j->project, j->dataset, -1, trained);
        if (j->validation[0]) store_dataset_use(j->project, j->validation, -1, 0);
        if (j->norm_from[0]) store_dataset_use(j->project, j->norm_from, -1, 0);
    }
    j->uses_sets = 0;
}

static void finish(job *j, int state) { /* lock held */
    job *n;
    j->state = state;
    j->finished = nmzp_now();
    j->elapsed = j->t0 > 0 ? nmzp_clock() - j->t0 : 0;
    release(j);
    push_state(j, "end");
    /* the model's later jobs counted on this one (a curriculum, then its shuffled run): they go too, saying why (S44) */
    while ((state == J_FAILED || state == J_CANCELLED) && (n = model_next(j)) != NULL) {
        snprintf(n->err_code, sizeof n->err_code, "cancelled");
        snprintf(n->err_msg, sizeof n->err_msg, "job %s, ahead of it on model %s, %s%s%.500s", j->id, j->model,
                 state == J_FAILED ? "failed" : "was cancelled", state == J_FAILED ? ": " : "",
                 state == J_FAILED ? j->err_msg : "");
        n->cancel = 1;
        log_line(LOG_INFO, "job", "id=%s message=%s", n->id, log_quote(n->err_msg));
        finish(n, J_CANCELLED); /* and the jobs after it, in turn */
    }
}

static void fail_job(job *j, const api_error *e) { /* lock held */
    snprintf(j->err_code, sizeof j->err_code, "%s", api_error_name(e));
    snprintf(j->err_msg, sizeof j->err_msg, "%s", e->message);
    finish(j, J_FAILED);
}

/* the job may be seen by u: 1 (lock held; accounts' lock is taken inside) */
static int visible(const job *j, const user *u) { return accounts_role(j->project, u) >= ROLE_READER; }

static int may_manage(const job *j, const user *u) {
    return (u->perms & PERM_ADMIN) || (!strcmp(u->name, j->owner) && (u->perms & PERM_TRAIN)) ||
           accounts_role(j->project, u) >= ROLE_OWNER;
}

/* ---------------------------------------------------------- callbacks */

static int on_epoch(const nmz_epoch_info *info, void *ud) {
    job *j = (job *)ud;
    nmzp_buf b;
    nmzp_mw w;
    int stop;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    plat_lock(&g_mu);
    j->epoch = info->epoch;
    j->loss = info->loss;
    j->acc = info->accuracy;
    j->vloss = info->val_loss;
    j->vacc = info->val_accuracy;
    j->lr = info->learning_rate;
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "epoch", info->epoch);
    num_or_null(&w, "loss", info->loss, 1);
    num_or_null(&w, "accuracy", info->accuracy, 1);
    num_or_null(&w, "val_loss", info->val_loss, 1);
    num_or_null(&w, "val_accuracy", info->val_accuracy, 1);
    nmzp_mw_kfloat(&w, "learning_rate", info->learning_rate);
    nmzp_mw_kint(&w, "clipped_batches", info->clipped_batches);
    nmzp_mw_kbool(&w, "improved", info->improved);
    nmzp_mw_kfloat(&w, "elapsed_s", nmzp_clock() - j->t0);
    nmzp_mw_kint(&w, "done", j->batches_done);
    nmzp_mw_kint(&w, "total", steps_total(j));
    nmzp_mw_end_map(&w);
    if (!nmzp_mw_done(&w)) push_event(j, "epoch", b.data, b.len);
    write_job(j);
    stop = j->cancel || j->interrupt || g_stopping;
    plat_unlock(&g_mu);
    nmzp_buf_free(&b);
    return stop;
}

static int on_batch(const nmz_batch_info *info, void *ud) {
    job *j = (job *)ud;
    int stop;
    plat_lock(&g_mu);
    j->batch = info->batch;
    j->batches = info->n_batches;
    j->batches_done++;
    if (isfinite(info->loss)) j->loss = info->loss;
    j->lr = info->learning_rate;
    j->batch_seq++;
    stop = j->cancel || j->interrupt || g_stopping;
    plat_unlock(&g_mu);
    if (j->batch_seq % 8 == 0) plat_cond_broadcast(&g_events); /* live batch events: a few per second at most */
    return stop;
}

/* -------------------------------------------------------------- a run */

/* ------------------------------------------- predict and importance jobs */

/* the name of prediction column k (as the program names them) */
static void out_name(nmz_net *net, int k, char *buf, size_t n) {
    int n_out = nmz_net_output_size(net), n_cls = nmz_net_class_count(net);
    if (n_cls == n_out) snprintf(buf, n, "p_%s", nmz_net_class_name(net, k));
    else if (nmz_net_loss_kind(net) == NMZ_LOSS_GAUSSIAN_NLL)
        snprintf(buf, n, "%s%d", k < n_out / 2 ? "mean" : "sd", k < n_out / 2 ? k : k - n_out / 2);
    else snprintf(buf, n, "out%d", k);
}

/* the setup is done (the model and the data are ready): the job computes
 * now, and its GPU time starts (S41: the setup is never charged to the
 * GPU budget) */
static void begin_compute(job *j, int on_gpu, double *gpu_t0) {
    plat_lock(&g_mu);
    j->state = J_RUNNING;
    j->setup_s = nmzp_clock() - j->t0;
    push_state(j, "state"); /* running: with its device and configuration */
    plat_unlock(&g_mu);
    if (on_gpu) *gpu_t0 = nmzp_clock();
}

static void set_progress(job *j, long long done, long long total) {
    plat_lock(&g_mu);
    j->prog_done = done;
    j->prog_total = total;
    j->batch_seq++;
    plat_unlock(&g_mu);
    plat_cond_broadcast(&g_events);
}

/* predict: every row's predictions (and with_targets, the targets) as CSV
 * in the job's .out.csv, downloaded with jobs.output (PROTOCOL §12.4) */
static int run_predict(job *j, nmz_net *net, const nmzp_val *req, long limit, int header, int on_gpu, double *gpu_t0,
                       nmzp_mw *w, api_error *e) {
    nmz_dataset *ds = NULL;
    float *y = NULL;
    int with_t = 0, n_out = nmz_net_output_size(net), r, k, rc = -1;
    char path[CFG_PATH], nm[96];
    FILE *f = NULL;
    double loss = NAN, acc = NAN;
    long long size;
    nmzp_get_bool(req, "with_targets", &with_t);
    if (work_data_ex(net, j->dataset, (int)limit, header, 0, req, !with_t, &ds, e)) return -1;
    if (nmz_net_is_sequence(net)) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "jobs.predict is for rows of numbers; a text model generates");
        goto out;
    }
    if (!(y = malloc(sizeof(float) * (size_t)ds->n_samples * (size_t)n_out + 1))) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %d x %d predictions", ds->n_samples, n_out);
        goto out;
    }
    begin_compute(j, on_gpu, gpu_t0);
    { /* in chunks of whole library chunks (256 rows): the same numbers, and progress in rows (S41) */
        int at, chunk = 256 * 64;
        set_progress(j, 0, ds->n_samples);
        for (at = 0; at < ds->n_samples; at += chunk) {
            int b = ds->n_samples - at < chunk ? ds->n_samples - at : chunk;
            if (j->cancel || j->interrupt) {
                api_fail(e, NMZP_E_CANCELLED, "cancelled after %d of %d rows", at, ds->n_samples);
                goto out;
            }
            if (nmz_net_predict_batch(net, ds->x + (size_t)at * ds->n_inputs, b, y + (size_t)at * n_out) != NMZ_OK) {
                api_lib_fail(e, NMZ_ERR_ARG, "predicting");
                goto out;
            }
            set_progress(j, at + b, ds->n_samples);
        }
    }
    if (with_t && ds->n_outputs > 0 && nmz_net_evaluate(net, ds, &loss, &acc) != NMZ_OK) {
        api_lib_fail(e, NMZ_ERR_ARG, "evaluating");
        goto out;
    }
    if (job_file(j->id, ".out.csv", path, sizeof path) || !(f = plat_fopen(path, "wb"))) {
        api_fail(e, NMZP_E_INTERNAL, "cannot write the job's output file");
        goto out;
    }
    for (k = 0; k < n_out; k++) {
        out_name(net, k, nm, sizeof nm);
        fprintf(f, "%s%s", k ? "," : "", nm);
    }
    for (k = 0; with_t && k < ds->n_outputs; k++) fprintf(f, ",target%d", k);
    fputc('\n', f);
    for (r = 0; r < ds->n_samples; r++) { /* %.9g: a float reads back exactly */
        for (k = 0; k < n_out; k++) fprintf(f, "%s%.9g", k ? "," : "", (double)y[(size_t)r * n_out + k]);
        for (k = 0; with_t && k < ds->n_outputs; k++) fprintf(f, ",%.9g", (double)ds->y[(size_t)r * ds->n_outputs + k]);
        fputc('\n', f);
    }
    if (fclose(f) != 0) {
        f = NULL;
        api_fail(e, NMZP_E_INTERNAL, "cannot write the job's output file");
        goto out;
    }
    f = NULL;
    size = plat_file_size(path);
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "rows", ds->n_samples);
    nmzp_mw_kint(w, "outputs", n_out);
    nmzp_mw_kbool(w, "with_targets", with_t && ds->n_outputs > 0);
    nmzp_mw_kint(w, "size", size);
    if (with_t && ds->n_outputs > 0) {
        nmzp_mw_kfloat(w, "loss", loss);
        if (isnan(acc)) nmzp_mw_knil(w, "accuracy");
        else nmzp_mw_kfloat(w, "accuracy", acc);
    }
    nmzp_mw_end_map(w);
    rc = 0;
out:
    if (f) fclose(f);
    free(y);
    nmz_dataset_free(ds);
    return rc;
}

/* importance: the library's permutation importance over groups that may
 * overlap (decision 206 there), the result in the job; progress in passes */
static int importance_pass(int done, int total, void *ud) {
    job *j = (job *)ud;
    set_progress(j, done, total);
    return j->cancel || j->interrupt;
}

static int run_importance(job *j, nmz_net *net, const nmzp_val *req, long limit, int header, int on_gpu, double *gpu_t0,
                          nmzp_mw *w, api_error *e) {
    nmz_dataset *ds = NULL;
    nmz_importance_opts io = nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_importance_set *set = NULL;
    int g, k, r, rc = -1;
    long long v;
    if (nmzp_get_int(req, "repeats", &v)) {
        if (v < 1 || v > 1000) return api_fail(e, NMZP_E_BAD_REQUEST, "repeats is 1..1000");
        io.repeats = (int)v;
    }
    if (nmzp_get_int(req, "seed", &v)) io.seed = (uint64_t)v;
    io.limit = (int)limit;
    io.on_pass = importance_pass;
    io.user = j;
    if (work_data_ex(net, j->dataset, 0, header, 0, req, 0, &ds, e)) return -1;
    if (nmz_importance_set_parse(ds, nmzp_get_str(req, "groups"), &set) != NMZ_OK) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "importance: %s", nmz_last_error());
        goto out;
    }
    begin_compute(j, on_gpu, gpu_t0);
    set_progress(j, 0, 1 + (long long)set->n_groups * io.repeats);
    if (nmz_net_importance_set(net, ds, set, &io, &imp) != NMZ_OK) {
        if (j->cancel || j->interrupt) api_fail(e, NMZP_E_CANCELLED, "cancelled");
        else api_fail(e, NMZP_E_INVALID_ARGUMENT, "importance: %s", nmz_last_error());
        goto out;
    }
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "samples", imp->samples);
    nmzp_mw_kint(w, "repeats", imp->repeats);
    nmzp_mw_kfloat(w, "base_loss", imp->base_loss);
    if (isnan(imp->scale_ratio)) nmzp_mw_knil(w, "scale_ratio");
    else nmzp_mw_kfloat(w, "scale_ratio", imp->scale_ratio);
    nmzp_mw_key(w, "seeds"); /* repeat r's seed (P68) */
    nmzp_mw_arr(w);
    for (r = 0; r < imp->repeats; r++) nmzp_mw_int(w, (long long)imp->seeds[r]);
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "target_base"); /* each target's own loss term (they add up to base_loss) */
    nmzp_mw_arr(w);
    for (k = 0; k < imp->n_targets; k++) nmzp_mw_float(w, imp->target_base[k]);
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "groups");
    nmzp_mw_arr(w);
    for (g = 0; g < imp->n_groups; g++) { /* in the order given: the client ranks them */
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "name", imp->names[g]);
        nmzp_mw_kint(w, "inputs", imp->size[g]);
        if (isnan(imp->delta[g])) nmzp_mw_knil(w, "delta");
        else nmzp_mw_kfloat(w, "delta", imp->delta[g]);
        if (isnan(imp->ci[g])) nmzp_mw_knil(w, "ci95");
        else nmzp_mw_kfloat(w, "ci95", imp->ci[g]);
        if (isnan(imp->weight[g])) nmzp_mw_knil(w, "weight_rms");
        else nmzp_mw_kfloat(w, "weight_rms", imp->weight[g]);
        nmzp_mw_key(w, "repeats");
        nmzp_mw_arr(w);
        for (r = 0; r < imp->repeats; r++) nmzp_mw_float(w, imp->repeat_delta[(size_t)g * imp->repeats + r]);
        nmzp_mw_end_arr(w);
        nmzp_mw_key(w, "targets");
        nmzp_mw_arr(w);
        for (k = 0; k < imp->n_targets; k++) nmzp_mw_float(w, imp->target_delta[(size_t)g * imp->n_targets + k]);
        nmzp_mw_end_arr(w);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    rc = 0;
out:
    nmz_importance_free(imp);
    nmz_importance_set_free(set);
    nmz_dataset_free(ds);
    return rc;
}

static void run_job(job *j) {
    api_error e;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL, *vds = NULL, **parts = NULL;
    int n_parts = 0, k;
    nmz_parts_opts po;
    nmz_train_opts o;
    nmz_train_result res;
    nmzp_val *req = NULL;
    char path[CFG_PATH], used[8], storage[8], want[8];
    long version, limit = 0, max_epochs;
    int header = -1, hb, on_gpu = 0, requeue = 0, timed = 0;
    double gpu_t0 = 0, tm_start = nmzp_clock(), tm_model = 0, tm_data = 0, tm_train = 0, tm_save = 0;
    char data_src[16] = "";
    nmz_status s;
    user owner;
    memset(&e, 0, sizeof e);
    memset(&res, 0, sizeof res);
    memset(&owner, 0, sizeof owner);
    snprintf(owner.name, sizeof owner.name, "%s", j->owner);
    owner.perms = j->owner_perms;
    owner.legacy = j->owner_legacy;
    snprintf(owner.project, sizeof owner.project, "%s", j->project);
    work_project(j->project);
    req = nmzp_decode(j->body, j->body_n, NULL, 0);
    snprintf(want, sizeof want, "%s", j->device_req);
    plat_lock(&g_mu);
    if (!strcmp(want, "auto") && g_srv.cuda_usable && gpu_exhausted(j)) snprintf(want, sizeof want, "cpu"); /* the budget */
    plat_unlock(&g_mu);
    if (work_gpu_driver(req, &e) || work_device(want, used, sizeof used, &e)) goto failed;
    {
        long keep = -1; /* keep_alive: checked at submit; the GPU stays this long after the job (S38) */
        api_error ke;
        if (!work_keep_alive(req, j->project, j->owner, &keep, &ke)) work_device_keep(keep);
    }
    on_gpu = !strcmp(used, "cuda");
    plat_lock(&g_mu);
    snprintf(j->device, sizeof j->device, "%s", used);
    if (on_gpu) g_running_gpu++;
    plat_unlock(&g_mu);
    if (store_model_file(j->project, j->model, path, sizeof path, &version, storage, &e) || work_load(path, &net, &e))
        goto failed;
    tm_model = nmzp_clock();
    memset(&po, 0, sizeof po);
    if (strcmp(j->type, "train")) { /* predict, importance: the model is read, never written */
        nmzp_buf rb;
        nmzp_mw rw;
        long long lv;
        int r;
        if (nmzp_get_int(req, "limit", &lv) && lv > 0) limit = lv > 2000000000LL ? 2000000000L : (long)lv;
        if (nmzp_get_bool(req, "header", &hb)) header = hb;
        nmzp_buf_init(&rb);
        nmzp_mw_init(&rw, &rb);
        plat_lock(&g_mu);
        snprintf(j->config, sizeof j->config, "%s of %s on %s", j->type, j->model, j->dataset);
        plat_unlock(&g_mu);
        r = !strcmp(j->type, "predict") ? run_predict(j, net, req, limit, header, on_gpu, &gpu_t0, &rw, &e)
                                        : run_importance(j, net, req, limit, header, on_gpu, &gpu_t0, &rw, &e);
        if (r || nmzp_mw_done(&rw)) {
            if (!r) api_fail(&e, NMZP_E_INTERNAL, "out of memory");
            nmzp_buf_free(&rb);
            goto failed;
        }
        plat_lock(&g_mu);
        free(j->result_mp);
        j->result_mp = (unsigned char *)rb.data;
        j->result_n = rb.len;
        j->has_result = 1;
        finish(j, j->cancel ? J_CANCELLED : J_SUCCEEDED);
        plat_unlock(&g_mu);
        goto done;
    }
    o = *nmz_net_train_config(net);
    if (work_options(req, &o, &e)) goto failed;
    max_epochs = settings_int(j->project, j->owner, SET_MAX_EPOCHS);
    if (o.max_epochs > max_epochs) {
        api_fail(&e, NMZP_E_INVALID_ARGUMENT, "epochs %d is more than project %s allows (max_epochs %ld)", o.max_epochs,
                 j->project, max_epochs);
        goto failed;
    }
    {
        long long lv;
        if (nmzp_get_int(req, "limit", &lv) && lv > 0) limit = lv > 2000000000LL ? 2000000000L : (long)lv;
    }
    if (nmzp_get_bool(req, "header", &hb)) header = hb;
    { /* every dataset of the run, from the parsed tables (S36), within max_dataset_memory_mb */
        double bytes = 0, max = (double)g_srv.cfg.max_dataset_memory_mb * 1048576.0;
        const char *groups = nmzp_get_str(req, "normalize_groups");
        n_parts = j->n_sets ? j->n_sets : 1;
        if (!(parts = calloc((size_t)n_parts, sizeof *parts))) {
            api_fail(&e, NMZP_E_OUT_OF_MEMORY, "out of memory");
            goto failed;
        }
        for (k = 0; k < n_parts; k++) {
            if (work_data_ex(net, j->n_sets ? j->sets[k] : j->dataset, (int)limit, header, o.seq_len, req, 0, &parts[k], &e))
                goto failed;
            if (k == 0) snprintf(data_src, sizeof data_src, "%s", dcache_last_source());
            bytes += (double)parts[k]->n_samples * (parts[k]->n_inputs + parts[k]->n_outputs) * 4.0;
            if (bytes > max) {
                api_fail(&e, NMZP_E_INVALID_ARGUMENT, "the run's datasets take more than max_dataset_memory_mb (%d MiB) in "
                         "memory (at dataset %d of %d)", g_srv.cfg.max_dataset_memory_mb, k + 1, n_parts);
                goto failed;
            }
        }
        ds = parts[0];
        if (j->validation[0] && work_data_ex(net, j->validation, 0, header, o.seq_len, req, 0, &vds, &e)) goto failed;
        if (groups) {
            if (strcmp(groups, "feature") && strcmp(groups, "channel")) {
                api_fail(&e, NMZP_E_BAD_REQUEST, "normalize_groups is feature or channel");
                goto failed;
            }
            nmz_net_set_normalization_groups(net, !strcmp(groups, "feature") ? NMZ_NORM_GROUPS_FEATURE
                                                                             : NMZ_NORM_GROUPS_CHANNEL);
        }
        if (j->norm_from[0]) { /* fitted on a dataset you choose, before the run */
            nmz_dataset *nd = NULL;
            nmz_status ns;
            if (nmz_net_normalization(net, NULL, NULL, NULL, NULL) == NMZ_NORM_NONE) {
                api_fail(&e, NMZP_E_INVALID_ARGUMENT, "normalize_from: the model has no input normalization");
                goto failed;
            }
            if (work_data_ex(net, j->norm_from, 0, header, o.seq_len, req, 0, &nd, &e)) goto failed;
            ns = nmz_net_fit_normalization(net, nd);
            nmz_dataset_free(nd);
            if (ns != NMZ_OK) {
                api_lib_fail(&e, ns, "normalize_from");
                goto failed;
            }
        }
        {
            int b = 0;
            long long sd;
            if (nmzp_get_bool(req, "shuffle_files", &b)) po.shuffle_parts = b;
            if (nmzp_get_int(req, "shuffle_files_from", &sd)) { /* a curriculum: the listed order before epoch N (P70) */
                if (sd < 1 || sd > 1000000) {
                    api_fail(&e, NMZP_E_BAD_REQUEST, "shuffle_files_from is an epoch >= 1");
                    goto failed;
                }
                po.shuffle_parts = 1;
                po.shuffle_from = (int)sd;
            }
            if (nmzp_get_int(req, "seed", &sd) && sd >= 0) po.seed = (uint64_t)sd;
            else po.seed = 1;
        }
    }
    tm_data = nmzp_clock();
    {
        char cfg[600];
        nmz_train_describe(&o, cfg, sizeof cfg);
        plat_lock(&g_mu);
        snprintf(j->config, sizeof j->config, "%s", cfg);
        j->epochs = o.max_epochs;
        j->target_loss = o.target_loss;
        j->model_version = version; /* what a resume after a restart checks */
        plat_unlock(&g_mu);
        begin_compute(j, on_gpu, &gpu_t0);
    }
    o.on_epoch = on_epoch;
    o.on_batch = on_batch;
    o.user = j;
    if (n_parts == 1 && !po.shuffle_parts)
        s = nmz_net_train_val(net, ds, vds, &o, &res);
    else
        s = nmz_net_train_parts(net, (const nmz_dataset *const *)parts, n_parts, vds, &o, &po, &res);
    tm_train = nmzp_clock();
    if (s == NMZ_ERR_NOMEM && on_gpu) {
        plat_lock(&g_mu);
        requeue = g_running_gpu > 1 && !j->retry_alone && !j->cancel && !j->interrupt;
        plat_unlock(&g_mu);
        if (requeue) goto done; /* wait for the GPU to be free, then once more */
        api_fail(&e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
        goto failed;
    }
    if (s != NMZ_OK) {
        api_lib_fail(&e, s, "training");
        goto failed;
    }
    if (j->interrupt && !j->cancel) { /* the server stops: nothing is written, so it can resume after the restart */
        plat_lock(&g_mu);
        j->state = J_INTERRUPTED;
        j->pending_resume = 1;
        j->elapsed = nmzp_clock() - j->t0;
        snprintf(j->err_code, sizeof j->err_code, "shutting_down");
        snprintf(j->err_msg, sizeof j->err_msg,
                 "the server stopped while job %s ran: nothing was written; it runs again after the restart when that is "
                 "safe, or with jobs.retry",
                 j->id);
        push_state(j, "state");
        plat_unlock(&g_mu);
        goto done;
    }
    if (on_gpu) {
        nmz_device_info di;
        if (nmz_backend_info(&di) == NMZ_OK) j->gpu_peak_mb = di.mem_peak / 1048576.0;
    }
    /* where the result goes (PROTOCOL.md §14) */
    if (j->batches_done > 0) {
        int created = 0;
        if (!strcmp(j->save, "client") && !strcmp(storage, "server")) {
            char out[160];
            snprintf(out, sizeof out, "%s.%s", j->model, j->id);
            if (strlen(out) > 64) snprintf(out, sizeof out, "m.%s", j->id);
            if (store_put_model(j->project, out, &owner, "client", net, 1, NULL, &created, &e)) goto failed;
            snprintf(j->output_model, sizeof j->output_model, "%.64s", out); /* at most 64, above */
        } else {
            if (store_put_model(j->project, j->model, &owner, j->save, net, 2, j->id, &created, &e)) goto failed;
            snprintf(j->output_model, sizeof j->output_model, "%s", j->model);
        }
    }
    tm_save = nmzp_clock();
    timed = 1;
    plat_lock(&g_mu);
    j->res = res;
    j->has_result = 1;
    finish(j, j->cancel ? J_CANCELLED : J_SUCCEEDED);
    plat_unlock(&g_mu);
    goto done;
failed:
    plat_lock(&g_mu);
    if (j->cancel && WORKING(j) && (!e.code || e.code == NMZP_E_CANCELLED)) finish(j, J_CANCELLED);
    else fail_job(j, &e);
    plat_unlock(&g_mu);
done:
    if (requeue) {
        plat_lock(&g_mu);
        j->state = J_QUEUED;
        j->retry_alone = 1;
        j->started = 0;
        j->epoch = j->batch = 0;
        j->batches_done = 0;
        push_state(j, "state");
        log_line(LOG_INFO, "job", "id=%s message=%s", j->id,
                 log_quote("out of GPU memory beside other jobs: it runs again when the GPU is free"));
        plat_unlock(&g_mu);
    }
    if (on_gpu) {
        plat_lock(&g_mu);
        g_running_gpu--;
        {
            double secs = gpu_t0 > 0 ? nmzp_clock() - gpu_t0 : 0.0, *u = gpu_slot('u', j->owner), *p = gpu_slot('p', j->project);
            if (u) *u += secs;
            if (p) *p += secs;
            gpu_save();
        }
        plat_cond_broadcast(&g_work);
        plat_unlock(&g_mu);
    }
    work_device_done();
    for (k = 0; parts && k < n_parts; k++) nmz_dataset_free(parts[k]);
    free(parts);
    nmz_dataset_free(vds);
    nmz_net_free(net);
    nmzp_val_free(req);
    if (on_gpu) work_gpu_note(j->id, 1); /* what the GPU holds after the job: flat from job to job (S39) */
    if (timed) /* where a training job's time went (S40): the setup beside the training */
        log_line(LOG_INFO, "job",
                 "id=%s message=timing model_s=%.4f data_s=%.4f data=%s train_s=%.4f save_s=%.4f cleanup_s=%.4f", j->id,
                 tm_model - tm_start, tm_data - tm_model, data_src[0] ? data_src : "other", tm_train - tm_data,
                 tm_save - tm_train, nmzp_clock() - tm_save);
}

/* --------------------------------------------------------- scheduling */

static long *rr_tick(const char *who) { /* lock held */
    int i;
    for (i = 0; i < g_nrr; i++)
        if (!strcmp(g_rr[i].user, who)) return &g_rr[i].tick;
    {
        rr *n = realloc(g_rr, (size_t)(g_nrr + 1) * sizeof *n);
        if (!n) return NULL;
        g_rr = n;
    }
    snprintf(g_rr[g_nrr].user, sizeof g_rr[g_nrr].user, "%s", who);
    g_rr[g_nrr].tick = 0;
    return &g_rr[g_nrr++].tick;
}

/* a cache of limits for one scheduling pass: settings read once per user and per project */
typedef struct lim {
    char kind, name[65];
    long value;
} lim;

static long limit_of(lim **c, int *n, char kind, const char *name) {
    int i;
    setting_value v;
    for (i = 0; i < *n; i++)
        if ((*c)[i].kind == kind && !strcmp((*c)[i].name, name)) return (*c)[i].value;
    if (kind == 'u') settings_of_user(name, SET_MAX_CONCURRENT, &v);
    else settings_of_project(name, SET_MAX_CONCURRENT, &v);
    {
        lim *nc = realloc(*c, (size_t)(*n + 1) * sizeof *nc);
        if (!nc) return 1;
        *c = nc;
    }
    (*c)[*n].kind = kind;
    snprintf((*c)[*n].name, sizeof (*c)[*n].name, "%s", name);
    (*c)[*n].value = atol(v.value);
    return (*c)[(*n)++].value;
}

static int running_of(char kind, const char *name) { /* lock held */
    job *j;
    int n = 0;
    for (j = g_jobs; j; j = j->next)
        if (WORKING(j) && !strcmp(kind == 'u' ? j->owner : j->project, name)) n++;
    return n;
}

static int queue_room(const char *project, const char *owner, api_error *e);

/* a held job's reason, from the limit queue_room named (S46) */
static void held_text(job *j, const api_error *e) {
    /* the limit's text, cut to what fits in waiting[] around the fixed words (66 characters); bounded with
     * %.*s so that GCC's -Wformat-truncation can see it fits */
    enum { ROOM = (int)sizeof j->waiting - 67 };
    char m[ROOM + 1];
    char *cut;
    snprintf(m, sizeof m, "%.*s", ROOM, e->message);
    if ((cut = strstr(m, "; try again later")) != NULL) *cut = '\0';
    snprintf(j->waiting, sizeof j->waiting, "for room in the queue (%.*s); held jobs join it in the order they came", ROOM,
             m);
}

/* a batch's jobs held beyond the queue's limits join the queue, oldest first, while the limits leave
 * room (S46): after a job leaves the queue (it starts, is cancelled or fails), and before a new job
 * is placed, so a later job never passes a held one (lock held) */
static void promote(void) {
    job *j;
    long last = 0;
    int n = 0, nb = 0, k;
    const job *blocked[32]; /* an owner and project whose next held job did not fit: neither do its later ones */
    for (j = g_jobs; j; j = j->next) n += j->state == J_HELD;
    while (n-- > 0) {
        job *first = NULL;
        api_error e;
        int skip = 0;
        for (j = g_jobs; j; j = j->next) /* the oldest held job after the last one looked at */
            if (j->state == J_HELD && j->seq > last && (!first || j->seq < first->seq)) first = j;
        if (!first) break;
        last = first->seq;
        for (k = 0; k < nb && !skip; k++)
            skip = !strcmp(blocked[k]->owner, first->owner) && !strcmp(blocked[k]->project, first->project);
        if (skip) continue;
        memset(&e, 0, sizeof e);
        if (queue_room(first->project, first->owner, &e)) {
            held_text(first, &e); /* the reason as it is now */
            if (nb < 32) blocked[nb++] = first;
            continue;
        }
        first->state = J_QUEUED;
        first->waiting[0] = '\0';
        push_state(first, "state");
    }
}

/* the next job to run: round robin between users, each user's oldest first (lock held) */
static job *next_job(void) {
    job *j, *pick = NULL;
    long pick_tick = 0;
    lim *cache = NULL;
    int nc = 0;
    promote();
    for (j = g_jobs; j; j = j->next) { /* newest first: on a tie the later (older) one wins */
        long *t;
        if (j->state != J_QUEUED) continue;
        j->waiting[0] = '\0';
        {
            job *a = model_ahead(j);
            if (a) { /* FIFO per model; other models' jobs are scheduled around it (S44) */
                snprintf(j->waiting, sizeof j->waiting, "for %s (an earlier job on model %s)", a->id, j->model);
                continue;
            }
        }
        if (j->retry_alone && g_running_gpu > 0) {
            snprintf(j->waiting, sizeof j->waiting, "for the GPU to be free (it ran out of memory beside other jobs)");
            continue;
        }
        if (running_of('u', j->owner) >= limit_of(&cache, &nc, 'u', j->owner)) {
            snprintf(j->waiting, sizeof j->waiting, "for one of %s's running jobs (max_concurrent_jobs)", j->owner);
            continue;
        }
        if (running_of('p', j->project) >= limit_of(&cache, &nc, 'p', j->project)) {
            snprintf(j->waiting, sizeof j->waiting, "for one of project %s's running jobs (max_concurrent_jobs)", j->project);
            continue;
        }
        if (!strcmp(j->device_req, "cuda") && gpu_exhausted(j)) {
            snprintf(j->waiting, sizeof j->waiting, "for tomorrow (UTC): today's GPU minutes are used up (gpu_minutes_per_day)");
            continue;
        }
        t = rr_tick(j->owner);
        if (!pick || (t && *t <= pick_tick)) {
            pick = j;
            pick_tick = t ? *t : 0;
        }
    }
    free(cache);
    if (pick) {
        long *t = rr_tick(pick->owner);
        if (t) *t = ++g_rr_tick;
    }
    return pick;
}

static int hold(job *j, api_error *e);

static void worker(void *arg) {
    (void)arg;
    plat_lock(&g_mu);
    while (!g_stopping) {
        job *j = next_job();
        api_error he;
        if (!j) {
            plat_cond_wait(&g_work, &g_mu, 1000);
            continue;
        }
        memset(&he, 0, sizeof he);
        if (!j->claimed && hold(j, &he)) { /* its turn on the model, and the model is not to be had (S44) */
            fail_job(j, &he);
            continue;
        }
        j->state = J_PREPARING; /* the model and the data are read; run_job says when it computes (S41) */
        j->started = nmzp_now();
        j->t0 = nmzp_clock();
        j->setup_s = 0;
        j->waiting[0] = '\0';
        push_state(j, "state");
        promote(); /* its place in the queue goes to the oldest held job (S46) */
        plat_unlock(&g_mu);
        run_job(j);
        plat_lock(&g_mu);
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ start-up */

static void load_events(job *j) {
    char path[CFG_PATH], *text, *p;
    size_t n;
    if (job_file(j->id, ".events", path, sizeof path) || !(text = plat_read_file(path, 256u << 20, &n))) return;
    for (p = text; *p;) {
        char *nl = strchr(p, '\n'), type[8], hexbuf[16];
        long id;
        if (nl) *nl = '\0';
        if (sscanf(p, "%ld %7s %15s", &id, type, hexbuf) >= 2) {
            const char *h = strchr(strchr(p, ' ') + 1, ' ');
            size_t dn = 0; /* set with data (MSVC C4701 cannot see that) */
            unsigned char *data = h ? unhex(h + 1, &dn) : NULL;
            if (data && id == j->n_ev + 1) {
                if (j->n_ev == j->cap_ev) {
                    int nc2 = j->cap_ev ? j->cap_ev * 2 : 16;
                    jevent *ne = realloc(j->ev, (size_t)nc2 * sizeof *ne);
                    if (!ne) {
                        free(data);
                        break;
                    }
                    j->ev = ne;
                    j->cap_ev = nc2;
                }
                j->ev[j->n_ev].id = id;
                snprintf(j->ev[j->n_ev].type, sizeof j->ev[j->n_ev].type, "%s", type);
                j->ev[j->n_ev].data = data;
                j->ev[j->n_ev].n = dn;
                j->n_ev++;
            } else {
                free(data);
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    free(text);
}

static int state_of(const char *s) {
    int i;
    for (i = 0; s && i < N_STATES; i++)
        if (!strcmp(k_state[i], s)) return i;
    return J_FAILED;
}

static void load_job(const char *file, void *ud) {
    char path[CFG_PATH], *text;
    size_t n;
    nmzp_json *o;
    job *j;
    double d;
    const nmzp_json *r;
    (void)ud;
    if (strstr(file, ".batch.json") || plat_join(path, sizeof path, g_srv.cfg.jobs_dir, file)) return;
    if (!(text = plat_read_file(path, 64u << 20, &n))) return;
    o = nmzp_json_parse(text, n, 16, NULL, 0);
    free(text);
    if (!o || !nmzp_json_get_str(o, "id") || !(j = calloc(1, sizeof *j))) {
        nmzp_json_free(o);
        return;
    }
#define S(field, key) snprintf(j->field, sizeof j->field, "%s", nmzp_json_get_str(o, key) ? nmzp_json_get_str(o, key) : "")
    S(id, "id");
    S(type, "type");
    S(project, "project");
    S(batch_id, "batch");
    S(owner, "owner");
    S(model, "model");
    S(dataset, "dataset");
    S(validation, "validation");
    S(dataset_sha, "dataset_sha");
    S(validation_sha, "validation_sha");
    S(device_req, "device_requested");
    S(device, "device");
    S(save, "save");
    S(output_model, "output_model");
    S(config, "config");
    S(err_code, "error");
    S(err_msg, "message");
#undef S
#define N(field, key, type)                                                                                            \
    if (nmzp_json_get_num(o, key, &d)) j->field = (type)d
    N(seq, "seq", long);
    N(owner_perms, "owner_perms", unsigned);
    N(model_version, "model_version", long);
    N(attempt, "attempt", long);
    N(created, "created", long long);
    N(started, "started", long long);
    N(finished, "finished", long long);
    N(epoch, "epoch", int);
    N(epochs, "epochs", int);
    N(batches, "batches", int);
    N(batches_done, "batches_done", long);
    N(prog_done, "progress_done", long long);
    N(prog_total, "progress_total", long long);
    N(setup_s, "setup_s", double);
    N(elapsed, "elapsed_s", double);
    N(gpu_peak_mb, "gpu_memory_peak_mb", double);
#undef N
    {
        int b = 0;
        nmzp_json_get_bool(o, "owner_legacy", &b);
        j->owner_legacy = b;
        b = 0;
        nmzp_json_get_bool(o, "pending_resume", &b);
        j->pending_resume = b;
    }
    j->loss = nmzp_json_get_num(o, "loss", &d) ? d : NAN;
    j->acc = nmzp_json_get_num(o, "accuracy", &d) ? d : NAN;
    j->vloss = nmzp_json_get_num(o, "val_loss", &d) ? d : NAN;
    j->vacc = nmzp_json_get_num(o, "val_accuracy", &d) ? d : NAN;
    j->lr = nmzp_json_get_num(o, "learning_rate", &d) ? d : 0;
    if ((r = nmzp_json_get(o, "result")) && r->type == NMZP_JSON_OBJECT) {
        int b;
        j->has_result = 1;
        if (nmzp_json_get_num(r, "epochs", &d)) j->res.epochs = (int)d;
        j->res.loss = nmzp_json_get_num(r, "loss", &d) ? (float)d : NAN;
        j->res.accuracy = nmzp_json_get_num(r, "accuracy", &d) ? (float)d : NAN;
        j->res.val_loss = nmzp_json_get_num(r, "val_loss", &d) ? (float)d : NAN;
        j->res.val_accuracy = nmzp_json_get_num(r, "val_accuracy", &d) ? (float)d : NAN;
        if (nmzp_json_get_bool(r, "converged", &b)) j->res.converged = b;
        if (nmzp_json_get_bool(r, "stopped", &b)) j->res.stopped = b;
        if (nmzp_json_get_num(r, "best_epoch", &d)) j->res.best_epoch = (int)d;
        if (nmzp_json_get_bool(r, "early_stopped", &b)) j->res.early_stopped = b;
        if (nmzp_json_get_num(r, "target_loss", &d)) j->target_loss = d;
    }
    j->state = state_of(nmzp_json_get_str(o, "state"));
    j->body = unhex(nmzp_json_get_str(o, "request_mp"), &j->body_n);
    if (nmzp_json_get_str(o, "result_mp")) j->result_mp = unhex(nmzp_json_get_str(o, "result_mp"), &j->result_n);
    if (!j->type[0]) snprintf(j->type, sizeof j->type, "train"); /* job files from before types */
    nmzp_json_free(o);
    if (j->body) fill_from_body(j);
    if (!j->project[0]) snprintf(j->project, sizeof j->project, "%s", DEFAULT_PROJECT);
    if (!j->body || !accounts_project_exists(j->project)) {
        log_line(LOG_WARN, "job", "id=%s message=%s", j->id, log_quote("a job file without its request or project: skipped"));
        free_job(j);
        return;
    }
    load_events(j);
    if (j->seq > g_seq) g_seq = j->seq;
    j->next = g_jobs; /* sorted afterwards */
    g_jobs = j;
}

static void load_batch(const char *file, void *ud) {
    char path[CFG_PATH], *text;
    size_t n;
    nmzp_json *o;
    batch *b;
    double d;
    (void)ud;
    if (plat_join(path, sizeof path, g_srv.cfg.jobs_dir, file) || !(text = plat_read_file(path, 1u << 20, &n))) return;
    o = nmzp_json_parse(text, n, 8, NULL, 0);
    free(text);
    if (!o || !nmzp_json_get_str(o, "id") || !(b = calloc(1, sizeof *b))) {
        nmzp_json_free(o);
        return;
    }
    snprintf(b->id, sizeof b->id, "%s", nmzp_json_get_str(o, "id"));
    snprintf(b->project, sizeof b->project, "%s", nmzp_json_get_str(o, "project") ? nmzp_json_get_str(o, "project") : DEFAULT_PROJECT);
    snprintf(b->owner, sizeof b->owner, "%s", nmzp_json_get_str(o, "owner") ? nmzp_json_get_str(o, "owner") : "");
    snprintf(b->label, sizeof b->label, "%s", nmzp_json_get_str(o, "label") ? nmzp_json_get_str(o, "label") : "");
    if (nmzp_json_get_num(o, "seq", &d)) b->seq = (long)d;
    if (nmzp_json_get_num(o, "created", &d)) b->created = (long long)d;
    nmzp_json_free(o);
    if (b->seq > g_bseq) g_bseq = b->seq;
    b->next = g_batches;
    g_batches = b;
}

static int cmp_job_seq(const void *a, const void *b) {
    long x = (*(job *const *)a)->seq, y = (*(job *const *)b)->seq;
    return x < y ? 1 : x > y ? -1 : 0; /* newest first */
}

static int cmp_batch_seq(const void *a, const void *b) {
    long x = (*(batch *const *)a)->seq, y = (*(batch *const *)b)->seq;
    return x < y ? 1 : x > y ? -1 : 0;
}

static void sort_lists(void) {
    job *j, **v;
    batch *b, **bv;
    size_t n = 0, i;
    for (j = g_jobs; j; j = j->next) n++;
    if (n && (v = malloc(n * sizeof *v)) != NULL) {
        for (i = 0, j = g_jobs; j; j = j->next) v[i++] = j;
        qsort(v, n, sizeof *v, cmp_job_seq);
        for (i = 0; i + 1 < n; i++) v[i]->next = v[i + 1];
        v[n - 1]->next = NULL;
        g_jobs = v[0];
        free(v);
    }
    n = 0;
    for (b = g_batches; b; b = b->next) n++;
    if (n && (bv = malloc(n * sizeof *bv)) != NULL) {
        for (i = 0, b = g_batches; b; b = b->next) bv[i++] = b;
        qsort(bv, n, sizeof *bv, cmp_batch_seq);
        for (i = 0; i + 1 < n; i++) bv[i]->next = bv[i + 1];
        bv[n - 1]->next = NULL;
        g_batches = bv[0];
        free(bv);
    }
}

/* a job waiting or running again holds its model and datasets (lock held): 0 = ok */
static int hold(job *j, api_error *e) {
    char storage[8], path[CFG_PATH];
    long version;
    if (store_model_file(j->project, j->model, path, sizeof path, &version, storage, e)) return -1;
    if (writes_model(j, storage) && !j->claimed) { /* only training writes the model */
        if (!store_model_claim(j->project, j->model, j->id, e)) j->claimed = 1;
        else if (model_ahead(j)) memset(e, 0, sizeof *e); /* an earlier job holds it: it comes to j in turn (S44) */
        else return -1;
    }
    if (!j->uses_sets) {
        int k;
        if (j->n_sets)
            for (k = 0; k < j->n_sets; k++) store_dataset_use(j->project, j->sets[k], 1, 0);
        else
            store_dataset_use(j->project, j->dataset, 1, 0);
        if (j->validation[0]) store_dataset_use(j->project, j->validation, 1, 0);
        if (j->norm_from[0]) store_dataset_use(j->project, j->norm_from, 1, 0);
        j->uses_sets = 1;
    }
    return 0;
}

/* after a restart: is running j again the same run? (its model and data unchanged) */
static const char *resume_unsafe(const job *j) {
    long version;
    char sha[65];
    if (!g_srv.cfg.resume_interrupted) return "[jobs] resume_interrupted is off";
    if (j->cancel) return "it was being cancelled";
    if (store_model_version(j->project, j->model, &version)) return "its model is gone";
    if (j->model_version && version != j->model_version) return "its model changed since it started";
    if ((j->n_sets ? sets_sha(j->project, j->sets, j->n_sets, sha) : store_dataset_sha(j->project, j->dataset, sha)) ||
        (j->dataset_sha[0] && strcmp(sha, j->dataset_sha)))
        return j->n_sets > 1 ? "one of its datasets changed or is gone" : "its dataset changed or is gone";
    if (j->validation[0] && (store_dataset_sha(j->project, j->validation, sha) || (j->validation_sha[0] && strcmp(sha, j->validation_sha))))
        return "its validation dataset changed or is gone";
    return NULL;
}

static void restore(void) { /* lock held: the state of each job after a restart */
    job *j;
    int queued = 0, held = 0, promoted = 0, resumed = 0, interrupted = 0;
    for (j = g_jobs; j; j = j->next) {
        api_error e;
        memset(&e, 0, sizeof e);
        if (WORKING(j) || (j->state == J_INTERRUPTED && j->pending_resume)) { /* a crash, or a stop */
            const char *why = resume_unsafe(j);
            j->pending_resume = 0;
            if (!why && !hold(j, &e)) {
                j->state = J_QUEUED;
                j->attempt++;
                j->started = 0;
                j->epoch = j->batch = 0;
                j->batches_done = 0;
                j->err_code[0] = j->err_msg[0] = '\0';
                push_state(j, "state");
                resumed++;
            } else {
                release(j);
                j->state = J_INTERRUPTED;
                if (!j->finished) j->finished = nmzp_now();
                snprintf(j->err_code, sizeof j->err_code, "shutting_down");
                snprintf(j->err_msg, sizeof j->err_msg, "job %s was running when the server stopped, and %.500s: jobs.retry runs it again",
                         j->id, why ? why : e.message);
                push_state(j, "state");
                interrupted++;
            }
        } else if (WAITING(j)) { /* queued, or held for room in the queue (S46): each stays as it was */
            if (hold(j, &e)) fail_job(j, &e);
            else if (j->state == J_HELD) held++;
            else queued++;
        }
    }
    if (held) { /* room the restart left (a raised queue_size, jobs that will not run again) goes to the held jobs
                 * now, oldest first, before any worker or request looks (S50) */
        promote();
        for (j = g_jobs; j; j = j->next) promoted += j->state == J_HELD;
        promoted = held - promoted;
    }
    if (queued || held || resumed || interrupted)
        log_line(LOG_INFO, "jobs", "queued=%d held=%d promoted=%d resumed=%d interrupted=%d message=%s", queued, held,
                 promoted, resumed, interrupted, log_quote("the queue after the restart"));
}

int jobs_start(char *err, size_t errn) {
    int i;
    char path[CFG_PATH];
    plat_cond_init(&g_work);
    plat_cond_init(&g_events);
    if (plat_mkdirs(g_srv.cfg.jobs_dir)) {
        snprintf(err, errn, "cannot create the jobs directory %s", g_srv.cfg.jobs_dir);
        return -1;
    }
    plat_lock(&g_mu);
    plat_list_dir(g_srv.cfg.jobs_dir, ".batch.json", load_batch, NULL);
    plat_list_dir(g_srv.cfg.jobs_dir, ".json", load_job, NULL);
    sort_lists();
    if (!plat_join(path, sizeof path, g_srv.cfg.jobs_dir, "gpu_usage.json")) {
        size_t n;
        char *text = plat_read_file(path, 4u << 20, &n);
        nmzp_json *o = text ? nmzp_json_parse(text, n, 8, NULL, 0) : NULL;
        const nmzp_json *a;
        double d;
        free(text);
        if (o && nmzp_json_get_num(o, "day", &d) && (long long)d == utc_day(nmzp_now()) && (a = nmzp_json_get(o, "usage")) &&
            a->type == NMZP_JSON_ARRAY) {
            size_t k;
            g_gpu_day = (long long)d;
            for (k = 0; k < a->n; k++) {
                const char *kind = nmzp_json_get_str(a->items[k], "kind"), *name = nmzp_json_get_str(a->items[k], "name");
                double *slot;
                if (kind && name && nmzp_json_get_num(a->items[k], "seconds", &d) && (slot = gpu_slot(kind[0], name))) *slot = d;
            }
        }
        nmzp_json_free(o);
    }
    restore();
    plat_unlock(&g_mu);
    g_nworkers = g_srv.cfg.max_concurrent;
    g_workers = calloc((size_t)g_nworkers, sizeof *g_workers);
    if (!g_workers) {
        snprintf(err, errn, "out of memory");
        return -1;
    }
    for (i = 0; i < g_nworkers; i++)
        if (plat_thread_start(&g_workers[i], worker, NULL)) {
            snprintf(err, errn, "cannot start the job workers");
            return -1;
        }
    return 0;
}

void jobs_stop(void) {
    int i;
    job *j;
    plat_lock(&g_mu);
    g_stopping = 1;
    for (j = g_jobs; j; j = j->next)
        if (WORKING(j)) j->interrupt = 1; /* after its batch, nothing written: it resumes after the restart */
    plat_cond_broadcast(&g_work);
    plat_cond_broadcast(&g_events);
    plat_unlock(&g_mu);
    for (i = 0; i < g_nworkers; i++) plat_thread_join(&g_workers[i]);
    free(g_workers);
    g_workers = NULL;
    plat_lock(&g_mu);
    for (i = 0; i < 100; i++) { /* subscriptions see the end and leave (10 s at most) before the jobs go */
        int watched = 0;
        for (j = g_jobs; j; j = j->next) watched += j->watchers;
        if (!watched) break;
        plat_cond_broadcast(&g_events);
        plat_cond_wait(&g_events, &g_mu, 100);
    }
    while (g_jobs) { /* queued jobs stay queued on disk */
        j = g_jobs;
        g_jobs = j->next;
        release(j);
        free_job(j);
    }
    while (g_batches) {
        batch *b = g_batches;
        g_batches = b->next;
        free(b);
    }
    free(g_rr);
    g_rr = NULL;
    g_nrr = 0;
    free(g_gpu);
    g_gpu = NULL;
    g_ngpu = 0;
    g_stopping = 0;
    plat_unlock(&g_mu);
}

int jobs_running_on_gpu(void) {
    int n;
    plat_lock(&g_mu);
    n = g_running_gpu;
    plat_unlock(&g_mu);
    return n;
}

int jobs_active_in(const char *project) {
    job *j;
    int n = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next)
        n += !strcmp(j->project, project) && (WAITING(j) || WORKING(j));
    plat_unlock(&g_mu);
    return n;
}

void jobs_forget_project(const char *project) {
    job **pp;
    batch **pb;
    plat_lock(&g_mu);
    for (pp = &g_jobs; *pp;) {
        job *j = *pp;
        if (strcmp(j->project, project) || j->watchers || WAITING(j) || WORKING(j)) {
            pp = &j->next;
            continue;
        }
        remove_job_files(j->id);
        *pp = j->next;
        free_job(j);
    }
    for (pb = &g_batches; *pb;) {
        batch *b = *pb;
        char p[CFG_PATH];
        if (strcmp(b->project, project)) {
            pb = &b->next;
            continue;
        }
        if (!job_file(b->id, ".batch.json", p, sizeof p)) plat_remove(p);
        *pb = b->next;
        free(b);
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ the API */

/* the queue's limits for one more job of u in project (lock held): 0 = room */
static int queue_room(const char *project, const char *owner, api_error *e) {
    job *it;
    int all = 0, mine = 0, here = 0;
    setting_value pv, uv;
    for (it = g_jobs; it; it = it->next) {
        if (it->state != J_QUEUED) continue;
        all++;
        mine += !strcmp(it->owner, owner);
        here += !strcmp(it->project, project);
    }
    settings_of_project(project, SET_MAX_QUEUED, &pv);
    settings_of_user(owner, SET_MAX_QUEUED, &uv);
    if (all >= g_srv.cfg.queue_size)
        return api_fail(e, NMZP_E_QUEUE_FULL, "%d jobs are waiting already (the server's queue_size); try again later", all);
    if (here >= atol(pv.value))
        return api_fail(e, NMZP_E_QUEUE_FULL, "project %s has %d jobs waiting (max_queued_jobs %s, from %s); try again later",
                        project, here, pv.value, pv.source);
    if (mine >= atol(uv.value))
        return api_fail(e, NMZP_E_QUEUE_FULL, "%s has %d jobs waiting (max_queued_jobs %s, from %s); try again later", owner, mine,
                        uv.value, uv.source);
    return 0;
}

/* where a new or retried job goes (lock held, S46): the queue when its limits leave room; past them a
 * batch's job is held (its reason in j->waiting) while fewer than max_held are, and joins the queue
 * in order as room frees; any other job gets queue_full, as before. Held jobs that fit now are queued
 * first, so the job never passes one. 0 = *state is J_QUEUED or J_HELD */
static int place(job *j, int *state, api_error *e) {
    job *it;
    int held = 0;
    promote();
    if (!queue_room(j->project, j->owner, e)) {
        *state = J_QUEUED;
        return 0;
    }
    for (it = g_jobs; it; it = it->next) held += it->state == J_HELD;
    if (!j->batch_id[0] || g_srv.cfg.max_held <= 0) return -1; /* e: queue_full, from queue_room */
    if (held >= g_srv.cfg.max_held)
        return api_fail(e, NMZP_E_QUEUE_FULL, "the queue is full and %d jobs of batches are held for it already (the "
                        "server's max_held); try again later", held);
    held_text(j, e);
    memset(e, 0, sizeof *e);
    *state = J_HELD;
    return 0;
}

int jobs_submit(const char *project, const nmzp_val *req, const user *u, nmzp_mw *w, api_error *e) {
    return jobs_submit_type(project, "train", req, u, w, e);
}

int jobs_submit_type(const char *project, const char *type, const nmzp_val *req, const user *u, nmzp_mw *w,
                     api_error *e) {
    const char *model = nmzp_get_str(req, "model");
    const char *dataset, *validation = nmzp_get_str(req, "validation"), *norm_from = nmzp_get_str(req, "normalize_from");
    char (*sets)[65] = NULL;
    int n_sets = 0, k, train = !strcmp(type, "train");
    const char *device = nmzp_get_str(req, "device"), *save = nmzp_get_str(req, "save"), *bid = nmzp_get_str(req, "batch");
    char path[CFG_PATH], format[16], labels[CFG_PATH], storage[8];
    long version;
    nmz_train_opts probe = nmz_train_defaults();
    nmzp_buf body;
    nmzp_mw bw;
    job *j;
    long max_epochs;
    if (!model) return api_fail(e, NMZP_E_BAD_REQUEST, "\"model\" and \"dataset\" are required");
    if (request_sets(req, &sets, &n_sets, e)) return -1;
    if (!train && n_sets > 1) {
        free(sets);
        return api_fail(e, NMZP_E_BAD_REQUEST, "jobs.%s takes one dataset", type);
    }
    dataset = sets[0];
    if (!nmzp_name_valid(model) || (validation && !nmzp_name_valid(validation)) || (norm_from && !nmzp_name_valid(norm_from))) {
        free(sets);
        return api_fail(e, NMZP_E_INVALID_NAME, "a model or dataset name is not valid");
    }
    if (!device) device = g_srv.cfg.backend;
    if (strcmp(device, "auto") && strcmp(device, "cpu") && strcmp(device, "cuda"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "device must be auto, cpu or cuda");
    { /* checked now, applied by the worker (S48) */
        const nmzp_val *gd = nmzp_get(req, "gpu_driver");
        nmz_gpu_driver d;
        if (gd && !nmzp_is_nil(gd) && (!nmzp_get_str(req, "gpu_driver") || nmz_gpu_driver_parse(nmzp_get_str(req, "gpu_driver"), &d) != NMZ_OK))
            return api_fail(e, NMZP_E_BAD_REQUEST, "gpu_driver is native or cudnn");
    }
    if (!strcmp(device, "cuda") && !g_srv.cuda_usable)
        return api_fail(e, NMZP_E_UNAVAILABLE, "the cuda device is not available on this server: %s", g_srv.cuda_reason);
    if (!save) save = g_srv.cfg.default_save;
    if (strcmp(save, "server") && strcmp(save, "client")) return api_fail(e, NMZP_E_BAD_REQUEST, "save must be server or client");
    if (!strcmp(save, "server") ? !g_srv.cfg.allow_server : !g_srv.cfg.allow_client)
        return api_fail(e, NMZP_E_SAVE_NOT_ALLOWED, "this server does not allow save=%s", save);
    {
        long keep;
        if (work_keep_alive(req, project, u->name, &keep, e)) {
            free(sets);
            return -1;
        }
    }
    if (store_model_file(project, model, path, sizeof path, &version, storage, e)) {
        free(sets);
        return -1;
    }
    for (k = 0; k < n_sets; k++)
        if (store_dataset_files(project, sets[k], path, sizeof path, format, sizeof format, labels, sizeof labels, e)) {
            free(sets);
            return -1;
        }
    if ((validation &&
         store_dataset_files(project, validation, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) ||
        (norm_from && store_dataset_files(project, norm_from, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) ||
        (train && work_options(req, &probe, e))) { /* the options are checked now, applied by the worker */
        free(sets);
        return -1;
    }
    max_epochs = settings_int(project, u->name, SET_MAX_EPOCHS);
    if (nmzp_get(nmzp_get(req, "options"), "epochs") && probe.max_epochs > max_epochs)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "epochs %d is more than project %s allows (max_epochs %ld)", probe.max_epochs,
                        project, max_epochs);
    if (!strcmp(device, "cuda")) {
        long gm = settings_int(project, u->name, SET_GPU_MINUTES);
        if (gm > 0) {
            job probe_job;
            int over;
            memset(&probe_job, 0, sizeof probe_job);
            snprintf(probe_job.owner, sizeof probe_job.owner, "%s", u->name);
            snprintf(probe_job.project, sizeof probe_job.project, "%s", project);
            plat_lock(&g_mu);
            over = gpu_exhausted(&probe_job);
            plat_unlock(&g_mu);
            if (over)
                return api_fail(e, NMZP_E_BUDGET_EXCEEDED,
                                "today's GPU minutes (gpu_minutes_per_day %ld) are used up for %s or project %s: use device "
                                "auto (the CPU) or wait for tomorrow (UTC)",
                                gm, u->name, project);
        }
    }
    if (!(j = calloc(1, sizeof *j))) {
        free(sets);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    snprintf(j->type, sizeof j->type, "%s", type);
    j->sets = sets;
    j->n_sets = n_sets;
    snprintf(j->norm_from, sizeof j->norm_from, "%s", norm_from ? norm_from : "");
    /* the worker decodes the request again: keep it, encoded */
    nmzp_buf_init(&body);
    nmzp_mw_init(&bw, &body);
    nmzp_mw_val(&bw, req);
    if (nmzp_mw_done(&bw)) {
        nmzp_buf_free(&body);
        free(j->sets);
        free(j);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    j->body = (unsigned char *)body.data;
    j->body_n = body.len;
    snprintf(j->project, sizeof j->project, "%s", project);
    snprintf(j->owner, sizeof j->owner, "%s", u->name);
    j->owner_perms = u->perms;
    j->owner_legacy = u->legacy;
    snprintf(j->model, sizeof j->model, "%s", model);
    snprintf(j->dataset, sizeof j->dataset, "%s", dataset);
    snprintf(j->validation, sizeof j->validation, "%s", validation ? validation : "");
    snprintf(j->device_req, sizeof j->device_req, "%s", device);
    snprintf(j->save, sizeof j->save, "%s", save);
    sets_sha(project, j->sets, j->n_sets, j->dataset_sha); /* a multi-file run: the hash of their hashes */
    if (validation) store_dataset_sha(project, validation, j->validation_sha);
    j->model_version = version;
    j->created = nmzp_now();
    j->attempt = 1;
    j->vloss = j->vacc = j->acc = NAN;
    plat_lock(&g_mu);
    if (bid) {
        batch *b = find_batch(bid);
        if (!b || strcmp(b->project, project)) {
            plat_unlock(&g_mu);
            free_job(j);
            return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s in project %s", bid, project);
        }
        snprintf(j->batch_id, sizeof j->batch_id, "%s", bid);
    }
    {
        int state;
        if (place(j, &state, e)) { /* the queue, or held for it (a batch's job past its limits, S46) */
            plat_unlock(&g_mu);
            free_job(j);
            return -1;
        }
        j->state = state;
    }
    j->seq = ++g_seq;
    snprintf(j->id, sizeof j->id, "j%ld", j->seq);
    if (hold(j, e)) { /* a job that will write the model claims it (one writer at a time) */
        snprintf(e->job, sizeof e->job, "%s", j->id);
        plat_unlock(&g_mu);
        free_job(j);
        return -1;
    }
    j->next = g_jobs;
    g_jobs = j;
    push_state(j, "state");
    job_object(j, w);
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
    return 0;
}

int jobs_json(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int ok;
    plat_lock(&g_mu);
    j = find(id);
    ok = j && visible(j, u);
    if (ok) job_object(j, w);
    plat_unlock(&g_mu);
    if (!ok) snprintf(e->job, sizeof e->job, "%.23s", id);
    return ok ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no job %s (it may have been forgotten after keep_finished_hours)", id);
}

/* a page of jobs, newest first: in project (NULL = every project u sees), with state, batch, owner */
int jobs_list_json(const char *project, const char *state, const char *batch_id, const char *owner, const char *cursor,
                   long limit, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    long shown = 0, total = 0, after = 0;
    char last[24] = "";
    int more = 0;
    if (state && *state && state_of(state) == J_FAILED && strcmp(state, "failed"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "state is queued, running, succeeded, failed, cancelled or interrupted");
    if (cursor && (cursor[0] != 'j' || (after = atol(cursor + 1)) <= 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is an answer's \"next\"");
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next) { /* newest first */
        if (project ? strcmp(j->project, project) != 0 : !visible(j, u)) continue;
        if (state && *state && strcmp(state, k_state[j->state])) continue;
        if (batch_id && strcmp(batch_id, j->batch_id)) continue;
        if (owner && strcmp(owner, j->owner)) continue;
        total++;
        if (after && j->seq >= after) continue;
        if (shown == limit) {
            more = 1;
            continue;
        }
        job_object(j, w);
        snprintf(last, sizeof last, "%s", j->id);
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", more ? last : NULL); /* the last item's id: the next page is what is older */
    nmzp_mw_kint(w, "total", total);
    plat_unlock(&g_mu);
    nmzp_mw_end_map(w);
    return 0;
}

int jobs_cancel(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int r = 0;
    snprintf(e->job, sizeof e->job, "%.23s", id);
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    else if (!may_manage(j, u)) r = api_fail(e, NMZP_E_FORBIDDEN, "the job %s belongs to %s", id, j->owner);
    else if (!WAITING(j) && !WORKING(j))
        r = api_fail(e, NMZP_E_CONFLICT, "the job %s has already %s", id, j->state == J_INTERRUPTED ? "been interrupted" : k_state[j->state]);
    else {
        j->cancel = 1;
        if (WAITING(j)) finish(j, J_CANCELLED); /* queued or held: it ends now, never having run (S46) */
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote("cancel requested"), log_quote(u->name));
        job_object(j, w);
        promote();                    /* a place in the queue may be free: the oldest held job takes it (S46) */
        plat_cond_broadcast(&g_work); /* (the workers may all be busy: promote here, not only when one is idle) */
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

int jobs_retry(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int r = 0, placed = J_QUEUED;
    snprintf(e->job, sizeof e->job, "%.23s", id);
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    else if (!may_manage(j, u)) r = api_fail(e, NMZP_E_FORBIDDEN, "the job %s belongs to %s", id, j->owner);
    else if (WAITING(j) || WORKING(j) || j->state == J_SUCCEEDED)
        r = api_fail(e, NMZP_E_CONFLICT, "the job %s is %s: only a failed, cancelled or interrupted job is retried", id, k_state[j->state]);
    else if (!(r = place(j, &placed, e)) && !(r = hold(j, e))) { /* queued, or held when its batch is past the limits */
        long version;
        j->state = placed;
        j->attempt++;
        j->cancel = j->interrupt = 0;
        j->started = j->finished = 0;
        j->epoch = j->batch = 0;
        j->batches_done = 0;
        j->prog_done = j->prog_total = 0;
        j->setup_s = 0;
        j->has_result = 0;
        j->retry_alone = 0;
        j->output_model[0] = j->err_code[0] = j->err_msg[0] = j->device[0] = '\0';
        j->vloss = j->vacc = j->acc = NAN;
        if (!store_model_version(j->project, j->model, &version)) j->model_version = version;
        store_dataset_sha(j->project, j->dataset, j->dataset_sha);
        if (j->validation[0]) store_dataset_sha(j->project, j->validation, j->validation_sha);
        free_events(j); /* a new run: its events start again (a subscriber asks from "after": 0) */
        {
            char p[CFG_PATH];
            if (!job_file(j->id, ".events", p, sizeof p)) plat_remove(p);
        }
        push_state(j, "state");
        log_line(LOG_INFO, "job", "id=%s attempt=%ld message=%s user=%s", id, j->attempt, log_quote("retried"), log_quote(u->name));
        job_object(j, w);
        plat_cond_broadcast(&g_work);
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

int jobs_model_file(const char *id, const user *u, char *project, size_t pn, char *name, size_t nn, char *path, size_t n,
                    long *version, api_error *e) {
    job *j;
    char out[80] = "", proj[65] = "";
    int ok;
    plat_lock(&g_mu);
    j = find(id);
    ok = j && visible(j, u);
    if (ok) {
        snprintf(out, sizeof out, "%s", j->output_model);
        snprintf(proj, sizeof proj, "%s", j->project);
    }
    plat_unlock(&g_mu);
    snprintf(e->job, sizeof e->job, "%.23s", id);
    if (!ok) return api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    if (!out[0]) return api_fail(e, NMZP_E_NOT_FOUND, "the job %s has no trained model", id);
    snprintf(project, pn, "%s", proj);
    snprintf(name, nn, "%s", out);
    if (store_model_file(proj, out, path, n, version, NULL, e)) return -1;
    e->job[0] = '\0';
    return 0;
}

/* a predict job's rows (.out.csv), for jobs.output */
int jobs_output_file(const char *id, const user *u, char *path, size_t n, api_error *e) {
    job *j;
    int ok, has = 0;
    char type[12] = "";
    plat_lock(&g_mu);
    j = find(id);
    ok = j && visible(j, u);
    if (ok) {
        snprintf(type, sizeof type, "%s", j->type);
        has = j->state == J_SUCCEEDED && j->result_mp != NULL;
    }
    plat_unlock(&g_mu);
    snprintf(e->job, sizeof e->job, "%.23s", id);
    if (!ok) return api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    if (strcmp(type, "predict")) return api_fail(e, NMZP_E_NOT_FOUND, "the job %s is a %s job: only predict jobs have rows", id, type);
    if (!has) return api_fail(e, NMZP_E_CONFLICT, "the job %s has not finished (or failed): no rows yet", id);
    if (job_file(id, ".out.csv", path, n) || !plat_exists(path)) return api_fail(e, NMZP_E_NOT_FOUND, "the rows of job %s are gone", id);
    e->job[0] = '\0';
    return 0;
}

void jobs_sweep(long long now) {
    job **pp = &g_jobs;
    plat_lock(&g_mu);
    promote(); /* once a minute too: a setting raised meanwhile (max_queued_jobs) lets held jobs in (S46) */
    while (*pp) {
        job *j = *pp;
        if (j->finished && !j->watchers && !WAITING(j) && !WORKING(j) &&
            now > j->finished + (long long)g_srv.cfg.keep_finished_hours * 3600) {
            *pp = j->next;
            remove_job_files(j->id);
            free_job(j);
            continue;
        }
        pp = &j->next;
    }
    { /* a batch goes when its last job went */
        batch **pb = &g_batches;
        while (*pb) {
            batch *b = *pb;
            job *k;
            int any = 0;
            for (k = g_jobs; k && !any; k = k->next) any = !strcmp(k->batch_id, b->id);
            if (!any && now > b->created + (long long)g_srv.cfg.keep_finished_hours * 3600) {
                char p[CFG_PATH];
                if (!job_file(b->id, ".batch.json", p, sizeof p)) plat_remove(p);
                *pb = b->next;
                free(b);
                continue;
            }
            pb = &b->next;
        }
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ batches */

static void batch_object(const batch *b, nmzp_mw *w) { /* lock held */
    job *j;
    long counts[N_STATES] = {0}, njobs = 0, done = 0, total = 0, unknown = 0;
    int i;
    const char *state;
    for (j = g_jobs; j; j = j->next) {
        long t;
        if (strcmp(j->batch_id, b->id)) continue;
        njobs++;
        counts[j->state]++;
        done += j->batches_done;
        t = steps_total(j);
        if (j->state == J_SUCCEEDED && t < j->batches_done) t = j->batches_done;
        if (!t && !(j->type[0] && strcmp(j->type, "train"))) unknown++; /* predict, importance: no mini-batches */
        total += t;
    }
    if (counts[J_RUNNING] || counts[J_PREPARING]) state = "running";
    else if (counts[J_QUEUED] || counts[J_HELD]) state = counts[J_SUCCEEDED] + counts[J_FAILED] + counts[J_CANCELLED] + counts[J_INTERRUPTED] ? "running" : "queued";
    else if (!njobs) state = "empty";
    else if (counts[J_INTERRUPTED]) state = "interrupted";
    else if (counts[J_FAILED]) state = "failed";
    else if (counts[J_CANCELLED]) state = "cancelled";
    else state = "succeeded";
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "id", b->id);
    nmzp_mw_kstr(w, "project", b->project);
    nmzp_mw_kstr(w, "owner", b->owner);
    nmzp_mw_kstr(w, "label", b->label[0] ? b->label : NULL);
    nmzp_mw_kint(w, "created", b->created);
    nmzp_mw_kstr(w, "state", state);
    nmzp_mw_kint(w, "jobs", njobs);
    nmzp_mw_kint(w, "jobs_finished", counts[J_SUCCEEDED] + counts[J_FAILED] + counts[J_CANCELLED] + counts[J_INTERRUPTED]);
    nmzp_mw_key(w, "counts");
    nmzp_mw_map(w);
    for (i = 0; i < N_STATES; i++) nmzp_mw_kint(w, k_state[i], counts[i]);
    nmzp_mw_end_map(w);
    nmzp_mw_kint(w, "done", done);
    nmzp_mw_kint(w, "total", total);
    nmzp_mw_kint(w, "total_unknown", unknown); /* jobs that have not started: their batches are not known yet */
    nmzp_mw_kstr(w, "unit", "batches");
    nmzp_mw_end_map(w);
}

int jobs_batch_create(const char *project, const char *label, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    if (label && strlen(label) > 128) return api_fail(e, NMZP_E_BAD_REQUEST, "a label of at most 128 bytes");
    if (!(b = calloc(1, sizeof *b))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    plat_lock(&g_mu);
    b->seq = ++g_bseq;
    snprintf(b->id, sizeof b->id, "b%ld", b->seq);
    snprintf(b->project, sizeof b->project, "%s", project);
    snprintf(b->owner, sizeof b->owner, "%s", u->name);
    snprintf(b->label, sizeof b->label, "%s", label ? label : "");
    b->created = nmzp_now();
    b->next = g_batches;
    g_batches = b;
    write_batch(b);
    batch_object(b, w);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s project=%s user=%s", b->id, project, log_quote(u->name));
    return 0;
}

int jobs_batch_json(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    int ok;
    plat_lock(&g_mu);
    b = find_batch(id);
    ok = b && accounts_role(b->project, u) >= ROLE_READER;
    if (ok) batch_object(b, w);
    plat_unlock(&g_mu);
    return ok ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
}

int jobs_batches_json(const char *project, const char *cursor, long limit, nmzp_mw *w, api_error *e) {
    batch *b;
    long shown = 0, after = 0;
    const char *last = NULL;
    int more = 0;
    if (cursor && (cursor[0] != 'b' || (after = atol(cursor + 1)) <= 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is an answer's \"next\"");
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    plat_lock(&g_mu);
    for (b = g_batches; b; b = b->next) {
        if (strcmp(b->project, project) || (after && b->seq >= after)) continue;
        if (shown == limit) {
            more = 1;
            break;
        }
        batch_object(b, w);
        last = b->id;
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", more ? last : NULL);
    plat_unlock(&g_mu);
    nmzp_mw_end_map(w);
    return 0;
}

int jobs_batch_cancel(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    job *j;
    int n = 0;
    plat_lock(&g_mu);
    b = find_batch(id);
    if (!b || accounts_role(b->project, u) < ROLE_READER) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
    }
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->batch_id, id) || (!WAITING(j) && !WORKING(j)) || !may_manage(j, u)) continue;
        j->cancel = 1;
        if (WAITING(j)) finish(j, J_CANCELLED); /* held ones too, in this one step: none joins the queue meanwhile */
        n++;
    }
    batch_object(b, w);
    promote(); /* the places it had in the queue go to other held jobs (S46), even while every worker is busy */
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s cancelled=%d user=%s", id, n, log_quote(u->name));
    return 0;
}

/* who may delete a finished job (S42): its owner with train, or the
 * project's owner, being at least a trainer of its project; or an admin */
static int may_delete(const job *j, const user *u) {
    return (u->perms & PERM_ADMIN) || (accounts_role(j->project, u) >= ROLE_TRAINER && may_manage(j, u));
}

static int unlink_job(job *j) { /* lock held: 0 = gone */
    job **pp;
    for (pp = &g_jobs; *pp; pp = &(*pp)->next)
        if (*pp == j) {
            *pp = j->next;
            remove_job_files(j->id);
            free_job(j);
            return 0;
        }
    return -1;
}

int jobs_delete(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int r = 0;
    snprintf(e->job, sizeof e->job, "%.23s", id);
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    else if (!may_delete(j, u))
        r = api_fail(e, NMZP_E_FORBIDDEN, "%s may not delete job %s (it belongs to %s; a project's trainers delete their own "
                     "jobs, its owners every job)", u->name, id, j->owner);
    else if (WAITING(j) || WORKING(j))
        r = api_fail(e, NMZP_E_CONFLICT, "job %s is %s: only a finished job is deleted (`jobs cancel %s` first)", id,
                     k_state[j->state], id);
    else if (j->watchers)
        r = api_fail(e, NMZP_E_CONFLICT, "job %s is being followed right now; try again in a moment", id);
    else {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "deleted", id);
        nmzp_mw_end_map(w);
        unlink_job(j);
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote("deleted"), log_quote(u->name));
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

int jobs_batch_delete(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    batch *b, **pb;
    job *j, *next;
    int active = 0, denied = 0, n = 0;
    char who[65] = "";
    plat_lock(&g_mu);
    b = find_batch(id);
    if (!b || accounts_role(b->project, u) < ROLE_READER) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
    }
    if (!(u->perms & PERM_ADMIN) && (accounts_role(b->project, u) < ROLE_TRAINER ||
                                     (strcmp(b->owner, u->name) && accounts_role(b->project, u) < ROLE_OWNER))) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_FORBIDDEN, "%s may not delete batch %s (it belongs to %s)", u->name, id, b->owner);
    }
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->batch_id, id)) continue;
        if (WAITING(j) || WORKING(j) || j->watchers) active++;
        else if (!may_delete(j, u) && !denied++) snprintf(who, sizeof who, "%s", j->owner);
    }
    if (active || denied) {
        plat_unlock(&g_mu);
        if (active)
            return api_fail(e, NMZP_E_CONFLICT, "batch %s has %d job(s) not finished: only a finished batch is deleted "
                            "(`batch cancel %s` first)", id, active, id);
        return api_fail(e, NMZP_E_FORBIDDEN, "batch %s holds %d job(s) of other users (%s): its project's owner deletes it",
                        id, denied, who);
    }
    for (j = g_jobs; j; j = next) {
        next = j->next;
        if (!strcmp(j->batch_id, id)) {
            unlink_job(j);
            n++;
        }
    }
    for (pb = &g_batches; *pb; pb = &(*pb)->next)
        if (*pb == b) {
            char p[CFG_PATH];
            if (!job_file(b->id, ".batch.json", p, sizeof p)) plat_remove(p);
            *pb = b->next;
            free(b);
            break;
        }
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "deleted", id);
    nmzp_mw_kint(w, "jobs", n);
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s message=%s jobs=%d user=%s", id, log_quote("deleted"), n, log_quote(u->name));
    return 0;
}

/* ------------------------------------------------------ subscriptions */

/* an EVENT payload: {"event", "seq", "data"}, the data already encoded */
static int event_payload(nmzp_buf *b, const char *type, long seq, const void *data, size_t n) {
    nmzp_mw w;
    nmzp_buf_clear(b);
    nmzp_mw_init(&w, b);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "event", type);
    nmzp_mw_kint(&w, "seq", seq);
    nmzp_mw_key(&w, "data");
    nmzp_mw_raw(&w, data, n);
    nmzp_mw_end_map(&w);
    return nmzp_mw_done(&w);
}

static int batch_payload(nmzp_buf *b, const job *j) { /* lock held */
    nmzp_buf d;
    nmzp_mw w;
    int r;
    nmzp_buf_init(&d);
    nmzp_mw_init(&w, &d);
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "epoch", j->epoch + 1);
    nmzp_mw_kint(&w, "batch", j->batch);
    nmzp_mw_kint(&w, "batches", j->batches);
    num_or_null(&w, "loss", j->loss, 1);
    nmzp_mw_kfloat(&w, "learning_rate", j->lr);
    nmzp_mw_kint(&w, "done", j->batches_done);
    nmzp_mw_kint(&w, "total", steps_total(j));
    nmzp_mw_end_map(&w);
    r = nmzp_mw_done(&w) || event_payload(b, "batch", 0, d.data, d.len);
    nmzp_buf_free(&d);
    return r;
}

/* a job's subscription ends with its "end" event: the job finished. An
 * interrupted job's last numbered event is a "state": the subscription
 * then ends with that one (it is the job's last word until it runs again). */
static int is_last(const job *j, int k) { /* lock held */
    if (!strcmp(j->ev[k].type, "end")) return 1;
    return k == j->n_ev - 1 && j->state == J_INTERRUPTED;
}

int jobs_subscribe(const char *id, long long after, const user *u, sub_sink *s, api_error *e) {
    job *j;
    nmzp_buf b, head;
    nmzp_mw w;
    long sent_seq = -1;
    int sent = 0, r = 0;
    double last_send, last_batch = 0;
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) {
        plat_unlock(&g_mu);
        snprintf(e->job, sizeof e->job, "%.23s", id);
        api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
        return 1; /* the caller answers with the error */
    }
    j->watchers++;
    nmzp_buf_init(&b);
    nmzp_buf_init(&head);
    nmzp_mw_init(&w, &head);
    nmzp_mw_map(&w);
    nmzp_mw_key(&w, "job");
    job_object(j, &w);
    nmzp_mw_end_map(&w);
    while (sent < j->n_ev && j->ev[sent].id <= after) sent++;
    sent_seq = j->batch_seq; /* live batch events from now on */
    plat_unlock(&g_mu);
    if (nmzp_mw_done(&w) || s->send(s->user, NMZP_RESPONSE, NMZP_MORE, head.data, head.len)) r = -1;
    nmzp_buf_free(&head);
    last_send = nmzp_clock();
    plat_lock(&g_mu);
    while (!r) {
        double now;
        if (*s->abort) { /* unsubscribed (ABORT), or the connection is closing */
            r = 1;
            break;
        }
        if (sent < j->n_ev) { /* the numbered events, in order; the payload is built under the lock */
            int last = is_last(j, sent);
            int bad = event_payload(&b, j->ev[sent].type, j->ev[sent].id, j->ev[sent].data, j->ev[sent].n);
            sent++;
            plat_unlock(&g_mu);
            if (bad || s->send(s->user, NMZP_EVENT, last ? 0 : NMZP_MORE, b.data, b.len)) r = -1;
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            if (last) break; /* the subscription's last frame went out */
            continue;
        }
        if (j->state == J_INTERRUPTED && sent >= j->n_ev && j->n_ev) { /* subscribed after the interruption's event */
            r = 2;
            break;
        }
        now = nmzp_clock();
        if (j->state == J_RUNNING && j->batch_seq != sent_seq && now - last_batch >= 0.25) { /* live: at most 4 a second */
            int bad = batch_payload(&b, j);
            sent_seq = j->batch_seq;
            last_batch = now;
            plat_unlock(&g_mu);
            if (bad || s->send(s->user, NMZP_EVENT, NMZP_MORE, b.data, b.len)) r = -1;
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            continue;
        }
        if (now - last_send >= 30) { /* quiet: a PING shows whether the client is still there */
            plat_unlock(&g_mu);
            if (s->ping && s->ping(s->user)) r = -1;
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            continue;
        }
        if (g_stopping && !WORKING(j) && sent >= j->n_ev) {
            r = 2; /* stopping, and nothing more will come */
            break;
        }
        plat_cond_wait(&g_events, &g_mu, j->state == J_RUNNING ? 250 : 1000);
    }
    j->watchers--;
    plat_cond_broadcast(&g_events);
    plat_unlock(&g_mu);
    nmzp_buf_free(&b);
    if (r == 2) {
        snprintf(e->job, sizeof e->job, "%.23s", id);
        if (g_stopping) api_fail(e, NMZP_E_SHUTTING_DOWN, "the server is stopping: job %s continues after the restart", id);
        else api_fail(e, NMZP_E_SHUTTING_DOWN, "job %s was interrupted by a restart: jobs.retry runs it again", id);
        return 1;
    }
    if (r == 1) api_fail(e, NMZP_E_CANCELLED, "unsubscribed");
    return r;
}
