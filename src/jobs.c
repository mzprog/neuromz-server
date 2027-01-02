/* jobs.c — the training queue (PROTOCOL.md §12.4), batches (§12.10) and
 * the events of jobs (§9), kept on disk.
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
 * within the limits of settings: jobs running at once per user and
 * per project, and a day's GPU minutes per user and per project (over it,
 * "auto" runs on the CPU and "cuda" waits for the next day). Each worker
 * selects its job's device for itself (nmz_backend_select_thread) and
 * trains its own nmz_net; progress comes from the library's on_epoch /
 * on_batch callbacks; a cancel makes on_batch ask the library to stop after
 * the current batch. A job that runs out of GPU memory while other GPU jobs
 * run goes back to the queue and runs again when it has the GPU to itself;
 * out of memory alone, it fails cleanly. */
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"
#include "jobs_internal.h"

const char *const k_state[] = {"queued",      "running",   "succeeded", "failed",
                               "cancelled",   "interrupted", "preparing", "held"};
plat_mutex g_mu = PLAT_MUTEX_INIT;
plat_cond g_work, g_events;
job *g_jobs;     /* newest first */
batch *g_batches; /* newest first */
int64_t g_seq, g_bseq, g_rr_tick;
int g_running_gpu, g_nworkers, g_stopping;
plat_thread *g_workers;
rr *g_rr;
int g_nrr;
gpu_use *g_gpu;
int g_ngpu;
long long g_gpu_day;

/* ------------------------------------------------------------ GPU time */

static long long utc_day(long long t) { return t / 86400; }

void gpu_save(void) { /* lock held */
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

double *gpu_slot(char kind, const char *name) { /* lock held */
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
int gpu_exhausted(const job *j) {
    long long limit = settings_int(j->project, j->owner, SET_GPU_MINUTES);
    double *u, *p;
    if (limit <= 0) return 0;
    u = gpu_slot('u', j->owner);
    p = gpu_slot('p', j->project);
    return (u && *u >= limit * 60.0) || (p && *p >= limit * 60.0);
}

/* ------------------------------------------------------------ objects */

void num_or_null(nmzp_mw *w, const char *k, double v, int have) {
    if (have && isfinite(v)) nmzp_mw_kfloat(w, k, v);
    else nmzp_mw_knil(w, k);
}

void nums_or_null(nmzp_mw *w, const char *k, const double *v, int n) {
    int i;
    if (!v || n < 1) return;
    nmzp_mw_key(w, k);
    nmzp_mw_arr(w);
    for (i = 0; i < n; i++) {
        if (isfinite(v[i])) nmzp_mw_float(w, v[i]);
        else nmzp_mw_nil(w);
    }
    nmzp_mw_end_arr(w);
}

static double *nums_copy(double **dst, const double *src, int n) {
    double *d = n > 0 && src ? realloc(*dst, (size_t)n * sizeof *d) : NULL;
    if (!d) {
        free(*dst);
        *dst = NULL;
        return NULL;
    }
    memcpy(d, src, (size_t)n * sizeof *d);
    return *dst = d;
}

void job_vparts(job *j, const double *loss, const double *acc, int n, int best) {
    int ok = n > 0 && loss && acc;
    ok = ok && nums_copy(&j->vpart_loss, loss, n) && nums_copy(&j->vpart_acc, acc, n);
    if (ok && best) ok = nums_copy(&j->vbest_loss, loss, n) && nums_copy(&j->vbest_acc, acc, n);
    if (!ok) {
        free(j->vpart_loss), free(j->vpart_acc), free(j->vbest_loss), free(j->vbest_acc);
        j->vpart_loss = j->vpart_acc = j->vbest_loss = j->vbest_acc = NULL;
        n = 0;
    }
    j->n_vparts = n;
}

static void time_or_nil(nmzp_mw *w, const char *k, long long t) {
    if (t) nmzp_mw_kint(w, k, t);
    else nmzp_mw_knil(w, k);
}

int64_t steps_total(const job *j) { return j->batches > 0 && j->epochs > 0 ? (int64_t)j->epochs * j->batches : 0; }

/* (2.3.0) a job's sizes of data, counts of mini-batches among them, are noted as they are written (§4.5); its stored
 * maps' members that are not are these */
const char *const k_not_sizes[] = {"created", "started", "finished", "size", "seeds", "attempt", "code", "times",
                                   NULL};

/* the collapse warnings of bits as "warnings": [{"code", "epoch", the numbers, "message"}] (lock held) */
void warning_objects(const job *j, int bits, nmzp_mw *w) {
    char m[240];
    nmzp_mw_key(w, "warnings");
    nmzp_mw_arr(w);
    if (bits & 1) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "code", "dead_units");
        nmzp_mw_kint(w, "epoch", j->wd_epoch);
        api_size(w, "units", j->wd_units);
        api_size(w, "relu_units", j->wd_relu);
        nmzp_mw_kint(w, "layer", j->wd_layer + 1);
        snprintf(m, sizeof m, "%" PRId64 " of %" PRId64 " relu units output 0 for every sample (dead; from layer %d, epoch %d): a lower "
                 "learning rate, or leaky_relu, keeps them alive", j->wd_units, j->wd_relu, j->wd_layer + 1, j->wd_epoch);
        nmzp_mw_kstr(w, "message", m);
        nmzp_mw_end_map(w);
    }
    if (bits & 2) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "code", "constant_output");
        nmzp_mw_kint(w, "epoch", j->wc_epoch);
        snprintf(m, sizeof m, "the output is the same for every sample (epoch %d): the net has collapsed to a constant; "
                 "a lower learning rate helps, or inputs on a smaller scale", j->wc_epoch);
        nmzp_mw_kstr(w, "message", m);
        nmzp_mw_end_map(w);
    }
    if (bits & 4) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "code", "large_preactivation");
        nmzp_mw_kint(w, "epoch", j->wp_epoch);
        nmzp_mw_kfloat(w, "value", j->wp_value);
        nmzp_mw_kint(w, "layer", j->wp_layer + 1);
        snprintf(m, sizeof m, "a pre-activation reaches %.3g (layer %d, epoch %d): the inputs or the weights are very "
                 "large; normalize the inputs or lower the learning rate", j->wp_value, j->wp_layer + 1, j->wp_epoch);
        nmzp_mw_kstr(w, "message", m);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
}

/* a running training job's phase: "phase" (training, evaluating, validating, saving) and, while it measures,
 * "phase_done" of "phase_total" samples (lock held) */
void job_phase(const job *j, nmzp_mw *w) {
    nmzp_mw_kstr(w, "phase", j->phase);
    if (!strcmp(j->phase, "evaluating") || !strcmp(j->phase, "validating")) {
        api_size(w, "phase_done", j->ph_done);
        api_size(w, "phase_total", j->ph_total);
    }
}

static job *model_ahead(const job *j);
static job *ahead_of(const job *j);
static int cmp_job_seq(const void *a, const void *b);

/* (round 5e) said by a job that trains a model whose file holds its weights only */
const char *const k_opt_reset_note = "the model's file holds its weights only (an older version keeps no optimizer "
                                     "state): the optimizer's state starts from zero";

void job_object(const job *j, nmzp_mw *w) { /* lock held */
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "id", j->id);
    nmzp_mw_kstr(w, "type", j->type[0] ? j->type : "train");
    /* asked to stop and still at it: "cancelling" until it ends */
    nmzp_mw_kstr(w, "state", j->cancel && WORKING(j) ? "cancelling" : k_state[j->state]);
    nmzp_mw_kstr(w, "project", j->project);
    nmzp_mw_kstr(w, "batch", j->batch_id[0] ? j->batch_id : NULL);
    if (j->as[0]) { /* the version it saves */
        char v[NAME_N * 2 + 1];
        snprintf(v, sizeof v, "%s@%s", j->model, j->as);
        nmzp_mw_kstr(w, "version_saved", v);
    }
    nmzp_mw_key(w, "tags");
    nmzp_mw_arr(w);
    {
        const char *p = JT(j->tags);
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            nmzp_mw_strn(w, p, len); /* (2.3.0: whole; a tag was cut at 31 characters) */
            p += len + (c ? 1 : 0);
        }
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "owner", j->owner);
    nmzp_mw_kstr(w, "model", j->model);
    if (j->from_model[0]) nmzp_mw_kstr(w, "from_model", j->from_model); /* output_model: copied from this one */
    if (j->model_gone) nmzp_mw_kbool(w, "model_gone", 1); /* the model it ran on is gone: not the one of that name now */
    nmzp_mw_kstr(w, "dataset", j->dataset);
    if (j->n_sets > 1) { /* a multi-file run: every dataset, in order */
        int k;
        nmzp_mw_key(w, "datasets");
        nmzp_mw_arr(w);
        for (k = 0; k < j->n_sets; k++) nmzp_mw_str(w, j->sets[k]);
        nmzp_mw_end_arr(w);
    }
    nmzp_mw_kstr(w, "validation", j->validation[0] ? j->validation : NULL);
    if (j->n_vsets > 1) { /* several validation datasets, joined in order */
        int k;
        nmzp_mw_key(w, "validations");
        nmzp_mw_arr(w);
        for (k = 0; k < j->n_vsets; k++) nmzp_mw_str(w, j->vsets[k]);
        nmzp_mw_end_arr(w);
    }
    nmzp_mw_kstr(w, "device_requested", j->device_req);
    nmzp_mw_kstr(w, "device", j->device[0] ? j->device : NULL);
    nmzp_mw_kstr(w, "save", j->save);
    nmzp_mw_kint(w, "attempt", j->attempt);
    time_or_nil(w, "created", j->created);
    time_or_nil(w, "started", j->started);
    time_or_nil(w, "finished", j->finished);
    if (j->type[0] && strcmp(j->type, "train")) { /* predict: rows, importance: passes over the data, collect: bytes */
        api_size(w, "done", j->prog_done);
        api_size(w, "total", j->prog_total);
        nmzp_mw_kstr(w, "unit", !strcmp(j->type, "predict") ? "rows" : !strcmp(j->type, "collect") ? "bytes" : "passes");
        if (!strcmp(j->type, "collect")) { /* (round 6d) its collection, the chunks added so far */
            nmzp_mw_kstr(w, "collection", j->collection);
            api_size(w, "chunks", j->co.chunks);
            api_size(w, "added", j->co.added);
        }
    } else {
        api_size(w, "done", j->batches_done);
        api_size(w, "total", steps_total(j) > j->batches_done ? steps_total(j) : j->state == J_SUCCEEDED ? j->batches_done : steps_total(j));
        nmzp_mw_kstr(w, "unit", "batches");
    }
    if (JT(j->waiting)[0] && WAITING(j)) nmzp_mw_kstr(w, "waiting", j->waiting);
    if (WAITING(j)) { /* the earlier job on its model it waits for, by id (`status`: "after jN") */
        const job *a = ahead_of(j);
        if (a) nmzp_mw_kstr(w, "after", a->id);
    }
    if (j->warned) warning_objects(j, j->warned, w);
    if (j->stage_n) { /* a stage of a plan (its batch): which, of how many */
        nmzp_mw_key(w, "stage");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "k", j->stage_k);
        nmzp_mw_kint(w, "n", j->stage_n);
        if (j->sched_span > 0) {
            nmzp_mw_kfloat(w, "schedule_from", j->sched_from);
            nmzp_mw_kfloat(w, "schedule_span", j->sched_span);
        }
        nmzp_mw_end_map(w);
    }
    if (j->n_parts) { /* (round 5e: split-on-demand) the parts its stage cuts: on the disk only while it reads them */
        int k;
        nmzp_mw_key(w, "parts");
        nmzp_mw_arr(w);
        for (k = 0; k < j->n_parts; k++) {
            int on = 0;
            store_parts_on_disk(j->project, j->id, j->parts[k].name, &on);
            nmzp_mw_map(w);
            nmzp_mw_kstr(w, "name", j->parts[k].name);
            nmzp_mw_kstr(w, "dataset", j->parts[k].dataset);
            nmzp_mw_kint(w, "bytes", j->parts[k].header + j->parts[k].bytes);
            nmzp_mw_kbool(w, "on_disk", on);
            nmzp_mw_end_map(w);
        }
        nmzp_mw_end_arr(w);
    }
    if (j->opt_reset) { /* (round 5e: weights-only-versions) */
        nmzp_mw_kstr(w, "optimizer_state", "reset");
        nmzp_mw_key(w, "notes");
        nmzp_mw_arr(w);
        nmzp_mw_str(w, k_opt_reset_note);
        nmzp_mw_end_arr(w);
    }
    if (j->resumes) { /* resumed after a restart from its checkpoint: where it went on */
        nmzp_mw_key(w, "resumed");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "times", j->resumes);
        nmzp_mw_kint(w, "epoch", j->resume_epoch);
        api_size(w, "batch", j->resume_batch);
        nmzp_mw_end_map(w);
    }
    if (j->sample_prime) { /* --sample: the prime, and the texts made so far (the newest last) */
        size_t k;
        nmzp_mw_key(w, "sample");
        nmzp_mw_map(w);
        nmzp_mw_key(w, "prime"); /* (round 6c) its bytes, a 0x00 one too */
        nmzp_mw_strn(w, j->sample_prime, j->sample_prime_n);
        nmzp_mw_kint(w, "length", j->sample_length);
        nmzp_mw_key(w, "texts");
        nmzp_mw_arr(w);
        for (k = 0; k < j->n_samples; k++) {
            nmzp_mw_map(w);
            nmzp_mw_kint(w, "epoch", j->samples[k].epoch);
            nmzp_mw_key(w, "text"); /* (round 6b) its bytes, a 0x00 one too */
            nmzp_mw_strn(w, j->samples[k].text, j->samples[k].len);
            nmzp_mw_end_map(w);
        }
        nmzp_mw_end_arr(w);
        nmzp_mw_end_map(w);
    }
    if (j->ckpt_epoch > 0) { /* the last checkpoint */
        char v[NAME_X];
        snprintf(v, sizeof v, "%s@checkpoint", j->model);
        nmzp_mw_key(w, "checkpoint");
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "model", v);
        nmzp_mw_kint(w, "epoch", j->ckpt_epoch);
        api_size(w, "batch", j->ckpt_batch); /* the batches of that epoch it holds (all of them: its end) */
        nmzp_mw_end_map(w);
    }
    if (WAITING(j)) {
        nmzp_mw_kfloat(w, "order", j->order);
        nmzp_mw_kbool(w, "paused", j->paused);
    }
    if (j->state == J_PREPARING) nmzp_mw_kfloat(w, "setup_s", nmzp_clock() - j->t0); /* so far */
    else if (j->setup_s > 0) nmzp_mw_kfloat(w, "setup_s", j->setup_s);
    else nmzp_mw_knil(w, "setup_s");
    nmzp_mw_kstr(w, "config", JT(j->config)[0] ? j->config : NULL);
    nmzp_mw_key(w, "progress");
    if (j->started) {
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "epoch", j->epoch);
        nmzp_mw_kint(w, "epochs", j->epochs);
        api_size(w, "batch", j->batch);
        api_size(w, "batches", j->batches);
        num_or_null(w, "loss", j->loss, j->epoch > 0 || j->batch > 0);
        num_or_null(w, "accuracy", j->acc, j->epoch > 0);
        num_or_null(w, "val_loss", j->vloss, j->epoch > 0);
        num_or_null(w, "val_accuracy", j->vacc, j->epoch > 0);
        if (j->epoch > 0) { /* (round 6a: val-per-file) each validation dataset's, in the order of "validations" */
            nums_or_null(w, "val_losses", j->vpart_loss, j->n_vparts);
            nums_or_null(w, "val_accuracies", j->vpart_acc, j->n_vparts);
        }
        nmzp_mw_kfloat(w, "learning_rate", j->lr);
        nmzp_mw_kfloat(w, "elapsed_s", WORKING(j) ? nmzp_clock() - j->t0 : j->elapsed);
        if (j->state == J_RUNNING && j->phase[0]) job_phase(j, w);
        nmzp_mw_end_map(w);
    } else {
        nmzp_mw_nil(w);
    }
    if (j->groups_mp && WORKING(j)) { /* an importance job: the groups finished so far, final */
        api_size_raw(w, "partial", j->groups_mp, j->groups_n, k_not_sizes);
    }
    if (j->has_result && j->result_mp) { /* predict, importance */
        api_size_raw(w, "result", j->result_mp, j->result_n, k_not_sizes);
    } else if (j->has_result) {
        nmzp_mw_key(w, "result");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "epochs", j->res.epochs);
        num_or_null(w, "loss", j->res.loss, 1);
        num_or_null(w, "accuracy", j->res.accuracy, 1);
        num_or_null(w, "val_loss", j->res.val_loss, 1);
        num_or_null(w, "val_accuracy", j->res.val_accuracy, 1);
        nums_or_null(w, "val_losses", j->vbest_loss, j->n_vparts); /* (round 6a) at the best epoch */
        nums_or_null(w, "val_accuracies", j->vbest_acc, j->n_vparts);
        if (!isnan(j->res.psnr)) { /* an image output's, in dB */
            num_or_null(w, "psnr", j->res.psnr, 1);
            num_or_null(w, "val_psnr", j->res.val_psnr, 1);
        }
        nmzp_mw_kbool(w, "converged", j->res.converged);
        nmzp_mw_kbool(w, "stopped", j->res.stopped);
        nmzp_mw_kint(w, "best_epoch", j->res.best_epoch);
        nmzp_mw_kbool(w, "early_stopped", j->res.early_stopped); /* patience ended it before max_epochs */
        /* (2.3.0) loss and accuracy measured as its one epoch trained, not by a pass over the training data after it
         * (false: the pass, as every job of an older server) */
        nmzp_mw_kbool(w, "measured_in_training", j->res.measured_in_training);
        api_size(w, "norm_fit_rows", j->res.norm_fit_rows); /* rows the normalization was fitted on */
        if (j->res.n_train > 0) { /* how many trained and validated, and whether those were taken at random */
            api_size(w, "train_samples", j->res.n_train);
            api_size(w, "val_samples", j->res.n_val);
            nmzp_mw_kbool(w, "val_random", j->res.val_random);
        }
        nmzp_mw_kfloat(w, "target_loss", j->target_loss);
        if (j->run_batch > 0) { /* the mini-batch, and the update's samples: batch x accumulate */
            api_size(w, "batch_size", j->run_batch);
            nmzp_mw_kint(w, "accumulate", j->run_accumulate > 1 ? j->run_accumulate : 1);
        }
        nmzp_mw_end_map(w);
    } else {
        nmzp_mw_knil(w, "result");
    }
    nmzp_mw_key(w, "error");
    if (j->err_code[0]) {
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "code", nmzp_error_code(j->err_code) ? nmzp_error_code(j->err_code) : NMZP_E_INTERNAL);
        nmzp_mw_kstr(w, "name", j->err_code);
        nmzp_mw_kstr(w, "message", JT(j->err_msg));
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
void push_event(job *j, const char *type, const void *data, size_t n) {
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

void push_state(job *j, const char *type) { /* lock held */
    nmzp_buf b;
    nmzp_mw w;
    size_note keep; /* (the sizes job_object notes are the event's, not those of a request this thread answers) */
    api_size_take(&keep);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    job_object(j, &w);
    api_size_take(NULL);
    api_size_again(&keep);
    api_size_note_free(&keep);
    if (!nmzp_mw_done(&w)) push_event(j, type, b.data, b.len);
    nmzp_buf_free(&b);
    write_job(j);
    log_line(j->state == J_FAILED ? LOG_WARN : LOG_INFO, "job",
             "id=%s state=%s project=%s model=%s dataset=%s device=%s save=%s user=%s attempt=%" PRId64 "%s%s", j->id,
             k_state[j->state], j->project, j->model, j->dataset, j->device[0] ? j->device : j->device_req, j->save,
             log_quote(j->owner), j->attempt, j->err_code[0] ? " error=" : "", j->err_code[0] ? log_quote(JT(j->err_msg)) : "");
}

job *find(const char *id) {
    job *j;
    for (j = g_jobs; j; j = j->next)
        if (!strcmp(j->id, id)) return j;
    return NULL;
}

batch *find_batch(const char *id) {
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

char *job_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

char *job_memdup(const void *p, size_t n) {
    char *d = malloc(n + 1);
    if (d) {
        if (n) memcpy(d, p, n);
        d[n] = '\0';
    }
    return d;
}

void job_text(char **text, const char *fmt, ...) {
    char small[256], *t = NULL;
    va_list ap;
    int n;
    if (!fmt || !*fmt) {
        free(*text);
        *text = NULL;
        return;
    }
    va_start(ap, fmt);
    n = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (*text && (size_t)n < sizeof small && !strcmp(*text, small)) return; /* the same (a scheduling pass again) */
    if ((t = malloc((size_t)n + 1)) == NULL) return; /* out of memory: the text it had */
    if ((size_t)n < sizeof small) {
        memcpy(t, small, (size_t)n + 1);
    } else {
        va_start(ap, fmt);
        vsnprintf(t, (size_t)n + 1, fmt, ap);
        va_end(ap);
    }
    free(*text);
    *text = t;
}

/* the samples go (a job freed, or run again from its start) */
void drop_samples(job *j) {
    size_t k;
    for (k = 0; k < j->n_samples; k++) free(j->samples[k].text);
    free(j->samples);
    j->samples = NULL;
    j->n_samples = j->cap_samples = 0;
}

/* the k oldest samples go */
static void drop_oldest(job *j, size_t k) {
    size_t i;
    for (i = 0; i < k && i < j->n_samples; i++) free(j->samples[i].text);
    memmove(j->samples, j->samples + i, (j->n_samples - i) * sizeof j->samples[0]);
    j->n_samples -= i;
}

/* a sample made at epoch: kept (text is the job's), the oldest going past [jobs] kept_samples (0: every one; 2.3.0,
 * it was 10, fixed); out of memory, the oldest makes room for it (lock held) */
void add_sample(job *j, int epoch, char *text, size_t len) {
    size_t keep = (size_t)g_srv.cfg.kept_samples;
    if (keep && j->n_samples >= keep) drop_oldest(j, j->n_samples - keep + 1);
    if (j->n_samples == j->cap_samples) {
        size_t nc = j->cap_samples ? j->cap_samples * 2 : 8;
        struct job_sample *ns =
            nc > j->cap_samples && nc <= SIZE_MAX / sizeof *ns ? realloc(j->samples, nc * sizeof *ns) : NULL;
        if (ns) {
            j->samples = ns;
            j->cap_samples = nc;
        } else if (j->n_samples) {
            drop_oldest(j, 1);
        } else {
            free(text);
            return;
        }
    }
    j->samples[j->n_samples].epoch = epoch;
    j->samples[j->n_samples].len = len;
    j->samples[j->n_samples++].text = text;
}

void free_job(job *j) {
    drop_samples(j);
    job_vparts(j, NULL, NULL, 0, 0);
    free(j->vpart_rows);
    free(j->sample_prime);
    free_events(j);
    free(j->body);
    free(j->sets);
    free(j->vsets);
    free(j->parts);
    free(j->result_mp);
    free(j->groups_mp);
    free(j->refused);
    free(j->config);
    free(j->err_msg);
    free(j->waiting);
    free(j->tags);
    free(j->co.ranges);
    free(j);
}

/* jobs on one model run in the order they came: the nearest earlier job on j's model that has not finished (the
 * waiting one just before it), else the one that runs on it (nothing passes a started job), or NULL (lock held).
 * (round 5e: the nearest, as it says: it was the running one first, so every stage behind a running one named it,
 * and a stage's state told once, by an event, still named a stage that had ended long since: "after j1804" while
 * j1808 ran. Which jobs wait is the same either way.) */
static job *model_ahead(const job *j) {
    job *k, *before = NULL, *working = NULL;
    for (k = g_jobs; k; k = k->next) {
        if (k == j || strcmp(k->project, j->project) || strcmp(k->model, j->model)) continue;
        if (WAITING(k) && k->order < j->order && (!before || k->order > before->order)) before = k;
        else if (WORKING(k) && (!working || k->order > working->order)) working = k;
    }
    return before ? before : working;
}

/* (round 6a) model_ahead() of every job at once, in O(n log n) (lock held): j->ahead for each waiting job, while
 * g_ahead_on and the jobs do not change. A scheduling pass and a list asked it of each job, each a pass over every
 * job: n^2 string compares under the lock, which held back the submits and the workers (a queue of 2000 jobs took
 * minutes to start). The result is model_ahead's: the waiting job of the model with the greatest order below j's
 * (of equal orders, the first in the list), else the working job of the model with the greatest order */
static int g_ahead_on;

typedef struct ahead_ent {
    job *j;
    size_t ix; /* its place in the list */
} ahead_ent;

static int ahead_cmp(const void *pa, const void *pb) {
    const ahead_ent *a = pa, *b = pb;
    int c = strcmp(a->j->project, b->j->project);
    if (!c) c = strcmp(a->j->model, b->j->model);
    if (c) return c;
    if (WAITING(a->j) != WAITING(b->j)) return WAITING(a->j) ? 1 : -1; /* the working ones first */
    if (a->j->order != b->j->order) return a->j->order < b->j->order ? -1 : 1;
    return a->ix < b->ix ? -1 : a->ix > b->ix;
}

static void ahead_build(void) {
    job *j;
    size_t n = 0, i, g;
    ahead_ent *v;
    g_ahead_on = 0;
    for (j = g_jobs; j; j = j->next) {
        j->ahead = NULL;
        n += WAITING(j) || WORKING(j);
    }
    if (!n) {
        g_ahead_on = 1;
        return;
    }
    if (!(v = malloc(n * sizeof *v))) return; /* (out of memory: each job asks model_ahead) */
    for (i = 0, n = 0, j = g_jobs; j; j = j->next, i++)
        if (WAITING(j) || WORKING(j)) v[n].j = j, v[n++].ix = i;
    qsort(v, n, sizeof *v, ahead_cmp);
    for (g = 0; g < n;) { /* each model's jobs: [g, e) */
        size_t e = g, w;
        job *working = NULL, *prev_first = NULL, *cur_first = NULL;
        double cur_order = 0;
        while (e < n && !strcmp(v[e].j->project, v[g].j->project) && !strcmp(v[e].j->model, v[g].j->model)) e++;
        for (w = g; w < e && !WAITING(v[w].j); w++) /* the working ones: the greatest order, the first of equal ones */
            if (!working || v[w].j->order > working->order) working = v[w].j;
        for (i = w; i < e; i++) { /* the waiting ones, by order */
            if (!cur_first || v[i].j->order != cur_order) {
                prev_first = cur_first;
                cur_first = v[i].j;
                cur_order = v[i].j->order;
            }
            v[i].j->ahead = prev_first ? prev_first : working;
        }
        g = e;
    }
    free(v);
    g_ahead_on = 1;
}

/* model_ahead(j), from ahead_build's pass while it holds */
static job *ahead_of(const job *j) { return g_ahead_on && WAITING(j) ? j->ahead : model_ahead(j); }

/* k waits after j: every waiting job does once j has started (nothing passes a started job) */
static int after(const job *k, const job *j) { return j->started || k->order > j->order; }

/* the next job in j's model's queue: the earliest waiting one after j, queued or held (lock held) */
job *model_next(const job *j) {
    job *k, *best = NULL;
    for (k = g_jobs; k; k = k->next)
        if (k != j && after(k, j) && WAITING(k) && !strcmp(k->project, j->project) &&
            !strcmp(k->model, j->model) && (!best || k->order < best->order))
            best = k;
    return best;
}

/* the next waiting training job on j's model */
static job *model_next_train(const job *j) {
    job *k, *best = NULL;
    for (k = g_jobs; k; k = k->next)
        if (k != j && after(k, j) && WAITING(k) && !strcmp(k->project, j->project) && !strcmp(k->model, j->model) &&
            !strcmp(k->type[0] ? k->type : "train", "train") && (!best || k->order < best->order))
            best = k;
    return best;
}

/* the next waiting training job on j's model that counts on j: its owner's (the rest of a plan, a curriculum); another
 * user's job waits for j and then runs on the model as it is, as a cancel of theirs is not j's owner's to give */
static job *model_next_train_own(const job *j) {
    job *k, *best = NULL;
    for (k = g_jobs; k; k = k->next)
        if (k != j && after(k, j) && WAITING(k) && !strcmp(k->project, j->project) && !strcmp(k->model, j->model) &&
            !strcmp(k->owner, j->owner) && !strcmp(k->type[0] ? k->type : "train", "train") &&
            (!best || k->order < best->order))
            best = k;
    return best;
}

/* a training job waits behind j on its model: the rest of a plan, or jobs queued after it (lock held) */
int model_train_after(const job *j) {
    return model_next_train(j) != NULL;
}

static int writes_model(const job *j, const char *storage) {
    return !strcmp(j->type, "train") && (!strcmp(j->save, "server") || !strcmp(storage, "client"));
}

/* what the job held while it waited or ran: the model, its datasets */
static void release(job *j) { /* lock held */
    if (j->claimed) { /* handed to the next writer in the model's queue, or given up */
        job *n = model_next(j);
        char storage[8] = "", path[CFG_PATH];
        int64_t version;
        api_error e;
        memset(&e, 0, sizeof e);
        if (n && !n->claimed && !store_model_file(n->project, n->model, path, sizeof path, &version, storage, &e) &&
            writes_model(n, storage) && !store_model_handover(j->project, j->model, j->id, n->id))
            n->claimed = 1;
        else
            store_model_unclaim(j->project, j->model, j->id);
        api_error_clear(&e);
    }
    j->claimed = 0;
    if (j->uses_sets) {
        int trained = j->state == J_SUCCEEDED || (j->state == J_CANCELLED && j->batches_done > 0), k;
        char scope[24];
        store_part_scope(j->id, scope); /* (round 5e) its parts by their names */
        if (strcmp(j->type, "train")) trained = 0; /* delete_after_training: training only */
        if (j->n_sets)
            for (k = 0; k < j->n_sets; k++) store_dataset_use(j->project, j->sets[k], -1, trained);
        else
            store_dataset_use(j->project, j->dataset, -1, trained);
        if (j->n_vsets)
            for (k = 0; k < j->n_vsets; k++) store_dataset_use(j->project, j->vsets[k], -1, 0);
        else if (j->validation[0])
            store_dataset_use(j->project, j->validation, -1, 0);
        if (j->norm_from[0]) store_dataset_use(j->project, j->norm_from, -1, 0);
        store_part_scope(scope, NULL);
        if (j->n_parts) store_parts_forget(j->project, j->id); /* (round 5e) its parts: none stays */
    }
    j->uses_sets = 0;
    if (strchr(j->model, '@') || j->from_model[0]) versions_poke(); /* (round 5e) a version it named is free now */
}

void finish(job *j, int state) { /* lock held */
    job *n;
    j->state = state;
    j->finished = nmzp_now();
    j->elapsed = j->t0 > 0 ? nmzp_clock() - j->t0 : 0;
    release(j);
    push_state(j, "end");
    /* the model's later training jobs of the same owner counted on this one (a curriculum, then its shuffled run):
     * they go too, saying why. Only training builds on training: a predict, test or importance job queued behind
     * reads the model as it is and runs, and so does another user's training job */
    while ((state == J_FAILED || state == J_CANCELLED) && !strcmp(j->type[0] ? j->type : "train", "train") &&
           (n = model_next_train_own(j)) != NULL) {
        snprintf(n->err_code, sizeof n->err_code, "cancelled");
        job_text(&n->err_msg, "job %s, ahead of it on model %s, %s%s%s", j->id, j->model,
                 state == J_FAILED ? "failed" : "was cancelled", state == J_FAILED ? ": " : "",
                 state == J_FAILED ? JT(j->err_msg) : "");
        n->cancel = 1;
        log_line(LOG_INFO, "job", "id=%s message=%s", n->id, log_quote(JT(n->err_msg)));
        finish(n, J_CANCELLED); /* and the jobs after it, in turn */
    }
}

static void resume_point(job *j);

/* (2.3.0) a training job that failed with later training jobs waiting behind it on its model (the rest of its
 * plan): paused with the failure as its reason, so that they wait as they are and one failure does not lose the
 * plan. `jobs resume` runs it again, from its last checkpoint when it has one (or ends it with its result, when
 * that was saved before it failed); `jobs cancel` cancels it and them. A job being cancelled, or with nothing
 * behind it, fails as before. 1: paused (lock held) */
static int pause_failed(job *j, const api_error *e) {
    if (strcmp(j->type[0] ? j->type : "train", "train") || j->cancel || !model_train_after(j)) return 0;
    j->state = J_QUEUED;
    j->paused = 1;
    j->started = 0;
    j->restarted = 1; /* its model's file may hold its result already: the run again then ends with it */
    j->has_result = 0;
    j->err_code[0] = '\0';
    job_text(&j->err_msg, NULL);
    job_text(&j->refused, "it failed (%s): %s", api_error_name(e), api_error_text(e));
    job_text(&j->waiting, "paused: %s (`jobs resume %s` runs it again, `jobs cancel %s` cancels it "
             "and the jobs after it)", JT(j->refused), j->id, j->id);
    resume_point(j); /* from its checkpoint, when it has one */
    log_line(LOG_WARN, "job", "id=%s message=%s code=%s reason=%s resume_epoch=%d", j->id,
             log_quote("it failed: paused, and the jobs after it on its model wait (`jobs resume` runs it again, "
                       "`jobs cancel` cancels it and them)"),
             api_error_name(e), log_quote(api_error_text(e)), j->resume_epoch);
    push_state(j, "state");
    plat_cond_broadcast(&g_work);
    return 1;
}

void fail_job(job *j, const api_error *e) { /* lock held */
    if (pause_failed(j, e)) return;
    snprintf(j->err_code, sizeof j->err_code, "%s", api_error_name(e));
    job_text(&j->err_msg, "%s", api_error_text(e));
    finish(j, J_FAILED);
}

/* the job may be seen by u: 1 (lock held; accounts' lock is taken inside) */
int visible(const job *j, const user *u) { return accounts_role(j->project, u) >= ROLE_READER; }

int may_manage(const job *j, const user *u) {
    return (u->perms & PERM_ADMIN) || (!strcmp(u->name, j->owner) && (u->perms & PERM_TRAIN)) ||
           accounts_role(j->project, u) >= ROLE_OWNER;
}

/* --------------------------------------------------------- scheduling */

static int64_t *rr_tick(const char *who) { /* lock held */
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
    char kind, name[NAME_N];
    int64_t value;
    int running; /* (round 6a) running_of, once a pass (it was a pass over the jobs for each job asked) */
} lim;

static int running_of(char kind, const char *name);

static int64_t limit_of(lim **c, int *n, char kind, const char *name) {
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
    (*c)[*n].running = running_of(kind, name);
    return (*c)[(*n)++].value;
}

/* the jobs of a user ('u') or project ('p') running now, from the pass's cache (after limit_of) */
static int running_cached(lim *c, int n, char kind, const char *name) {
    int i;
    for (i = 0; i < n; i++)
        if (c[i].kind == kind && !strcmp(c[i].name, name)) return c[i].running;
    return running_of(kind, name);
}

static int running_of(char kind, const char *name) { /* lock held */
    job *j;
    int n = 0;
    for (j = g_jobs; j; j = j->next)
        if (WORKING(j) && !strcmp(kind == 'u' ? j->owner : j->project, name)) n++;
    return n;
}

static int queue_room(const char *project, const char *owner, int held_too, api_error *e);

/* a held job's reason, from the limit queue_room named */
static void held_text(job *j, const api_error *e) {
    /* the limit's text, whole (2.3.0: it was cut to fit a fixed array), without its "try again later" */
    const char *m = api_error_text(e), *cut = strstr(m, "; try again later");
    job_text(&j->waiting, "for room in the queue (%.*s); held jobs join it in the order they came",
             (int)(cut ? (size_t)(cut - m) : strlen(m)), m);
}

/* a batch's jobs held beyond the queue's limits join the queue, oldest first, while the limits leave
 * room: after a job leaves the queue (it starts, is cancelled or fails), and before a new job
 * is placed, so a later job never passes a held one (lock held) */
void promote(void) {
    job *j, **held;
    size_t n = 0, nb = 0, k, i;
    int64_t queued = 0;
    int full = 0; /* the server's queue_size reached: every later held job waits for the same reason */
    api_error fe;
    const job **blocked; /* an owner and project whose next held job did not fit: neither do its later ones (2.3.0:
                          * every one; past 32, they were asked again) */
    for (j = g_jobs; j; j = j->next) {
        n += j->state == J_HELD;
        queued += j->state == J_QUEUED;
    }
    if (!n) return;
    /* (round 6a) the held jobs oldest first, sorted once: each was found by a pass over every job, and each asked
     * queue_room (another pass) even once the whole queue was full: n^2 under the lock */
    if (!(held = malloc(n * sizeof *held))) return; /* (out of memory: promoted at the next pass) */
    for (i = 0, j = g_jobs; j; j = j->next)
        if (j->state == J_HELD) held[i++] = j;
    qsort(held, n, sizeof *held, cmp_job_seq);
    for (i = 0; i < n / 2; i++) { /* (cmp_job_seq is newest first) */
        job *t = held[i];
        held[i] = held[n - 1 - i];
        held[n - 1 - i] = t;
    }
    blocked = n <= SIZE_MAX / sizeof *blocked ? malloc(n * sizeof *blocked) : NULL; /* (none: each is asked) */
    memset(&fe, 0, sizeof fe);
    for (i = 0; i < n; i++) {
        job *first = held[i];
        api_error e;
        int skip = 0;
        for (k = 0; k < nb && !skip; k++)
            skip = !strcmp(blocked[k]->owner, first->owner) && !strcmp(blocked[k]->project, first->project);
        if (skip) continue;
        if (full) { /* queue_room's answer, the same for each: the server's queue is full */
            held_text(first, &fe);
            if (blocked) blocked[nb++] = first;
            continue;
        }
        memset(&e, 0, sizeof e);
        if (queue_room(first->project, first->owner, 0, &e)) {
            held_text(first, &e); /* the reason as it is now */
            if (queued >= g_srv.cfg.queue_size) {
                full = 1;
                fe = e; /* (kept: freed below) */
            } else {
                api_error_clear(&e);
            }
            if (blocked) blocked[nb++] = first;
            continue;
        }
        first->state = J_QUEUED;
        queued++;
        job_text(&first->waiting, NULL);
        push_state(first, "state");
    }
    api_error_clear(&fe);
    free(blocked);
    free(held);
}

static NMZS_TLS int t_worker; /* this worker's number, 1 ... (0: not a worker) */
static NMZS_TLS int t_plan_making;

void jobs_plan_making(int on) { t_plan_making = on; }

void jobs_plan_made(char (*ids)[32], int n) {
    int k;
    plat_lock(&g_mu);
    for (k = 0; k < n; k++) {
        job *j = find(ids[k]);
        if (j) j->plan_making = 0;
    }
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
}
static int g_worker_seq;

int jobs_worker(void) { return t_worker; }

/* the next job to run: round robin between users, each user's oldest first (lock held). A training job whose
 * model another worker keeps in memory for it waits for that worker; this worker's own such reservations end
 * here, whatever it picks */
static job *next_job(void) {
    job *j, *pick = NULL;
    int64_t pick_tick = 0;
    lim *cache = NULL;
    int nc = 0;
    promote();
    ahead_build(); /* (round 6a: once, not a pass over the jobs for each one) */
    for (j = g_jobs; j; j = j->next) { /* newest first: on a tie the later (older) one wins */
        int64_t *t, lu, lp;
        if (j->state != J_QUEUED) continue;
        if (j->plan_making) { /* (for an instant) */
            job_text(&j->waiting, "for the rest of its plan to be queued");
            continue;
        }
        if (j->paused) {
            if (JT(j->refused)[0]) /* paused by the server: refused for memory, or it failed (2.3.0) */
                job_text(&j->waiting, "paused: %s (`jobs resume %s` runs it again, `jobs cancel %s` "
                         "cancels it and the jobs after it)", j->refused, j->id, j->id);
            else
                job_text(&j->waiting, "paused (`jobs resume %s` lets it start)", j->id);
            continue;
        }
        {
            job *a = ahead_of(j);
            if (a) { /* FIFO per model; other models' jobs are scheduled around it */
                job_text(&j->waiting, "for %s (an earlier job on model %s%s)", a->id, j->model,
                         a->paused ? ", paused" : "");
                continue;
            }
        }
        if (j->reserved_by && j->reserved_by != t_worker) { /* for an instant: that worker starts it next */
            job_text(&j->waiting, "for its model, kept in memory by the worker of the job before it");
            continue;
        }
        if (j->retry_alone && g_running_gpu > 0) {
            job_text(&j->waiting, "for the GPU to be free (it ran out of memory beside other jobs)");
            continue;
        }
        lu = limit_of(&cache, &nc, 'u', j->owner); /* (first: it caches the running count) */
        if (lu <= running_cached(cache, nc, 'u', j->owner)) {
            job_text(&j->waiting, "for one of %s's running jobs (max_concurrent_jobs)", j->owner);
            continue;
        }
        lp = limit_of(&cache, &nc, 'p', j->project);
        if (lp <= running_cached(cache, nc, 'p', j->project)) {
            job_text(&j->waiting, "for one of project %s's running jobs (max_concurrent_jobs)", j->project);
            continue;
        }
        if (!strcmp(j->device_req, "cuda") && gpu_exhausted(j)) {
            job_text(&j->waiting, "for tomorrow (UTC): today's GPU minutes are used up (gpu_minutes_per_day)");
            continue;
        }
        t = rr_tick(j->owner);
        if (!pick || (t && (*t < pick_tick || (*t == pick_tick && j->order <= pick->order)))) { /* by order */
            pick = j;
            pick_tick = t ? *t : 0;
        }
    }
    free(cache);
    g_ahead_on = 0;
    for (j = g_jobs; j; j = j->next)
        if (j->reserved_by && j->reserved_by == t_worker) {
            j->reserved_by = 0;
            if (j != pick) plat_cond_broadcast(&g_work); /* not its turn here: another worker may start it */
        }
    if (pick) {
        int64_t *t = rr_tick(pick->owner);
        if (t) *t = ++g_rr_tick;
    }
    return pick;
}

static int hold(job *j, api_error *e);

void worker(void *arg) {
    (void)arg;
    plat_lock(&g_mu);
    t_worker = ++g_worker_seq;
    while (!g_stopping) {
        job *j = next_job();
        api_error he;
        run_kept_drop(j ? j->id : NULL); /* a trained net kept for a job that does not start now goes */
        if (!j) {
            plat_cond_wait(&g_work, &g_mu, 1000);
            continue;
        }
        memset(&he, 0, sizeof he);
        if (!j->claimed && hold(j, &he)) { /* its turn on the model, and the model is not to be had */
            fail_job(j, &he);
            api_error_clear(&he);
            continue;
        }
        api_error_clear(&he);
        j->state = J_PREPARING; /* the model and the data are read; run_job says when it computes */
        j->started = nmzp_now();
        j->t0 = nmzp_clock();
        j->setup_s = 0;
        job_text(&j->waiting, NULL);
        push_state(j, "state");
        promote(); /* its place in the queue goes to the oldest held job */
        plat_unlock(&g_mu);
        run_job(j);
        plat_lock(&g_mu);
    }
    run_kept_drop(NULL);
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ start-up */

/* (round 6a) kept MessagePack (an event, a job's result, a model's description) whose text is not valid UTF-8
 * (written before the protocol's writer repaired it: a BPE sample cut inside a character, and the job objects of the
 * state events that held it) is kept repaired, each bad sequence as U+FFFD: sent as it was, a client refused the
 * whole answer or event, and with it the job's progress. Anything else is kept as it is */
void mp_repair(unsigned char **data, size_t *n) {
    nmzp_val *v = nmzp_decode_ex(*data, *n, 0, 0, NULL, 0), *fixed;
    nmzp_buf b;
    nmzp_mw w;
    if (v) { /* (as it should be) */
        nmzp_val_free(v);
        return;
    }
    if (!(fixed = nmzp_decode_repair(*data, *n, 0, 0, NULL, 0))) return; /* (not that: as before) */
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_val(&w, fixed);
    nmzp_val_free(fixed);
    if (nmzp_mw_done(&w) || b.oom || !b.data) {
        nmzp_buf_free(&b);
        return;
    }
    free(*data);
    *data = (unsigned char *)b.data; /* (the buffer's memory, freed as the event's) */
    *n = b.len;
}

/* (2.3.0) read a line at a time, however large the file (it was read whole, up to 256 MiB) */
static void load_events(job *j) {
    char path[CFG_PATH], *p = NULL;
    size_t cap = 0;
    FILE *f;
    if (job_file(j->id, ".events", path, sizeof path) || !(f = plat_fopen(path, "rb"))) return;
    while (plat_read_line(f, &p, &cap) >= 0) {
        char type[8], hexbuf[16];
        int64_t id;
        if (sscanf(p, "%" SCNd64 " %7s %15s", &id, type, hexbuf) >= 2) {
            const char *h = strchr(strchr(p, ' ') + 1, ' ');
            size_t dn = 0; /* set with data (MSVC C4701 cannot see that) */
            unsigned char *data = h ? unhex(h + 1, &dn) : NULL;
            if (data) mp_repair(&data, &dn);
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
    }
    free(p);
    fclose(f);
}

static int state_of(const char *s) {
    int i;
    for (i = 0; s && i < N_STATES; i++)
        if (!strcmp(k_state[i], s)) return i;
    return J_FAILED;
}

static nmzp_json *read_record(const char *path) {
    size_t n;
    char *text = plat_read_file(path, SIZE_MAX, &n); /* (2.3.0: whole; it was at most 64 MiB) */
    nmzp_json *o = text ? nmzp_json_parse(text, n, 16, NULL, 0) : NULL;
    free(text);
    return o;
}

/* (2.3.0) ID.json and ID.progress are the records of one job: the same id, sequence number, creation time, type,
 * project, owner and model (the id alone is given again once every job is deleted) */
static int same_job(const nmzp_json *a, const nmzp_json *b) {
    static const char *const strs[] = {"id", "type", "project", "owner", "model", NULL};
    static const char *const nums[] = {"seq", "created", NULL};
    int k;
    for (k = 0; strs[k]; k++) {
        const char *x = nmzp_json_get_str(a, strs[k]), *y = nmzp_json_get_str(b, strs[k]);
        if (!x != !y || (x && strcmp(x, y))) return 0;
    }
    for (k = 0; nums[k]; k++) {
        double x = 0, y = 0;
        int hx = nmzp_json_get_num(a, nums[k], &x), hy = nmzp_json_get_num(b, nums[k], &y);
        if (hx != hy || x != y) return 0;
    }
    return nmzp_json_get_str(a, "id") != NULL;
}

static void load_job(const char *file, void *ud) {
    char path[CFG_PATH];
    nmzp_json *o;
    job *j;
    double d;
    const nmzp_json *r;
    (void)ud;
    if (strstr(file, ".batch.json") || plat_join(path, sizeof path, g_srv.cfg.jobs_dir, file)) return;
    o = read_record(path);
    if (o && nmzp_json_get_str(o, "id")) { /* (2.3.0) a running job's progress since its record's last sync */
        char pp[CFG_PATH];
        double w0 = 0, w1 = 0;
        nmzp_json *p;
        if (!job_file(nmzp_json_get_str(o, "id"), ".progress", pp, sizeof pp) && (p = read_record(pp)) != NULL) {
            if (!same_job(o, p)) { /* (2.3.0) another job's, of the same id: an older server deleted it and left
                                    * its ID.progress, and the id was given again. Never this job's: removed */
                nmzp_json_free(p);
                plat_remove(pp);
            } else if (nmzp_json_get_num(o, "writes", &w0) && nmzp_json_get_num(p, "writes", &w1) && w1 > w0) {
                nmzp_json_free(o); /* (an older server's ID.json has no writes: its own is the newest) */
                o = p;
            } else {
                nmzp_json_free(p);
            }
        }
    }
    if (!o || !nmzp_json_get_str(o, "id") || !(j = calloc(1, sizeof *j))) {
        nmzp_json_free(o);
        return;
    }
#define S(field, key) snprintf(j->field, sizeof j->field, "%s", nmzp_json_get_str(o, key) ? nmzp_json_get_str(o, key) : "")
    S(id, "id");
    S(type, "type");
    S(project, "project");
    S(batch_id, "batch");
    S(as, "as");
    S(owner, "owner");
    S(model, "model");
    S(from_model, "from_model");
    S(dataset, "dataset");
    S(validation, "validation");
    S(dataset_sha, "dataset_sha");
    S(validation_sha, "validation_sha");
    S(device_req, "device_requested");
    S(device, "device");
    S(save, "save");
    S(output_model, "output_model");
    S(err_code, "error");
#undef S
#define T(field, key) job_text(&j->field, "%s", nmzp_json_get_str(o, key) ? nmzp_json_get_str(o, key) : "")
    T(config, "config");
    T(err_msg, "message");
    T(refused, "refused");
    if (nmzp_json_get_str(o, "tags") && *nmzp_json_get_str(o, "tags")) T(tags, "tags");
#undef T
#define N(field, key, type)                                                                                            \
    if (nmzp_json_get_num(o, key, &d)) j->field = (type)d
    N(seq, "seq", int64_t);
    N(order, "order", double);
    N(ckpt_every, "checkpoint_every", int);
    N(ckpt_epoch, "checkpoint_epoch", int);
    N(ckpt_minutes, "checkpoint_minutes", int);
    N(ckpt_batches, "checkpoint_batches", int64_t); /* (2.3.0; absent: 0) */
    N(ckpt_batch, "checkpoint_batch", int64_t);
    N(resumes, "resumes", int);
    N(resume_epoch, "resume_epoch", int);
    N(resume_batch, "resume_batch", int64_t);
    N(run_batch, "run_batch", int64_t);
    N(run_accumulate, "run_accumulate", int);
    N(warned, "warned", int);
    N(wd_units, "warn_dead_units", int64_t);
    N(wd_relu, "warn_relu_units", int64_t);
    N(wd_layer, "warn_dead_layer", int);
    N(wd_epoch, "warn_dead_epoch", int);
    N(wc_epoch, "warn_constant_epoch", int);
    N(wp_value, "warn_preact", double);
    N(wp_layer, "warn_preact_layer", int);
    N(wp_epoch, "warn_preact_epoch", int);
    N(owner_perms, "owner_perms", unsigned);
    N(model_version, "model_version", int64_t);
    N(attempt, "attempt", int64_t);
    N(writes, "writes", int64_t);
    N(created, "created", long long);
    N(started, "started", long long);
    N(finished, "finished", long long);
    N(epoch, "epoch", int);
    N(epochs, "epochs", int);
    N(batches, "batches", int64_t);
    N(batches_done, "batches_done", long long);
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
        b = 0;
        nmzp_json_get_bool(o, "model_gone", &b);
        j->model_gone = b;
        b = 0;
        nmzp_json_get_bool(o, "paused", &b); /* (written since jobs.pause, read since 2.3.0: a restart kept no pause) */
        j->paused = b;
        b = 0;
        nmzp_json_get_bool(o, "restarted", &b); /* (2.3.0; absent: false) */
        j->restarted = b;
        b = 0;
        nmzp_json_get_bool(o, "optimizer_reset", &b); /* (round 5e; absent: false) */
        j->opt_reset = b;
    }
    j->loss = nmzp_json_get_num(o, "loss", &d) ? d : NAN;
    j->acc = nmzp_json_get_num(o, "accuracy", &d) ? d : NAN;
    j->vloss = nmzp_json_get_num(o, "val_loss", &d) ? d : NAN;
    j->vacc = nmzp_json_get_num(o, "val_accuracy", &d) ? d : NAN;
    j->lr = nmzp_json_get_num(o, "learning_rate", &d) ? d : 0;
    { /* (round 6a: val-per-file) each validation dataset's numbers, the last epoch's and the best's (absent: none) */
        const nmzp_json *vl = nmzp_json_get(o, "val_losses"), *va = nmzp_json_get(o, "val_accuracies");
        const nmzp_json *rj = nmzp_json_get(o, "result");
        const nmzp_json *bl = rj ? nmzp_json_get(rj, "val_losses") : NULL, *ba = rj ? nmzp_json_get(rj, "val_accuracies") : NULL;
        if (vl && va && vl->type == NMZP_JSON_ARRAY && va->type == NMZP_JSON_ARRAY && vl->n == va->n && vl->n > 0 &&
            vl->n < INT_MAX) {
            int n = (int)vl->n, k, best = bl && ba && bl->type == NMZP_JSON_ARRAY && ba->type == NMZP_JSON_ARRAY &&
                                               bl->n == vl->n && ba->n == vl->n;
            double *t = malloc((size_t)n * 4 * sizeof *t);
            if (t) {
                for (k = 0; k < n; k++) {
                    t[k] = nmzp_json_num(nmzp_json_at(vl, (size_t)k), &d) ? d : NAN;
                    t[n + k] = nmzp_json_num(nmzp_json_at(va, (size_t)k), &d) ? d : NAN;
                    t[2 * n + k] = best && nmzp_json_num(nmzp_json_at(bl, (size_t)k), &d) ? d : NAN;
                    t[3 * n + k] = best && nmzp_json_num(nmzp_json_at(ba, (size_t)k), &d) ? d : NAN;
                }
                job_vparts(j, t + 2 * n, t + 3 * n, n, 1); /* (the best's, then the last's over them) */
                if (j->n_vparts) {
                    memcpy(j->vpart_loss, t, (size_t)n * sizeof *t);
                    memcpy(j->vpart_acc, t + n, (size_t)n * sizeof *t);
                }
                free(t);
            }
        }
    }
    {
        const nmzp_json *sa = nmzp_json_get(o, "samples");
        size_t k;
        for (k = 0; sa && sa->type == NMZP_JSON_ARRAY && k < sa->n; k++) {
            const nmzp_json *it = nmzp_json_at(sa, k);
            const nmzp_json *tj = nmzp_json_get(it, "text");
            const char *t = nmzp_json_str(tj);
            char *own;
            if (t && nmzp_json_get_num(it, "epoch", &d) && (own = malloc(tj->len + 1)) != NULL) { /* (its bytes, a \u0000 too) */
                memcpy(own, t, tj->len);
                own[tj->len] = '\0';
                add_sample(j, (int)d, own, tj->len);
            }
        }
    }
    if ((r = nmzp_json_get(o, "collect")) && r->type == NMZP_JSON_OBJECT) { /* (round 6d) a collect job's place */
        const nmzp_json *rg = nmzp_json_get(r, "ids");
        size_t k;
#define C(field, key)                                                                                                  \
    if (nmzp_json_get_num(r, key, &d)) j->co.field = (int64_t)d
        C(at, "at");
        C(line, "line");
        C(next_id, "next_id");
        C(chunks, "chunks");
        C(added, "added");
        C(skipped, "skipped");
        C(tokens, "tokens");
        C(size, "size");
#undef C
        if (rg && rg->type == NMZP_JSON_ARRAY && rg->n && rg->n < INT_MAX &&
            (j->co.ranges = malloc(rg->n * sizeof *j->co.ranges)) != NULL) {
            j->co.cap_ranges = (int)rg->n;
            for (k = 0; k < rg->n; k++) {
                const nmzp_json *pr = nmzp_json_at(rg, k);
                double a0, a1;
                if (pr && pr->type == NMZP_JSON_ARRAY && pr->n == 2 && nmzp_json_num(nmzp_json_at(pr, 0), &a0) &&
                    nmzp_json_num(nmzp_json_at(pr, 1), &a1)) {
                    j->co.ranges[j->co.n_ranges][0] = (int64_t)a0;
                    j->co.ranges[j->co.n_ranges][1] = (int64_t)a1;
                    j->co.n_ranges++;
                }
            }
        }
    }
    if ((r = nmzp_json_get(o, "result")) && r->type == NMZP_JSON_OBJECT) {
        int b;
        j->has_result = 1;
        if (nmzp_json_get_num(r, "epochs", &d)) j->res.epochs = (int)d;
        /* (as written: 17 digits since 2.3.0, 9 before; no longer rounded to a float here) */
        j->res.loss = nmzp_json_get_num(r, "loss", &d) ? d : NAN;
        j->res.accuracy = nmzp_json_get_num(r, "accuracy", &d) ? d : NAN;
        j->res.val_loss = nmzp_json_get_num(r, "val_loss", &d) ? d : NAN;
        j->res.val_accuracy = nmzp_json_get_num(r, "val_accuracy", &d) ? d : NAN;
        j->res.psnr = nmzp_json_get_num(r, "psnr", &d) ? d : NAN;
        j->res.val_psnr = nmzp_json_get_num(r, "val_psnr", &d) ? d : NAN;
        if (nmzp_json_get_bool(r, "converged", &b)) j->res.converged = b;
        if (nmzp_json_get_bool(r, "stopped", &b)) j->res.stopped = b;
        if (nmzp_json_get_num(r, "best_epoch", &d)) j->res.best_epoch = (int)d;
        if (nmzp_json_get_bool(r, "early_stopped", &b)) j->res.early_stopped = b;
        if (nmzp_json_get_bool(r, "measured_in_training", &b)) j->res.measured_in_training = b; /* (absent: false) */
        if (nmzp_json_get_num(r, "norm_fit_rows", &d)) j->res.norm_fit_rows = (int64_t)d;
        if (nmzp_json_get_num(r, "train_samples", &d)) j->res.n_train = (int64_t)d;
        if (nmzp_json_get_num(r, "val_samples", &d)) j->res.n_val = (int64_t)d;
        if (nmzp_json_get_bool(r, "val_random", &b)) j->res.val_random = b;
        if (nmzp_json_get_num(r, "target_loss", &d)) j->target_loss = d;
    }
    j->state = state_of(nmzp_json_get_str(o, "state"));
    j->body = unhex(nmzp_json_get_str(o, "request_mp"), &j->body_n);
    if (nmzp_json_get_str(o, "result_mp")) j->result_mp = unhex(nmzp_json_get_str(o, "result_mp"), &j->result_n);
    if (j->result_mp) mp_repair(&j->result_mp, &j->result_n); /* (round 6a) */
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
    job_files_measure(j);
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
    if (plat_join(path, sizeof path, g_srv.cfg.jobs_dir, file) || !(text = plat_read_file(path, SIZE_MAX, &n))) return; /* (2.3.0: whole; it was at most 1 MiB) */
    o = nmzp_json_parse(text, n, 8, NULL, 0);
    free(text);
    if (!o || !nmzp_json_get_str(o, "id") || !(b = calloc(1, sizeof *b))) {
        nmzp_json_free(o);
        return;
    }
    snprintf(b->id, sizeof b->id, "%s", nmzp_json_get_str(o, "id"));
    snprintf(b->project, sizeof b->project, "%s", nmzp_json_get_str(o, "project") ? nmzp_json_get_str(o, "project") : DEFAULT_PROJECT);
    snprintf(b->owner, sizeof b->owner, "%s", nmzp_json_get_str(o, "owner") ? nmzp_json_get_str(o, "owner") : "");
    if (nmzp_json_get_str(o, "label") && *nmzp_json_get_str(o, "label"))
        b->label = str_printf("%s", nmzp_json_get_str(o, "label")); /* (out of memory: none) */
    if (nmzp_json_get_num(o, "seq", &d)) b->seq = (int64_t)d;
    if (nmzp_json_get_num(o, "created", &d)) b->created = (long long)d;
    if (nmzp_json_get_num(o, "expected", &d)) b->expected = (int64_t)d;
    nmzp_json_free(o);
    if (b->seq > g_bseq) g_bseq = b->seq;
    b->next = g_batches;
    g_batches = b;
}

static int cmp_job_seq(const void *a, const void *b) {
    int64_t x = (*(job *const *)a)->seq, y = (*(job *const *)b)->seq;
    return x < y ? 1 : x > y ? -1 : 0; /* newest first */
}

static int cmp_batch_seq(const void *a, const void *b) {
    int64_t x = (*(batch *const *)a)->seq, y = (*(batch *const *)b)->seq;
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
    int64_t version;
    if (store_model_file(j->project, j->model, path, sizeof path, &version, storage, e)) return -1;
    if (writes_model(j, storage) && !j->claimed) { /* only training writes the model */
        if (!store_model_claim(j->project, j->model, j->id, e)) j->claimed = 1;
        else if (ahead_of(j)) api_error_clear(e); /* an earlier job holds it: it comes to j in turn */
        else return -1;
    }
    if (!j->uses_sets && strcmp(j->type, "collect")) { /* (round 6d: a collect job reads its own file) */
        int k;
        char scope[24];
        if (j->n_parts && store_parts_register(j->project, j->id, j->parts, j->n_parts)) /* (round 5e) */
            return api_fail(e, NMZP_E_NOT_FOUND, "the datasets of its parts are gone (%s ...): make the plan again",
                            j->parts[0].dataset);
        store_part_scope(j->id, scope);
        if (j->n_sets)
            for (k = 0; k < j->n_sets; k++) store_dataset_use(j->project, j->sets[k], 1, 0);
        else
            store_dataset_use(j->project, j->dataset, 1, 0);
        if (j->n_vsets)
            for (k = 0; k < j->n_vsets; k++) store_dataset_use(j->project, j->vsets[k], 1, 0);
        else if (j->validation[0])
            store_dataset_use(j->project, j->validation, 1, 0);
        if (j->norm_from[0]) store_dataset_use(j->project, j->norm_from, 1, 0);
        store_part_scope(scope, NULL);
        j->uses_sets = 1;
    }
    return 0;
}

/* after a restart: is running j again the same run? (its model and data unchanged) */
static const char *resume_unsafe_scoped(const job *j);
static const char *collect_gone(const job *j);

static const char *resume_unsafe(const job *j) { /* (round 5e) its parts by their names */
    char scope[24];
    const char *r;
    store_part_scope(j->id, scope);
    r = resume_unsafe_scoped(j);
    store_part_scope(scope, NULL);
    return r;
}

static const char *resume_unsafe_scoped(const job *j) {
    int64_t version;
    char sha[65];
    if (!g_srv.cfg.resume_interrupted) return "[jobs] resume_interrupted is off";
    if (j->cancel) return "it was being cancelled";
    if (store_model_version(j->project, j->model, &version)) return "its model is gone";
    if (!strcmp(j->type, "collect")) return collect_gone(j); /* (round 6d) it goes on after the chunks it added */
    if (j->model_version && version != j->model_version) { /* changed by this job itself: its result, saved before a
                                                              * crash (2.3.0); the run finds it in the file */
        char who[24] = "";
        if (!WORKING(j) || strcmp(j->type, "train") || store_model_job(j->project, j->model, who) || strcmp(who, j->id))
            return "its model changed since it started";
    }
    if ((j->n_sets ? sets_sha(j->project, j->sets, j->n_sets, sha) : store_dataset_sha(j->project, j->dataset, sha)) ||
        (j->dataset_sha[0] && strcmp(sha, j->dataset_sha)))
        return j->n_sets > 1 ? "one of its datasets changed or is gone" : "its dataset changed or is gone";
    if (j->validation[0] &&
        ((j->n_vsets ? sets_sha(j->project, j->vsets, j->n_vsets, sha) : store_dataset_sha(j->project, j->validation, sha)) ||
         (j->validation_sha[0] && strcmp(sha, j->validation_sha))))
        return j->n_vsets > 1 ? "one of its validation datasets changed or is gone" : "its validation dataset changed or is gone";
    return NULL;
}

/* a training job found running (a crash) or interrupted by a stop goes on from its last checkpoint, the one this run
 * wrote (MODEL@checkpoint, made by this job): in its epoch after the batches it holds, or the next epoch when it holds
 * a whole one; without one, from the start (lock held) */
static void resume_point(job *j) {
    char ver[NAME_X], who[24] = "";
    snprintf(ver, sizeof ver, "%s@checkpoint", j->model);
    if (strcmp(j->type, "train") || !store_model_name_valid(ver) || store_model_job(j->project, ver, who)) { /* none */
        j->resume_epoch = 0;
        j->resume_batch = 0;
        j->epoch = j->batch = 0;
        j->batches_done = 0;
        drop_samples(j);
        return;
    }
    if (j->ckpt_epoch < 1 || strcmp(who, j->id)) { /* (2.3.0) a checkpoint its job file does not name (written just
                                                    * before a crash, its metadata or the job file not yet): the file
                                                    * says whose it is and where (run_job); a file of before 2.3.0
                                                    * says neither, and the job runs from the start */
        j->resume_epoch = 1;
        j->resume_batch = -1;
        j->epoch = j->batch = 0;
        j->batches_done = 0;
        drop_samples(j);
        return;
    } else if (j->batches > 0 && j->ckpt_batch >= j->batches && j->ckpt_epoch < j->epochs) {
        j->resume_epoch = j->ckpt_epoch + 1;
        j->resume_batch = 0;
    } else { /* within its epoch (the last epoch, whole: measured, then saved) */
        j->resume_epoch = j->ckpt_epoch;
        j->resume_batch = j->ckpt_batch;
    }
    j->resumes++;
    j->epoch = j->resume_epoch - 1;
    j->batch = 0;
}

static void restore(void) { /* lock held: the state of each job after a restart */
    job *j;
    int queued = 0, held = 0, promoted = 0, resumed = 0, interrupted = 0;
    for (j = g_jobs; j; j = j->next) /* the jobs that had started claim their models first (the list is newest first):
                                      * so the jobs queued behind one on its model (its plan's next stage) wait for it */
        if (WORKING(j) || (j->state == J_INTERRUPTED && j->pending_resume)) {
            api_error e;
            memset(&e, 0, sizeof e);
            hold(j, &e); /* (a failure is said below, where hold is asked again) */
            api_error_clear(&e);
        }
    ahead_build(); /* (round 6a: once; hold changes no job's state or order) */
    for (j = g_jobs; j; j = j->next) /* then the first waiting job of each model's queue (none running ahead of it),
                                      * as a plan's first stage still queued (paused, or refused for memory): else a
                                      * later stage would claim the model first and the first one would fail (2.3.0) */
        if (WAITING(j) && !ahead_of(j)) {
            api_error e;
            memset(&e, 0, sizeof e);
            hold(j, &e); /* (as above) */
            api_error_clear(&e);
        }
    g_ahead_on = 0;
    for (j = g_jobs; j; j = j->next) {
        api_error e;
        memset(&e, 0, sizeof e);
        if (WORKING(j) || (j->state == J_INTERRUPTED && j->pending_resume)) { /* a crash, or a stop */
            const char *why = resume_unsafe(j);
            if (WORKING(j) && !strcmp(j->type, "train")) j->restarted = 1; /* a crash: its result may be saved (2.3.0) */
            j->pending_resume = 0;
            if (!why && !hold(j, &e)) {
                j->state = J_QUEUED;
                j->resumes_now = 1; /* (not counted again as waiting below) */
                j->attempt++;
                j->started = 0;
                resume_point(j);
                j->err_code[0] = '\0';
                job_text(&j->err_msg, NULL);
                push_state(j, "state");
                resumed++;
            } else {
                release(j);
                j->state = J_INTERRUPTED;
                if (!j->finished) j->finished = nmzp_now();
                snprintf(j->err_code, sizeof j->err_code, "shutting_down");
                job_text(&j->err_msg, "job %s was running when the server stopped, and %s: retrying it runs it again",
                         j->id, why ? why : api_error_text(&e));
                push_state(j, "state");
                interrupted++;
            }
        }
        api_error_clear(&e);
    }
    /* then the waiting jobs (2.3.0: after every resumed one is queued again, so that a job queued behind a stage
     * stopped by a clean stop, newer in the list and seen first, finds it ahead of it and waits, instead of
     * failing with "model ... is being trained by job ...") */
    ahead_build(); /* (round 6a: once, and again after a job fails, as hold asks it of each) */
    for (j = g_jobs; j; j = j->next) {
        api_error e;
        memset(&e, 0, sizeof e);
        if (WAITING(j) && !j->resumes_now) { /* queued, or held: each stays as it was */
            if (hold(j, &e)) {
                g_ahead_on = 0; /* (its events say "after" as it is) */
                fail_job(j, &e);
                ahead_build();
            } else if (j->state == J_HELD) held++;
            else queued++;
        }
        api_error_clear(&e);
        j->resumes_now = 0;
    }
    g_ahead_on = 0;
    if (held) { /* room the restart left (a raised queue_size, jobs that will not run again) goes to the held jobs
                 * now, oldest first, before any worker or request looks */
        promote();
        for (j = g_jobs; j; j = j->next) promoted += j->state == J_HELD;
        promoted = held - promoted;
    }
    if (queued || held || resumed || interrupted)
        log_line(LOG_INFO, "jobs", "queued=%d held=%d promoted=%d resumed=%d interrupted=%d message=%s", queued, held,
                 promoted, resumed, interrupted, log_quote("the queue after the restart"));
}

/* (round 5e) the models of the datasets, from the kept job records, once (a server of 2.3.0's round 5e on keeps them
 * as its jobs train): the training jobs that trained (to the end, or some of it) */
static void backfill_links(void) {
    job *j;
    int n = 0, k;
    if (store_links_backfilled()) return;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->type[0] ? j->type : "train", "train") || j->model_gone ||
            !(j->state == J_SUCCEEDED || j->batches_done > 0))
            continue;
        if (j->n_sets)
            for (k = 0; k < j->n_sets; k++) store_dataset_link(j->project, j->sets[k], j->model);
        else
            store_dataset_link(j->project, j->dataset, j->model);
        if (j->n_vsets)
            for (k = 0; k < j->n_vsets; k++) store_dataset_link(j->project, j->vsets[k], j->model);
        else if (j->validation[0])
            store_dataset_link(j->project, j->validation, j->model);
        if (j->norm_from[0]) store_dataset_link(j->project, j->norm_from, j->model);
        for (k = 0; k < j->n_parts; k++) store_dataset_link(j->project, j->parts[k].dataset, j->model);
        n++;
    }
    plat_unlock(&g_mu);
    store_links_backfill_done();
    log_line(LOG_INFO, "store", "jobs=%d message=%s", n,
             log_quote("the datasets' models linked from the kept job records (once): `datasets delete -m MODEL`"));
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
    {
        int n = plat_remove_stale_tmp(g_srv.cfg.jobs_dir); /* (2.3.0) writes a crash cut short */
        if (n) log_line(LOG_INFO, "start", "message=%s files=%d", log_quote("removed the temporary files of writes cut short"), n);
    }
    plat_list_dir(g_srv.cfg.jobs_dir, ".batch.json", load_batch, NULL);
    plat_list_dir(g_srv.cfg.jobs_dir, ".json", load_job, NULL);
    sort_lists();
    if (!plat_join(path, sizeof path, g_srv.cfg.jobs_dir, "gpu_usage.json")) {
        size_t n;
        char *text = plat_read_file(path, SIZE_MAX, &n); /* (2.3.0: whole; it was at most 4 MiB) */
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
    backfill_links(); /* (takes g_mu itself) */
    g_nworkers = g_srv.cfg.max_concurrent;
    g_workers = calloc((size_t)g_nworkers, sizeof *g_workers);
    if (!g_workers) {
        snprintf(err, errn, "out of memory");
        return -1;
    }
    versions_start(); /* (round 5e) */
    for (i = 0; i < g_nworkers; i++)
        if (plat_thread_start(&g_workers[i], worker, NULL)) {
            snprintf(err, errn, "cannot start the job workers");
            return -1;
        }
    return 0;
}

void jobs_stop(void) {
    int i;
    long long w;
    job *j;
    versions_stop(); /* (round 5e) */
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
    for (w = 0; w < 10LL * g_srv.cfg.stop_wait_s; w++) { /* subscriptions see the end and leave ([jobs] stop_wait_s
                                                            * at most) before the jobs go */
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
        free(b->label);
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

int jobs_training(const char *project, const char *model, char *id, size_t n) {
    job *j;
    int found = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j && !found; j = j->next)
        if (!strcmp(j->type, "train") && !strcmp(j->project, project) && !strcmp(j->model, model) &&
            (WAITING(j) || WORKING(j))) {
            if (id && n) snprintf(id, n, "%s", j->id);
            found = 1;
        }
    plat_unlock(&g_mu);
    return found;
}

/* (round 6a) a training job that started on the model as it is now (not one whose model was replaced since) */
int jobs_trained_model(const char *project, const char *model, char *id, size_t n) {
    job *j;
    int found = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j && !found; j = j->next)
        if ((!j->type[0] || !strcmp(j->type, "train")) && !strcmp(j->project, project) && !strcmp(j->model, model) &&
            !j->model_gone && j->started > 0) {
            if (id && n) snprintf(id, n, "%s", j->id);
            found = 1;
        }
    plat_unlock(&g_mu);
    return found;
}

int jobs_using_model(const char *project, const char *model, int versions, char *id, size_t n) {
    job *j;
    size_t len = strlen(model);
    int found = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j && !found; j = j->next)
        if (!strcmp(j->project, project) && (WAITING(j) || WORKING(j)) &&
            (!strcmp(j->model, model) || (versions && !strncmp(j->model, model, len) && j->model[len] == '@'))) {
            if (id && n) snprintf(id, n, "%s", j->id);
            found = 1;
        }
    plat_unlock(&g_mu);
    return found;
}

/* model NAME of the project is gone (deleted, or a new model took its name): its finished jobs say so, and are not
 * the jobs of a model of that name made later (status MODEL) */
void jobs_model_gone(const char *project, const char *model) {
    job *j;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next)
        if (!j->model_gone && !strcmp(j->project, project) && !strcmp(j->model, model) && !WAITING(j) && !WORKING(j)) {
            j->model_gone = 1;
            write_job(j);
        }
    plat_unlock(&g_mu);
}

/* model NAME of the project is called TO now: its jobs go with it */
void jobs_model_renamed(const char *project, const char *model, const char *to) {
    job *j;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next)
        if (!j->model_gone && !strcmp(j->project, project) && !strcmp(j->model, model) && !WAITING(j) && !WORKING(j)) {
            snprintf(j->model, sizeof j->model, "%s", to);
            write_job(j);
        }
    plat_unlock(&g_mu);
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
        free(b->label);
        free(b);
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ the API */

/* jobs in batch b (any state), held jobs of owner (or of everyone: NULL), and the room still reserved by
 * owner's batches created with "jobs" (or everyone's), except batch skip (lock held) */
static int64_t jobs_in_batch(const batch *b) {
    const job *j;
    int64_t n = 0;
    for (j = g_jobs; j; j = j->next) n += !strcmp(j->batch_id, b->id);
    return n;
}

static int64_t held_of(const char *owner) {
    const job *j;
    int64_t n = 0;
    for (j = g_jobs; j; j = j->next) n += j->state == J_HELD && (!owner || !strcmp(j->owner, owner));
    return n;
}

/* a batch's announced jobs keep their room for [jobs] batch_reserve_s after it is made (2.3.0: config; it was 10
 * minutes, fixed): long enough to submit them, and a batch whose jobs never come does not hold the room for good */
static int reserving(const batch *b) {
    return b->expected > 0 && nmzp_now() - b->created < g_srv.cfg.batch_reserve_s;
}

static int64_t reserved_of(const char *owner, const batch *skip) {
    const batch *b;
    int64_t n = 0, in;
    for (b = g_batches; b; b = b->next)
        if (b != skip && reserving(b) && (!owner || !strcmp(b->owner, owner)) && (in = jobs_in_batch(b)) < b->expected)
            n += b->expected - in;
    return n;
}

/* the queue's limits for one more job of u in project (lock held): 0 = room. With held_too (a job outside a
 * batch), the user's and the project's held jobs count against their max_queued_jobs too. */
static int queue_room(const char *project, const char *owner, int held_too, api_error *e) {
    job *it;
    int all = 0, mine = 0, here = 0, mine_held = 0, here_held = 0;
    setting_value pv, uv;
    for (it = g_jobs; it; it = it->next) {
        if (it->state == J_HELD && held_too) {
            mine_held += !strcmp(it->owner, owner);
            here_held += !strcmp(it->project, project);
        }
        if (it->state != J_QUEUED) continue;
        all++;
        mine += !strcmp(it->owner, owner);
        here += !strcmp(it->project, project);
    }
    settings_of_project(project, SET_MAX_QUEUED, &pv);
    settings_of_user(owner, SET_MAX_QUEUED, &uv);
    if (all >= g_srv.cfg.queue_size)
        return api_fail(e, NMZP_E_QUEUE_FULL, "%d job%s %s waiting already (the server's queue_size); try again later", all,
                        all == 1 ? "" : "s", all == 1 ? "is" : "are");
    if (here + here_held >= atol(pv.value))
        return api_fail(e, NMZP_E_QUEUE_FULL, "project %s has %d job%s waiting%s (max_queued_jobs %s, from %s); try again later",
                        project, here + here_held, here + here_held == 1 ? "" : "s",
                        here_held ? ", held batch jobs included" : "", pv.value, pv.source);
    if (mine + mine_held >= atol(uv.value))
        return api_fail(e, NMZP_E_QUEUE_FULL, "%s has %d job%s waiting%s (max_queued_jobs %s, from %s); try again later", owner,
                        mine + mine_held, mine + mine_held == 1 ? "" : "s", mine_held ? ", held batch jobs included" : "",
                        uv.value, uv.source);
    return 0;
}

/* how many more jobs of owner in project fit now: in the queue (*queue) and held (*hold), within
 * the queue's limits, max_held and max_held_per_user, less the room other batches reserved (lock held) */
void jobs_room_now(const char *project, const char *owner, int64_t *queue, int64_t *hold) {
    job *it;
    int64_t all = 0, mine = 0, here = 0, q, h, hu;
    setting_value pv, uv;
    int held_here = 0;
    for (it = g_jobs; it; it = it->next) {
        held_here |= it->state == J_HELD && !strcmp(it->owner, owner) && !strcmp(it->project, project);
        if (it->state != J_QUEUED) continue;
        all++;
        mine += !strcmp(it->owner, owner);
        here += !strcmp(it->project, project);
    }
    settings_of_project(project, SET_MAX_QUEUED, &pv);
    settings_of_user(owner, SET_MAX_QUEUED, &uv);
    q = g_srv.cfg.queue_size - all;
    if (atol(pv.value) - here < q) q = atol(pv.value) - here;
    if (atol(uv.value) - mine < q) q = atol(uv.value) - mine;
    if (q < 0 || held_here) q = 0; /* held jobs go first: a new one queues only behind them */
    h = g_srv.cfg.max_held - held_of(NULL) - reserved_of(NULL, NULL);
    hu = g_srv.cfg.max_held_per_user - held_of(owner) - reserved_of(owner, NULL);
    if (hu < h) h = hu;
    if (h < 0) h = 0;
    *queue = q; /* a reserved job takes hold room (set aside for it above), not queue room */
    *hold = h;
}

/* where a new or retried job goes (lock held): the queue when its limits leave room; past them a
 * batch's job is held (its reason in j->waiting) while fewer than max_held are, and fewer than
 * max_held_per_user of its owner's (a job of a batch created with "jobs" has its room reserved),
 * and joins the queue in order as room frees; any other job gets queue_full, as before, with the owner's
 * held jobs counted against max_queued_jobs. Held jobs that fit now are queued first, so the job never passes
 * one. 0 = *state is J_QUEUED or J_HELD */
static int place(job *j, int *state, api_error *e) {
    const batch *b = j->batch_id[0] ? find_batch(j->batch_id) : NULL;
    int64_t held, mine;
    int reserved = 0;
    promote();
    if (!queue_room(j->project, j->owner, !j->batch_id[0], e)) {
        *state = J_QUEUED;
        return 0;
    }
    if (!j->batch_id[0] || g_srv.cfg.max_held <= 0) return -1; /* e: queue_full, from queue_room */
    if (b) { /* a job already in the list (a retry) is one of its batch's count */
        const job *it;
        int64_t in = jobs_in_batch(b);
        for (it = g_jobs; it; it = it->next) in -= it == j;
        reserved = reserving(b) && b->expected > in;
    }
    if (!reserved) {
        held = held_of(NULL) + reserved_of(NULL, b);
        mine = held_of(j->owner) + reserved_of(j->owner, b);
        if (held >= g_srv.cfg.max_held)
            return api_fail(e, NMZP_E_QUEUE_FULL, "the queue is full and %" PRId64 " job%s of batches %s held for it already (the "
                            "server's max_held); try again later", held, held == 1 ? "" : "s", held == 1 ? "is" : "are");
        if (mine >= g_srv.cfg.max_held_per_user)
            return api_fail(e, NMZP_E_QUEUE_FULL, "the queue is full and %s has %" PRId64 " job%s of batches held for it already "
                            "(max_held_per_user %d); try again later", j->owner, mine, mine == 1 ? "" : "s",
                            g_srv.cfg.max_held_per_user);
    }
    held_text(j, e);
    api_error_clear(e);
    *state = J_HELD;
    return 0;
}

/* the copy a job was to train (output_model), when the job was refused after all */
static void undo_copy(const char *project, const char *into, const user *u) {
    api_error ue;
    memset(&ue, 0, sizeof ue);
    (void)store_delete_model(project, into, u, 1, NULL, &ue);
    api_error_clear(&ue);
}

int jobs_submit(const char *project, const nmzp_val *req, const user *u, nmzp_mw *w, api_error *e) {
    int stages = 0, split = 0;
    nmzp_get_bool(req, "stages", &stages);
    nmzp_get_bool(req, "split", &split);
    if (stages || split) return jobs_submit_plan(project, req, u, w, e); /* a plan of stages */
    if (!nmzp_is_nil(nmzp_get(req, "labels")))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"labels\" names the versions of a plan's stages (stages, split); one "
                        "job: \"as\"");
    return jobs_submit_type(project, "train", req, u, w, e);
}

int version_name_check(const char *model, const char *label, api_error *e) {
    size_t vn = strlen(model) + strlen(label) + 2;
    char *v = malloc(vn);
    int bad;
    if (!v) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf(v, vn, "%s@%s", model, label);
    bad = store_name_check("model", v, e);
    free(v);
    return bad;
}

/* (round 5e) the dataset a name of a plan's stage reads: a part it cuts, its dataset; any other, itself */
static const char *stage_part_of(const nmzp_val *req, const char *name) {
    const nmzp_val *ps = nmzp_get(nmzp_get(req, "stage"), "parts");
    size_t i;
    for (i = 0; ps && ps->type == NMZP_ARRAY && i < ps->n; i++) {
        const char *nm = nmzp_get_str(ps->items[i], "name"), *ds = nmzp_get_str(ps->items[i], "dataset");
        if (nm && ds && !strcmp(nm, name)) return ds;
    }
    return name;
}

int jobs_submit_type(const char *project, const char *type, const nmzp_val *req, const user *u, nmzp_mw *w,
                     api_error *e) {
    const char *model = nmzp_get_str(req, "model");
    const char *dataset, *validation = NULL, *norm_from = nmzp_get_str(req, "normalize_from");
    char (*sets)[NAME_N] = NULL, (*vsets)[NAME_N] = NULL;
    int n_sets = 0, n_vsets = 0, k, train = !strcmp(type, "train");
    const char *device = nmzp_get_str(req, "device"), *save = nmzp_get_str(req, "save"), *bid = nmzp_get_str(req, "batch");
    char path[CFG_PATH], format[16], labels[CFG_PATH], storage[8];
    int64_t version;
    nmz_train_opts probe = nmz_train_defaults();
    nmzp_buf body;
    nmzp_mw bw;
    job *j;
    long long max_epochs;
    const nmzp_val *tv = nmzp_get(req, "tags");
    const char *as = nmzp_get_str(req, "as");
    const char *into = nmzp_get_str(req, "output_model"); /* trains a copy of the model, named this */
    int copied = 0;
    if (!model) return api_fail(e, NMZP_E_BAD_REQUEST, "\"model\" and \"dataset\" are required");
    if (into && (!train || !store_model_name_valid(into) || strchr(into, '@')))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"output_model\" names the new model a training job trains (a model's "
                        "name, not a saved version)");
    if (into && !strcmp(into, model))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"output_model\" is %s itself: leave it out to train %s", model, model);
    if (into && store_model_exists(project, into))
        return api_fail(e, NMZP_E_CONFLICT, "model %s exists: name a new model, or train %s itself", into, into);
    if (train && !into && strchr(model, '@'))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s is a saved version: it is read-only; train the model itself, or a "
                        "copy of it (output_model)", model);
    if (as && (!train || !nmzp_name_valid(as)))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"as\" names the version a training job saves (a name)");
    if (as && version_name_check(into ? into : model, as, e)) return -1;
    { /* a plan's stage (the server's plans set it), the sample */
        const nmzp_val *st = nmzp_get(req, "stage");
        const char *sm = nmzp_get_str(req, "sample");
        long long sk = 0, n = 0, sl = 0;
        double f = 0, sp = 0;
        if (!nmzp_is_nil(st) &&
            (!train || !nmzp_get_int(st, "k", &sk) || !nmzp_get_int(st, "n", &n) || sk < 1 || sk > n || n > INT_MAX ||
             (nmzp_get(st, "schedule_span") && (!nmzp_get_num(st, "schedule_from", &f) ||
                                                 !nmzp_get_num(st, "schedule_span", &sp) || f < 0 || !(sp > 0) ||
                                                 f + sp > 1.000001))))
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"stage\" is {\"k\", \"n\"} (stage k of n) and its share of the plan's "
                            "schedule {\"schedule_from\", \"schedule_span\"} (fractions, within 0..1)");
        if (!nmzp_is_nil(nmzp_get(st, "parts")) && !t_plan_making) /* (round 5e) */
            return api_fail(e, NMZP_E_BAD_REQUEST, "a stage's \"parts\" are the server's: the parts a plan cuts");
        /* (a training job's; an importance job's "sample" is its rows, read with its options). (2.3.0) Of any length:
         * the prime was at most 4000 bytes, and the sample 4000 characters */
        if (train && !nmzp_is_nil(nmzp_get(req, "sample")) && (!sm || !nmzp_get(req, "sample")->len))
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"sample\" is the text a training job continues after each epoch "
                            "(one or more bytes)");
        if (train && nmzp_get(req, "sample_length") && (!sm || !nmzp_get_int(req, "sample_length", &sl) || sl < 1))
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"sample_length\" is with \"sample\": 1 or more characters");
    }
    { /* "tags": names (2.3.0: any number, of any length; it was at most 4 of up to 24 characters) */
        long long ce = -1;
        /* (2.3.0) checkpoint_every and checkpoint_minutes: any int (they were at most 100000) */
        if (nmzp_get(req, "checkpoint_every") &&
            (!train || !nmzp_get_int(req, "checkpoint_every", &ce) || ce < 0 || ce > INT_MAX))
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"checkpoint_every\" is for training jobs: an int, 0 or more epochs");
        if (nmzp_get(req, "checkpoint_minutes") &&
            (!train || !nmzp_get_int(req, "checkpoint_minutes", &ce) || ce < 0 || ce > INT_MAX))
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"checkpoint_minutes\" is for training jobs: an int, 0 or more minutes");
        if (nmzp_get(req, "checkpoint_batches") &&
            (!train || !nmzp_get_int(req, "checkpoint_batches", &ce) || ce < 0)) /* (2.3.0: any; it was 10^9 at most) */
            return api_fail(e, NMZP_E_BAD_REQUEST,
                            "\"checkpoint_batches\" is for training jobs: an int, 0 or more mini-batches");
        size_t t;
        if (!nmzp_is_nil(tv)) {
            if (tv->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "\"tags\" is an array of names");
            for (t = 0; t < tv->n; t++)
                if (!nmzp_str(tv->items[t]) || !nmzp_name_valid(nmzp_str(tv->items[t])))
                    return api_fail(e, NMZP_E_BAD_REQUEST, "a tag is a name (letters, digits, - _ .)");
        }
    }
    if (request_sets(req, &sets, &n_sets, e)) return -1;
    if (!train && n_sets > 1) {
        free(sets);
        free(vsets);
        return api_fail(e, NMZP_E_BAD_REQUEST, "jobs.%s takes one dataset", type);
    }
    if (request_vsets(req, &vsets, &n_vsets, e)) return free(sets), -1;
    if (n_vsets > 1 && !train) {
        free(sets);
        free(vsets);
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"validations\" is for training jobs");
    }
    if (n_vsets) validation = vsets[0];
    for (k = 0; k < n_vsets; k++) /* checked now; the job reads them from its request */
        if (store_dataset_files(project, vsets[k], path, sizeof path, format, sizeof format, labels, sizeof labels, e)) {
            free(sets);
        free(vsets);
            return -1;
        }
    dataset = sets[0];
    if (!store_model_name_valid(model) || (validation && !nmzp_name_valid(validation)) || (norm_from && !nmzp_name_valid(norm_from))) {
        free(sets);
        free(vsets);
        return api_fail(e, NMZP_E_INVALID_NAME, "a model or dataset name is not valid");
    }
    if (!device) device = g_srv.cfg.backend;
    if (strcmp(device, "auto") && strcmp(device, "cpu") && strcmp(device, "cuda"))
        return free(sets), free(vsets), api_fail(e, NMZP_E_BAD_REQUEST, "device must be auto, cpu or cuda");
    { /* checked now, applied by the worker */
        const nmzp_val *gd = nmzp_get(req, "gpu_driver");
        nmz_gpu_driver d;
        if (gd && !nmzp_is_nil(gd) && (!nmzp_get_str(req, "gpu_driver") || nmz_gpu_driver_parse(nmzp_get_str(req, "gpu_driver"), &d) != NMZ_OK))
            return free(sets), free(vsets), api_fail(e, NMZP_E_BAD_REQUEST, "gpu_driver is native or cudnn");
    }
    if (!strcmp(device, "cuda") && !g_srv.cuda_usable)
        return free(sets), free(vsets), api_fail(e, NMZP_E_UNAVAILABLE, "the cuda device is not available on this server: %s", g_srv.cuda_reason ? g_srv.cuda_reason : "");
    if (!save) save = g_srv.cfg.default_save;
    if (strcmp(save, "server") && strcmp(save, "client")) return free(sets), free(vsets), api_fail(e, NMZP_E_BAD_REQUEST, "save must be server or client");
    if (!strcmp(save, "server") ? !g_srv.cfg.allow_server : !g_srv.cfg.allow_client)
        return free(sets), free(vsets), api_fail(e, NMZP_E_SAVE_NOT_ALLOWED, "this server does not allow save=%s", save);
    {
        int64_t keep;
        if (work_keep_alive(req, project, u->name, &keep, e)) {
            free(sets);
        free(vsets);
            return -1;
        }
    }
    if (store_model_file(project, model, path, sizeof path, &version, storage, e)) {
        free(sets);
        free(vsets);
        return -1;
    }
    for (k = 0; k < n_sets; k++)
        if (store_dataset_files(project, stage_part_of(req, sets[k]), path, sizeof path, format, sizeof format, labels,
                                sizeof labels, e)) { /* (round 5e: a stage's part, its dataset) */
            free(sets);
        free(vsets);
            return -1;
        }
    if (train && !nmzp_is_nil(nmzp_get(req, "health_rows"))) { /* (round 6a: count-options) the collapse checks' rows */
        long long hr = 0;
        if (!nmzp_get_int(req, "health_rows", &hr) || hr < 1)
            return free(sets), free(vsets), api_fail(e, NMZP_E_BAD_REQUEST, "\"health_rows\" is an int of at least 1");
    }
    if (train && store_model_image_output(project, model)) { /* as the job would, before it is queued */
        double noise = 0;
        if (!nmzp_get_num(req, "noise", &noise) || !(noise > 0))
            return free(sets), free(vsets), api_fail(e, NMZP_E_INVALID_ARGUMENT, WORK_NOISE_NEEDED, "trains on");
    }
    if ((norm_from && store_dataset_files(project, norm_from, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) ||
        (train && work_options(req, &probe, e))) { /* the options are checked now, applied by the worker */
        nmz_train_opts_free(&probe); /* (2.3.0's round 5d: the steps it parsed are its own) */
        free(sets);
        free(vsets);
        return -1;
    }
    nmz_train_opts_free(&probe); /* (its numbers stay readable: max_epochs below) */
    max_epochs = settings_int(project, u->name, SET_MAX_EPOCHS);
    if (nmzp_get(nmzp_get(req, "options"), "epochs") && probe.max_epochs > max_epochs)
        return free(sets), free(vsets), api_fail(e, NMZP_E_INVALID_ARGUMENT, "epochs %d is more than project %s allows (max_epochs %lld)", probe.max_epochs,
                        project, max_epochs);
    if (!strcmp(device, "cuda")) {
        long long gm = settings_int(project, u->name, SET_GPU_MINUTES);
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
                return free(sets), free(vsets), api_fail(e, NMZP_E_BUDGET_EXCEEDED,
                                "today's GPU minutes (gpu_minutes_per_day %lld) are used up for %s or project %s: use device "
                                "auto (the CPU) or wait for tomorrow (UTC)",
                                gm, u->name, project);
        }
    }
    if (into) { /* the copy the job trains, made now: what is queued after it on that model starts from its result */
        if (api_copy_model(project, model, into, u, save, 0, NULL, e) || store_model_version(project, into, &version)) {
            free(sets);
            free(vsets);
            return -1;
        }
        copied = 1;
    }
    if (!(j = calloc(1, sizeof *j))) {
        free(sets);
        free(vsets);
        if (copied) undo_copy(project, into, u);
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
    job_extras(j, req);
    snprintf(j->project, sizeof j->project, "%s", project);
    snprintf(j->owner, sizeof j->owner, "%s", u->name);
    j->owner_perms = u->perms;
    j->owner_legacy = u->legacy;
    snprintf(j->model, sizeof j->model, "%s", into ? into : model);
    snprintf(j->from_model, sizeof j->from_model, "%s", into ? model : "");
    snprintf(j->dataset, sizeof j->dataset, "%s", dataset);
    snprintf(j->validation, sizeof j->validation, "%s", validation ? validation : "");
    snprintf(j->device_req, sizeof j->device_req, "%s", device);
    snprintf(j->save, sizeof j->save, "%s", save);
    if (!j->n_parts) sets_sha(project, j->sets, j->n_sets, j->dataset_sha); /* a multi-file run: the hash of their hashes */
    if (n_vsets) sets_sha(project, vsets, n_vsets, j->validation_sha); /* several: the hash of their hashes */
    j->vsets = vsets;
    j->n_vsets = n_vsets;
    vsets = NULL;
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
            if (copied) undo_copy(project, into, u);
            return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s in project %s", bid, project);
        }
        snprintf(j->batch_id, sizeof j->batch_id, "%s", bid);
    }
    if (!nmzp_is_nil(tv) && tv->n) { /* comma-separated, in memory of their own */
        nmzp_buf tb;
        size_t t;
        int bad = 0;
        nmzp_buf_init(&tb);
        for (t = 0; t < tv->n && !bad; t++) bad = nmzp_buf_printf(&tb, "%s%s", t ? "," : "", nmzp_str(tv->items[t]));
        if (bad || nmzp_buf_add(&tb, "", 1)) {
            plat_unlock(&g_mu);
            nmzp_buf_free(&tb);
            free_job(j);
            if (copied) undo_copy(project, into, u);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
        j->tags = tb.data; /* (NUL-terminated: the buffer's own) */
    }
    snprintf(j->as, sizeof j->as, "%s", as ? as : "");
    {
        long long ce;
        j->ckpt_every = train ? (nmzp_get_int(req, "checkpoint_every", &ce) ? (int)ce : g_srv.cfg.checkpoint_every) : 0;
        j->ckpt_minutes =
            train ? (nmzp_get_int(req, "checkpoint_minutes", &ce) ? (int)ce : g_srv.cfg.checkpoint_minutes) : 0;
        j->ckpt_batches =
            train ? (nmzp_get_int(req, "checkpoint_batches", &ce) ? ce : g_srv.cfg.checkpoint_batches) : 0;
    }
    {
        int state;
        if (place(j, &state, e)) { /* the queue, or held for it (a batch's job past its limits) */
            plat_unlock(&g_mu);
            free_job(j);
            if (copied) undo_copy(project, into, u);
            return -1;
        }
        j->state = state;
    }
    j->seq = ++g_seq;
    j->order = (double)j->seq;
    j->plan_making = t_plan_making;
    snprintf(j->id, sizeof j->id, "j%" PRId64, j->seq);
    { /* (2.3.0) an ID.progress of an earlier job of this id (an older server deleted that job and left it): gone
       * before this job's first ID.json, so a restart never reads it as this job */
        char pp[CFG_PATH];
        if (!job_file(j->id, ".progress", pp, sizeof pp)) plat_remove(pp);
    }
    if (hold(j, e)) { /* a job that will write the model claims it (one writer at a time) */
        snprintf(e->job, sizeof e->job, "%s", j->id);
        plat_unlock(&g_mu);
        free_job(j);
        if (copied) undo_copy(project, into, u);
        return -1;
    }
    if (j->n_parts) { /* (round 5e) its parts are registered now: their content by their names */
        char scope[24];
        store_part_scope(j->id, scope);
        sets_sha(project, j->sets, j->n_sets, j->dataset_sha);
        store_part_scope(scope, NULL);
    }
    j->next = g_jobs;
    g_jobs = j;
    push_state(j, "state");
    job_object(j, w);
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
    return 0;
}

/* (round 6d) a collect job: the file uploaded for collections.upload, cut into chunks, each embedded by the
 * collection's model and added to it, in the job queue as the other jobs (its device, its progress in bytes, a
 * cancel keeps the chunks added, a restart goes on after them) */
int jobs_submit_collect(const char *project, const nmzp_val *req, const user *u, const char *model, const char *file,
                        nmzp_mw *w, api_error *e) {
    const char *device = nmzp_get_str(req, "device"), *coll = nmzp_get_str(req, "name");
    char path[CFG_PATH], storage[8], in[CFG_PATH], tmp[CFG_PATH];
    int64_t version;
    nmzp_buf body;
    nmzp_mw bw;
    job *j;
    long long size = plat_file_size(file);
    if (!coll) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (the collection's) is required");
    if (!device) device = g_srv.cfg.backend;
    if (strcmp(device, "auto") && strcmp(device, "cpu") && strcmp(device, "cuda"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "device must be auto, cpu or cuda");
    if (!strcmp(device, "cuda") && !g_srv.cuda_usable)
        return api_fail(e, NMZP_E_UNAVAILABLE, "the cuda device is not available on this server: %s",
                        g_srv.cuda_reason ? g_srv.cuda_reason : "");
    if (store_model_file(project, model, path, sizeof path, &version, storage, e)) return -1;
    if (!(j = calloc(1, sizeof *j))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf(j->type, sizeof j->type, "collect");
    nmzp_buf_init(&body);
    nmzp_mw_init(&bw, &body);
    nmzp_mw_val(&bw, req);
    if (nmzp_mw_done(&bw)) {
        nmzp_buf_free(&body);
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
    snprintf(j->collection, sizeof j->collection, "%s", coll);
    snprintf(j->device_req, sizeof j->device_req, "%s", device);
    snprintf(j->save, sizeof j->save, "server");
    j->model_version = version;
    j->created = nmzp_now();
    j->attempt = 1;
    j->vloss = j->vacc = j->acc = NAN;
    j->co.size = size > 0 ? size : 0;
    j->co.line = 1;
    j->co.next_id = -1; /* (set when it starts) */
    j->prog_total = j->co.size;
    { /* into the jobs' folder first (another disk: copied), outside the lock; then named for the job */
        unsigned char rnd[8];
        char hex[17], nm[40];
        nmzp_random(rnd, sizeof rnd);
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(nm, sizeof nm, "collect-%s.in.tmp", hex);
        if (plat_join(tmp, sizeof tmp, g_srv.cfg.jobs_dir, nm) ||
            (plat_rename_replace(file, tmp) && (nmz_file_copy(file, tmp, 0) != NMZ_OK || plat_remove(file)))) {
            plat_remove(tmp);
            free_job(j);
            return api_fail(e, NMZP_E_INTERNAL, "cannot keep the uploaded file for its job");
        }
    }
    plat_lock(&g_mu);
    {
        int state;
        if (place(j, &state, e)) {
            plat_unlock(&g_mu);
            plat_remove(tmp);
            free_job(j);
            return -1;
        }
        j->state = state;
    }
    j->seq = ++g_seq;
    j->order = (double)j->seq;
    snprintf(j->id, sizeof j->id, "j%" PRId64, j->seq);
    {
        char pp[CFG_PATH];
        if (!job_file(j->id, ".progress", pp, sizeof pp)) plat_remove(pp);
    }
    if (job_file(j->id, ".in", in, sizeof in) || plat_rename_replace(tmp, in)) {
        plat_remove(tmp);
        plat_unlock(&g_mu);
        free_job(j);
        return api_fail(e, NMZP_E_INTERNAL, "cannot keep the uploaded file for its job");
    }
    j->disk[JOB_INPUT] = j->co.size;
    if (hold(j, e)) {
        snprintf(e->job, sizeof e->job, "%s", j->id);
        plat_remove(in);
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

int jobs_collection_writer(const char *project, const char *name, char *id, size_t n) {
    job *j;
    int found = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next) /* (newest first: the oldest one waiting or running is the last seen) */
        if ((WAITING(j) || WORKING(j)) && !strcmp(j->type, "collect") && !strcmp(j->project, project) &&
            !strcmp(j->collection, name) && (!found || WORKING(j))) {
            snprintf(id, n, "%s", j->id);
            found = 1;
        }
    plat_unlock(&g_mu);
    return found;
}

int jobs_collection_users(const char *project, const char *name, nmzp_mw *w) {
    job *j;
    int n = 0;
    plat_lock(&g_mu);
    if (w) {
        nmzp_mw_key(w, "jobs");
        nmzp_mw_arr(w);
    }
    for (j = g_jobs; j; j = j->next)
        if ((WAITING(j) || WORKING(j)) && !strcmp(j->type, "collect") && !strcmp(j->project, project) &&
            !strcmp(j->collection, name)) {
            if (w) nmzp_mw_str(w, j->id);
            n++;
        }
    if (w) nmzp_mw_end_arr(w);
    plat_unlock(&g_mu);
    return n;
}

int jobs_json(const char *id, int history, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int ok;
    plat_lock(&g_mu);
    j = find(id);
    ok = j && visible(j, u);
    if (ok && history) { /* the job's object with its epochs' events, as "history" */
        nmzp_buf b;
        nmzp_mw o;
        int k;
        nmzp_buf_init(&b);
        nmzp_mw_init(&o, &b);
        job_object(j, &o);
        if (nmzp_mw_done(&o)) {
            nmzp_buf_free(&b);
            job_object(j, w);
        } else {
            nmzp_mw_map(w);
            nmzp_mw_members(w, b.data, b.len);
            nmzp_mw_key(w, "history");
            nmzp_mw_arr(w);
            for (k = 0; k < j->n_ev; k++)
                if (!strcmp(j->ev[k].type, "epoch")) nmzp_mw_raw(w, j->ev[k].data, j->ev[k].n);
            nmzp_mw_end_arr(w);
            nmzp_mw_end_map(w);
            nmzp_buf_free(&b);
        }
    } else if (ok) {
        job_object(j, w);
    }
    plat_unlock(&g_mu);
    if (!ok) snprintf(e->job, sizeof e->job, "%.23s", id);
    return ok ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no job %s (it may have been forgotten after keep_finished_hours)", id);
}

/* a page of jobs, newest first: in project (NULL = every project u sees), with state, batch, owner */
/* tag is one of the job's tags */
int has_tag(const job *j, const char *tag) {
    size_t n = strlen(tag);
    const char *p = JT(j->tags);
    while (*p) {
        const char *c = strchr(p, ',');
        size_t len = c ? (size_t)(c - p) : strlen(p);
        if (len == n && !strncmp(p, tag, n)) return 1;
        p += len + (c ? 1 : 0);
    }
    return 0;
}

int jobs_list_json(const char *project, const char *state, const char *batch_id, const char *owner, const char *tag,
                   const char *cursor, int64_t limit, int narrow, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    nmzp_buf one;
    nmzp_mw ow;
    int64_t shown = 0, total = 0, after = 0;
    char last[24] = "";
    int more = 0;
    if (state && *state && state_of(state) == J_FAILED && strcmp(state, "failed"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "state is held, queued, preparing, running, succeeded, failed, cancelled or interrupted");
    if (cursor && (cursor[0] != 'j' || (after = atol(cursor + 1)) <= 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is an answer's \"next\"");
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    plat_lock(&g_mu);
    ahead_build(); /* (round 6a) each waiting job's "after", for the whole list at once */
    for (j = g_jobs; j; j = j->next) { /* newest first */
        if (project ? strcmp(j->project, project) != 0 : !visible(j, u)) continue;
        if (state && *state && strcmp(state, k_state[j->state])) continue;
        if (batch_id && strcmp(batch_id, j->batch_id)) continue;
        if (owner && strcmp(owner, j->owner)) continue;
        if (tag && *tag && !has_tag(j, tag)) continue;
        total++;
        if (after && j->seq >= after) continue;
        if (shown == limit) {
            more = 1;
            continue;
        }
        if (!narrow) {
            job_object(j, w);
        } else { /* (2.3.0) a client before 2.3 gets the list: a job with a size past 2^31-1 without that size */
            size_note n;
            api_size_take(NULL); /* (none before: the answer so far has no size) */
            nmzp_buf_init(&one);
            nmzp_mw_init(&ow, &one);
            job_object(j, &ow);
            api_size_take(&n);
            if (n.key) {
                nmzp_buf_clear(&one);
                nmzp_mw_init(&ow, &one);
                api_size_leave_out(1);
                job_object(j, &ow);
                api_size_leave_out(0);
                api_size_take(NULL);
            }
            api_size_note_free(&n);
            if (nmzp_mw_done(&ow)) w->bad = 1; /* (out of memory: the answer says so) */
            else nmzp_mw_raw(w, one.data, one.len);
            nmzp_buf_free(&one);
        }
        snprintf(last, sizeof last, "%s", j->id);
        shown++;
    }
    g_ahead_on = 0;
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
        if (WAITING(j)) finish(j, J_CANCELLED); /* queued or held: it ends now, never having run */
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote("cancel requested"), log_quote(u->name));
        job_object(j, w);
        promote();                    /* a place in the queue may be free: the oldest held job takes it */
        plat_cond_broadcast(&g_work); /* (the workers may all be busy: promote here, not only when one is idle) */
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

/* jobs.pause (1), jobs.resume (0) */
int jobs_pause(const char *id, int pause, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int r = 0;
    snprintf(e->job, sizeof e->job, "%.23s", id);
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    else if (!may_manage(j, u)) r = api_fail(e, NMZP_E_FORBIDDEN, "the job %s belongs to %s", id, j->owner);
    else if (!WAITING(j))
        r = api_fail(e, NMZP_E_CONFLICT, "the job %s is %s: only a waiting job is %s%s", id,
                     j->state == J_INTERRUPTED ? "interrupted" : k_state[j->state], pause ? "paused" : "resumed",
                     pause && WORKING(j) ? " (`jobs cancel` stops a running one)" : "");
    else if (!pause && !j->paused) r = api_fail(e, NMZP_E_CONFLICT, "the job %s is not paused", id);
    else {
        j->paused = pause;
        job_text(&j->refused, NULL);
        if (!pause) job_text(&j->waiting, NULL);
        else job_text(&j->waiting, "paused (`jobs resume %s` lets it start)", j->id);
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote(pause ? "paused" : "resumed"), log_quote(u->name));
        push_state(j, "state");
        job_object(j, w);
        plat_cond_broadcast(&g_work);
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

/* jobs.move: before the waiting job `before`, or before every waiting job (before NULL) */
int jobs_move(const char *id, const char *before, const user *u, nmzp_mw *w, api_error *e) {
    job *j, *b = NULL, *k;
    int r = 0;
    snprintf(e->job, sizeof e->job, "%.23s", id);
    plat_lock(&g_mu);
    j = find(id);
    if (before) b = find(before);
    if (!j || !visible(j, u)) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    else if (before && (!b || !visible(b, u))) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", before);
    else if (!may_manage(j, u)) r = api_fail(e, NMZP_E_FORBIDDEN, "the job %s belongs to %s", id, j->owner);
    else if (!WAITING(j)) r = api_fail(e, NMZP_E_CONFLICT, "the job %s is %s: only a waiting job moves", id, k_state[j->state]);
    else if (b && !WAITING(b))
        r = api_fail(e, NMZP_E_CONFLICT, "the job %s is %s: a job moves before a waiting one", before, k_state[b->state]);
    else if (b == j) r = api_fail(e, NMZP_E_BAD_REQUEST, "a job does not move before itself");
    else {
        double lo = -1e300, hi = 1e300;
        if (b) { /* between b and the waiting job just before it */
            hi = b->order;
            for (k = g_jobs; k; k = k->next)
                if (k != j && WAITING(k) && k->order < hi && k->order > lo) lo = k->order;
            j->order = lo > -1e300 ? (lo + hi) / 2 : hi - 1;
        } else {
            for (k = g_jobs; k; k = k->next)
                if (k != j && WAITING(k) && k->order < hi) hi = k->order;
            if (hi < j->order) j->order = hi - 1;
        }
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote(b ? "moved before a job" : "moved first"),
                 log_quote(u->name));
        push_state(j, "state");
        job_object(j, w);
        plat_cond_broadcast(&g_work);
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

/* the bytes of owner's jobs' files (the job, its events, a predict job's rows); with w, each job as an item */
/* (round 5e) does an active job read the dataset (its parts' datasets too) */
static int job_reads(const job *j, const char *name) {
    int k;
    if (!strcmp(j->dataset, name) || !strcmp(j->validation, name) || !strcmp(j->norm_from, name)) return 1;
    for (k = 0; k < j->n_sets; k++)
        if (!strcmp(j->sets[k], name)) return 1;
    for (k = 0; k < j->n_vsets; k++)
        if (!strcmp(j->vsets[k], name)) return 1;
    for (k = 0; k < j->n_parts; k++)
        if (!strcmp(j->parts[k].dataset, name)) return 1;
    return 0;
}

int jobs_dataset_users(const char *project, const char *name, nmzp_mw *w) {
    job *j;
    char *batches = NULL;
    size_t bn = 0;
    int n = 0;
    plat_lock(&g_mu);
    if (!w) {
        for (j = g_jobs; j; j = j->next)
            n += (WAITING(j) || WORKING(j)) && !strcmp(j->project, project) && (!name || job_reads(j, name));
        plat_unlock(&g_mu);
        return n;
    }
    nmzp_mw_key(w, "jobs");
    nmzp_mw_arr(w);
    for (j = g_jobs; j; j = j->next)
        if ((WAITING(j) || WORKING(j)) && !strcmp(j->project, project) && (!name || job_reads(j, name))) {
            nmzp_mw_str(w, j->id);
            n++;
            if (j->batch_id[0]) { /* ",b1,b2," */
                char key[32];
                snprintf(key, sizeof key, ",%s,", j->batch_id);
                if (!batches || !strstr(batches, key)) {
                    char *nb = realloc(batches, bn + strlen(key) + 1);
                    if (nb) {
                        batches = nb;
                        bn += (size_t)sprintf(batches + bn, "%s", bn ? key + 1 : key);
                    }
                }
            }
        }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "batches");
    nmzp_mw_arr(w);
    {
        const char *p = batches ? batches + 1 : NULL;
        while (p && *p) {
            const char *c = strchr(p, ',');
            if (c && c > p) nmzp_mw_strn(w, p, (size_t)(c - p));
            p = c ? c + 1 : NULL;
        }
    }
    nmzp_mw_end_arr(w);
    plat_unlock(&g_mu);
    free(batches);
    return n;
}

int jobs_project_active(const char *project, char id[24]) {
    job *j;
    int n = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next)
        if ((WAITING(j) || WORKING(j)) && !strcmp(j->project, project)) {
            if (!n) snprintf(id, 24, "%s", j->id);
            n++;
        }
    plat_unlock(&g_mu);
    return n;
}

int jobs_dataset(const char *id, const char *project, char out[NAME_N]) {
    job *j;
    plat_lock(&g_mu);
    j = id && *id ? find(id) : NULL;
    snprintf(out, NAME_N, "%s", j && !strcmp(j->project, project) && !strcmp(j->type, "train") ? j->dataset : "");
    plat_unlock(&g_mu);
    return out[0] ? 0 : -1;
}

/* the jobs' files (their sizes as kept in each job: no file is read) */
/* (round 6a) the latest time a job of the project was submitted, started or finished (0: none) */
long long jobs_project_last(const char *project) {
    job *j;
    long long last = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->project, project)) continue;
        if (j->created > last) last = j->created;
        if (j->started > last) last = j->started;
        if (j->finished > last) last = j->finished;
    }
    plat_unlock(&g_mu);
    return last;
}

long long jobs_usage(const char *project, const char *owner, nmzp_mw *w) {
    job *j;
    long long total = 0;
    int k;
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next) {
        long long size = 0;
        if ((owner && strcmp(j->owner, owner)) || (project && strcmp(j->project, project))) continue;
        for (k = 0; k < JOB_FILES; k++) size += j->disk[k];
        total += size;
        if (w) {
            nmzp_mw_map(w);
            nmzp_mw_kstr(w, "kind", "job");
            nmzp_mw_kstr(w, "project", j->project);
            nmzp_mw_kstr(w, "name", j->id);
            nmzp_mw_kint(w, "size", size);
            nmzp_mw_end_map(w);
        }
    }
    plat_unlock(&g_mu);
    return total;
}

/* what a retry sets again: it runs from the start */
static void retry_reset(job *j) {
    j->attempt++;
    j->cancel = j->interrupt = 0;
    j->started = j->finished = 0;
    j->epoch = j->batch = 0;
    j->batches_done = 0;
    j->resume_epoch = 0; /* a retry runs from the start */
    j->resume_batch = 0;
    j->prog_done = j->prog_total = 0;
    j->setup_s = 0;
    j->has_result = 0;
    j->retry_alone = 0;
    j->restarted = 0; /* (2.3.0) from the start, whatever its model's file holds */
    j->output_model[0] = j->err_code[0] = j->device[0] = '\0';
    j->vloss = j->vacc = j->acc = NAN;
}

/* (2.3.0) for a client without wide_sizes: the job as the retry makes it (not as it is: a run's sizes go) has no
 * size past 2^31-1, or payload_too_large, before anything changes */
static int retry_fits(const job *j, api_error *e) {
    job *c = malloc(sizeof *c);
    nmzp_buf b;
    nmzp_mw w;
    int r;
    if (!c) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    *c = *j; /* (a copy read once: what it points to stays the job's) */
    retry_reset(c);
    c->state = J_QUEUED;
    c->n_samples = c->cap_samples = 0;
    c->samples = NULL;
    c->refused = c->err_msg = NULL;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    job_object(c, &w);
    nmzp_buf_free(&b);
    free(c);
    r = api_commit_check(NULL, e);
    api_size_take(NULL);
    return r;
}

/* (round 6d) what a collect job lacks to run again (its uploaded file, its collection), NULL for nothing */
static const char *collect_gone(const job *j) {
    colls_meta m;
    char p[CFG_PATH];
    if (colls_meta_read(j->project, j->collection, &m)) return "its collection is gone";
    colls_meta_free(&m);
    if (job_file(j->id, ".in", p, sizeof p) || !plat_exists(p)) return "its file is gone (a job keeps it until it succeeds)";
    return NULL;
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
        r = api_fail(e, NMZP_E_CONFLICT, "the job %s %s %s: only a failed, cancelled or interrupted job is retried", id,
                     j->state == J_SUCCEEDED ? "has" : "is", k_state[j->state]);
    else if (!strcmp(j->type, "collect") && collect_gone(j)) /* (round 6d) its file and its collection, still there */
        r = api_fail(e, NMZP_E_CONFLICT, "the job %s cannot run again: %s", id, collect_gone(j));
    else if (!(r = retry_fits(j, e)) && !(r = place(j, &placed, e)) && !(r = hold(j, e))) {
        /* queued, or held when its batch is past the limits */
        int64_t version;
        j->state = placed;
        retry_reset(j);
        drop_samples(j);
        job_text(&j->refused, NULL);
        job_text(&j->err_msg, NULL);
        if (!store_model_version(j->project, j->model, &version)) j->model_version = version;
        {
            char scope[24];
            store_part_scope(j->id, scope); /* (round 5e) its parts by their names */
            if (j->n_sets > 1) sets_sha(j->project, j->sets, j->n_sets, j->dataset_sha);
            else store_dataset_sha(j->project, j->dataset, j->dataset_sha);
            if (j->n_vsets) sets_sha(j->project, j->vsets, j->n_vsets, j->validation_sha);
            else if (j->validation[0]) store_dataset_sha(j->project, j->validation, j->validation_sha);
            store_part_scope(scope, NULL);
        }
        free_events(j); /* a new run: its events start again (a subscriber asks from "after": 0) */
        {
            char p[CFG_PATH];
            if (!job_file(j->id, ".events", p, sizeof p)) plat_remove(p);
            j->disk[JOB_EVENTS] = 0;
        }
        push_state(j, "state");
        log_line(LOG_INFO, "job", "id=%s attempt=%" PRId64 " message=%s user=%s", id, j->attempt, log_quote("retried"), log_quote(u->name));
        job_object(j, w);
        plat_cond_broadcast(&g_work);
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

int jobs_model_file(const char *id, const user *u, char *project, size_t pn, char *name, size_t nn, char *path, size_t n,
                    int64_t *version, api_error *e) {
    job *j;
    char out[NAME_N] = "", proj[NAME_N] = "";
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
    promote(); /* once a minute too: a setting raised meanwhile (max_queued_jobs) lets held jobs in */
    while (*pp) {
        job *j = *pp;
        if (g_srv.cfg.keep_finished_hours > 0 && j->finished && !j->watchers && !WAITING(j) && !WORKING(j) &&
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
            if (!any && g_srv.cfg.keep_finished_hours > 0 && now > b->created + (long long)g_srv.cfg.keep_finished_hours * 3600) {
                char p[CFG_PATH];
                if (!job_file(b->id, ".batch.json", p, sizeof p)) plat_remove(p);
                *pb = b->next;
                free(b->label);
                free(b);
                continue;
            }
            pb = &b->next;
        }
    }
    plat_unlock(&g_mu);
}
