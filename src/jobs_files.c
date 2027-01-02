/* jobs_files.c — the queue on disk (jobs.c): a job's ID.json and ID.events,
 * a batch's ID.batch.json, and reading a job's request back. */
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"
#include "jobs_internal.h"

/* --------------------------------------------------------------- files */

int job_file(const char *id, const char *ext, char *out, size_t n) {
    char *f = str_printf("%s%s", id, ext); /* (2.3.0: whole; it was cut at 47 characters) */
    int r = f ? plat_join(out, n, g_srv.cfg.jobs_dir, f) : -1;
    free(f);
    return r;
}

static void hexs(nmzp_jw *w, const char *k, const unsigned char *p, size_t n) {
    char *h = malloc(n * 2 + 1);
    if (!h) return;
    nmzp_hex(p, n, h);
    nmzp_jw_kstr(w, k, h);
    free(h);
}

unsigned char *unhex(const char *h, size_t *n) {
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
int request_sets(const nmzp_val *req, char (**out)[NAME_N], int *n, api_error *e) {
    const nmzp_val *a = nmzp_get(req, "datasets");
    const char *one = nmzp_get_str(req, "dataset");
    size_t k;
    *out = NULL;
    *n = 0;
    if (!nmzp_is_nil(a)) {
        if (one) return api_fail(e, NMZP_E_BAD_REQUEST, "\"dataset\" or \"datasets\", not both");
        if (a->type != NMZP_ARRAY || a->n < 1 || a->n > INT_MAX) /* (2.3.0: any number; it was 10000 at most) */
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"datasets\" is an array of one or more dataset names");
        if (!(*out = calloc(a->n, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        for (k = 0; k < a->n; k++) {
            const char *nm = nmzp_str(nmzp_at(a, k));
            if (!nm || !nmzp_name_valid(nm)) {
                free(*out);
                *out = NULL;
                return api_fail(e, NMZP_E_INVALID_NAME, "datasets[%zu] is not a valid dataset name", k);
            }
            if (store_name_check("dataset", nm, e)) return free(*out), *out = NULL, -1; /* (2.3.0: any length) */
            snprintf((*out)[k], sizeof (*out)[k], "%s", nm);
        }
        *n = (int)a->n;
        return 0;
    }
    if (!one) return api_fail(e, NMZP_E_BAD_REQUEST, "\"dataset\" (or \"datasets\") is required");
    if (!nmzp_name_valid(one)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", one);
    if (store_name_check("dataset", one, e)) return -1; /* (2.3.0) any length its files take: it was 64 */
    if (!(*out = calloc(1, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf((*out)[0], sizeof (*out)[0], "%s", one);
    *n = 1;
    return 0;
}

/* the validation datasets a request names: "validations" (an array of names) or "validation", or none
 * (*n 0); 0 = ok */
int request_vsets(const nmzp_val *req, char (**out)[NAME_N], int *n, api_error *e) {
    const nmzp_val *a = nmzp_get(req, "validations");
    const char *one = nmzp_get_str(req, "validation");
    size_t k;
    *out = NULL;
    *n = 0;
    if (!nmzp_is_nil(a)) {
        if (one) return api_fail(e, NMZP_E_BAD_REQUEST, "\"validation\" or \"validations\", not both");
        if (a->type != NMZP_ARRAY || a->n < 1 || a->n > INT_MAX) /* (2.3.0: any number; it was 64 at most) */
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"validations\" is an array of one or more dataset names");
        if (!(*out = calloc(a->n, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        for (k = 0; k < a->n; k++) {
            const char *nm = nmzp_str(nmzp_at(a, k));
            if (!nm || !nmzp_name_valid(nm)) {
                free(*out);
                *out = NULL;
                return api_fail(e, NMZP_E_INVALID_NAME, "validations[%zu] is not a valid dataset name", k);
            }
            if (store_name_check("dataset", nm, e)) return free(*out), *out = NULL, -1; /* (2.3.0: any length) */
            snprintf((*out)[k], sizeof (*out)[k], "%s", nm);
        }
        *n = (int)a->n;
        return 0;
    }
    if (!nmzp_get(req, "validation") || nmzp_is_nil(nmzp_get(req, "validation"))) return 0;
    if (!one || !nmzp_name_valid(one)) return api_fail(e, NMZP_E_INVALID_NAME, "\"validation\" is not a valid dataset name");
    if (store_name_check("dataset", one, e)) return -1; /* (2.3.0) any length its files take: it was 64 */
    if (!(*out = calloc(1, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf((*out)[0], sizeof (*out)[0], "%s", one);
    *n = 1;
    return 0;
}

/* the content of the training datasets in order: one dataset's SHA-256, or a
 * SHA-256 of theirs; 0 = every one exists */
int sets_sha(const char *project, char (*sets)[NAME_N], int n, char out[65]) {
    char *buf;
    int k;
    out[0] = '\0';
    if (n == 1) return store_dataset_sha(project, sets[0], out);
    if (!(buf = malloc((size_t)n * 64 + 1))) return -1;
    for (k = 0; k < n; k++) {
        char one[NAME_N];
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

/* the stage of a plan and the sample a job's request asks for (submit, load) */
void job_extras(job *j, const nmzp_val *req) {
    { /* a stage of a plan: its place and its share of the plan's schedule (checked at the submission) */
        const nmzp_val *st = req ? nmzp_get(req, "stage") : NULL;
        long long k = 0, n = 0;
        double f = 0, sp = 0;
        j->stage_k = j->stage_n = 0;
        j->sched_from = j->sched_span = 0;
        free(j->parts);
        j->parts = NULL;
        j->n_parts = 0;
        { /* (round 5e) the parts it cuts: [{name, dataset, offset, bytes, header, sha256, source_sha256}] */
            const nmzp_val *ps = st ? nmzp_get(st, "parts") : NULL;
            size_t i;
            if (ps && ps->type == NMZP_ARRAY && ps->n && (j->parts = calloc(ps->n, sizeof *j->parts)) != NULL) {
                for (i = 0; i < ps->n; i++) {
                    const nmzp_val *p = ps->items[i];
                    store_part_spec *o = &j->parts[j->n_parts];
                    const char *nm = nmzp_get_str(p, "name"), *ds = nmzp_get_str(p, "dataset");
                    const char *sh = nmzp_get_str(p, "sha256"), *ss = nmzp_get_str(p, "source_sha256");
                    long long off = -1, by = -1, hd = -1;
                    if (!nm || !ds || !sh || !ss || strlen(nm) >= sizeof o->name || strlen(ds) >= sizeof o->dataset ||
                        strlen(sh) != 64 || strlen(ss) != 64 || !nmzp_get_int(p, "offset", &off) ||
                        !nmzp_get_int(p, "bytes", &by) || !nmzp_get_int(p, "header", &hd) || off < 0 || by < 0 || hd < 0)
                        continue;
                    snprintf(o->name, sizeof o->name, "%s", nm);
                    snprintf(o->dataset, sizeof o->dataset, "%s", ds);
                    snprintf(o->sha256, sizeof o->sha256, "%s", sh);
                    snprintf(o->source_sha256, sizeof o->source_sha256, "%s", ss);
                    o->offset = off;
                    o->bytes = by;
                    o->header = hd;
                    j->n_parts++;
                }
                if (!j->n_parts) {
                    free(j->parts);
                    j->parts = NULL;
                }
            }
        }
        if (st && nmzp_get_int(st, "k", &k) && nmzp_get_int(st, "n", &n) && k >= 1 && k <= n && n <= INT_MAX) {
            j->stage_k = (int)k;
            j->stage_n = (int)n;
            if (nmzp_get_num(st, "schedule_from", &f) && nmzp_get_num(st, "schedule_span", &sp) && f >= 0 && sp > 0 &&
                f + sp <= 1.000001) {
                j->sched_from = f;
                j->sched_span = sp;
            }
        }
    }
    { /* --sample (a training job's) */
        const nmzp_val *sm = req && !strcmp(j->type, "train") ? nmzp_get(req, "sample") : NULL;
        long long sl = 0;
        free(j->sample_prime);
        /* (round 6c) its bytes whole, a 0x00 among them: it was cut there */
        j->sample_prime = sm && sm->type == NMZP_STR ? job_memdup(sm->s, sm->len) : NULL;
        j->sample_prime_n = j->sample_prime ? sm->len : 0;
        j->sample_length = req && nmzp_get_int(req, "sample_length", &sl) && sl > 0 ? sl : JOB_SAMPLE_LENGTH;
    }
}

/* the datasets and normalize_from of a job from its request (submit, load) */
void fill_from_body(job *j) {
    nmzp_val *req = nmzp_decode_ex(j->body, j->body_n, 0, 0, NULL, 0);
    api_error e = {0};
    const char *nf;
    free(j->sets);
    j->sets = NULL;
    j->n_sets = 0;
    if (req && request_sets(req, &j->sets, &j->n_sets, &e) != 0) j->n_sets = 0;
    free(j->vsets);
    j->vsets = NULL;
    j->n_vsets = 0;
    if (req && request_vsets(req, &j->vsets, &j->n_vsets, &e) != 0) j->n_vsets = 0;
    api_error_clear(&e);
    nf = req ? nmzp_get_str(req, "normalize_from") : NULL;
    snprintf(j->norm_from, sizeof j->norm_from, "%s", nf && name_valid(nf) ? nf : "");
    if (!strcmp(j->type, "collect")) { /* (round 6d) its collection: the request's "name" */
        const char *cn = req ? nmzp_get_str(req, "name") : NULL;
        snprintf(j->collection, sizeof j->collection, "%s", cn && name_valid(cn) ? cn : "");
    }
    job_extras(j, req);
    nmzp_val_free(req);
}

static void num_j(nmzp_jw *w, const char *k, double v) {
    if (isfinite(v)) nmzp_jw_knum(w, k, v);
}

/* (round 6a) numbers, a JSON null for one that is not finite */
static void nums_j(nmzp_jw *w, const char *k, const double *v, int n) {
    int i;
    nmzp_jw_key(w, k);
    nmzp_jw_arr(w);
    for (i = 0; i < n; i++) nmzp_jw_num(w, v[i]); /* (not finite: null) */
    nmzp_jw_end_arr(w);
}

/* (2.3.0) a result's value with every digit, so that it reads back as it was (9 digits before) */
static void num17_j(nmzp_jw *w, const char *k, double v) {
    char t[40];
    if (!isfinite(v)) return;
    snprintf(t, sizeof t, "%.17g", v);
    nmzp_jw_key(w, k);
    nmzp_jw_raw(w, t);
}

static void write_record(job *j, int sync) { /* lock held */
    nmzp_buf b;
    nmzp_jw w;
    char path[CFG_PATH];
    if (job_file(j->id, sync ? ".json" : ".progress", path, sizeof path)) return;
    if (sync && j->state == J_RUNNING) plat_test_crash("job_sync", NULL); /* (tests: a running job's synced writes) */
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "id", j->id);
    nmzp_jw_kint(&w, "writes", ++j->writes);
    nmzp_jw_kstr(&w, "type", j->type);
    nmzp_jw_kint(&w, "seq", j->seq);
    nmzp_jw_kstr(&w, "project", j->project);
    nmzp_jw_kstr(&w, "batch", j->batch_id);
    nmzp_jw_kstr(&w, "tags", JT(j->tags));
    nmzp_jw_kstr(&w, "as", j->as);
    nmzp_jw_knum(&w, "order", j->order); /* a waiting job's place */
    nmzp_jw_kbool(&w, "paused", j->paused);
    if (JT(j->refused)[0]) nmzp_jw_kstr(&w, "refused", j->refused); /* (2.3.0: only for such a job) */
    nmzp_jw_kint(&w, "checkpoint_every", j->ckpt_every);
    nmzp_jw_kint(&w, "checkpoint_epoch", j->ckpt_epoch);
    nmzp_jw_kint(&w, "checkpoint_minutes", j->ckpt_minutes);
    if (j->ckpt_batches) nmzp_jw_kint(&w, "checkpoint_batches", j->ckpt_batches); /* (2.3.0: only when set) */
    if (j->restarted) nmzp_jw_kbool(&w, "restarted", 1);                          /* (2.3.0: only when set) */
    if (j->opt_reset) nmzp_jw_kbool(&w, "optimizer_reset", 1);                    /* (round 5e: only when set) */
    nmzp_jw_kint(&w, "checkpoint_batch", j->ckpt_batch);
    if (j->resumes) { /* resumed from its checkpoint after a restart */
        nmzp_jw_kint(&w, "resumes", j->resumes);
        nmzp_jw_kint(&w, "resume_epoch", j->resume_epoch);
        nmzp_jw_kint(&w, "resume_batch", j->resume_batch);
    }
    if (j->n_samples) {
        size_t k;
        nmzp_jw_key(&w, "samples");
        nmzp_jw_arr(&w);
        for (k = 0; k < j->n_samples; k++) {
            nmzp_jw_obj(&w);
            nmzp_jw_kint(&w, "epoch", j->samples[k].epoch);
            nmzp_jw_key(&w, "text"); /* (round 6b) its bytes: a 0x00 one is written \u0000 */
            nmzp_jw_strn(&w, j->samples[k].text, j->samples[k].len);
            nmzp_jw_end_obj(&w);
        }
        nmzp_jw_end_arr(&w);
    }
    if (j->run_batch) {
        nmzp_jw_kint(&w, "run_batch", j->run_batch);
        nmzp_jw_kint(&w, "run_accumulate", j->run_accumulate);
    }
    if (j->warned) { /* the collapse check's warning */
        nmzp_jw_kint(&w, "warned", j->warned);
        nmzp_jw_kint(&w, "warn_dead_units", j->wd_units);
        nmzp_jw_kint(&w, "warn_relu_units", j->wd_relu);
        nmzp_jw_kint(&w, "warn_dead_layer", j->wd_layer);
        nmzp_jw_kint(&w, "warn_dead_epoch", j->wd_epoch);
        nmzp_jw_kint(&w, "warn_constant_epoch", j->wc_epoch);
        num_j(&w, "warn_preact", j->wp_value);
        nmzp_jw_kint(&w, "warn_preact_layer", j->wp_layer);
        nmzp_jw_kint(&w, "warn_preact_epoch", j->wp_epoch);
    }
    nmzp_jw_kstr(&w, "owner", j->owner);
    nmzp_jw_kint(&w, "owner_perms", j->owner_perms);
    nmzp_jw_kbool(&w, "owner_legacy", j->owner_legacy);
    nmzp_jw_kstr(&w, "state", k_state[j->state]);
    nmzp_jw_kstr(&w, "model", j->model);
    nmzp_jw_kstr(&w, "from_model", j->from_model);
    nmzp_jw_kbool(&w, "model_gone", j->model_gone);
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
    nmzp_jw_kstr(&w, "config", JT(j->config));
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
    if (j->n_vparts > 0) { /* (round 6a: val-per-file) */
        nums_j(&w, "val_losses", j->vpart_loss, j->n_vparts);
        nums_j(&w, "val_accuracies", j->vpart_acc, j->n_vparts);
    }
    num_j(&w, "learning_rate", j->lr);
    nmzp_jw_knum(&w, "elapsed_s", j->elapsed);
    if (j->has_result) {
        nmzp_jw_key(&w, "result");
        nmzp_jw_obj(&w);
        nmzp_jw_kint(&w, "epochs", j->res.epochs);
        num17_j(&w, "loss", j->res.loss);
        num17_j(&w, "accuracy", j->res.accuracy);
        num17_j(&w, "val_loss", j->res.val_loss);
        num17_j(&w, "val_accuracy", j->res.val_accuracy);
        if (j->n_vparts > 0 && j->vbest_loss) { /* (round 6a) at the best epoch */
            nums_j(&w, "val_losses", j->vbest_loss, j->n_vparts);
            nums_j(&w, "val_accuracies", j->vbest_acc, j->n_vparts);
        }
        num17_j(&w, "psnr", j->res.psnr);
        num17_j(&w, "val_psnr", j->res.val_psnr);
        nmzp_jw_kbool(&w, "converged", j->res.converged);
        nmzp_jw_kbool(&w, "stopped", j->res.stopped);
        nmzp_jw_kint(&w, "best_epoch", j->res.best_epoch);
        nmzp_jw_kbool(&w, "early_stopped", j->res.early_stopped);
        if (j->res.measured_in_training) /* 2.3.0: only then, so a job of more epochs is written as before */
            nmzp_jw_kbool(&w, "measured_in_training", 1);
        nmzp_jw_kint(&w, "norm_fit_rows", j->res.norm_fit_rows);
        nmzp_jw_kint(&w, "train_samples", j->res.n_train);
        nmzp_jw_kint(&w, "val_samples", j->res.n_val);
        nmzp_jw_kbool(&w, "val_random", j->res.val_random);
        nmzp_jw_knum(&w, "target_loss", j->target_loss);
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_kstr(&w, "error", j->err_code);
    nmzp_jw_kstr(&w, "message", JT(j->err_msg));
    nmzp_jw_knum(&w, "gpu_memory_peak_mb", j->gpu_peak_mb);
    if (!strcmp(j->type, "collect")) { /* (round 6d) where a collect job is: it goes on from there */
        int k;
        nmzp_jw_key(&w, "collect");
        nmzp_jw_obj(&w);
        nmzp_jw_kint(&w, "at", j->co.at);
        nmzp_jw_kint(&w, "line", j->co.line);
        nmzp_jw_kint(&w, "next_id", j->co.next_id);
        nmzp_jw_kint(&w, "chunks", j->co.chunks);
        nmzp_jw_kint(&w, "added", j->co.added);
        nmzp_jw_kint(&w, "skipped", j->co.skipped);
        nmzp_jw_kint(&w, "tokens", j->co.tokens);
        nmzp_jw_kint(&w, "size", j->co.size);
        nmzp_jw_key(&w, "ids");
        nmzp_jw_arr(&w);
        for (k = 0; k < j->co.n_ranges; k++) {
            nmzp_jw_arr(&w);
            nmzp_jw_int(&w, j->co.ranges[k][0]);
            nmzp_jw_int(&w, j->co.ranges[k][1]);
            nmzp_jw_end_arr(&w);
        }
        nmzp_jw_end_arr(&w);
        nmzp_jw_end_obj(&w);
    }
    if (j->body) hexs(&w, "request_mp", j->body, j->body_n);
    if (j->result_mp) hexs(&w, "result_mp", j->result_mp, j->result_n);
    nmzp_jw_end_obj(&w);
    if (!b.oom && (sync ? plat_write_file(path, b.data, b.len) : plat_write_file_unsynced(path, b.data, b.len)))
        log_line(LOG_ERROR, "job", "id=%s message=%s", j->id, log_quote("cannot write the job's file"));
    else if (!b.oom)
        j->disk[sync ? JOB_RECORD : JOB_PROGRESS] = (long long)b.len;
    nmzp_buf_free(&b);
    if (sync && !b.oom && j->disk[JOB_PROGRESS] && !WORKING(j) && !job_file(j->id, ".progress", path, sizeof path)) {
        plat_remove(path); /* (not running: ID.json is the newest, and the progress is over) */
        j->disk[JOB_PROGRESS] = 0;
    }
}

void write_job(job *j) { write_record(j, 1); }

void write_progress(job *j) { write_record(j, 0); }

void append_event(job *j, const jevent *ev) { /* lock held */
    char path[CFG_PATH], *h;
    FILE *f;
    if (job_file(j->id, ".events", path, sizeof path) || !(h = malloc(ev->n * 2 + 1))) return;
    nmzp_hex(ev->data, ev->n, h);
    if ((f = plat_fopen(path, "ab")) != NULL) {
        const int k = fprintf(f, "%" PRId64 " %s %s\n", ev->id, ev->type, h);
        if (fclose(f) == 0 && k > 0) j->disk[JOB_EVENTS] += k;
    }
    free(h);
}

static const char *const job_ext[JOB_FILES] = JOB_FILE_EXT;

/* the sizes of a job's files as they are on the disk (a job read from its folder) */
void job_files_measure(job *j) {
    int k;
    for (k = 0; k < JOB_FILES; k++) {
        char p[CFG_PATH];
        long long sz;
        j->disk[k] = !job_file(j->id, job_ext[k], p, sizeof p) && (sz = plat_file_size(p)) > 0 ? sz : 0;
    }
}

void remove_job_files(const char *id) {
    int k;
    for (k = 0; k < JOB_FILES; k++) {
        char p[CFG_PATH];
        if (!job_file(id, job_ext[k], p, sizeof p)) plat_remove(p);
    }
}

void write_batch(const batch *b) { /* lock held */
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
    nmzp_jw_kstr(&w, "label", b->label ? b->label : "");
    nmzp_jw_kint(&w, "created", b->created);
    if (b->expected) nmzp_jw_kint(&w, "expected", b->expected);
    nmzp_jw_end_obj(&w);
    if (!buf.oom) plat_write_file(path, buf.data, buf.len);
    nmzp_buf_free(&buf);
}
