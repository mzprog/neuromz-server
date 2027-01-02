/* jobs_run.c — one job run by a worker (jobs.c): training, predict and
 * importance, with the library's progress callbacks. */
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"
#include "jobs_internal.h"

/* ---------------------------------------------------------- callbacks */

static void prefetch_next(job *j, struct prefetch *p);
static int prefetch_due(const struct prefetch *p, double now);

/* the program's collapse checks (the library's nmz_net_health) after the first epoch and every tenth of the run, on
 * the first rows of the training data; the warnings found now (bits), each once a run. Outside the lock: the
 * net is the training thread's own between epochs. */
static int health_now(job *j, int epoch) {
    nmz_health h;
    int bits = 0;
    if (!j->run_net || !j->run_ds || j->health_every < 1 || j->warned == 7 || (epoch != 1 && epoch % j->health_every)) return 0;
    if (nmz_net_health(j->run_net, j->run_ds, j->health_rows, &h) != NMZ_OK) return 0;
    plat_lock(&g_mu);
    if (!(j->warned & 1) && h.dead_units >= 2 && h.dead_units * 2 >= h.relu_units) {
        j->wd_units = h.dead_units;
        j->wd_relu = h.relu_units;
        j->wd_layer = h.dead_layer;
        j->wd_epoch = epoch;
        bits |= 1;
    }
    if (!(j->warned & 2) && epoch >= 2 && h.outputs > 0 && h.const_outputs == h.outputs) {
        j->wc_epoch = epoch;
        bits |= 2;
    }
    if (!(j->warned & 4) && h.max_preact > 1e3) {
        j->wp_value = h.max_preact;
        j->wp_layer = h.preact_layer;
        j->wp_epoch = epoch;
        bits |= 4;
    }
    j->warned |= bits;
    plat_unlock(&g_mu);
    return bits;
}

/* MODEL@checkpoint, a read-only version others read while this job trains on: the net as it is now, at batch
 * at_batch of epoch `epoch` (n_batches: its end). The file holds where it is, with the weights (2.3.0): the job,
 * the epoch and the mini-batch as its program data ({"job", "epoch", "batch", "batches"}), and inside an epoch
 * the library's own resume state, so a crash at any point of the write leaves the old checkpoint or the new one,
 * each with its own position. Outside the lock; a failed save is logged and training goes on */
static void checkpoint(job *j, nmz_net *net, int epoch, int64_t at_batch, int64_t n_batches) {
    char ver[NAME_X], app[200];
    int created = 0;
    api_error ce;
    if (!net || !j->run_owner) return;
    memset(&ce, 0, sizeof ce);
    snprintf(ver, sizeof ver, "%s@checkpoint", j->model);
    plat_test_crash("ckpt_begin", NULL);
    snprintf(app, sizeof app, "{\"job\":\"%s\",\"epoch\":%d,\"batch\":%" PRId64 ",\"batches\":%" PRId64 "}", j->id, epoch,
             at_batch, n_batches);
    nmz_net_set_app_data(net, app);
    if (store_model_name_valid(ver) && /* (2.3.0: a model's name leaves room for it, store_name_room) */
        !store_put_model(j->project, ver, j->run_owner, "server", net, 1, NULL, NULL, &created, &ce)) {
        store_model_set_job(j->project, ver, j->id);
        plat_test_crash("ckpt_meta", NULL);
        plat_lock(&g_mu);
        j->ckpt_epoch = epoch;
        j->ckpt_batch = at_batch;
        j->ckpt_t = nmzp_clock();
        j->ckpt_at = j->batches_done;
        push_state(j, "state");
        plat_unlock(&g_mu);
        plat_test_crash("ckpt_end", NULL);
    } else {
        log_line(LOG_WARN, "job", "id=%s message=%s", j->id, log_quote(ce.message ? ce.message : "the checkpoint was not saved"));
    }
    api_error_clear(&ce);
}

/* checkpoint_minutes, or checkpoint_batches mini-batches, since the last checkpoint (or the start of the training) */
static int checkpoint_due(const job *j) {
    return (j->ckpt_minutes > 0 && nmzp_clock() - j->ckpt_t >= j->ckpt_minutes * 60.0) ||
           (j->ckpt_batches > 0 && j->batches_done - j->ckpt_at >= j->ckpt_batches);
}

/* --sample: the model's continuation of the prime now (between epochs: the training's graphs are recorded again at the
 * start of the next one, and the generation has a random generator of its own), kept with the job and sent as a
 * "sample" event. Outside the lock; a failed one is logged and training goes on */
static void make_sample(job *j, nmz_net *net, int epoch) {
    nmz_gen_opts g;
    char *text = NULL;
    size_t len = 0;
    nmz_status s;
    if (!j->sample_prime) return;
    g = nmz_net_gen_opts(net); /* the model's temperature and end */
    g.prime = j->sample_prime;
    g.prime_n = j->sample_prime_n; /* (round 6c) whole, a 0x00 among its bytes */
    g.length = j->sample_length;
    g.seed = 1; /* the same draw each time: the texts differ by what the model learned */
    if ((s = nmz_net_generate_n(net, &g, &text, NULL, &len)) != NMZ_OK || !text) { /* (round 6b) its bytes */
        log_line(LOG_WARN, "job", "id=%s message=%s", j->id, log_quote(nmz_last_error()));
        free(text);
        return;
    }
    plat_lock(&g_mu);
    {
        nmzp_buf b;
        nmzp_mw w;
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        nmzp_mw_kint(&w, "epoch", epoch);
        nmzp_mw_key(&w, "text");
        nmzp_mw_strn(&w, text, len);
        nmzp_mw_end_map(&w);
        if (!nmzp_mw_done(&w)) push_event(j, "sample", b.data, b.len);
        nmzp_buf_free(&b);
    }
    add_sample(j, epoch, text, len);
    write_progress(j); /* (2.3.0: not synced; it was, after every epoch) */
    plat_unlock(&g_mu);
}

static void set_phase(job *j, const char *phase) { /* lock held */
    if (strcmp(j->phase, phase)) {
        snprintf(j->phase, sizeof j->phase, "%s", phase);
        j->ph_done = j->ph_total = 0;
        j->batch_seq++;
        plat_cond_broadcast(&g_events);
    }
}

static int on_epoch(const nmz_epoch_info *info, void *ud) {
    job *j = (job *)ud;
    nmzp_buf b;
    nmzp_mw w;
    int stop, warn = health_now(j, info->epoch);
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
    if (!isnan(info->psnr)) { /* an image output's, in dB */
        num_or_null(&w, "psnr", info->psnr, 1);
        num_or_null(&w, "val_psnr", info->val_psnr, 1);
    }
    if (info->n_val_parts > 0 && info->val_part_loss && info->val_part_accuracy) {
        /* (round 6a: val-per-file) each validation dataset's, from the one pass, in the order of "validations" */
        nums_or_null(&w, "val_losses", info->val_part_loss, info->n_val_parts);
        nums_or_null(&w, "val_accuracies", info->val_part_accuracy, info->n_val_parts);
        job_vparts(j, info->val_part_loss, info->val_part_accuracy, info->n_val_parts, info->improved || !j->vbest_loss);
    }
    nmzp_mw_kfloat(&w, "learning_rate", info->learning_rate);
    /* (2.3.0: int64_t in the library) an event's ints are sizes to a client without wide_sizes (api_size_scan) */
    nmzp_mw_kint(&w, "clipped_batches", info->clipped_batches);
    nmzp_mw_kbool(&w, "improved", info->improved);
    if (info->measured_in_training) /* (2.3.0) loss and accuracy as the epoch trained: a job of one epoch */
        nmzp_mw_kbool(&w, "measured_in_training", 1);
    if (info->val_auc && info->n_val_auc > 0) { /* each output's AUC on the validation split (nil: not a bce output) */
        int k;
        nmzp_mw_key(&w, "val_auc");
        nmzp_mw_arr(&w);
        for (k = 0; k < info->n_val_auc; k++) nmzp_mw_float(&w, info->val_auc[k]); /* not finite: nil */
        nmzp_mw_end_arr(&w);
        if (info->val_output_accuracy) { /* and each one's accuracy (p >= 0.5); val_accuracy is their mean */
            nmzp_mw_key(&w, "val_output_accuracy");
            nmzp_mw_arr(&w);
            for (k = 0; k < info->n_val_auc; k++) nmzp_mw_float(&w, info->val_output_accuracy[k]);
            nmzp_mw_end_arr(&w);
        }
    }
    if (warn) warning_objects(j, warn, &w); /* the ones found at this epoch */
    nmzp_mw_kfloat(&w, "elapsed_s", nmzp_clock() - j->t0);
    nmzp_mw_kint(&w, "done", j->batches_done);
    nmzp_mw_kint(&w, "total", steps_total(j));
    nmzp_mw_end_map(&w);
    if (!nmzp_mw_done(&w)) push_event(j, "epoch", b.data, b.len);
    write_progress(j); /* (2.3.0: not synced: a checkpoint's position is written, synced, by push_state) */
    stop = j->cancel || j->interrupt || g_stopping;
    plat_unlock(&g_mu);
    nmzp_buf_free(&b);
    /* every ckpt_every epochs, the last one too (as protocol 1.2 says: the checkpoint stays after the job); by the
     * clock or the mini-batches not after the last epoch (2.3.0), where the job's own save comes next */
    if (!stop && ((j->ckpt_every > 0 && info->epoch % j->ckpt_every == 0) || (info->epoch < j->epochs && checkpoint_due(j))))
        checkpoint(j, j->run_net, info->epoch, j->batches, j->batches);
    if (!stop && !j->stage_n && j->run_net) make_sample(j, j->run_net, info->epoch); /* plain training: each epoch's */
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
    set_phase(j, "training");
    stop = j->cancel || j->interrupt || g_stopping;
    if (!stop && plat_test_fail("train_batch")) stop = j->test_failed = 1; /* (tests: a failure in the middle) */
    plat_unlock(&g_mu);
    if (j->batch_seq % 8 == 0) plat_cond_broadcast(&g_events); /* live batch events: a few per second at most */
    /* (2.3.0) asked of the library, which takes it at the update's end with nothing queued (on_checkpoint): the
     * weights then hold exactly the batches it says. An epoch's last: at its end, measured */
    if (!stop && checkpoint_due(j) && info->batch < info->n_batches && j->run_net)
        nmz_train_checkpoint_request(j->run_net);
    if (!stop && j->run_pf && prefetch_due(j->run_pf, nmzp_clock())) /* the next stage, submitted since */
        prefetch_next(j, j->run_pf);
    return stop;
}

/* the checkpoint asked for, now (2.3.0) */
static int on_checkpoint(const nmz_checkpoint_info *ci, nmz_net *net, void *ud) {
    job *j = (job *)ud;
    int stop;
    checkpoint(j, net, ci->epoch, ci->batch, ci->n_batches);
    plat_lock(&g_mu);
    stop = j->cancel || j->interrupt || g_stopping;
    plat_unlock(&g_mu);
    return stop;
}

/* the passes that measure an epoch: the phase and its samples, live (a few events per second at most) */
static int on_phase(const nmz_phase_info *info, void *ud) {
    job *j = (job *)ud;
    int stop;
    plat_lock(&g_mu);
    set_phase(j, info->phase == NMZ_PHASE_VALIDATING ? "validating" : "evaluating");
    if (info->done == 0) j->ph_t0 = nmzp_clock(); /* a pass begins, and ends at its total (the timing line's) */
    if (info->done == info->total) *(info->phase == NMZ_PHASE_VALIDATING ? &j->val_s : &j->eval_s) += nmzp_clock() - j->ph_t0;
    j->ph_done = info->done;
    j->ph_total = info->total;
    j->batch_seq++;
    stop = j->cancel || j->interrupt || g_stopping;
    plat_unlock(&g_mu);
    if (info->done == 0 || info->done == info->total) plat_cond_broadcast(&g_events);
    return stop;
}

/* -------------------------------------------------------------- a run */

/* ------------------------------------------- predict and importance jobs */

/* the name of prediction column k (as the program names them) */
static void out_name(nmz_net *net, int64_t k, char *buf, size_t n) {
    int64_t n_out = nmz_net_output_size(net), n_cls = nmz_net_class_count(net);
    if (n_cls == n_out) snprintf(buf, n, "p_%s", nmz_net_class_name(net, (int)k)); /* (k < the classes: an int) */
    else if (nmz_net_loss_kind(net) == NMZ_LOSS_GAUSSIAN_NLL)
        snprintf(buf, n, "%s%" PRId64, k < n_out / 2 ? "mean" : "sd", k < n_out / 2 ? k : k - n_out / 2);
    else snprintf(buf, n, "out%" PRId64, k);
}

/* the setup is done (the model and the data are ready): the job computes
 * now, and its GPU time starts (the setup is never charged to the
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

/* a predict job's rows done; non-zero stops it (a cancel, or the server's stop) */
static int predict_rows(int64_t done, int64_t total, void *ud) {
    job *j = (job *)ud;
    set_progress(j, done, total);
    return j->cancel || j->interrupt;
}

/* predict: every row's predictions (and with_targets, the targets) as CSV
 * in the job's .out.csv, downloaded with jobs.output (PROTOCOL §12.4) */
static int run_predict(job *j, nmz_net *net, const nmzp_val *req, int64_t limit, int header, int on_gpu, double *gpu_t0,
                       nmzp_mw *w, api_error *e) {
    nmz_dataset *ds = NULL;
    float *y = NULL;
    int with_t = 0, rc = -1;
    int64_t n_out = nmz_net_output_size(net), r, k, done = 0;
    char path[CFG_PATH], nm[96];
    FILE *f = NULL;
    double loss = NAN, acc = NAN;
    long long size;
    nmzp_get_bool(req, "with_targets", &with_t);
    if (work_data_ex(net, j->dataset, limit, header, 0, req, !with_t, &ds, e)) return -1;
    if (nmz_net_is_sequence(net)) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "jobs.predict is for rows of numbers; a text model generates");
        goto out;
    }
    if ((uint64_t)ds->n_samples > (SIZE_MAX - 1) / sizeof(float) / (size_t)(n_out > 0 ? n_out : 1) ||
        !(y = malloc(sizeof(float) * (size_t)ds->n_samples * (size_t)n_out + 1))) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " x %" PRId64 " predictions", ds->n_samples, n_out);
        goto out;
    }
    begin_compute(j, on_gpu, gpu_t0);
    /* the library's chunks of 256 rows (the numbers of one call); on a GPU the inputs stay there (a lazy dataset's
     * windows are cut there); progress, cancel and stop between blocks of 16,384 rows */
    set_progress(j, 0, ds->n_samples);
    if (nmz_net_predict_dataset(net, ds, y, predict_rows, j, &done) != NMZ_OK) {
        api_lib_fail(e, NMZ_ERR_ARG, "predicting");
        goto out;
    }
    if (done < ds->n_samples) {
        api_fail(e, NMZP_E_CANCELLED, "cancelled after %" PRId64 " of %" PRId64 " row%s", done, ds->n_samples,
                 ds->n_samples == 1 ? "" : "s");
        goto out;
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
    for (k = 0; with_t && k < ds->n_outputs; k++) fprintf(f, ",target%" PRId64, k);
    fputc('\n', f);
    for (r = 0; r < ds->n_samples; r++) { /* %.9g: a float reads back exactly */
        for (k = 0; k < n_out; k++) fprintf(f, "%s%.9g", k ? "," : "", (double)y[(size_t)r * (size_t)n_out + (size_t)k]);
        for (k = 0; with_t && k < ds->n_outputs; k++)
            fprintf(f, ",%.9g", (double)ds->y[(size_t)r * (size_t)ds->n_outputs + (size_t)k]);
        fputc('\n', f);
    }
    { /* the file's size is the job's, written whole or not */
        const int closed = fclose(f) == 0;
        f = NULL;
        size = plat_file_size(path);
        plat_lock(&g_mu);
        j->disk[JOB_ROWS] = size > 0 ? size : 0;
        plat_unlock(&g_mu);
        if (!closed) {
            api_fail(e, NMZP_E_INTERNAL, "cannot write the job's output file");
            goto out;
        }
    }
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
    work_dataset_free(ds);
    return rc;
}

/* (round 6d) collect: the job's file (ID.in) cut into chunks of the model's tokens, each embedded and added to the
 * collection, a batch at a time (the collection is written alone only while a batch is added: searches go on
 * meanwhile). Its place is kept in the job's record after every batch; a run after a restart (or a retry) removes
 * what a run cut short added after that place and goes on from it. A cancel keeps what was added (the result says
 * it); the server's stop interrupts it, to go on after the restart. */
#define COLLECT_READ (1 << 20) /* the file is read this many bytes at a time (more when a chunk needs more) */

typedef struct collect_batch {
    nmz_coll_new *items;
    char **texts;
    size_t *lens;
    int64_t *tokens;
    float *vecs;
    int n;
} collect_batch;

static void batch_clear(collect_batch *b) {
    int k;
    for (k = 0; k < b->n; k++) {
        free(b->texts[k]);
        b->texts[k] = NULL;
    }
    b->n = 0;
}

static int add_range(job *j, int64_t first, int64_t last) { /* lock held */
    struct collect_state *co = &j->co;
    if (co->n_ranges && co->ranges[co->n_ranges - 1][1] + 1 == first) {
        co->ranges[co->n_ranges - 1][1] = last;
        return 0;
    }
    if (co->n_ranges == co->cap_ranges) {
        int nc = co->cap_ranges ? co->cap_ranges * 2 : 8;
        int64_t(*nr)[2] = realloc(co->ranges, (size_t)nc * sizeof *nr);
        if (!nr) return -1;
        co->ranges = nr;
        co->cap_ranges = nc;
    }
    co->ranges[co->n_ranges][0] = first;
    co->ranges[co->n_ranges][1] = last;
    co->n_ranges++;
    return 0;
}

/* the batch embedded together (the library's batched passes) and added; the job's place (at, line: where the chunk
 * after it is looked for) recorded with it. A chunk with no unit the model knows is skipped. */
static int collect_flush(job *j, nmz_net *net, collect_batch *b, const nmz_coll_model *m, int64_t at, int64_t line,
                         api_error *e) {
    coll_ref *ref;
    nmz_coll *c;
    int64_t first = -1, tokens = 0, skipped = 0;
    nmz_status s;
    int k, kept = 0;
    if (b->n) {
        s = nmz_net_embed_texts(net, (const char *const *)b->texts, b->lens, b->n, NMZ_EMBED_MEAN, b->vecs, b->tokens);
        if (s != NMZ_OK) return api_lib_fail(e, s, "embedding the chunks");
        for (k = 0; k < b->n; k++) { /* the kept ones first, in order */
            if (!b->tokens[k]) {
                free(b->texts[k]);
                b->texts[k] = NULL;
                skipped++;
                continue;
            }
            tokens += b->tokens[k];
            if (kept != k) {
                b->items[kept] = b->items[k];
                b->texts[kept] = b->texts[k];
                b->texts[k] = NULL;
                memcpy(b->vecs + (size_t)kept * (size_t)m->dim, b->vecs + (size_t)k * (size_t)m->dim,
                       (size_t)m->dim * sizeof *b->vecs);
            }
            b->items[kept].vec = b->vecs + (size_t)kept * (size_t)m->dim;
            kept++;
        }
        b->n = kept;
    }
    if (!b->n) {
        plat_lock(&g_mu);
        j->co.at = at;
        j->co.line = line;
        j->co.tokens += tokens;
        j->co.skipped += skipped;
        write_progress(j);
        plat_unlock(&g_mu);
        return 0;
    }
    { /* the quota, of the collection's owner (its use is counted as theirs), a batch at a time */
        colls_meta cm;
        int r = 0;
        if (!colls_meta_read(j->project, j->collection, &cm)) {
            r = store_room(j->project, cm.owner, colls_add_bytes(b->items, b->n, m->dim), "the chunks of this batch", e);
            colls_meta_free(&cm);
        }
        if (r) return -1;
    }
    if (!(c = colls_take(j->project, j->collection, 1, &ref, e))) return -1;
    s = nmz_coll_add(c, m, b->items, b->n, &first);
    colls_give(ref, s == NMZ_OK);
    if (s != NMZ_OK) {
        if (s == NMZ_ERR_STATE)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "collection '%s': %s", j->collection, nmz_last_error());
        return api_lib_fail(e, s, "adding to the collection");
    }
    plat_lock(&g_mu);
    add_range(j, first, first + b->n - 1);
    j->co.added += b->n;
    j->co.skipped += skipped;
    j->co.next_id = first + b->n;
    j->co.at = at;
    j->co.line = line;
    j->co.tokens += tokens;
    write_progress(j);
    plat_unlock(&g_mu);
    batch_clear(b);
    return 0;
}

/* a run cut short after its last recorded place added items of its file after it: they go, to be added again */
static int collect_undo(job *j, const char *source, api_error *e) {
    coll_ref *ref;
    nmz_coll *c;
    int64_t id, removed = 0, *ids = NULL, n = 0, cap = 0;
    nmz_coll_info in;
    int r = 0;
    if (!(c = colls_take(j->project, j->collection, 1, &ref, e))) return -1;
    if (j->co.next_id < 0) { /* its first run: where the collection is now */
        if (nmz_coll_info_get(c, &in) == NMZ_OK) j->co.next_id = in.next_id;
        colls_give(ref, 0);
        return 0;
    }
    for (id = j->co.next_id - 1; nmz_coll_next(c, id, &id) == NMZ_OK;) {
        nmz_coll_item it;
        if (nmz_coll_get(c, id, &it, NULL) != NMZ_OK) continue;
        free(it.text);
        if (strcmp(it.source, source)) continue;
        if (n == cap) {
            int64_t nc = cap ? cap * 2 : 64, *ni = realloc(ids, (size_t)nc * sizeof *ni);
            if (!ni) {
                r = api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
                break;
            }
            ids = ni;
            cap = nc;
        }
        ids[n++] = id;
    }
    if (!r && n && nmz_coll_remove(c, ids, n, &removed) != NMZ_OK) r = api_lib_fail(e, NMZ_ERR_IO, "the collection");
    colls_give(ref, n > 0);
    free(ids);
    if (removed)
        log_line(LOG_INFO, "job", "id=%s message=%s items=%" PRId64, j->id,
                 log_quote("removed the items a run cut short added after its last recorded place: added again"), removed);
    return r;
}

static int run_collect(job *j, nmz_net *net, const nmzp_val *req, int on_gpu, double *gpu_t0, nmzp_mw *w, api_error *e) {
    const char *source = nmzp_get_str(req, "file");
    long long ck = g_srv.cfg.coll_chunk_tokens, ov = g_srv.cfg.coll_chunk_overlap;
    int64_t D = nmz_net_embed_dim(net), size = 0, base, line, version = j->model_version;
    char path[CFG_PATH], fp[17];
    FILE *f = NULL;
    char *buf = NULL;
    size_t cap = COLLECT_READ, len = 0, rel = 0;
    int eof = 0, rc = -1, stop = 0;
    collect_batch b;
    nmz_coll_model m;
    int64_t per; /* chunks a batch: [collections] batch_tokens of them, embedded together and added as one record */
    memset(&b, 0, sizeof b);
    if (!source) source = "";
    nmzp_get_int(req, "chunk", &ck);
    nmzp_get_int(req, "overlap", &ov);
    if (ck < 1 || ov < 0 || ov >= ck)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "a chunk is 1 or more tokens and its overlap less than that (chunk "
                        "%lld, overlap %lld)", ck, ov);
    if (D <= 0 || nmz_net_embed_fingerprint(net, fp, sizeof fp) != NMZ_OK)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s makes no embedding: it is not a text model with a layer before "
                        "its output", j->model);
    store_model_version(j->project, j->model, &version);
    m.name = j->model;
    m.version = version;
    m.fingerprint = fp;
    m.dim = D;
    { /* the model is the collection's */
        coll_ref *ref;
        nmz_coll *c = colls_take(j->project, j->collection, 0, &ref, e);
        nmz_status s;
        if (!c) return -1;
        s = nmz_coll_check_model(c, &m);
        colls_give(ref, 0);
        if (s != NMZ_OK) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "collection '%s': %s", j->collection, nmz_last_error());
    }
    if (collect_undo(j, source, e)) return -1;
    plat_lock(&g_mu);
    write_job(j); /* (its collection's next id when it starts: synced) */
    base = j->co.at;
    line = j->co.line > 0 ? j->co.line : 1;
    size = j->co.size;
    plat_unlock(&g_mu);
    per = g_srv.cfg.coll_batch_tokens / ck;
    if (per < 1) per = 1;
    if ((uint64_t)per > SIZE_MAX / sizeof(float) / (uint64_t)D) per = 1;
    if (!(b.items = calloc((size_t)per, sizeof *b.items)) || !(b.texts = calloc((size_t)per, sizeof *b.texts)) ||
        !(b.lens = calloc((size_t)per, sizeof *b.lens)) || !(b.tokens = calloc((size_t)per, sizeof *b.tokens)) ||
        !(b.vecs = malloc((size_t)per * (size_t)D * sizeof *b.vecs)) || !(buf = malloc(cap))) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        goto out;
    }
    if (job_file(j->id, ".in", path, sizeof path) || !(f = plat_fopen(path, "rb")) || plat_fseek64(f, base)) {
        api_fail(e, NMZP_E_INTERNAL, "cannot read the job's file (it may have been deleted)");
        goto out;
    }
    begin_compute(j, on_gpu, gpu_t0);
    set_progress(j, base, size);
    for (;;) {
        nmz_chunk c;
        nmz_status s;
        size_t k;
        int64_t start_line = line;
        if (j->cancel || j->interrupt) {
            stop = 1;
            break;
        }
        if (!eof && len - rel < cap / 2) { /* more of the file, the part before rel let go */
            size_t got;
            memmove(buf, buf + rel, len - rel);
            base += (int64_t)rel;
            len -= rel;
            rel = 0;
            got = fread(buf + len, 1, cap - len, f);
            len += got;
            if (got == 0) {
                if (ferror(f)) {
                    api_fail(e, NMZP_E_INTERNAL, "cannot read the job's file");
                    goto out;
                }
                eof = 1;
            }
            continue;
        }
        s = nmz_net_chunk_next(net, buf, len, rel, ck, ov, eof, &c);
        if (s != NMZ_OK) {
            api_lib_fail(e, s, "cutting the file into chunks");
            goto out;
        }
        if (c.more) { /* a chunk longer than what is read: a larger buffer */
            char *nb;
            if (eof) {
                api_fail(e, NMZP_E_INTERNAL, "cutting the file into chunks: more asked past its end");
                goto out;
            }
            if (rel == 0) {
                if (cap > SIZE_MAX / 2 || !(nb = realloc(buf, cap * 2))) {
                    api_fail(e, NMZP_E_OUT_OF_MEMORY, "a chunk needs more than %zu bytes of the file in memory", cap);
                    goto out;
                }
                buf = nb;
                cap *= 2;
            }
            eof = 0;
            if (len - rel >= cap / 2) { /* (the read above skips while half the buffer is left: read now) */
                size_t got;
                memmove(buf, buf + rel, len - rel);
                base += (int64_t)rel;
                len -= rel;
                rel = 0;
                got = fread(buf + len, 1, cap - len, f);
                len += got;
                if (!got) eof = 1;
            }
            continue;
        }
        for (k = rel; k < c.start; k++) start_line += buf[k] == '\n';
        if (c.end > c.start) { /* a chunk, kept for the batch (embedded with it) */
            const size_t n = c.end - c.start;
            nmz_coll_new *it = &b.items[b.n];
            if (!(b.texts[b.n] = malloc(n + 1))) {
                api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
                goto out;
            }
            memcpy(b.texts[b.n], buf + c.start, n);
            b.texts[b.n][n] = '\0';
            b.lens[b.n] = n;
            it->text = b.texts[b.n];
            it->len = n;
            it->source = source;
            it->start = base + (int64_t)c.start;
            it->end = base + (int64_t)c.end;
            it->line = start_line;
            it->vec = NULL;
            b.n++;
            plat_lock(&g_mu);
            j->co.chunks++;
            plat_unlock(&g_mu);
        }
        for (k = rel; k < c.next; k++) line += buf[k] == '\n';
        rel = c.next;
        if (b.n == per || (eof && rel >= len)) {
            if (collect_flush(j, net, &b, &m, base + (int64_t)rel, line, e)) goto out;
            set_progress(j, base + (int64_t)rel, size);
        }
        if (eof && rel >= len) break;
        if (c.end == c.start && eof) break; /* only spaces were left */
    }
    if (collect_flush(j, net, &b, &m, base + (int64_t)rel, line, e)) goto out; /* what a stop left in the batch */
    if (stop && j->interrupt && !j->cancel) { /* the server stops: it goes on after the restart */
        api_fail(e, NMZP_E_CANCELLED, "interrupted");
        goto out;
    }
    set_progress(j, stop ? base + (int64_t)rel : size, size);
    plat_lock(&g_mu);
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "collection", j->collection);
    nmzp_mw_kstr(w, "file", source);
    nmzp_mw_kint(w, "size", size);
    api_size(w, "chunks", j->co.chunks);
    api_size(w, "added", j->co.added);
    api_size(w, "skipped", j->co.skipped);
    nmzp_mw_key(w, "ids");
    nmzp_mw_arr(w);
    {
        int r;
        for (r = 0; r < j->co.n_ranges; r++) {
            nmzp_mw_arr(w);
            api_size_item(w, "ids", j->co.ranges[r][0]);
            api_size_item(w, "ids", j->co.ranges[r][1]);
            nmzp_mw_end_arr(w);
        }
    }
    nmzp_mw_end_arr(w);
    api_size(w, "tokens", j->co.tokens);
    nmzp_mw_kint(w, "model_version", version);
    nmzp_mw_kint(w, "chunk", ck);
    nmzp_mw_kint(w, "overlap", ov);
    nmzp_mw_kbool(w, "cancelled", j->cancel != 0);
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    rc = 0;
out:
    if (f) fclose(f);
    batch_clear(&b);
    free(b.items);
    free(b.texts);
    free(b.lens);
    free(b.tokens);
    free(b.vecs);
    free(buf);
    return rc;
}

/* importance: the library's permutation importance over groups that may
 * overlap, the result in the job; progress in passes */
static int importance_pass(int done, int total, void *ud) {
    job *j = (job *)ud;
    set_progress(j, done, total);
    return j->cancel || j->interrupt;
}

/* a group has all its repeats: the groups so far, for jobs.status while the job runs ("partial": the result's
 * fields, with groups_total; imp->n_groups is the set's until the end) */
static void importance_group(const nmz_importance *imp, int g, void *ud) {
    job *j = (job *)ud;
    nmzp_buf b;
    nmzp_mw w;
    int k;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "samples", imp->samples);
    nmzp_mw_kint(&w, "repeats", imp->repeats);
    nmzp_mw_kfloat(&w, "base_loss", imp->base_loss);
    nmzp_mw_kfloat(&w, "scale_ratio", imp->scale_ratio); /* not finite: nil */
    nmzp_mw_kint(&w, "groups_total", imp->n_groups);
    nmzp_mw_key(&w, "groups");
    nmzp_mw_arr(&w);
    for (k = 0; k <= g; k++) {
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "name", imp->names[k]);
        nmzp_mw_kint(&w, "inputs", imp->size[k]);
        nmzp_mw_kfloat(&w, "delta", imp->delta[k]);
        nmzp_mw_kfloat(&w, "ci95", imp->ci[k]);
        nmzp_mw_kfloat(&w, "weight_rms", imp->weight[k]);
        nmzp_mw_end_map(&w);
    }
    nmzp_mw_end_arr(&w);
    nmzp_mw_end_map(&w);
    if (nmzp_mw_done(&w)) {
        nmzp_buf_free(&b);
        return;
    }
    plat_lock(&g_mu);
    free(j->groups_mp);
    j->groups_mp = (unsigned char *)b.data;
    j->groups_n = b.len;
    plat_unlock(&g_mu);
}

static int run_importance(job *j, nmz_net *net, const nmzp_val *req, int64_t limit, int header, int on_gpu, double *gpu_t0,
                          nmzp_mw *w, api_error *e) {
    nmz_dataset *ds = NULL;
    nmz_importance_opts io = nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_importance_set *set = NULL;
    int g, k, r, rc = -1;
    long long v;
    if (nmzp_get_int(req, "repeats", &v)) {
        /* (2.3.0) up to an int's (the library's count; it was at most 1000): the memory they take is the bound */
        if (v < 1 || v > INT_MAX) return api_fail(e, NMZP_E_BAD_REQUEST, "repeats is 1 or more");
        io.repeats = (int)v;
    }
    if (nmzp_get_int(req, "seed", &v)) io.seed = (uint64_t)v;
    if (nmzp_get_int(req, "sample", &v)) { /* rows drawn at random */
        if (v < 2) return api_fail(e, NMZP_E_BAD_REQUEST, "sample is 2 or more rows"); /* (2.3.0: any; it was 2e9) */
        io.sample = v;
    }
    io.limit = limit;
    io.on_pass = importance_pass;
    io.on_group = importance_group;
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
    if (imp->stopped && !j->cancel) { /* the server stops: as before, nothing is kept and the job runs again */
        api_fail(e, NMZP_E_CANCELLED, "cancelled");
        goto out;
    }
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "samples", imp->samples);
    if (imp->stopped) { /* cancelled: the groups finished before it, each with all its repeats */
        nmzp_mw_kbool(w, "stopped", 1);
        nmzp_mw_kint(w, "groups_total", set->n_groups);
    }
    nmzp_mw_kint(w, "repeats", imp->repeats);
    nmzp_mw_kfloat(w, "base_loss", imp->base_loss);
    if (isnan(imp->scale_ratio)) nmzp_mw_knil(w, "scale_ratio");
    else nmzp_mw_kfloat(w, "scale_ratio", imp->scale_ratio);
    nmzp_mw_key(w, "seeds"); /* repeat r's seed */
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
        if (imp->target_ci) { /* each target's 95% half-width (nil with one repeat) */
            nmzp_mw_key(w, "targets_ci95");
            nmzp_mw_arr(w);
            for (k = 0; k < imp->n_targets; k++) nmzp_mw_float(w, imp->target_ci[(size_t)g * imp->n_targets + k]);
            nmzp_mw_end_arr(w);
        }
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    rc = 0;
out:
    nmz_importance_free(imp);
    nmz_importance_set_free(set);
    work_dataset_free(ds);
    return rc;
}

/* the server stops while j works: interrupted, to run again after the restart when that is safe (lock held) */
/* ------------------------------------------------- training stages */

/* A training job's trained net, kept by its worker for the next job on the model when that is a training job on the
 * same device (a plan's next stage): the worker starts it next, and it takes the net instead of reading the file
 * just written, when the file is still that version. A saved net read again is the same net (weights, optimizer
 * state, PRNG, step counter: FORMATS.md), so the stage trains as it would from the file, and the GPU does not wait
 * for the read and the upload. Anything else the worker starts, or none, and the net goes. */
static NMZS_TLS nmz_net *t_kept;
static NMZS_TLS int64_t t_kept_version;
static NMZS_TLS char t_kept_for[24], t_kept_from[24];

void run_kept_drop(const char *unless) {
    if (t_kept && (!unless || strcmp(unless, t_kept_for))) {
        nmz_net_free(t_kept);
        t_kept = NULL;
    }
}

/* after j saved its net as the model's file: kept for the model's next job, a training job on the same device, which
 * this worker then starts (*net is NULL then; the lock is not held) */
static void keep_for_next(job *j, nmz_net **net) {
    char path[CFG_PATH], storage[8];
    int64_t version;
    api_error e;
    job *n;
    memset(&e, 0, sizeof e);
    if (j->cancel || j->interrupt || store_model_file(j->project, j->model, path, sizeof path, &version, storage, &e)) {
        api_error_clear(&e);
        return;
    }
    plat_lock(&g_mu);
    n = model_next(j);
    if (n && !g_stopping && !n->paused && !n->retry_alone && !n->reserved_by && !strcmp(n->type[0] ? n->type : "train", "train") &&
        !strcmp(n->device_req, j->device_req) && jobs_worker() > 0) {
        run_kept_drop(NULL);
        n->reserved_by = jobs_worker();
        t_kept = *net;
        t_kept_version = version;
        snprintf(t_kept_for, sizeof t_kept_for, "%s", n->id);
        snprintf(t_kept_from, sizeof t_kept_from, "%s", j->id);
        *net = NULL;
    }
    plat_unlock(&g_mu);
}

/* The next training job's datasets, made while this one trains, so the GPU does not wait for them between the
 * stages: each table parsed into the dataset cache (as the job's own read would parse it), then the dataset made
 * from it as the job will make it, with a lazy dataset's window scales (work_data_prepare), each when it fits
 * in the memory available. Tables only: text and images are read by the job. Joined at the end of the job; the
 * datasets made go to this worker when it runs that job next (a kept net's stage), else they go. */
typedef struct prefetch {
    plat_thread th;
    int started, n;
    int cut; /* (round 5e) the job's stage cuts parts: the prefetch cuts them for its reading, then deletes them */
    int64_t n_inputs;
    double looked; /* when the model's queue was last looked at */
    char project[NAME_N], job[24];
    char (*names)[NAME_N];
    int *kinds;          /* each name's: 0 a training dataset, WORK_DATA_VALIDATION, or 1 normalize_from */
    unsigned char *body; /* the job's request */
    size_t body_n;
    work_prepared *made;
} prefetch;

/* time to look again: not found yet, and half a second since the last look */
static int prefetch_due(const prefetch *p, double now) { return !p->started && now - p->looked >= 0.5; }

static void prefetch_run(void *arg) {
    prefetch *p = (prefetch *)arg;
    nmzp_val *req = nmzp_decode_ex(p->body, p->body_n, 0, 0, NULL, 0);
    int64_t limit = 0;
    int k, header = -1, hb;
    long long lv;
    store_part_scope(p->job, NULL); /* (round 5e) the next stage's parts by their names */
    if (p->cut) { /* cut now, unless another part of their datasets is on the disk: then the stage cuts them itself */
        api_error ce;
        memset(&ce, 0, sizeof ce);
        k = store_parts_cut(p->project, p->job, 0, &ce);
        api_error_clear(&ce);
        if (k) { /* (the job says what is wrong) */
            nmzp_val_free(req);
            store_part_scope(NULL, NULL);
            return;
        }
    }
    if (req && nmzp_get_int(req, "limit", &lv) && lv > 0) limit = lv; /* as run_job (2.3.0: whole; it was 2e9 at most) */
    if (req && nmzp_get_bool(req, "header", &hb)) header = hb;
    for (k = 0; k < p->n; k++) {
        char path[CFG_PATH], labels[CFG_PATH], format[16], sha[65] = "";
        const nmz_table *t = NULL;
        dcache_ref ref;
        api_error e;
        memset(&e, 0, sizeof e);
        if (store_dataset_files(p->project, p->names[k], path, sizeof path, format, sizeof format, labels, sizeof labels, &e) ||
            (strcmp(format, "csv") && strcmp(format, "nmzd"))) {
            api_error_clear(&e); /* the job says what is wrong */
            continue;
        }
        store_dataset_sha(p->project, p->names[k], sha);
        if (sha[0] && !dcache_get(sha, path, p->names[k], !strcmp(format, "nmzd"), &t, &ref, &e)) dcache_release(&ref);
        api_error_clear(&e);
    }
    for (k = 0; req && k < p->n; k++) /* then the datasets, as the job makes them (normalize_from: no limit) */
        (void)work_data_prepare(&p->made, p->project, p->n_inputs, p->names[k], p->kinds[k] ? 0 : limit,
                                header, req, p->kinds[k] == WORK_DATA_VALIDATION ? WORK_DATA_VALIDATION : 0);
    if (p->cut) store_parts_drop(p->project, p->job); /* (round 5e) read: in memory for the stage (it cuts them
                                                       * again only when these are not its), and off the disk: never
                                                       * two parts of a dataset there at once, a long stage's included */
    store_part_scope(NULL, NULL);
    nmzp_val_free(req);
}

static void add_name(prefetch *p, const char *name, int kind) {
    if (name && name[0]) {
        p->kinds[p->n] = kind;
        snprintf(p->names[p->n++], sizeof p->names[0], "%s", name);
    }
}

/* the model's next job, when it is a training job: its training and validation datasets and normalize_from, once */
static void prefetch_next(job *j, prefetch *p) {
    job *n;
    int k;
    if (p->started) return;
    p->looked = nmzp_clock();
    plat_lock(&g_mu);
    n = model_next(j);
    if (n && !g_stopping && !strcmp(n->type[0] ? n->type : "train", "train") &&
        (p->names = calloc((size_t)(n->n_sets + n->n_vsets + 3), sizeof *p->names)) != NULL &&
        (p->kinds = calloc((size_t)(n->n_sets + n->n_vsets + 3), sizeof *p->kinds)) != NULL &&
        (p->body = malloc(n->body_n + 1)) != NULL) {
        snprintf(p->project, sizeof p->project, "%s", n->project);
        snprintf(p->job, sizeof p->job, "%s", n->id);
        p->cut = n->n_parts > 0;
        memcpy(p->body, n->body, n->body_n);
        p->body_n = n->body_n;
        if (n->n_sets)
            for (k = 0; k < n->n_sets; k++) add_name(p, n->sets[k], 0);
        else
            add_name(p, n->dataset, 0);
        if (n->n_vsets)
            for (k = 0; k < n->n_vsets; k++) add_name(p, n->vsets[k], WORK_DATA_VALIDATION);
        else
            add_name(p, n->validation, WORK_DATA_VALIDATION);
        add_name(p, n->norm_from, 1);
    }
    plat_unlock(&g_mu);
    if (p->n && !plat_thread_start(&p->th, prefetch_run, p)) p->started = 1;
    if (!p->started) { /* none yet: looked for again during the run */
        free(p->names);
        free(p->kinds);
        free(p->body);
        p->names = NULL;
        p->kinds = NULL;
        p->body = NULL;
        p->n = 0;
    }
}

/* the prefetch joined; its datasets to this worker when it runs their job next (keep_for_next), else freed */
static void prefetch_end(prefetch *p) {
    if (p->started) plat_thread_join(&p->th);
    if (p->made && t_kept && !strcmp(t_kept_for, p->job)) work_prepared_use(p->made, p->job);
    else work_prepared_free(p->made);
    free(p->names);
    free(p->kinds);
    free(p->body);
    memset(p, 0, sizeof *p);
}

/* (round 5e) every part of the job's stage read ahead into this worker's memory */
static int parts_prepared(const job *j) {
    int k;
    for (k = 0; k < j->n_parts; k++)
        if (!work_prepared_holds(j->parts[k].name)) return 0;
    return 1;
}

static void stopped_by_server(job *j) {
    j->state = J_INTERRUPTED;
    j->pending_resume = 1;
    j->elapsed = j->t0 > 0 ? nmzp_clock() - j->t0 : 0;
    snprintf(j->err_code, sizeof j->err_code, "shutting_down");
    if (!strcmp(j->type, "collect")) /* (round 6d) what it added stays: it goes on from there */
        job_text(&j->err_msg,
                 "the server stopped while job %s ran: the %lld chunks added to %s so far stay; it goes on from there "
                 "after the restart, or when it is retried",
                 j->id, (long long)j->co.added, j->collection);
    else
        job_text(&j->err_msg,
                 "the server stopped while job %s ran: nothing was written; it runs again after the restart when that "
                 "is safe, or when it is retried",
                 j->id);
    push_state(j, "state");
}

/* ,"key":value with every digit of a double (null when not finite) */
static size_t app_num(char *b, size_t n, size_t at, const char *k, double v) {
    if (at >= n) return at;
    return at + (size_t)(isfinite(v) ? snprintf(b + at, n - at, ",\"%s\":%.17g", k, v) : snprintf(b + at, n - at, ",\"%s\":null", k));
}

/* the job and its result, kept with the trained weights in the model's file (2.3.0): after a crash between that
 * write and the job's end, the restart finds them there (found_result) */
static void result_app_data(const job *j, nmz_net *net, const nmz_train_result *r) {
    char app[1400];
    size_t at = (size_t)snprintf(app, sizeof app, "{\"job\":\"%s\",\"done\":true,\"epochs\":%d,\"best_epoch\":%d", j->id,
                                 r->epochs, r->best_epoch);
    at = app_num(app, sizeof app, at, "loss", r->loss);
    at = app_num(app, sizeof app, at, "accuracy", r->accuracy);
    at = app_num(app, sizeof app, at, "val_loss", r->val_loss);
    at = app_num(app, sizeof app, at, "val_accuracy", r->val_accuracy);
    at = app_num(app, sizeof app, at, "psnr", r->psnr);
    at = app_num(app, sizeof app, at, "val_psnr", r->val_psnr);
    if (at < sizeof app)
        at += (size_t)snprintf(app + at, sizeof app - at,
                               ",\"converged\":%d,\"stopped\":%d,\"early_stopped\":%d,\"measured_in_training\":%d,"
                               "\"norm_fit_rows\":%" PRId64 ",\"train_samples\":%" PRId64 ",\"val_samples\":%" PRId64
                               ",\"val_random\":%d}",
                               r->converged, r->stopped, r->early_stopped, r->measured_in_training, r->norm_fit_rows,
                               r->n_train, r->n_val, r->val_random);
    if (at < sizeof app) nmz_net_set_app_data(net, app);
}

static double app_get(const nmzp_json *a, const char *k) {
    double d;
    return nmzp_json_get_num(a, k, &d) ? d : NAN;
}

static int app_int(const nmzp_json *a, const char *k) {
    double d;
    return nmzp_json_get_num(a, k, &d) && d >= INT_MIN && d <= INT_MAX ? (int)d : 0;
}

/* (2.3.0) a size: rows, mini-batches (a double holds them exactly to 2^53) */
static int64_t app_i64(const nmzp_json *a, const char *k) {
    double d;
    return nmzp_json_get_num(a, k, &d) && d >= -9007199254740992.0 && d <= 9007199254740992.0 ? (int64_t)d : 0;
}

/* found running at a restart (2.3.0): its model's file (path) already holds its result, written before the stop.
 * It ends as it did, without training again: its result from the file, its saved version made if the stop came
 * before it. 1: ended so (lock not held) */
static int found_result(job *j, const char *path, const user *owner) {
    nmz_net *net = NULL;
    nmzp_json *a = NULL;
    const char *app;
    api_error le;
    int done = 0, ok = 0;
    memset(&le, 0, sizeof le);
    if (work_load_structure(path, &net, &le)) {
        api_error_clear(&le);
        return 0;
    }
    app = nmz_net_app_data(net);
    if (app) a = nmzp_json_parse(app, strlen(app), 8, NULL, 0);
    if (a && nmzp_json_get_str(a, "job") && !strcmp(nmzp_json_get_str(a, "job"), j->id) &&
        nmzp_json_get_bool(a, "done", &done) && done) {
        nmz_train_result r;
        memset(&r, 0, sizeof r);
        r.epochs = app_int(a, "epochs");
        r.best_epoch = app_int(a, "best_epoch");
        r.loss = app_get(a, "loss");
        r.accuracy = app_get(a, "accuracy");
        r.val_loss = app_get(a, "val_loss");
        r.val_accuracy = app_get(a, "val_accuracy");
        r.psnr = app_get(a, "psnr");
        r.val_psnr = app_get(a, "val_psnr");
        r.converged = app_int(a, "converged");
        r.stopped = app_int(a, "stopped");
        r.early_stopped = app_int(a, "early_stopped");
        r.measured_in_training = app_int(a, "measured_in_training");
        r.norm_fit_rows = app_i64(a, "norm_fit_rows");
        r.n_train = app_i64(a, "train_samples");
        r.n_val = app_i64(a, "val_samples");
        r.val_random = app_int(a, "val_random");
        ok = 1;
        if (j->as[0]) { /* its saved version MODEL@as, unless it was written before the stop */
            char ver[NAME_N * 2 + 1], who[24] = "";
            snprintf(ver, sizeof ver, "%s@%s", j->model, j->as);
            if (store_model_job(j->project, ver, who) || strcmp(who, j->id)) {
                nmz_net *full = NULL;
                int vc = 0;
                ok = !work_load(path, &full, &le) &&
                     !store_put_model(j->project, ver, owner, "server", full, 1, NULL, NULL, &vc, &le);
                if (ok) store_model_set_job(j->project, ver, j->id);
                nmz_net_free(full);
            }
        }
        if (ok) {
            plat_lock(&g_mu);
            j->restarted = 0;
            j->res = r;
            j->has_result = 1;
            j->epoch = r.epochs;
            snprintf(j->output_model, sizeof j->output_model, "%s", j->model);
            log_line(LOG_INFO, "job", "id=%s message=%s", j->id,
                     log_quote("its model's file holds its result, saved before the server stopped: it ends with it, "
                               "without training again"));
            finish(j, J_SUCCEEDED);
            plat_unlock(&g_mu);
        }
    }
    nmzp_json_free(a);
    nmz_net_free(net);
    api_error_clear(&le);
    return ok;
}

/* resumed (resume_epoch > 0): the checkpoint read, net, and where it goes on (2.3.0): the position its file holds,
 * when this job wrote it (its program data); a checkpoint from before 2.3.0 holds none, and the job's file gives it
 * (resume_batch >= 0: the checkpoint was this job's). 1: not this job's checkpoint, the job starts again (lock not
 * held) */
static int checkpoint_position(job *j, const nmz_net *net) {
    const char *app = nmz_net_app_data(net);
    nmzp_json *a = app ? nmzp_json_parse(app, strlen(app), 8, NULL, 0) : NULL;
    int other = 0;
    if (!app) {
        other = j->resume_batch < 0;
    } else if (!a || !nmzp_json_get_str(a, "job") || strcmp(nmzp_json_get_str(a, "job"), j->id) ||
               app_int(a, "epoch") < 1) {
        other = 1;
    } else {
        int epoch = app_int(a, "epoch");
        int64_t batches = app_i64(a, "batches"), at = app_i64(a, "batch");
        char msg[200];
        plat_lock(&g_mu);
        if (j->resume_batch < 0) j->resumes++; /* (counted here: resume_point left it to the file) */
        if (at >= batches && epoch < j->epochs) { /* an epoch's end: the next one */
            j->resume_epoch = epoch + 1;
            j->resume_batch = 0;
        } else {
            j->resume_epoch = epoch;
            j->resume_batch = at;
        }
        j->ckpt_epoch = epoch; /* (as the checkpoint is, if the job's file was not written after it) */
        j->ckpt_batch = at;
        plat_unlock(&g_mu);
        snprintf(msg, sizeof msg, "goes on from its checkpoint: epoch %d after mini-batch %" PRId64 " of %" PRId64, epoch,
                 at, batches);
        log_line(LOG_INFO, "job", "id=%s message=%s epoch=%d batch=%" PRId64, j->id, log_quote(msg), epoch, at);
    }
    nmzp_json_free(a);
    return other;
}

/* "1234.5 MiB" */
static const char *mb_text(size_t bytes, char *buf) {
    snprintf(buf, 32, "%.1f MiB", bytes / 1048576.0);
    return buf;
}

/* a training job's memory as the check counted it, by part, before it trains (2.3.0): what the GPU round compares
 * with what the job held */
static void log_train_memory(const job *j, const nmz_train_memory *m, int on_gpu, nmz_status s) {
    const double M = 1048576.0;
    log_line(s == NMZ_OK ? LOG_INFO : LOG_WARN, "job",
             "id=%s message=memory device=%s fits=%s need_mb=%.1f available_mb=%.1f free_mb=%.1f reserve_mb=%.1f "
             "weights_mb=%.1f gradients_mb=%.1f optimizer_mb=%.1f tensors_mb=%.1f workspace_mb=%.1f best_mb=%.1f "
             "lists_mb=%.1f uncounted_mb=%.1f host_mb=%.1f host_available_mb=%.1f epochs=%d measured=%d copy_best=%d",
             j->id, m->device ? "gpu" : on_gpu ? "gpu-host" : "cpu", s == NMZ_OK ? "yes" : "no", m->need / M,
             m->available / M, m->free / M, m->reserve / M, m->weights / M, m->gradients / M, m->optimizer / M,
             m->tensors / M, m->workspace / M, m->best / M, m->lists / M, m->uncounted / M, m->host / M,
             m->host_available / M, m->epochs, m->measured, m->copy_best);
}

/* after a GPU job's training: what it held (its thread's peak of the library's count, the per-thread work spaces)
 * and what the device lost beyond that count (now, and at most since it started), beside the check's parts */
static void log_gpu_used(const job *j) {
    const double M = 1048576.0;
    nmz_device_info d;
    memset(&d, 0, sizeof d);
    nmz_backend_info(&d);
    log_line(LOG_INFO, "job",
             "id=%s message=memory_used gpu_thread_peak_mb=%.1f gpu_thread_states_mb=%.1f gpu_used_mb=%.1f "
             "gpu_peak_mb=%.1f free_mb=%.1f uncounted_mb=%.1f uncounted_peak_mb=%.1f reserve_mb=%.1f",
             j->id, nmz_backend_thread_peak() / M, d.mem_thread_states / M, d.mem_used / M, d.mem_peak / M,
             d.mem_free / M, d.mem_uncounted / M, d.mem_uncounted_peak / M, d.mem_reserve / M);
}

/* a training job out of memory: on a GPU other jobs share, it waits for the GPU to be free and runs again once
 * (*requeue); else, with training jobs waiting behind it on its model (the rest of its plan), paused with its
 * reason (*refused), so that they wait as they are and are not cancelled with it; unless it is being cancelled or
 * the server stops. 1: one of them; 0: it fails (alone, nothing waits for it) */
static int memory_refusal(job *j, int on_gpu, int *requeue, int *refused) {
    plat_lock(&g_mu);
    *requeue = on_gpu && g_running_gpu > 1 && !j->retry_alone && !j->cancel && !j->interrupt;
    *refused = !*requeue && !j->cancel && !j->interrupt && model_train_after(j);
    plat_unlock(&g_mu);
    return *requeue || *refused;
}

void run_job(job *j) {
    api_error e;
    nmz_net *net = NULL, *kept = NULL;
    nmz_dataset *ds = NULL, *vds = NULL, **parts = NULL;
    int n_parts = 0, k, saved_model = 0, from_memory = 0;
    int64_t kept_version = 0;
    char kept_from[24] = "";
    prefetch pf;
    nmz_parts_opts po;
    nmz_train_opts o = nmz_train_defaults(); /* (owns nothing until work_options gives it steps: freed at done) */
    nmz_train_result res;
    nmzp_val *req = NULL;
    char path[CFG_PATH], used[8], storage[8], want[8];
    int64_t version;
    int64_t limit = 0;
    long long max_epochs;
    int header = -1, hb, on_gpu = 0, requeue = 0, timed = 0;
    int refused = 0;     /* out of memory alone: paused, with its reason (refused[]), the jobs after it as they are */
    char refused_why[200] = "";
    nmz_train_memory tm; /* what the training needs, by part (2.3.0) */
    double gpu_t0 = 0, tm_start = nmzp_clock(), tm_model = 0, tm_data = 0, tm_train = 0, tm_save = 0;
    size_t mem0 = 0, mem_peak = 0; /* the library's host memory before the training, and its peak during it */
    char data_src[16] = "";
    nmz_status s;
    user owner;
    memset(&e, 0, sizeof e);
    memset(&res, 0, sizeof res);
    memset(&owner, 0, sizeof owner);
    memset(&pf, 0, sizeof pf);
    if (t_kept && !strcmp(t_kept_for, j->id)) { /* the model's net as the job before it left it */
        kept = t_kept;
        kept_version = t_kept_version;
        snprintf(kept_from, sizeof kept_from, "%s", t_kept_from);
        t_kept = NULL;
    }
    run_kept_drop(NULL);
    plat_lock(&g_mu);
    j->phase[0] = '\0'; /* (a job run again) */
    plat_unlock(&g_mu);
    work_prepared_start(j->id); /* the datasets made for this job ahead, if any (others go) */
    store_part_scope(j->id, NULL); /* (round 5e) its stage's parts by their names, on this thread */
    snprintf(owner.name, sizeof owner.name, "%s", j->owner);
    owner.perms = j->owner_perms;
    owner.legacy = j->owner_legacy;
    snprintf(owner.project, sizeof owner.project, "%s", j->project);
    work_project(j->project);
    req = nmzp_decode_ex(j->body, j->body_n, 0, 0, NULL, 0);
    snprintf(want, sizeof want, "%s", j->device_req);
    plat_lock(&g_mu);
    if (!strcmp(want, "auto") && g_srv.cuda_usable && gpu_exhausted(j)) snprintf(want, sizeof want, "cpu"); /* the budget */
    plat_unlock(&g_mu);
    if (work_gpu_driver(req, &e) || work_device(want, used, sizeof used, &e)) goto failed;
    {
        int64_t keep = -1; /* keep_alive: checked at submit; the GPU stays this long after the job */
        api_error ke = {0};
        if (!work_keep_alive(req, j->project, j->owner, &keep, &ke)) work_device_keep(keep);
        api_error_clear(&ke);
    }
    on_gpu = !strcmp(used, "cuda");
    plat_lock(&g_mu);
    snprintf(j->device, sizeof j->device, "%s", used);
    if (on_gpu) g_running_gpu++;
    plat_unlock(&g_mu);
    if (on_gpu) { /* the job has the card: the cached models' GPU copies go first, their host copies stay */
        double freed = -1;
        size_t nets = mcache_gpu_job_begin(&freed);
        if (nets) {
            char msg[256];
            if (freed >= 0)
                snprintf(msg, sizeof msg, "the model cache gave back the GPU copies of %zu cached model(s), %.1f MiB, "
                         "before the job (their host copies stay)", nets, freed);
            else
                snprintf(msg, sizeof msg, "the model cache gave back the GPU copies of %zu cached model(s) before the job "
                         "(their host copies stay)", nets);
            log_line(LOG_INFO, "job", "id=%s message=%s", j->id, log_quote(msg));
        }
        nmz_backend_thread_peak_reset(); /* the job's GPU memory peak counts from here */
    }
    if (store_model_file(j->project, j->model, path, sizeof path, &version, storage, &e)) goto failed;
    if (j->restarted && !strcmp(j->type, "train") && found_result(j, path, &owner)) goto done; /* (2.3.0) */
    if (j->resume_epoch > 0) { /* resumed after a restart: the net of its checkpoint, the run goes on from there */
        char ver[NAME_X], cstorage[8];
        int64_t cv;
        api_error ce;
        memset(&ce, 0, sizeof ce);
        snprintf(ver, sizeof ver, "%s@checkpoint", j->model);
        if (store_model_file(j->project, ver, path, sizeof path, &cv, cstorage, &ce)) { /* gone since: from the start */
            log_line(LOG_WARN, "job", "id=%s message=%s", j->id, log_quote("its checkpoint is gone: it runs from the start"));
            plat_lock(&g_mu);
            j->resume_epoch = 0;
            j->resume_batch = 0;
            plat_unlock(&g_mu);
            if (store_model_file(j->project, j->model, path, sizeof path, &version, storage, &e)) {
                api_error_clear(&ce);
                goto failed;
            }
        }
        api_error_clear(&ce);
    }
    if (kept && kept_version == version && !strcmp(j->type, "train") && !j->resume_epoch) { /* the file is still the net it saved */
        char msg[160];
        net = kept;
        kept = NULL;
        from_memory = 1;
        snprintf(msg, sizeof msg, "the model as job %s left it, still in memory%s: not read from its file", kept_from,
                 on_gpu ? " (on the GPU)" : "");
        log_line(LOG_INFO, "job", "id=%s message=%s", j->id, log_quote(msg));
    } else if (work_load(path, &net, &e)) {
        goto failed;
    }
    nmz_net_free(kept); /* not this version's: the file was replaced since */
    kept = NULL;
    if (j->resume_epoch > 0 && !from_memory && checkpoint_position(j, net)) { /* not its checkpoint: from the start */
        log_line(LOG_INFO, "job", "id=%s message=%s", j->id,
                 log_quote("the model's checkpoint is not this job's: it runs from the start"));
        nmz_net_free(net);
        net = NULL;
        plat_lock(&g_mu);
        j->resume_epoch = 0;
        j->resume_batch = 0;
        j->epoch = j->batch = 0;
        j->batches_done = 0;
        plat_unlock(&g_mu);
        if (store_model_file(j->project, j->model, path, sizeof path, &version, storage, &e) || work_load(path, &net, &e))
            goto failed;
    }
    if (!strcmp(j->type, "train") && !j->resume_epoch) { /* (round 5e) a trained model's file without its optimizer
                                                           * state (an older version's copy): it starts from zero */
        int64_t ot = 0;
        if (nmz_net_optimizer_state(net, &ot) < 0 && nmz_net_step(net) > 0) {
            plat_lock(&g_mu);
            if (!j->opt_reset) {
                nmzp_buf nb;
                nmzp_mw nw;
                j->opt_reset = 1;
                nmzp_buf_init(&nb);
                nmzp_mw_init(&nw, &nb);
                nmzp_mw_map(&nw);
                nmzp_mw_kstr(&nw, "note", k_opt_reset_note);
                nmzp_mw_end_map(&nw);
                if (!nmzp_mw_done(&nw)) push_event(j, "note", nb.data, nb.len);
                nmzp_buf_free(&nb);
                write_job(j);
            }
            plat_unlock(&g_mu);
            log_line(LOG_INFO, "job", "id=%s message=%s", j->id, log_quote(k_opt_reset_note));
        }
    }
    tm_model = nmzp_clock();
    if (j->cancel) { /* a cancel during the setup ends it here, not after the data are read */
        api_fail(&e, NMZP_E_CANCELLED, "cancelled");
        goto failed;
    }
    memset(&po, 0, sizeof po);
    if (strcmp(j->type, "train")) { /* predict, importance: the model is read, never written */
        nmzp_buf rb;
        nmzp_mw rw;
        long long lv;
        int r;
        if (nmzp_get_int(req, "limit", &lv) && lv > 0) limit = lv; /* (2.3.0: whole; it was 2e9 at most) */
        if (nmzp_get_bool(req, "header", &hb)) header = hb;
        nmzp_buf_init(&rb);
        nmzp_mw_init(&rw, &rb);
        plat_lock(&g_mu);
        if (!strcmp(j->type, "collect")) job_text(&j->config, "collect into %s with %s", j->collection, j->model);
        else job_text(&j->config, "%s of %s on %s", j->type, j->model, j->dataset);
        plat_unlock(&g_mu);
        r = !strcmp(j->type, "predict")   ? run_predict(j, net, req, limit, header, on_gpu, &gpu_t0, &rw, &e)
            : !strcmp(j->type, "collect") ? run_collect(j, net, req, on_gpu, &gpu_t0, &rw, &e)
                                          : run_importance(j, net, req, limit, header, on_gpu, &gpu_t0, &rw, &e);
        if (r || nmzp_mw_done(&rw)) {
            if (!r) api_fail(&e, NMZP_E_INTERNAL, "out of memory");
            nmzp_buf_free(&rb);
            goto failed;
        }
        plat_lock(&g_mu);
        free(j->result_mp);
        free(j->groups_mp); /* the result has them */
        j->groups_mp = NULL;
        j->result_mp = (unsigned char *)rb.data;
        j->result_n = rb.len;
        j->has_result = 1;
        finish(j, j->cancel ? J_CANCELLED : J_SUCCEEDED);
        if (!strcmp(j->type, "collect") && j->state == J_SUCCEEDED) { /* (round 6d) its file: done with */
            char ip[CFG_PATH];
            if (!job_file(j->id, ".in", ip, sizeof ip)) plat_remove(ip);
            j->disk[JOB_INPUT] = 0;
        }
        plat_unlock(&g_mu);
        goto done;
    }
    o = *nmz_net_train_config(net);
    if (work_options(req, &o, &e)) goto failed;
    if (j->sample_prime && (!nmz_net_is_sequence(net) || (!nmz_net_vocab(net) && !nmz_net_tokenizer(net)))) {
        api_fail(&e, NMZP_E_INVALID_ARGUMENT, "sample: %s is not a text model (it has no vocabulary to write with)", j->model);
        goto failed;
    }
    if (j->sample_prime && nmz_net_generate_check(net) != NMZ_OK) {
        api_fail(&e, NMZP_E_INVALID_ARGUMENT, "sample: %s", nmz_last_error());
        goto failed;
    }
    o.schedule_from = (float)j->sched_from; /* a stage of a plan: its share of the plan's one schedule */
    o.schedule_span = (float)j->sched_span;
    o.resume_epoch = j->resume_epoch; /* resumed: where it goes on */
    o.resume_batch = j->resume_batch;
    max_epochs = settings_int(j->project, j->owner, SET_MAX_EPOCHS);
    if (o.max_epochs > max_epochs) {
        api_fail(&e, NMZP_E_INVALID_ARGUMENT, "epochs %d is more than project %s allows (max_epochs %lld)", o.max_epochs,
                 j->project, max_epochs);
        goto failed;
    }
    {
        long long lv;
        if (nmzp_get_int(req, "limit", &lv) && lv > 0) limit = lv; /* (2.3.0: whole; it was 2e9 at most) */
    }
    if (nmzp_get_bool(req, "header", &hb)) header = hb;
    if (j->n_parts && !parts_prepared(j)) { /* (round 5e) its stage's parts cut now, once no other part of their
                                              * datasets is on the disk (read ahead into memory: not cut again) */
        int c;
        while ((c = store_parts_cut(j->project, j->id, 250, &e)) == 1)
            if (j->cancel || j->interrupt) break;
        if (c) {
            if (c == 1) api_fail(&e, NMZP_E_CANCELLED, "cancelled");
            goto failed;
        }
    }
    { /* every dataset of the run, from the parsed tables (each refused by the library when it does not fit) */
        const char *groups = nmzp_get_str(req, "normalize_groups");
        n_parts = j->n_sets ? j->n_sets : 1;
        if (!(parts = calloc((size_t)n_parts, sizeof *parts))) {
            api_fail(&e, NMZP_E_OUT_OF_MEMORY, "out of memory");
            goto failed;
        }
        for (k = 0; k < n_parts; k++) {
            if (j->cancel) { /* between the datasets of the setup */
                api_fail(&e, NMZP_E_CANCELLED, "cancelled");
                goto failed;
            }
            if (work_data_ex(net, j->n_sets ? j->sets[k] : j->dataset, (int)limit, header, o.seq_len, req, WORK_DATA_TRAIN,
                            &parts[k], &e))
                goto failed;
            if (k == 0) snprintf(data_src, sizeof data_src, "%s", dcache_last_source());
        }
        ds = parts[0];
        if (j->cancel) {
            api_fail(&e, NMZP_E_CANCELLED, "cancelled");
            goto failed;
        }
        if (j->n_vsets > 1) { /* each validation dataset read as one is, then joined in order */
            nmz_dataset **vp = calloc((size_t)j->n_vsets, sizeof *vp);
            int k2, bad = !vp;
            nmz_status cs;
            if (bad) api_fail(&e, NMZP_E_INTERNAL, "out of memory");
            for (k2 = 0; !bad && k2 < j->n_vsets; k2++)
                bad = work_data_ex(net, j->vsets[k2], 0, header, o.seq_len, req, WORK_DATA_VALIDATION, &vp[k2], &e) != 0;
            if (!bad && (cs = nmz_dataset_concat(&vds, (const nmz_dataset *const *)vp, j->n_vsets)) != NMZ_OK) {
                api_lib_fail(&e, cs, "joining the validation datasets");
                bad = 1;
            }
            if (!bad) { /* (round 6a: val-per-file) each one's rows: the pass reports each one's loss and accuracy */
                free(j->vpart_rows);
                if ((j->vpart_rows = malloc((size_t)j->n_vsets * sizeof *j->vpart_rows)) != NULL) {
                    for (k2 = 0; k2 < j->n_vsets; k2++) j->vpart_rows[k2] = vp[k2]->n_samples;
                    o.val_part_rows = j->vpart_rows;
                    o.n_val_parts = j->n_vsets;
                }
            }
            for (k2 = 0; vp && k2 < j->n_vsets; k2++) work_dataset_free(vp[k2]);
            free(vp);
            if (bad) goto failed;
        } else if (j->validation[0] &&
                   work_data_ex(net, j->validation, 0, header, o.seq_len, req, WORK_DATA_VALIDATION, &vds, &e)) {
            goto failed;
        }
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
            work_dataset_free(nd);
            if (ns != NMZ_OK) {
                api_lib_fail(&e, ns, "normalize_from");
                goto failed;
            }
        }
        {
            int b = 0;
            long long sd;
            if (nmzp_get_bool(req, "shuffle_files", &b)) po.shuffle_parts = b;
            if (nmzp_get_int(req, "shuffle_files_from", &sd)) { /* a curriculum: the listed order before epoch N */
                if (sd < 1 || sd > INT_MAX) { /* (an int: it was at most 1 000 000) */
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
    if (j->n_parts) store_parts_drop(j->project, j->id); /* (round 5e) read: its parts go (cut again if it runs again) */
    { /* (round 5e) the datasets that trained the model, and validated it: `datasets delete -m MODEL` */
        int k2;
        if (j->n_sets)
            for (k2 = 0; k2 < j->n_sets; k2++) store_dataset_link(j->project, j->sets[k2], j->model);
        else
            store_dataset_link(j->project, j->dataset, j->model);
        if (j->n_vsets)
            for (k2 = 0; k2 < j->n_vsets; k2++) store_dataset_link(j->project, j->vsets[k2], j->model);
        else if (j->validation[0])
            store_dataset_link(j->project, j->validation, j->model);
        if (j->norm_from[0]) store_dataset_link(j->project, j->norm_from, j->model);
    }
    work_prepared_start(NULL); /* those made ahead and not taken */
    pf.n_inputs = nmz_net_input_size(net);
    if (!nmz_net_is_sequence(net)) prefetch_next(j, &pf); /* a text model's data are not tables */
    {
        char *cfg;
        /* the mini-batches of an epoch, known before the first one ends, and the schedule of this run (its end
         * rate and warm-up worked out from the run's rate and updates), as the library will train */
        int64_t per_epoch = nmz_train_batches(&o, (const nmz_dataset *const *)parts, n_parts, vds);
        nmz_train_opts run = o;
        nmz_train_resolve(&run, nmz_train_schedule_updates(&o, per_epoch));
        cfg = work_train_describe(&run); /* (2.3.0) whole: it was cut at 599 characters (a long lr_steps) */
        plat_lock(&g_mu);
        job_text(&j->config, "%s", cfg ? cfg : "");
        free(cfg);
        if (per_epoch > 0) j->batches = per_epoch;
        j->epochs = o.max_epochs;
        j->run_batch = o.batch_size;
        j->run_accumulate = o.accumulate > 1 ? o.accumulate : 1;
        if (j->resume_epoch > 0) { /* the batches before the checkpoint count as done */
            j->batches_done = (long long)(j->resume_epoch - 1) * j->batches + j->resume_batch;
            j->epoch = j->resume_epoch - 1;
        }
        j->target_loss = o.target_loss;
        j->model_version = version; /* what a resume after a restart checks */
        plat_unlock(&g_mu);
        begin_compute(j, on_gpu, &gpu_t0);
    }
    o.on_epoch = on_epoch;
    o.on_batch = on_batch;
    o.on_phase = on_phase;
    o.on_checkpoint = on_checkpoint;
    o.user = j;
    j->eval_s = j->val_s = 0.0;
    o.output_metrics = 1; /* each epoch's AUC of the bce outputs, when there is a validation split */
    plat_lock(&g_mu);
    j->run_net = net; /* for the checkpoints */
    j->run_pf = &pf;
    j->run_owner = &owner;
    j->ckpt_t = nmzp_clock(); /* checkpoint_minutes count from here */
    j->ckpt_at = j->batches_done; /* ... and checkpoint_batches */
    j->restarted = 0; /* it trains: its model's file is not its result (found again at the next restart) */
    j->run_ds = parts ? parts[0] : ds; /* the health checks' rows, as the program takes them */
    { /* (round 6a: count-options) the collapse checks' rows: the request's "health_rows", else [jobs] health_rows (it was
       * 256, fixed), at most a mini-batch */
        long long hr = g_srv.cfg.health_rows;
        if (!nmzp_get_int(req, "health_rows", &hr) || hr < 1) hr = g_srv.cfg.health_rows;
        j->health_rows = o.batch_size > 0 && o.batch_size < hr ? o.batch_size : (int64_t)hr;
    }
    j->health_every = o.max_epochs >= 10 ? o.max_epochs / 10 : 1;
    j->warned = 0;
    plat_unlock(&g_mu);
    { /* the check the library makes before it allocates anything, made here first: its parts logged, and a job
       * that does not fit is refused before it trains: it waits for a GPU it shares with other jobs, else it is
       * paused with its reason, and the jobs after it on its model (the rest of its plan) wait as they are */
        const nmz_dataset *one = ds;
        const int whole = n_parts == 1 && !po.shuffle_parts;
        s = nmz_net_train_check(net, whole ? &one : (const nmz_dataset *const *)parts, whole ? 1 : n_parts, vds, &o,
                                &tm);
        log_train_memory(j, &tm, on_gpu, s);
        if (s == NMZ_ERR_NOMEM) {
            char a[32], b[32];
            snprintf(refused_why, sizeof refused_why, "it needs %s of %s and %s is available", mb_text(tm.need, a),
                     on_gpu ? "the GPU's memory" : "memory", mb_text(tm.available, b));
            if (memory_refusal(j, on_gpu, &requeue, &refused)) goto done;
            api_fail(&e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
            goto failed;
        }
        if (s != NMZ_OK) {
            api_lib_fail(&e, s, "training");
            goto failed;
        }
    }
    mem0 = nmz_memory_thread_used(); /* this job's own, not the other jobs' that train at the same time */
    nmz_memory_thread_peak_reset();
    if (n_parts == 1 && !po.shuffle_parts)
        s = nmz_net_train_val(net, ds, vds, &o, &res);
    else
        s = nmz_net_train_parts(net, (const nmz_dataset *const *)parts, n_parts, vds, &o, &po, &res);
    tm_train = nmzp_clock();
    mem_peak = nmz_memory_thread_peak();
    plat_lock(&g_mu);
    j->run_net = NULL;
    j->run_pf = NULL;
    j->run_owner = NULL;
    j->run_ds = NULL;
    plat_unlock(&g_mu);
    if (on_gpu) log_gpu_used(j);
    if (s == NMZ_ERR_NOMEM) { /* while it trained, though the check said it fits: nothing was saved */
        char a[32];
        log_line(LOG_WARN, "job", "id=%s message=%s need_mb=%.1f", j->id,
                 log_quote("out of memory while training, though the check before it counted what it needs"),
                 tm.need / 1048576.0);
        snprintf(refused_why, sizeof refused_why, "it ran out of %s while training (the check before it counted %s)",
                 on_gpu ? "the GPU's memory" : "memory", mb_text(tm.need, a));
        if (memory_refusal(j, on_gpu, &requeue, &refused)) goto done; /* wait for the GPU to be free, or paused */
        api_fail(&e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
        goto failed;
    }
    if (s != NMZ_OK) {
        api_lib_fail(&e, s, "training");
        goto failed;
    }
    if (j->test_failed) { /* (tests only) as a library error in the middle of the training */
        j->test_failed = 0;
        api_fail(&e, NMZP_E_INTERNAL, "a failure the test asked for (NMZS_TEST_FAIL)");
        goto failed;
    }
    if (j->interrupt && !j->cancel) { /* the server stops: nothing is written, so it can resume after the restart */
        plat_lock(&g_mu);
        stopped_by_server(j);
        plat_unlock(&g_mu);
        goto done;
    }
    if (on_gpu) /* this job's own: its thread's tensors at most (the library's per-thread peak), not the server's peak since it started */
        j->gpu_peak_mb = (double)nmz_backend_thread_peak() / 1048576.0;
    if (j->stage_n && res.epochs > 0) make_sample(j, net, res.epochs); /* a stage: one sample, at its end */
    /* where the result goes (PROTOCOL.md §14): the trained weights replace the model's, as its new version, so the
     * job queued after it on the model starts from them. "save": "server" keeps a client model in the store from
     * now on; "client" leaves the model where it is */
    if (j->batches_done > 0) {
        int created = 0;
        plat_lock(&g_mu);
        set_phase(j, "saving");
        plat_unlock(&g_mu);
        result_app_data(j, net, &res); /* (2.3.0) the job and its result with the weights: a crash after this write
                                         * finds them there, and the job ends as it did, without training again */
        if (store_put_model(j->project, j->model, &owner, !strcmp(j->save, "server") ? "server" : storage, net, 2, j->id,
                            NULL, &created, &e))
            goto failed;
        snprintf(j->output_model, sizeof j->output_model, "%s", j->model);
        saved_model = 1; /* the model's file is this net now */
        if (j->as[0]) { /* also a read-only saved version MODEL@as (replaced when the same version is saved again) */
            char ver[NAME_N * 2 + 1];
            int vc = 0;
            snprintf(ver, sizeof ver, "%s@%s", j->model, j->as);
            if (store_put_model(j->project, ver, &owner, "server", net, 1, NULL, NULL, &vc, &e)) goto failed;
            store_model_set_job(j->project, ver, j->id);
        }
    }
    plat_test_crash("final_end", NULL); /* (tests: saved, the job's end not yet written) */
    tm_save = nmzp_clock();
    timed = 1;
    if (saved_model) keep_for_next(j, &net);
    plat_lock(&g_mu);
    j->res = res;
    j->has_result = 1;
    finish(j, j->cancel ? J_CANCELLED : J_SUCCEEDED);
    plat_unlock(&g_mu);
    goto done;
failed:
    plat_lock(&g_mu);
    free(j->groups_mp); /* an importance job's groups so far: a run again starts over */
    j->groups_mp = NULL;
    if (j->cancel && WORKING(j) && (!e.code || e.code == NMZP_E_CANCELLED)) finish(j, J_CANCELLED);
    /* the server stopped while the job read its model and data (preparing): interrupted like a running job, so
     * it runs again after the restart; it failed before, and a batch's cancel then missed it */
    else if (j->interrupt && WORKING(j) && (!e.code || e.code == NMZP_E_CANCELLED)) stopped_by_server(j);
    else fail_job(j, &e);
    plat_unlock(&g_mu);
done:
    nmz_train_opts_free(&o); /* (2.3.0's round 5d) the lr steps the job's options gave, the library's lists */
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
    if (refused) { /* paused, not failed: the jobs after it on its model wait behind it, as they are */
        plat_lock(&g_mu);
        j->state = J_QUEUED;
        j->paused = 1;
        j->started = 0;
        j->epoch = j->batch = 0;
        j->batches_done = 0;
        job_text(&j->refused, "%s", refused_why);
        job_text(&j->waiting, "paused: %s (`jobs resume %s` runs it again, `jobs cancel %s` cancels it "
                 "and the jobs after it)", JT(j->refused), j->id, j->id);
        push_state(j, "state");
        log_line(LOG_WARN, "job", "id=%s message=%s reason=%s", j->id,
                 log_quote("refused for memory: paused, and the jobs after it on its model wait (`jobs resume` runs "
                           "it again, `jobs cancel` cancels it and them)"),
                 log_quote(nmz_last_error()));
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
        mcache_gpu_job_end();
    }
    if (on_gpu) { /* failed, stopped or run again: its buffers, grown for this run, go now (not at the next release) */
        int ended_ok;
        plat_lock(&g_mu);
        ended_ok = j->state == J_SUCCEEDED;
        plat_unlock(&g_mu);
        if (!ended_ok) nmz_backend_thread_release(1);
    }
    work_device_done();
    prefetch_end(&pf);
    if (j->n_parts) store_parts_drop(j->project, j->id); /* (round 5e: a failure before its data were read) */
    store_part_scope(NULL, NULL);
    nmz_net_free(kept);
    for (k = 0; parts && k < n_parts; k++) work_dataset_free(parts[k]);
    free(parts);
    work_dataset_free(vds);
    nmz_net_free(net);
    nmzp_val_free(req);
    api_error_clear(&e);
    if (on_gpu) work_gpu_note(j->id, 1); /* what the GPU holds after the job: flat from job to job */
    if (timed) /* where a training job's time went: the setup beside the training */
        log_line(LOG_INFO, "job",
                 "id=%s message=timing model_s=%.4f model=%s data_s=%.4f data=%s train_s=%.4f evaluating_s=%.4f "
                 "validating_s=%.4f save_s=%.4f cleanup_s=%.4f train_host_mb=%.1f", j->id, tm_model - tm_start,
                 from_memory ? "memory" : "file", tm_data - tm_model, data_src[0] ? data_src : "other",
                 tm_train - tm_data, j->eval_s, j->val_s, tm_save - tm_train, nmzp_clock() - tm_save,
                 (mem_peak > mem0 ? mem_peak - mem0 : 0) / 1048576.0);
}
