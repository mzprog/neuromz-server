/* jobs.c — the training queue (PROTOCOL.md §7).
 *
 * Jobs wait in submission order; max_concurrent worker threads take them.
 * Each worker selects its job's device for itself (nmz_backend_select_thread)
 * and trains its own nmz_net, so CPU and GPU jobs run side by side (the
 * library gives every thread its own CUDA stream). Progress comes from the
 * library's on_epoch / on_batch callbacks; a cancel makes on_batch ask the
 * library to stop after the current batch. A job that runs out of GPU
 * memory while other GPU jobs run goes back to the queue and runs again
 * when it has the GPU to itself; out of memory alone, it fails cleanly
 * (decision S12). Jobs live in memory: a restart forgets them (S13). */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"

enum { J_QUEUED, J_RUNNING, J_SUCCEEDED, J_FAILED, J_CANCELLED };
static const char *const k_state[] = {"queued", "running", "succeeded", "failed", "cancelled"};

typedef struct jevent {
    long id;
    char type[8];
    char *data;
} jevent;

typedef struct job {
    char id[24], owner[64], model[65], dataset[65], validation[65];
    char device_req[8], device[8], save[8], output_model[80];
    unsigned owner_perms;
    int state, claimed, retry_alone, watchers;
    long long created, started, finished;
    char *body; /* the request, parsed again by the worker */
    char config[600];
    /* progress */
    int epoch, epochs, batch, batches, batches_done;
    double loss, acc, vloss, vacc, lr, t0, elapsed;
    long batch_seq;
    /* result */
    int has_result;
    nmz_train_result res;
    char err_code[32], err_msg[700];
    double gpu_peak_mb;
    volatile int cancel;
    jevent *ev;
    int n_ev, cap_ev;
    struct job *next;
} job;

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static plat_cond g_work, g_events;
static job *g_jobs;
static int g_seq, g_running_gpu, g_nworkers, g_stopping;
static plat_thread *g_workers;

/* ------------------------------------------------------------ objects */

static void num_or_null(nmzp_jw *w, const char *k, double v, int have) {
    if (have && isfinite(v)) nmzp_jw_knum(w, k, v);
    else nmzp_jw_knull(w, k);
}

static void job_object(const job *j, nmzp_jw *w) { /* lock held */
    char t[32];
    nmzp_jw_obj(w);
    nmzp_jw_kstr(w, "id", j->id);
    nmzp_jw_kstr(w, "type", "train");
    nmzp_jw_kstr(w, "state", k_state[j->state]);
    nmzp_jw_kstr(w, "owner", j->owner);
    nmzp_jw_kstr(w, "model", j->model);
    nmzp_jw_kstr(w, "dataset", j->dataset);
    nmzp_jw_kstr(w, "validation", j->validation[0] ? j->validation : NULL);
    nmzp_jw_kstr(w, "device_requested", j->device_req);
    nmzp_jw_kstr(w, "device", j->device[0] ? j->device : NULL);
    nmzp_jw_kstr(w, "save", j->save);
    nmzp_time_rfc3339(j->created, t);
    nmzp_jw_kstr(w, "created", t);
    if (j->started) nmzp_time_rfc3339(j->started, t);
    nmzp_jw_kstr(w, "started", j->started ? t : NULL);
    if (j->finished) nmzp_time_rfc3339(j->finished, t);
    nmzp_jw_kstr(w, "finished", j->finished ? t : NULL);
    nmzp_jw_kstr(w, "config", j->config[0] ? j->config : NULL);
    nmzp_jw_key(w, "progress");
    if (j->started) {
        nmzp_jw_obj(w);
        nmzp_jw_kint(w, "epoch", j->epoch);
        nmzp_jw_kint(w, "epochs", j->epochs);
        nmzp_jw_kint(w, "batch", j->batch);
        nmzp_jw_kint(w, "batches", j->batches);
        num_or_null(w, "loss", j->loss, j->epoch > 0 || j->batch > 0);
        num_or_null(w, "accuracy", j->acc, j->epoch > 0);
        num_or_null(w, "val_loss", j->vloss, j->epoch > 0);
        num_or_null(w, "val_accuracy", j->vacc, j->epoch > 0);
        nmzp_jw_knum(w, "learning_rate", j->lr);
        nmzp_jw_knum(w, "elapsed_s", j->state == J_RUNNING ? nmzp_clock() - j->t0 : j->elapsed);
        nmzp_jw_end_obj(w);
    } else {
        nmzp_jw_null(w);
    }
    nmzp_jw_key(w, "result");
    if (j->has_result) {
        nmzp_jw_obj(w);
        nmzp_jw_kint(w, "epochs", j->res.epochs);
        num_or_null(w, "loss", j->res.loss, 1);
        num_or_null(w, "accuracy", j->res.accuracy, 1);
        num_or_null(w, "val_loss", j->res.val_loss, 1);
        num_or_null(w, "val_accuracy", j->res.val_accuracy, 1);
        nmzp_jw_kbool(w, "converged", j->res.converged);
        nmzp_jw_kbool(w, "stopped", j->res.stopped);
        nmzp_jw_kint(w, "best_epoch", j->res.best_epoch);
        nmzp_jw_end_obj(w);
    } else {
        nmzp_jw_null(w);
    }
    nmzp_jw_key(w, "error");
    if (j->err_code[0]) {
        nmzp_jw_obj(w);
        nmzp_jw_kstr(w, "code", j->err_code);
        nmzp_jw_kstr(w, "message", j->err_msg);
        nmzp_jw_end_obj(w);
    } else {
        nmzp_jw_null(w);
    }
    nmzp_jw_kstr(w, "output_model", j->output_model[0] ? j->output_model : NULL);
    if (j->gpu_peak_mb > 0) nmzp_jw_knum(w, "gpu_memory_peak_mb", j->gpu_peak_mb);
    else nmzp_jw_knull(w, "gpu_memory_peak_mb");
    nmzp_jw_end_obj(w);
}

/* a numbered event (lock held); data = JSON text */
static void push_event(job *j, const char *type, const char *data) {
    if (j->n_ev == j->cap_ev) {
        int nc = j->cap_ev ? j->cap_ev * 2 : 16;
        jevent *ne = realloc(j->ev, (size_t)nc * sizeof *ne);
        if (!ne) return;
        j->ev = ne;
        j->cap_ev = nc;
    }
    j->ev[j->n_ev].id = j->n_ev + 1;
    snprintf(j->ev[j->n_ev].type, sizeof j->ev[j->n_ev].type, "%s", type);
    {
        size_t n = strlen(data) + 1;
        if (!(j->ev[j->n_ev].data = malloc(n))) return;
        memcpy(j->ev[j->n_ev].data, data, n);
    }
    j->n_ev++;
    plat_cond_broadcast(&g_events);
}

static void push_state(job *j, const char *type) { /* lock held */
    nmzp_buf b;
    nmzp_jw w;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    job_object(j, &w);
    if (!b.oom) push_event(j, type, b.data);
    nmzp_buf_free(&b);
    log_line(j->state == J_FAILED ? LOG_WARN : LOG_INFO, "job",
             "id=%s state=%s model=%s dataset=%s device=%s save=%s user=%s%s%s", j->id, k_state[j->state], j->model,
             j->dataset, j->device[0] ? j->device : j->device_req, j->save, log_quote(j->owner),
             j->err_code[0] ? " error=" : "", j->err_code[0] ? log_quote(j->err_msg) : "");
}

static job *find(const char *id) {
    job *j;
    for (j = g_jobs; j; j = j->next)
        if (!strcmp(j->id, id)) return j;
    return NULL;
}

static void free_job(job *j) {
    int i;
    for (i = 0; i < j->n_ev; i++) free(j->ev[i].data);
    free(j->ev);
    free(j->body);
    free(j);
}

static void finish(job *j, int state) { /* lock held */
    j->state = state;
    j->finished = nmzp_now();
    j->elapsed = j->t0 > 0 ? nmzp_clock() - j->t0 : 0;
    if (j->claimed) store_model_unclaim(j->model, j->id);
    j->claimed = 0;
    push_state(j, "end");
}

static void fail_job(job *j, const api_error *e) { /* lock held */
    snprintf(j->err_code, sizeof j->err_code, "%s", e->code);
    snprintf(j->err_msg, sizeof j->err_msg, "%s", e->message);
    finish(j, J_FAILED);
}

/* ---------------------------------------------------------- callbacks */

static int on_epoch(const nmz_epoch_info *info, void *ud) {
    job *j = (job *)ud;
    nmzp_buf b;
    nmzp_jw w;
    int stop;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    plat_lock(&g_mu);
    j->epoch = info->epoch;
    j->loss = info->loss;
    j->acc = info->accuracy;
    j->vloss = info->val_loss;
    j->vacc = info->val_accuracy;
    j->lr = info->learning_rate;
    nmzp_jw_obj(&w);
    nmzp_jw_kint(&w, "epoch", info->epoch);
    num_or_null(&w, "loss", info->loss, 1);
    num_or_null(&w, "accuracy", info->accuracy, 1);
    num_or_null(&w, "val_loss", info->val_loss, 1);
    num_or_null(&w, "val_accuracy", info->val_accuracy, 1);
    nmzp_jw_knum(&w, "learning_rate", info->learning_rate);
    nmzp_jw_kint(&w, "clipped_batches", info->clipped_batches);
    nmzp_jw_kbool(&w, "improved", info->improved);
    nmzp_jw_knum(&w, "elapsed_s", nmzp_clock() - j->t0);
    nmzp_jw_end_obj(&w);
    if (!b.oom) push_event(j, "epoch", b.data);
    stop = j->cancel || g_stopping;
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
    stop = j->cancel || g_stopping;
    plat_unlock(&g_mu);
    if (j->batch_seq % 8 == 0) plat_cond_broadcast(&g_events); /* live batch events: a few per second at most */
    return stop;
}

/* -------------------------------------------------------------- a run */

static void run_job(job *j) {
    api_error e;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL, *vds = NULL;
    nmz_train_opts o;
    nmz_train_result res;
    nmzp_json *req = NULL;
    char path[CFG_PATH], used[8], storage[8];
    long version, limit = 0;
    int header = -1, hb, on_gpu = 0, requeue = 0;
    double d;
    nmz_status s;
    user owner;
    memset(&e, 0, sizeof e);
    memset(&res, 0, sizeof res);
    snprintf(owner.name, sizeof owner.name, "%s", j->owner);
    owner.perms = j->owner_perms;
    req = nmzp_json_parse(j->body, strlen(j->body), 64, NULL, 0);
    if (work_device(j->device_req, used, sizeof used, &e)) goto failed;
    on_gpu = !strcmp(used, "cuda");
    plat_lock(&g_mu);
    snprintf(j->device, sizeof j->device, "%s", used);
    if (on_gpu) g_running_gpu++;
    plat_unlock(&g_mu);
    if (store_model_file(j->model, path, sizeof path, &version, storage, &e) || work_load(path, &net, &e)) goto failed;
    o = *nmz_net_train_config(net);
    if (work_options(req, &o, &e)) goto failed;
    if (nmzp_json_get_num(req, "limit", &d) && d > 0) limit = (long)d;
    if (nmzp_json_get_bool(req, "header", &hb)) header = hb;
    if (work_data(net, j->dataset, (int)limit, header, o.seq_len, &ds, &e)) goto failed;
    if (j->validation[0] && work_data(net, j->validation, 0, header, o.seq_len, &vds, &e)) goto failed;
    {
        char cfg[600];
        nmz_train_describe(&o, cfg, sizeof cfg);
        plat_lock(&g_mu);
        snprintf(j->config, sizeof j->config, "%s", cfg);
        j->epochs = o.max_epochs;
        push_state(j, "state"); /* running: with its device and configuration */
        plat_unlock(&g_mu);
    }
    o.on_epoch = on_epoch;
    o.on_batch = on_batch;
    o.user = j;
    s = nmz_net_train_val(net, ds, vds, &o, &res);
    if (s == NMZ_ERR_NOMEM && on_gpu) {
        plat_lock(&g_mu);
        requeue = g_running_gpu > 1 && !j->retry_alone && !j->cancel;
        plat_unlock(&g_mu);
        if (requeue) goto done; /* wait for the GPU to be free, then once more */
        api_fail(&e, 507, "out_of_memory", "%s", nmz_last_error());
        goto failed;
    }
    if (s != NMZ_OK) {
        api_lib_fail(&e, s, "training");
        goto failed;
    }
    if (on_gpu) {
        nmz_device_info di;
        if (nmz_backend_info(&di) == NMZ_OK) j->gpu_peak_mb = di.mem_peak / 1048576.0;
    }
    /* where the result goes (PROTOCOL.md §10) */
    if (j->batches_done > 0) {
        int created = 0;
        if (!strcmp(j->save, "client") && !strcmp(storage, "server")) {
            char out[160];
            snprintf(out, sizeof out, "%s.%s", j->model, j->id);
            if (strlen(out) > 64) snprintf(out, sizeof out, "m.%s", j->id);
            if (store_put_model(out, &owner, "client", net, 1, NULL, &created, &e)) goto failed;
            snprintf(j->output_model, sizeof j->output_model, "%.64s", out); /* at most 64, above */
        } else {
            if (store_put_model(j->model, &owner, j->save, net, 2, j->id, &created, &e)) goto failed;
            snprintf(j->output_model, sizeof j->output_model, "%s", j->model);
        }
    }
    plat_lock(&g_mu);
    j->res = res;
    j->has_result = 1;
    finish(j, j->cancel ? J_CANCELLED : J_SUCCEEDED);
    plat_unlock(&g_mu);
    goto done;
failed:
    plat_lock(&g_mu);
    if (j->cancel && j->state == J_RUNNING && !e.code[0]) finish(j, J_CANCELLED);
    else fail_job(j, &e);
    plat_unlock(&g_mu);
done:
    if (requeue) {
        plat_lock(&g_mu);
        j->state = J_QUEUED;
        j->retry_alone = 1;
        j->started = 0;
        j->epoch = j->batch = j->batches_done = 0;
        push_state(j, "state");
        log_line(LOG_INFO, "job", "id=%s message=%s", j->id,
                 log_quote("out of GPU memory beside other jobs: it runs again when the GPU is free"));
        plat_unlock(&g_mu);
    }
    if (on_gpu) {
        plat_lock(&g_mu);
        g_running_gpu--;
        plat_cond_broadcast(&g_work);
        plat_unlock(&g_mu);
    }
    work_device_done();
    nmz_dataset_free(ds);
    nmz_dataset_free(vds);
    nmz_net_free(net);
    nmzp_json_free(req);
}

/* the oldest runnable job (lock held) */
static job *next_job(void) {
    job *j, *pick = NULL;
    for (j = g_jobs; j; j = j->next) /* the list is newest first: the last match is the oldest */
        if (j->state == J_QUEUED && (!j->retry_alone || g_running_gpu == 0)) pick = j;
    return pick;
}

static void worker(void *arg) {
    (void)arg;
    plat_lock(&g_mu);
    while (!g_stopping) {
        job *j = next_job();
        if (!j) {
            plat_cond_wait(&g_work, &g_mu, 1000);
            continue;
        }
        j->state = J_RUNNING; /* announced by run_job once its device and options are known */
        j->started = nmzp_now();
        j->t0 = nmzp_clock();
        plat_unlock(&g_mu);
        run_job(j);
        plat_lock(&g_mu);
    }
    plat_unlock(&g_mu);
}

int jobs_start(char *err, size_t errn) {
    int i;
    plat_cond_init(&g_work);
    plat_cond_init(&g_events);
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
    for (j = g_jobs; j; j = j->next) {
        if (j->state == J_RUNNING) j->cancel = 1;
        if (j->state == J_QUEUED) finish(j, J_CANCELLED);
    }
    plat_cond_broadcast(&g_work);
    plat_cond_broadcast(&g_events);
    plat_unlock(&g_mu);
    for (i = 0; i < g_nworkers; i++) plat_thread_join(&g_workers[i]);
    free(g_workers);
    g_workers = NULL;
    plat_lock(&g_mu);
    while (g_jobs) {
        j = g_jobs;
        g_jobs = j->next;
        free_job(j);
    }
    plat_unlock(&g_mu);
}

int jobs_running_on_gpu(void) {
    int n;
    plat_lock(&g_mu);
    n = g_running_gpu;
    plat_unlock(&g_mu);
    return n;
}

/* ------------------------------------------------------------ the API */

int jobs_submit(const nmzp_json *req, const user *u, nmzp_jw *w, api_error *e) {
    const char *type = nmzp_json_get_str(req, "type"), *model = nmzp_json_get_str(req, "model");
    const char *dataset = nmzp_json_get_str(req, "dataset"), *validation = nmzp_json_get_str(req, "validation");
    const char *device = nmzp_json_get_str(req, "device"), *save = nmzp_json_get_str(req, "save");
    char path[CFG_PATH], format[16], labels[CFG_PATH], storage[8];
    long version;
    nmz_train_opts probe = nmz_train_defaults();
    nmzp_buf body;
    nmzp_jw bw;
    job *j, *it;
    int queued = 0, writes;
    if (type && strcmp(type, "train")) return api_fail(e, 400, "bad_request", "type must be \"train\"");
    if (!model || !dataset) return api_fail(e, 400, "bad_request", "\"model\" and \"dataset\" are required");
    if (!nmzp_name_valid(model) || !nmzp_name_valid(dataset) || (validation && !nmzp_name_valid(validation)))
        return api_fail(e, 400, "invalid_name", "a model or dataset name is not valid");
    if (!device) device = g_srv.cfg.backend;
    if (strcmp(device, "auto") && strcmp(device, "cpu") && strcmp(device, "cuda"))
        return api_fail(e, 400, "bad_request", "device must be auto, cpu or cuda");
    if (!strcmp(device, "cuda") && !g_srv.cuda_usable)
        return api_fail(e, 503, "unavailable", "the cuda device is not available on this server: %s", g_srv.cuda_reason);
    if (!save) save = g_srv.cfg.default_save;
    if (strcmp(save, "server") && strcmp(save, "client")) return api_fail(e, 400, "bad_request", "save must be server or client");
    if (!strcmp(save, "server") ? !g_srv.cfg.allow_server : !g_srv.cfg.allow_client)
        return api_fail(e, 403, "save_not_allowed", "this server does not allow save=%s", save);
    if (store_model_file(model, path, sizeof path, &version, storage, e)) return -1;
    if (store_dataset_files(dataset, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) return -1;
    if (validation && store_dataset_files(validation, path, sizeof path, format, sizeof format, labels, sizeof labels, e))
        return -1;
    if (work_options(req, &probe, e)) return -1; /* the options are checked now, applied by the worker */
    if (!(j = calloc(1, sizeof *j))) return api_fail(e, 500, "internal", "out of memory");
    /* the worker reads the request again: keep it as text */
    nmzp_buf_init(&body);
    nmzp_jw_init(&bw, &body);
    nmzp_jw_obj(&bw);
    if (nmzp_json_get(req, "options")) {
        const nmzp_json *op = nmzp_json_get(req, "options");
        size_t k;
        nmzp_jw_key(&bw, "options");
        nmzp_jw_obj(&bw);
        for (k = 0; k < op->n; k++) {
            const nmzp_json *v = op->items[k];
            if (v->type == NMZP_JSON_NUMBER) nmzp_jw_knum(&bw, v->key, v->number);
            else if (v->type == NMZP_JSON_STRING) nmzp_jw_kstr(&bw, v->key, v->string);
            else if (v->type == NMZP_JSON_TRUE || v->type == NMZP_JSON_FALSE) nmzp_jw_kbool(&bw, v->key, v->type == NMZP_JSON_TRUE);
        }
        nmzp_jw_end_obj(&bw);
    }
    if (nmzp_json_get(req, "args")) {
        const nmzp_json *a = nmzp_json_get(req, "args");
        size_t k;
        nmzp_jw_key(&bw, "args");
        nmzp_jw_arr(&bw);
        for (k = 0; k < a->n; k++) nmzp_jw_str(&bw, nmzp_json_str(a->items[k]) ? nmzp_json_str(a->items[k]) : "");
        nmzp_jw_end_arr(&bw);
    }
    {
        double d;
        int b;
        if (nmzp_json_get_num(req, "limit", &d)) nmzp_jw_knum(&bw, "limit", d);
        if (nmzp_json_get_bool(req, "header", &b)) nmzp_jw_kbool(&bw, "header", b);
    }
    nmzp_jw_end_obj(&bw);
    if (body.oom) {
        nmzp_buf_free(&body);
        free(j);
        return api_fail(e, 500, "internal", "out of memory");
    }
    j->body = body.data;
    snprintf(j->owner, sizeof j->owner, "%s", u->name);
    j->owner_perms = u->perms;
    snprintf(j->model, sizeof j->model, "%s", model);
    snprintf(j->dataset, sizeof j->dataset, "%s", dataset);
    snprintf(j->validation, sizeof j->validation, "%s", validation ? validation : "");
    snprintf(j->device_req, sizeof j->device_req, "%s", device);
    snprintf(j->save, sizeof j->save, "%s", save);
    j->created = nmzp_now();
    j->vloss = j->vacc = j->acc = NAN;
    plat_lock(&g_mu);
    for (it = g_jobs; it; it = it->next) queued += it->state == J_QUEUED;
    if (queued >= g_srv.cfg.queue_size) {
        plat_unlock(&g_mu);
        free(j->body);
        free(j);
        return api_fail(e, 429, "queue_full", "%d jobs are waiting already; try again later", queued);
    }
    snprintf(j->id, sizeof j->id, "j%d", ++g_seq);
    /* a job that will write the model claims it (one writer at a time) */
    writes = !strcmp(save, "server") || !strcmp(storage, "client");
    if (writes) {
        if (store_model_claim(model, j->id, e)) {
            plat_unlock(&g_mu);
            free(j->body);
            free(j);
            return -1;
        }
        j->claimed = 1;
    }
    j->next = g_jobs;
    g_jobs = j;
    push_state(j, "state");
    job_object(j, w);
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
    return 0;
}

int jobs_json(const char *id, nmzp_jw *w, api_error *e) {
    job *j;
    plat_lock(&g_mu);
    j = find(id);
    if (j) job_object(j, w);
    plat_unlock(&g_mu);
    return j ? 0 : api_fail(e, 404, "not_found", "no job %s", id);
}

void jobs_list_json(const char *state, nmzp_jw *w) {
    job *j;
    nmzp_jw_obj(w);
    nmzp_jw_key(w, "items");
    nmzp_jw_arr(w);
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next)
        if (!state || !*state || !strcmp(state, k_state[j->state])) job_object(j, w);
    plat_unlock(&g_mu);
    nmzp_jw_end_arr(w);
    nmzp_jw_end_obj(w);
}

int jobs_cancel(const char *id, const user *u, nmzp_jw *w, api_error *e) {
    job *j;
    int r = 0;
    plat_lock(&g_mu);
    j = find(id);
    if (!j) r = api_fail(e, 404, "not_found", "no job %s", id);
    else if (!(u->perms & PERM_ADMIN) && strcmp(u->name, j->owner))
        r = api_fail(e, 403, "forbidden", "the job %s belongs to %s", id, j->owner);
    else if (j->state != J_QUEUED && j->state != J_RUNNING)
        r = api_fail(e, 409, "conflict", "the job %s has already %s", id, k_state[j->state]);
    else {
        j->cancel = 1;
        if (j->state == J_QUEUED) finish(j, J_CANCELLED);
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote("cancel requested"), log_quote(u->name));
        job_object(j, w);
    }
    plat_unlock(&g_mu);
    return r;
}

int jobs_model_file(const char *id, char *path, size_t n, api_error *e) {
    job *j;
    char out[80] = "";
    plat_lock(&g_mu);
    j = find(id);
    if (j) snprintf(out, sizeof out, "%s", j->output_model);
    plat_unlock(&g_mu);
    if (!j) return api_fail(e, 404, "not_found", "no job %s", id);
    if (!out[0]) return api_fail(e, 404, "not_found", "the job %s has no trained model", id);
    return store_model_file(out, path, n, NULL, NULL, e);
}

void jobs_sweep(long long now) {
    job **pp = &g_jobs;
    plat_lock(&g_mu);
    while (*pp) {
        job *j = *pp;
        if (j->finished && !j->watchers && now > j->finished + (long long)g_srv.cfg.keep_finished_hours * 3600) {
            *pp = j->next;
            free_job(j);
            continue;
        }
        pp = &j->next;
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------- the stream */

int jobs_stream(const char *id, long last_id, nmzp_socket s, const char *headers, api_error *e) {
    job *j;
    nmzp_buf b;
    long sent_seq = -1;
    double last_send = nmzp_clock(), last_batch = 0;
    int sent = 0, done = 0;
    plat_lock(&g_mu);
    j = find(id);
    if (!j) {
        plat_unlock(&g_mu);
        return api_fail(e, 404, "not_found", "no job %s", id);
    }
    j->watchers++;
    nmzp_buf_init(&b);
    nmzp_buf_printf(&b,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n"
                    "Connection: close\r\nX-NeuroMZ-Protocol: %s\r\n%s\r\nretry: 2000\n\n",
                    NMZP_PROTOCOL, headers ? headers : "");
    while (sent < j->n_ev && j->ev[sent].id <= last_id) sent++;
    for (;;) {
        double now;
        while (sent < j->n_ev) {
            char idbuf[24];
            snprintf(idbuf, sizeof idbuf, "%ld", j->ev[sent].id);
            nmzp_sse_write(&b, j->ev[sent].type, idbuf, j->ev[sent].data);
            if (!strcmp(j->ev[sent].type, "end")) done = 1;
            sent++;
        }
        now = nmzp_clock();
        if (!done && j->state == J_RUNNING && j->batch_seq != sent_seq && now - last_batch >= 0.25) {
            nmzp_buf_printf(&b, "event: batch\ndata: {\"epoch\":%d,\"batch\":%d,\"batches\":%d,\"loss\":%.9g,\"learning_rate\":%.9g}\n\n",
                            j->epoch + 1, j->batch, j->batches, isfinite(j->loss) ? j->loss : 0.0, j->lr);
            sent_seq = j->batch_seq;
            last_batch = now;
        }
        if (!b.len && now - last_send >= 15) nmzp_buf_str(&b, ": ping\n\n");
        if (b.len) {
            int r;
            plat_unlock(&g_mu);
            r = nmzp_send_all(s, b.data, b.len);
            nmzp_buf_clear(&b);
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            if (r) break; /* the client went away */
        }
        if (done || g_srv.stop || g_stopping) break;
        plat_cond_wait(&g_events, &g_mu, j->state == J_RUNNING ? 250 : 1000);
    }
    j->watchers--;
    plat_unlock(&g_mu);
    nmzp_buf_free(&b);
    return 0;
}
