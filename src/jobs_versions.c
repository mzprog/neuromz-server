/*
 * (2.3.0's round 5e: weights-only-versions) Older versions keep their weights only.
 *
 * A saved version (MODEL@LABEL) held its weights and the optimizer's state (Adam's two moments: three times the
 * weights' size). With [storage] version_optimizer_state = newest (the default), only the model's newest version, its
 * MODEL@checkpoint and the model itself keep that state: training goes on from them. Every older version is copied
 * without it (nmz_file_copy NMZ_SAVE_NO_OPTIMIZER, piece by piece, its memory flat) and the copy takes its place: its
 * weights, its version number and its time stay, and everything that reads a model (generate, test, chat, copy)
 * works with it as before; a job that trains a copy of it starts the optimizer's state from zero, and says so.
 * A version that a waiting or running job names is left as it is until none does. "every" keeps every version's.
 *
 * One thread does it, after each version saved and once a minute: never on the connections' thread, whose sweep
 * only takes a lock for an instant.
 */
#include <stdlib.h>
#include <string.h>

#include "jobs_internal.h"

static plat_thread g_th;
static plat_mutex g_vmu = PLAT_MUTEX_INIT;
static plat_cond g_vcv;
static int g_started, g_stop, g_poked;

/* a waiting or running job names the version (its model, or the model it copies) */
static int version_in_use(const char *project, const char *name) {
    job *j;
    int used = 0;
    plat_lock(&g_mu);
    for (j = g_jobs; j && !used; j = j->next)
        used = (WAITING(j) || WORKING(j)) && !strcmp(j->project, project) &&
               (!strcmp(j->model, name) || !strcmp(j->from_model, name));
    plat_unlock(&g_mu);
    return used;
}

static void strip_one(const store_strip *c) {
    nmz_net *net = NULL;
    api_error e;
    char tmp[CFG_PATH + 16];
    int kind;
    int64_t t = 0;
    memset(&e, 0, sizeof e);
    if (version_in_use(c->project, c->name)) return; /* (tried again at the next pass) */
    if (work_load_structure(c->path, &net, &e)) { /* unreadable: left as it is */
        api_error_clear(&e);
        store_strip_done(c, NULL, 0, 1);
        return;
    }
    kind = nmz_net_optimizer_state(net, &t);
    nmz_net_free(net);
    if (kind < 0) { /* its weights only already */
        store_strip_done(c, NULL, 0, 0);
        return;
    }
    snprintf(tmp, sizeof tmp, "%s.wonly.tmp", c->path);
    if (nmz_file_copy(c->path, tmp, NMZ_SAVE_NO_OPTIMIZER) != NMZ_OK) {
        log_line(LOG_WARN, "store", "project=%s model=%s message=%s reason=%s", c->project, c->name,
                 log_quote("its optimizer state could not be taken out: kept as it is"), log_quote(nmz_last_error()));
        plat_remove(tmp);
        store_strip_done(c, NULL, 0, 1);
        return;
    }
    if (version_in_use(c->project, c->name)) { /* a job took it meanwhile */
        plat_remove(tmp);
        return;
    }
    if (!store_strip_done(c, tmp, 1, 0)) {
        long long now = plat_file_size(c->path);
        log_line(LOG_INFO, "store", "project=%s model=%s bytes_before=%lld bytes=%lld message=%s", c->project, c->name,
                 c->size, now, log_quote("an older version: its weights kept, its optimizer state taken out"));
    }
}

static void pass(void) {
    store_strip *c = NULL;
    int n = 0, k;
    if (!strcmp(g_srv.cfg.version_optimizer_state, "every")) return;
    store_strip_candidates(&c, &n);
    for (k = 0; k < n; k++) {
        plat_lock(&g_vmu);
        k = g_stop ? n : k;
        plat_unlock(&g_vmu);
        if (k < n) strip_one(&c[k]);
    }
    free(c);
}

static void thread_main(void *arg) {
    (void)arg;
    plat_lock(&g_vmu);
    while (!g_stop) {
        g_poked = 0;
        plat_unlock(&g_vmu);
        pass();
        plat_lock(&g_vmu);
        if (!g_stop && !g_poked) plat_cond_wait(&g_vcv, &g_vmu, 60000);
    }
    plat_unlock(&g_vmu);
}

void versions_start(void) {
    plat_cond_init(&g_vcv);
    g_stop = 0;
    if (!plat_thread_start(&g_th, thread_main, NULL)) g_started = 1;
}

void versions_poke(void) {
    if (!g_started) return;
    plat_lock(&g_vmu);
    g_poked = 1;
    plat_cond_broadcast(&g_vcv);
    plat_unlock(&g_vmu);
}

void versions_stop(void) {
    if (!g_started) return;
    plat_lock(&g_vmu);
    g_stop = 1;
    plat_cond_broadcast(&g_vcv);
    plat_unlock(&g_vmu);
    plat_thread_join(&g_th);
    g_started = 0;
}
