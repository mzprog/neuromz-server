/* mcache.c — models kept loaded for inference.
 *
 * Every predict, test and generate used to read its model file again (5 s
 * for GPT-2 small before the first token). The cache keeps recently used
 * nets in memory instead:
 *
 *   - An entry is one loaded net: a project, a model name, the store's
 *     stamp of the file it was read from (a new stamp at every write:
 *     upload, overwrite, training), and the device it computes on (cpu or
 *     cuda: a net never moves between devices inside the cache, so a CPU
 *     request never touches GPU memory).
 *   - A request checks an entry out (busy: no other request computes on
 *     that net; nets are never shared between threads) and gives it
 *     back. A second request for a busy model reads the file, as before;
 *     at most one copy per model and device stays cached.
 *   - Stale entries are never served: the lookup wants the stamp the store
 *     has now, and every write calls mcache_forget, which frees the idle
 *     entries of that model (a busy one is freed when it comes back).
 *   - A kept net only infers (nmz_net_drop_training_state): it holds its
 *     parameters alone, and what a request's backward pass or optimizer
 *     step stored (gradients, optimizer state) is freed.
 *   - Bounds: model_cache_mb (the nets' host memory, measured by
 *     nmz_net_host_bytes when they come back; least recently used idle
 *     entries go first; 0 = no cache); model_cache_idle_minutes (an entry
 *     unused that long is freed; a request's keep_alive keeps it longer).
 *   - The GPU's release (idle, or asked for) gives back the device copies of the cached
 *     nets first (nmz_net_release_device): their host copies stay, and
 *     the next GPU request uploads again.
 *   - A job on the GPU has the card: when it starts, the cached nets
 *     give their device copies back the same way, and while any job
 *     computes on the GPU a net that a GPU request gives back keeps no
 *     device copy either, so cached models never squeeze a job's memory.
 *   - A pass that the library would refuse for memory gets what the
 *     cache keeps idle first (work.c's reclaim), and the library looks
 *     again: for the GPU's memory, the device copies of the cached nets no
 *     request uses, as for a job; for the host's, those nets themselves.
 *   - Access: the lookup comes after the request's project and role checks
 *     and the store's lookup, under the same project and name, so a cached
 *     net is only ever handed to a request that may read that model. */
#include <stdlib.h>
#include <string.h>

#include "server.h"

typedef struct mc_entry {
    char project[NAME_N], name[NAME_N], device[8];
    unsigned long long stamp;
    nmz_net *net;
    size_t bytes;
    int busy, dead, on_device;
    double last_used, keep_until;
    struct mc_entry *next;
} mc_entry;

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static plat_mutex g_devmu = PLAT_MUTEX_INIT; /* GPU memory given back: one at a time, never during the release */
static mc_entry *g_list; /* most recently used first */
static size_t g_bytes;   /* every entry's, busy ones included */
static int g_gpu_jobs;   /* jobs computing on the GPU now: no cached net keeps a device copy meanwhile */
static long long g_hits, g_misses, g_evicted;

static size_t limit_bytes(void) { return config_mib(g_srv.cfg.model_cache_mb); }

int mcache_enabled(void) { return g_srv.cfg.model_cache_mb > 0; }

/* unlink e (lock held); its net goes on *victims, to be freed without the lock */
static void unlink_entry(mc_entry **pp, mc_entry ***victims_tail) {
    mc_entry *e = *pp;
    *pp = e->next;
    g_bytes -= e->bytes;
    e->next = NULL;
    **victims_tail = e;
    *victims_tail = &e->next;
}

static void free_victims(mc_entry *v, const char *why) {
    while (v) {
        mc_entry *n = v->next;
        log_line(LOG_DEBUG, "mcache", "message=freed reason=%s project=%s model=%s device=%s mb=%.1f", why, v->project,
                 v->name, v->device, (double)v->bytes / 1048576.0);
        if (v->on_device) plat_lock(&g_devmu);
        nmz_net_free(v->net);
        if (v->on_device) plat_unlock(&g_devmu);
        free(v);
        v = n;
    }
}

int mcache_load(const char *project, const char *name, const char *path, unsigned long long stamp, const char *device,
                nmz_net **net, mcache_ref *ref, api_error *e) {
    mc_entry **pp, *victims = NULL, **vt = &victims, *hit = NULL;
    double t0 = nmzp_clock();
    memset(ref, 0, sizeof *ref);
    snprintf(ref->project, sizeof ref->project, "%s", project);
    snprintf(ref->name, sizeof ref->name, "%s", name);
    snprintf(ref->device, sizeof ref->device, "%s", device);
    ref->stamp = stamp;
    *net = NULL;
    if (mcache_enabled()) {
        plat_lock(&g_mu);
        for (pp = &g_list; *pp;) {
            mc_entry *x = *pp;
            if (!strcmp(x->project, project) && !strcmp(x->name, name) && (x->stamp != stamp || x->dead)) {
                if (!x->busy) { /* an older (or newer) file: never served */
                    unlink_entry(pp, &vt);
                    continue;
                }
                x->dead = 1;
            } else if (!hit && !x->busy && !strcmp(x->project, project) && !strcmp(x->name, name) &&
                       !strcmp(x->device, device)) {
                hit = x;
            }
            pp = &x->next;
        }
        if (hit && hit != g_list) { /* to the front: the most recently used */
            for (pp = &g_list; *pp != hit; pp = &(*pp)->next) {
            }
            *pp = hit->next;
            hit->next = g_list;
            g_list = hit;
        }
        if (hit) {
            hit->busy = 1;
            g_hits++;
        } else {
            g_misses++;
        }
        plat_unlock(&g_mu);
        free_victims(victims, "stale");
        if (hit) {
            ref->entry = hit;
            ref->hit = 1;
            *net = hit->net;
            ref->load_s = nmzp_clock() - t0;
            return 0;
        }
    }
    if (work_load(path, net, e)) return -1;
    ref->load_s = nmzp_clock() - t0;
    return 0;
}

void mcache_done(mcache_ref *ref, nmz_net *net, int64_t keep_s, int ok) {
    mc_entry **pp, *victims = NULL, **vt = &victims, *x = (mc_entry *)ref->entry, *mine = NULL, *kept = NULL;
    double now = nmzp_clock();
    size_t bytes, limit = limit_bytes();
    unsigned long long current = 0;
    int gpu = strcmp(ref->device, "cpu") != 0, dropped = 0;
    if (!net) return;
    /* the store's stamp now: a model written while this request computed is not kept */
    if (store_model_stamp(ref->project, ref->name, &current)) current = 0;
    /* a net the cache may keep only infers: gradients or optimizer state a request stored go */
    if (ok && !x && mcache_enabled()) nmz_net_drop_training_state(net);
    bytes = nmz_net_host_bytes(net);
    if (gpu) plat_lock(&g_devmu); /* a GPU net kept while a job runs gives its device copy back here */
    plat_lock(&g_mu);
    if (x) { /* an entry this request checked out */
        x->busy = 0;
        x->last_used = now;
        x->keep_until = keep_s > 0 ? now + (double)keep_s : 0;
        x->on_device = strcmp(x->device, "cpu") != 0;
        g_bytes = g_bytes - x->bytes + bytes; /* activations may have grown */
        x->bytes = bytes;
        if (!ok || x->dead || x->stamp != current || !mcache_enabled()) { /* a failed request's net is not trusted */
            for (pp = &g_list; *pp && *pp != x; pp = &(*pp)->next) {
            }
            if (*pp) unlink_entry(pp, &vt);
        } else {
            kept = x;
        }
    } else if (ok && mcache_enabled() && current == ref->stamp && bytes <= limit) {
        int dup = 0;
        for (x = g_list; x; x = x->next)
            if (!strcmp(x->project, ref->project) && !strcmp(x->name, ref->name) && !strcmp(x->device, ref->device) &&
                x->stamp == ref->stamp && !x->dead)
                dup = 1; /* one copy per model and device: this one goes */
        if (!dup && (mine = calloc(1, sizeof *mine)) != NULL) {
            snprintf(mine->project, sizeof mine->project, "%s", ref->project);
            snprintf(mine->name, sizeof mine->name, "%s", ref->name);
            snprintf(mine->device, sizeof mine->device, "%s", ref->device);
            mine->stamp = ref->stamp;
            mine->net = net;
            mine->bytes = bytes;
            mine->last_used = now;
            mine->keep_until = keep_s > 0 ? now + (double)keep_s : 0;
            mine->on_device = strcmp(ref->device, "cpu") != 0;
            mine->next = g_list;
            g_list = mine;
            g_bytes += bytes;
            net = NULL; /* the cache's now */
            kept = mine;
        }
    }
    if (kept && kept->on_device && g_gpu_jobs > 0) { /* a job computes on the GPU: the host copy only */
        nmz_net_release_device(kept->net);
        kept->on_device = 0;
        dropped = 1;
    }
    /* the bound: the least recently used idle entries go */
    while (g_bytes > limit) {
        mc_entry **last = NULL;
        for (pp = &g_list; *pp; pp = &(*pp)->next)
            if (!(*pp)->busy) last = pp;
        if (!last) break;
        g_evicted++;
        unlink_entry(last, &vt);
    }
    plat_unlock(&g_mu);
    if (gpu) plat_unlock(&g_devmu);
    if (dropped)
        log_line(LOG_DEBUG, "mcache", "message=device_copy_released reason=gpu_job project=%s model=%s", ref->project,
                 ref->name);
    if (net && !ref->entry) nmz_net_free(net); /* not kept */
    free_victims(victims, "bound");
    memset(ref, 0, sizeof *ref);
}

void mcache_forget(const char *project, const char *name) {
    mc_entry **pp, *victims = NULL, **vt = &victims;
    plat_lock(&g_mu);
    for (pp = &g_list; *pp;) {
        mc_entry *x = *pp;
        if (strcmp(x->project, project) || (name && strcmp(x->name, name))) {
            pp = &x->next;
        } else if (x->busy) {
            x->dead = 1; /* freed when its request gives it back */
            pp = &x->next;
        } else {
            unlink_entry(pp, &vt);
        }
    }
    plat_unlock(&g_mu);
    free_victims(victims, "written");
}

void mcache_idle_check(void) {
    mc_entry **pp, *victims = NULL, **vt = &victims;
    double now = nmzp_clock(), idle_s = (double)g_srv.cfg.model_cache_idle_minutes * 60.0;
    if (g_srv.cfg.model_cache_idle_minutes <= 0) return;
    plat_lock(&g_mu);
    for (pp = &g_list; *pp;) {
        mc_entry *x = *pp;
        if (!x->busy && now - x->last_used >= idle_s && now >= x->keep_until) unlink_entry(pp, &vt);
        else pp = &x->next;
    }
    plat_unlock(&g_mu);
    free_victims(victims, "idle");
}

/* the GPU's release (work.c, its lock held: no request computes on the GPU now): the cached nets' device
 * copies go first; until mcache_release_device_end, no cached net gives GPU memory back elsewhere */
size_t mcache_release_device_begin(void) {
    mc_entry *x;
    size_t n = 0;
    plat_lock(&g_devmu);
    plat_lock(&g_mu);
    for (x = g_list; x; x = x->next)
        if (x->on_device && !x->busy) {
            nmz_net_release_device(x->net);
            x->on_device = 0;
            n++;
        }
    plat_unlock(&g_mu);
    return n;
}

void mcache_release_device_end(void) { plat_unlock(&g_devmu); }

/* the device copies of the cached nets no request uses go (g_devmu and g_mu held); their host copies stay: the
 * next GPU request uploads the parameters again, without reading the file. A net in use now gives its copy back
 * when its request ends. Returns the nets released; *freed_mb the library's GPU memory that went (0 for none, -1
 * when it could not be read). */
static size_t release_unused_copies(double *freed_mb) {
    mc_entry *x;
    size_t n = 0;
    nmz_device_info di;
    double before = -1, after = -1;
    for (x = g_list; x; x = x->next)
        if (x->on_device && !x->busy) {
            if (!n && nmz_backend_query("cuda", &di) == NMZ_OK) before = (double)di.mem_used;
            nmz_net_release_device(x->net);
            x->on_device = 0;
            n++;
        }
    if (n && before >= 0 && nmz_backend_query("cuda", &di) == NMZ_OK) after = (double)di.mem_used;
    *freed_mb = !n ? 0 : before >= 0 && after >= 0 ? (before - after) / 1048576.0 : -1;
    return n;
}

/* a job starts on the GPU (jobs_run.c, on its thread, the cuda backend selected): the cached nets give their
 * device copies back now, so the job has all the card that max_vram_mb allows. Until the job's
 * mcache_gpu_job_end, a net that a GPU request gives back keeps no device copy either (mcache_done). */
size_t mcache_gpu_job_begin(double *freed_mb) {
    size_t n;
    plat_lock(&g_devmu);
    plat_lock(&g_mu);
    g_gpu_jobs++;
    n = release_unused_copies(freed_mb);
    plat_unlock(&g_mu);
    plat_unlock(&g_devmu);
    return n;
}

/* a pass the library would refuse for the GPU's memory (work.c's reclaim, on the pass's thread): the same now */
size_t mcache_release_device_unused(double *freed_mb) {
    size_t n;
    plat_lock(&g_devmu);
    plat_lock(&g_mu);
    n = release_unused_copies(freed_mb);
    plat_unlock(&g_mu);
    plat_unlock(&g_devmu);
    return n;
}

/* a pass the library would refuse for the host's memory (work.c's reclaim): the cached nets no request uses go.
 * Returns how many; *freed_mb their host memory */
size_t mcache_free_unused(double *freed_mb) {
    mc_entry **pp, *victims = NULL, **vt = &victims;
    size_t n = 0, bytes = 0;
    plat_lock(&g_mu);
    for (pp = &g_list; *pp;) {
        if ((*pp)->busy) {
            pp = &(*pp)->next;
            continue;
        }
        bytes += (*pp)->bytes;
        n++;
        unlink_entry(pp, &vt);
    }
    plat_unlock(&g_mu);
    free_victims(victims, "reclaim");
    *freed_mb = (double)bytes / 1048576.0;
    return n;
}

void mcache_gpu_job_end(void) {
    plat_lock(&g_mu);
    if (g_gpu_jobs > 0) g_gpu_jobs--;
    plat_unlock(&g_mu);
}

void mcache_stats(nmzp_mw *w) {
    mc_entry *x;
    int n = 0, busy = 0;
    plat_lock(&g_mu);
    for (x = g_list; x; x = x->next) {
        n++;
        busy += x->busy;
    }
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "limit_mb", g_srv.cfg.model_cache_mb);
    nmzp_mw_kint(w, "idle_minutes", g_srv.cfg.model_cache_idle_minutes);
    nmzp_mw_kint(w, "models", n);
    nmzp_mw_kint(w, "in_use", busy);
    nmzp_mw_kfloat(w, "mb", (double)g_bytes / 1048576.0);
    nmzp_mw_kint(w, "hits", g_hits);
    nmzp_mw_kint(w, "misses", g_misses);
    nmzp_mw_kint(w, "evicted", g_evicted);
    plat_unlock(&g_mu);
    nmzp_mw_end_map(w);
}

/* at exit: the idle entries; a request still computing (the connections had 15 s) keeps its net, which its
 * mcache_done frees (dead) if it ever comes back */
void mcache_shutdown(void) {
    mc_entry **pp, *victims = NULL, **vt = &victims;
    plat_lock(&g_mu);
    for (pp = &g_list; *pp;) {
        if ((*pp)->busy) {
            (*pp)->dead = 1;
            pp = &(*pp)->next;
        } else {
            unlink_entry(pp, &vt);
        }
    }
    plat_unlock(&g_mu);
    free_victims(victims, "shutdown");
}
