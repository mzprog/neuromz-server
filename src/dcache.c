/* dcache.c — datasets parsed once.
 *
 * A CSV of 3,500 rows of 2,000 numbers took 2.4 s to read again on every
 * call, against 0.03 s of training. Now the
 * first use of a dataset parses it into a table (the library's nmz_table)
 * and writes the table as .nmzd to cache_dir, named by the dataset's
 * SHA-256: the content, so the same file uploaded twice or into two
 * projects is parsed once. Tables stay in memory, least recently used
 * first out, within dataset_cache_mb; a table in use is never dropped.
 * After a restart, or when memory is short, the .nmzd copy is read
 * instead of the text: a binary read, no parsing.
 *
 * Every job makes its own dataset from the shared table (columns, windows,
 * the legacy split), so the table itself is never changed.
 *
 * The copy keeps the CSV's float64 columns (numbers float32 cannot hold
 * exactly, such as prices), so windows
 * scaled from the copy equal those scaled from the CSV. It is named
 * SHA.f64.nmzd: an older copy (SHA.nmzd, float32 only) is not
 * read again, and is removed when its replacement is written. */
#include "server.h"

#include <stdlib.h>
#include <string.h>

typedef struct centry {
    char sha[65];
    nmz_table *t;
    size_t bytes;
    int refs;
    long long used; /* a tick: least recently used first out */
    struct centry *next;
} centry;

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static centry *g_list;
static size_t g_bytes;
static long long g_tick;
static int64_t g_hits, g_disk_hits, g_parses;
static NMZS_TLS const char *t_source = ""; /* where this thread's last table came from (the job's timing line) */

const char *dcache_last_source(void) { return t_source; }
void dcache_note_source(const char *source) { t_source = source; }

static int cache_dir(char *out, size_t n) {
    if (g_srv.cfg.cache_dir[0]) return snprintf(out, n, "%s", g_srv.cfg.cache_dir) >= (int)n ? -1 : 0;
    return plat_join(out, n, g_srv.cfg.datasets_dir, ".cache");
}

static int cache_name(const char *sha, const char *suffix, char *out, size_t n) {
    char dir[CFG_PATH], name[96];
    if (cache_dir(dir, sizeof dir)) return -1;
    snprintf(name, sizeof name, "%s%s", sha, suffix);
    return plat_join(out, n, dir, name);
}

static int cache_file(const char *sha, char *out, size_t n) { return cache_name(sha, ".f64.nmzd", out, n); }

int dcache_copy_path(const char *sha, char *out, size_t n) { return cache_file(sha, out, n); }

/* drop unused tables, oldest first, until the memory fits (lock held) */
static void trim(size_t limit) {
    while (g_bytes > limit) {
        centry **pp, **old = NULL;
        centry *e;
        for (pp = &g_list; *pp; pp = &(*pp)->next)
            if ((*pp)->refs == 0 && (!old || (*pp)->used < (*old)->used)) old = pp;
        if (!old) return; /* everything is in use */
        e = *old;
        *old = e->next;
        g_bytes -= e->bytes;
        nmz_table_free(e->t);
        free(e);
    }
}

static size_t limit_bytes(void) { return config_mib(g_srv.cfg.dataset_cache_mb); }

int dcache_get(const char *sha, const char *path, const char *name, int binary, const nmz_table **out, dcache_ref *ref,
               api_error *e) {
    centry *c;
    nmz_table *t = NULL;
    nmz_table_opts to = nmz_table_defaults();
    char cf[CFG_PATH];
    int from_disk = 0;
    *out = NULL;
    ref->entry = NULL;
    ref->owned = NULL;
    plat_lock(&g_mu);
    for (c = g_list; c; c = c->next)
        if (!strcmp(c->sha, sha)) {
            c->refs++;
            c->used = ++g_tick;
            g_hits++;
            plat_unlock(&g_mu);
            t_source = "memory";
            ref->entry = c;
            *out = c->t;
            return 0;
        }
    plat_unlock(&g_mu);
    /* the parsed copy, or the file itself (then the copy is written) */
    if (!binary && sha[0] && !cache_file(sha, cf, sizeof cf) && plat_exists(cf) && nmz_table_load(&t, cf, &to) == NMZ_OK) {
        from_disk = 1;
    } else {
        nmz_status s;
        t = NULL;
        if ((s = nmz_table_load(&t, path, &to)) != NMZ_OK) {
            /* the message names the dataset, not the server's file, which the user never sees */
            const char *m = nmz_last_error(), *p = strstr(m, path);
            int code = s == NMZ_ERR_NOMEM ? NMZP_E_OUT_OF_MEMORY : NMZP_E_INVALID_ARGUMENT;
            if (p) /* (2.3.0) whole: it was cut at 599 bytes */
                return api_fail(e, code, "reading the data: %.*s%s%s", (int)(p - m), m, name, p + strlen(path));
            return api_fail(e, code, "reading the data: %s", m);
        }
        if (sha[0] && !binary) { /* an uploaded .nmzd is read as it is */
            char dir[CFG_PATH];
            /* kept undecided (the first row as text too): every job decides its header as before */
            if (!cache_dir(dir, sizeof dir) && !plat_mkdirs(dir) && !cache_file(sha, cf, sizeof cf)) {
                char old[CFG_PATH];
                if (nmz_table_save_nmzd_f64(t, -2, "auto", cf) != NMZ_OK)
                    log_line(LOG_WARN, "dataset", "dataset=%s message=%s", name,
                             log_quote("the parsed copy could not be written; it is parsed again next time"));
                else if (!cache_name(sha, ".nmzd", old, sizeof old)) /* an older float32-only copy */
                    plat_remove(old);
            }
        }
    }
    t_source = from_disk ? "disk" : binary ? "nmzd" : "parsed";
    plat_lock(&g_mu);
    if (from_disk) g_disk_hits++;
    else g_parses++;
    for (c = g_list; c; c = c->next) /* another thread got there first */
        if (!strcmp(c->sha, sha) && sha[0]) break;
    if (c) {
        c->refs++;
        c->used = ++g_tick;
        plat_unlock(&g_mu);
        nmz_table_free(t);
        ref->entry = c;
        *out = c->t;
        return 0;
    }
    if (!sha[0] || limit_bytes() == 0 || nmz_table_bytes(t) > limit_bytes()) { /* not kept: this job's own */
        plat_unlock(&g_mu);
        ref->owned = t;
        *out = t;
        return 0;
    }
    c = calloc(1, sizeof *c);
    if (!c) {
        plat_unlock(&g_mu);
        ref->owned = t;
        *out = t;
        return 0;
    }
    snprintf(c->sha, sizeof c->sha, "%s", sha);
    c->t = t;
    c->bytes = nmz_table_bytes(t);
    c->refs = 1;
    c->used = ++g_tick;
    c->next = g_list;
    g_list = c;
    g_bytes += c->bytes;
    trim(limit_bytes());
    plat_unlock(&g_mu);
    ref->entry = c;
    *out = t;
    return 0;
}

void dcache_release(dcache_ref *ref) {
    if (ref->owned) nmz_table_free(ref->owned);
    ref->owned = NULL;
    if (ref->entry) {
        centry *c = ref->entry;
        plat_lock(&g_mu);
        c->refs--;
        trim(limit_bytes());
        plat_unlock(&g_mu);
    }
    ref->entry = NULL;
}

/* a dataset was deleted: its parsed copy goes when no other dataset has the content */
void dcache_forget(const char *sha) {
    centry **pp;
    char cf[CFG_PATH];
    if (!sha || !sha[0]) return;
    plat_lock(&g_mu);
    for (pp = &g_list; *pp; pp = &(*pp)->next)
        if (!strcmp((*pp)->sha, sha)) {
            centry *c = *pp;
            if (c->refs == 0) {
                *pp = c->next;
                g_bytes -= c->bytes;
                nmz_table_free(c->t);
                free(c);
            }
            break;
        }
    plat_unlock(&g_mu);
    if (!cache_file(sha, cf, sizeof cf)) plat_remove(cf);
    if (!cache_name(sha, ".nmzd", cf, sizeof cf)) plat_remove(cf); /* an older float32-only copy */
}

void dcache_stats(dcache_stats_t *st) {
    centry *c;
    plat_lock(&g_mu);
    st->tables = 0;
    for (c = g_list; c; c = c->next) st->tables++;
    st->bytes = (long long)g_bytes;
    st->hits = g_hits;
    st->disk_hits = g_disk_hits;
    st->parses = g_parses;
    plat_unlock(&g_mu);
}

void dcache_shutdown(void) {
    plat_lock(&g_mu);
    while (g_list) {
        centry *c = g_list;
        g_list = c->next;
        nmz_table_free(c->t);
        free(c);
    }
    g_bytes = 0;
    plat_unlock(&g_mu);
}
