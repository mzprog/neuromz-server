/* colls.c — collections (round 6d, capability collections): texts and their vectors kept in a project, searched
 * by the meaning of a text (PROTOCOL.md §12.11).
 *
 * A collection is the library's file (nmz_coll_*: NAME.nmzc and its HNSW index NAME.nmzc.hnsw) and NAME.meta.json
 * (its owner, its model, its numbers as the last change left them: a listing reads no collection), in a folder of
 * its project under [collections] dir. An open collection is kept here: many requests search it at once, one
 * writes it at a time (a reader-writer lock of the server's: the library's rule), and an idle one is closed
 * ([collections] idle_minutes) so that its item table and its index leave the memory.
 *
 * Its HNSW index is built by a thread of its own (the library's hnsw_background: no request builds it), which holds
 * the collection's lock only for its first and last steps (nmz_coll_index_begin, _refresh: a reader; _finish: the
 * writer), so that searches (exact until the index is there; during a rebuild the old index) and adds go on while
 * it runs; the adds meanwhile are put in before the new index is swapped in. One collection's index is built at a
 * time, by the library's threads ([server] cpu_threads). */
#include <ctype.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"

#define COLL_EXT ".nmzc"
#define COLL_META ".meta.json"
#define COLL_LONGEST ".nmzc.hnsw.0123456789abcdef.tmp" /* the longest file name of a collection: NAME and this (the
                                                          * library's index written: PATH.hnsw.HEX.tmp) */

typedef struct centry {
    char project[NAME_N], name[NAME_N];
    nmz_coll *c;
    int readers, writer, writers_waiting, opening, gone;
    int building;          /* its index's builder runs (the entry and its collection stay open meanwhile) */
    int no_build;          /* being deleted or closed: no builder starts */
    nmz_coll_build *build; /* the builder's, while it runs without the lock (to cancel it) */
    double used;
    struct centry *next;
} centry;

struct coll_ref {
    centry *en;
    int write;
};

static plat_mutex g_cmu;
static plat_cond g_ccv;
static centry *g_open;
static int g_inited;
static int g_builds; /* builders running or waiting (shutdown waits for none) */
static int g_building_now; /* one builds at a time */

/* ------------------------------------------------------------ paths */

static int base_dir(char *out, size_t n) {
    if (g_srv.cfg.collections_dir[0]) return snprintf(out, n, "%s", g_srv.cfg.collections_dir) >= (int)n ? -1 : 0;
    return plat_join(out, n, g_srv.cfg.datasets_dir, ".collections");
}

/* base for "default", base/.projects/P for another project (as the store's folders) */
static int project_dir(const char *project, char *out, size_t n) {
    char base[CFG_PATH], sub[NAME_X];
    if (base_dir(base, sizeof base)) return -1;
    if (!strcmp(project, DEFAULT_PROJECT)) return snprintf(out, n, "%s", base) >= (int)n ? -1 : 0;
    snprintf(sub, sizeof sub, ".projects%c%s", PLAT_SEP, project);
    return plat_join(out, n, base, sub);
}

static int file_of(const char *project, const char *name, const char *ext, char *out, size_t n) {
    char dir[CFG_PATH], file[NAME_X];
    if (project_dir(project, dir, sizeof dir)) return -1;
    if (snprintf(file, sizeof file, "%s%s", name, ext) >= (int)sizeof file) return -1;
    return plat_join(out, n, dir, file);
}

int colls_path(const char *project, const char *name, char *out, size_t n) { return file_of(project, name, COLL_EXT, out, n); }

int colls_name_check(const char *s, api_error *e) {
    size_t n = s ? strlen(s) : 0, k;
    int room = store_name_room('d') + (int)strlen(COLL_META) - (int)strlen(COLL_LONGEST);
    if (!s || !nmzp_name_valid(s))
        return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid collection name: a name has letters, digits, '.', "
                        "'_' and '-', starts with a letter or digit, does not end with '.' and is not a device name "
                        "such as con or nul", s ? s : "");
    for (k = 0; k < n && isdigit((unsigned char)s[k]); k++) {
    }
    if (k == n)
        return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid collection name: a collection's name is not a plain "
                        "number (its items' ids are numbers)", s);
    if ((int)n > room)
        return api_fail(e, NMZP_E_INVALID_NAME,
                        "a collection name of %zu characters is longer than the server's file system takes: a "
                        "collection's longest file name (NAME%s) adds %d characters to its name, so a collection name "
                        "has at most %d characters here", n, COLL_LONGEST, (int)strlen(COLL_LONGEST), room > 0 ? room : 0);
    return 0;
}

nmz_coll_params colls_params(void) {
    nmz_coll_params p = nmz_coll_params_defaults();
    p.hnsw_min_items = g_srv.cfg.coll_hnsw_min_items;
    p.hnsw_m = g_srv.cfg.coll_hnsw_m;
    p.hnsw_ef_construction = g_srv.cfg.coll_hnsw_efc;
    p.hnsw_ef_search = g_srv.cfg.coll_hnsw_efs;
    p.hnsw_rebuild_removed = g_srv.cfg.coll_rebuild_removed;
    p.compact_removed = g_srv.cfg.coll_compact_removed;
    p.hnsw_background = 1; /* (built by the builder below: no request waits for it) */
    return p;
}

/* what adding these items takes on disk, for the quota: their texts, sources and vectors, a record's numbers, and
 * their index nodes (written when the collection keeps one) */
long long colls_add_bytes(const nmz_coll_new *items, int64_t n, int64_t dim) {
    long long b = 0;
    int64_t k;
    for (k = 0; k < n; k++)
        b += (long long)items[k].len + (items[k].source ? (long long)strlen(items[k].source) : 0) + dim * 4 + 48 +
             4 * (2 * g_srv.cfg.coll_hnsw_m + 1) + 9;
    return b;
}

/* ------------------------------------------------------------ metadata */

void colls_meta_free(colls_meta *m) {
    free(m->fingerprint);
    memset(m, 0, sizeof *m);
}

int colls_meta_read(const char *project, const char *name, colls_meta *m) {
    char path[CFG_PATH];
    size_t len;
    char *text;
    nmzp_json *j;
    double v;
    memset(m, 0, sizeof *m);
    if (file_of(project, name, COLL_META, path, sizeof path) || !(text = plat_read_file(path, SIZE_MAX, &len))) return -1;
    j = nmzp_json_parse(text, len, 8, NULL, 0);
    free(text);
    if (!j) return -1;
    snprintf(m->owner, sizeof m->owner, "%s", nmzp_json_get_str(j, "owner") ? nmzp_json_get_str(j, "owner") : "admin");
    snprintf(m->model, sizeof m->model, "%s", nmzp_json_get_str(j, "model") ? nmzp_json_get_str(j, "model") : "");
    m->fingerprint = nmzp_json_get_str(j, "fingerprint") ? str_printf("%s", nmzp_json_get_str(j, "fingerprint")) : NULL;
#define N(field, key)                                                                                                  \
    if (nmzp_json_get_num(j, key, &v)) m->field = (int64_t)v
    N(created, "created");
    N(changed, "changed");
    N(items, "items");
    N(removed, "removed");
    N(next_id, "next_id");
    N(dim, "dim");
    N(sources, "sources");
    N(version_oldest, "model_version_oldest");
    N(version_newest, "model_version");
    N(indexed, "indexed");
#undef N
    nmzp_json_free(j);
    return m->model[0] ? 0 : -1;
}

static int meta_write(const char *project, const char *name, const colls_meta *m) {
    nmzp_buf b;
    nmzp_jw w;
    char path[CFG_PATH];
    int r = -1;
    if (file_of(project, name, COLL_META, path, sizeof path)) return -1;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "owner", m->owner);
    nmzp_jw_kstr(&w, "model", m->model);
    nmzp_jw_kstr(&w, "fingerprint", m->fingerprint ? m->fingerprint : "");
    nmzp_jw_kint(&w, "created", m->created);
    nmzp_jw_kint(&w, "changed", m->changed);
    nmzp_jw_kint(&w, "items", m->items);
    nmzp_jw_kint(&w, "removed", m->removed);
    nmzp_jw_kint(&w, "next_id", m->next_id);
    nmzp_jw_kint(&w, "dim", m->dim);
    nmzp_jw_kint(&w, "sources", m->sources);
    nmzp_jw_kint(&w, "model_version_oldest", m->version_oldest);
    nmzp_jw_kint(&w, "model_version", m->version_newest);
    nmzp_jw_kint(&w, "indexed", m->indexed);
    nmzp_jw_end_obj(&w);
    if (!b.oom) r = plat_write_file(path, b.data, b.len);
    nmzp_buf_free(&b);
    return r;
}

/* the numbers of an open collection into its metadata (after a change, the writer holding it) */
static void meta_update(const char *project, const char *name, nmz_coll *c) {
    colls_meta m;
    nmz_coll_info in;
    if (colls_meta_read(project, name, &m)) return;
    if (nmz_coll_info_get(c, &in) == NMZ_OK) {
        m.items = in.items;
        m.removed = in.removed;
        m.next_id = in.next_id;
        m.dim = in.dim;
        m.sources = in.sources;
        m.version_oldest = in.version_oldest;
        m.version_newest = in.version_newest;
        m.indexed = in.indexed;
        m.changed = in.changed;
        if (meta_write(project, name, &m))
            log_line(LOG_WARN, "collection", "project=%s collection=%s message=%s", project, log_quote(name),
                     log_quote("cannot write its metadata"));
    }
    colls_meta_free(&m);
}

/* index files a write left behind (NAME.nmzc.hnsw.HEX.tmp: a server stopped while it wrote one) */
typedef struct tmp_scan {
    const char *project;
    char prefix[NAME_X];
} tmp_scan;

static void tmp_each(const char *file, void *ud) {
    tmp_scan *ts = ud;
    char p[CFG_PATH], dir[CFG_PATH];
    if (strncmp(file, ts->prefix, strlen(ts->prefix)) || project_dir(ts->project, dir, sizeof dir) ||
        plat_join(p, sizeof p, dir, file))
        return;
    plat_remove(p);
}

static void remove_index_tmp(const char *project, const char *name) {
    tmp_scan ts;
    char dir[CFG_PATH];
    ts.project = project;
    if (snprintf(ts.prefix, sizeof ts.prefix, "%s%s.hnsw.", name, COLL_EXT) >= (int)sizeof ts.prefix ||
        project_dir(project, dir, sizeof dir))
        return;
    plat_list_dir(dir, ".tmp", tmp_each, &ts);
}

/* ------------------------------------------------------------ open collections */

int colls_init(char *err, size_t errn) {
    char base[CFG_PATH];
    plat_mutex_init(&g_cmu);
    plat_cond_init(&g_ccv);
    g_inited = 1;
    if (base_dir(base, sizeof base) || plat_mkdirs(base)) {
        snprintf(err, errn, "cannot create the collections' folder %s", base);
        return -1;
    }
    log_line(LOG_INFO, "collection", "dir=%s hnsw_min_items=%" PRId64 " hnsw_m=%" PRId64, log_quote(base),
             g_srv.cfg.coll_hnsw_min_items, g_srv.cfg.coll_hnsw_m);
    return 0;
}

static centry *find_entry(const char *project, const char *name) {
    centry *en;
    for (en = g_open; en; en = en->next)
        if (!en->gone && !strcmp(en->project, project) && !strcmp(en->name, name)) return en;
    return NULL;
}

static void drop_entry(centry *en) { /* lock held; nobody holds it */
    centry **pp;
    for (pp = &g_open; *pp; pp = &(*pp)->next)
        if (*pp == en) {
            *pp = en->next;
            break;
        }
    free(en);
}

/* the library's error opening a collection as the protocol's */
static int open_fail(const char *name, nmz_status s, api_error *e) {
    if (s == NMZ_ERR_NOMEM) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "collection '%s': %s", name, nmz_last_error());
    return api_fail(e, NMZP_E_INTERNAL, "collection '%s' cannot be read: %s", name, nmz_last_error());
}

nmz_coll *colls_take(const char *project, const char *name, int write, coll_ref **ref, api_error *e) {
    centry *en;
    coll_ref *r;
    *ref = NULL;
    if (!(r = calloc(1, sizeof *r))) return api_fail(e, NMZP_E_INTERNAL, "out of memory"), NULL;
    plat_lock(&g_cmu);
    if (!(en = find_entry(project, name))) {
        char path[CFG_PATH];
        if (file_of(project, name, COLL_META, path, sizeof path) || !plat_exists(path) ||
            colls_path(project, name, path, sizeof path) || !plat_exists(path)) {
            plat_unlock(&g_cmu);
            free(r);
            return api_fail(e, NMZP_E_NOT_FOUND, "no collection named '%s' in project %s", name, project), NULL;
        }
        if (!(en = calloc(1, sizeof *en))) {
            plat_unlock(&g_cmu);
            free(r);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory"), NULL;
        }
        snprintf(en->project, sizeof en->project, "%s", project);
        snprintf(en->name, sizeof en->name, "%s", name);
        en->next = g_open;
        g_open = en;
    }
    if (write) {
        en->writers_waiting++;
        while (en->readers || en->writer) plat_cond_wait(&g_ccv, &g_cmu, 1000);
        en->writers_waiting--;
        en->writer = 1;
    } else {
        while (en->writer || en->writers_waiting) plat_cond_wait(&g_ccv, &g_cmu, 1000);
        en->readers++;
    }
    while (!en->c && !en->gone) {
        if (en->opening) {
            plat_cond_wait(&g_ccv, &g_cmu, 1000);
            continue;
        }
        {
            char path[CFG_PATH];
            nmz_coll_params p = colls_params();
            nmz_coll *c = NULL;
            nmz_status s;
            en->opening = 1;
            plat_unlock(&g_cmu);
            remove_index_tmp(project, name); /* (left by a server stopped as it wrote: no builder runs now) */
            s = colls_path(project, name, path, sizeof path) ? NMZ_ERR_IO : nmz_coll_open(path, &p, 1, &c);
            plat_lock(&g_cmu);
            en->opening = 0;
            plat_cond_broadcast(&g_ccv);
            if (s != NMZ_OK) {
                if (write) en->writer = 0;
                else en->readers--;
                plat_cond_broadcast(&g_ccv);
                plat_unlock(&g_cmu);
                free(r);
                return open_fail(name, s, e), NULL;
            }
            en->c = c;
            {
                nmz_coll_info in;
                if (nmz_coll_info_get(c, &in) == NMZ_OK && in.repaired)
                    log_line(LOG_WARN, "collection", "project=%s collection=%s message=%s bytes=%" PRId64, project,
                             log_quote(name), log_quote("the tail of an interrupted write was dropped"), in.repaired);
            }
        }
    }
    if (en->gone) { /* deleted meanwhile */
        if (write) en->writer = 0;
        else en->readers--;
        plat_cond_broadcast(&g_ccv);
        plat_unlock(&g_cmu);
        free(r);
        return api_fail(e, NMZP_E_NOT_FOUND, "no collection named '%s' in project %s", name, project), NULL;
    }
    en->used = nmzp_clock();
    r->en = en;
    r->write = write;
    *ref = r;
    plat_unlock(&g_cmu);
    return en->c;
}

/* ------------------------------------------------------------ the index's builder */

/* the entry as a reader (write 0) or the writer (1) for the builder: 0, or -1 when it is being deleted or closed */
static int build_hold(centry *en, int write) {
    plat_lock(&g_cmu);
    if (write) {
        en->writers_waiting++;
        while ((en->readers || en->writer) && !en->no_build) plat_cond_wait(&g_ccv, &g_cmu, 1000);
        en->writers_waiting--;
        if (en->no_build || en->gone || !en->c) {
            plat_cond_broadcast(&g_ccv);
            plat_unlock(&g_cmu);
            return -1;
        }
        en->writer = 1;
    } else {
        while ((en->writer || en->writers_waiting) && !en->no_build) plat_cond_wait(&g_ccv, &g_cmu, 1000);
        if (en->no_build || en->gone || !en->c) {
            plat_unlock(&g_cmu);
            return -1;
        }
        en->readers++;
    }
    plat_unlock(&g_cmu);
    return 0;
}

static void build_release(centry *en, int write) {
    plat_lock(&g_cmu);
    if (write) en->writer = 0;
    else en->readers--;
    plat_cond_broadcast(&g_ccv);
    plat_unlock(&g_cmu);
}

static void index_log(const centry *en, const char *msg, double t0, nmz_coll *c) {
    nmz_coll_info in;
    memset(&in, 0, sizeof in);
    if (c) nmz_coll_info_get(c, &in);
    log_line(LOG_INFO, "collection", "project=%s collection=%s event=index message=%s items=%" PRId64 " nodes=%" PRId64
             " seconds=%.1f threads=%d", en->project, log_quote(en->name), log_quote(msg), in.items, in.index_nodes,
             nmzp_clock() - t0, nmz_threads());
}

static void builder(void *arg) {
    centry *en = arg;
    nmz_coll_build *b = NULL;
    nmz_status s;
    int64_t pending = 0, last = -1;
    int mine = 0;
    double t0;
    plat_lock(&g_cmu); /* (one at a time: each uses every thread) */
    while (g_building_now && !en->no_build) plat_cond_wait(&g_ccv, &g_cmu, 1000);
    if (!en->no_build) g_building_now = mine = 1;
    plat_unlock(&g_cmu);
    t0 = nmzp_clock();
    if (en->no_build || build_hold(en, 0)) goto done;
    s = nmz_coll_index_wanted(en->c) ? nmz_coll_index_begin(en->c, &b) : NMZ_ERR_STATE;
    if (s == NMZ_OK) {
        plat_lock(&g_cmu);
        en->build = b;
        plat_unlock(&g_cmu);
    }
    build_release(en, 0);
    if (s != NMZ_OK) goto done;
    log_line(LOG_INFO, "collection", "project=%s collection=%s event=index message=%s", en->project, log_quote(en->name),
             log_quote("building its index (searches are exact until it is there)"));
    for (;;) { /* without the lock; then the items added meanwhile, while that shrinks */
        s = nmz_coll_index_run(b);
        if (s != NMZ_OK || build_hold(en, 0)) break;
        s = nmz_coll_index_refresh(en->c, b, &pending);
        build_release(en, 0);
        if (s != NMZ_OK || pending == 0 || (last >= 0 && pending >= last)) break;
        last = pending;
    }
    plat_lock(&g_cmu);
    en->build = NULL;
    plat_unlock(&g_cmu);
    if (build_hold(en, 1)) { /* being deleted or closed */
        nmz_coll_index_abandon(NULL, b);
        goto done;
    }
    if (s == NMZ_ERR_STATE) { /* (stopped) */
        nmz_coll_index_abandon(en->c, b);
    } else {
        s = nmz_coll_index_finish(en->c, b); /* (a failure of run's said here) */
        if (s == NMZ_OK) {
            index_log(en, "its index is built", t0, en->c);
        } else {
            log_line(LOG_WARN, "collection", "project=%s collection=%s event=index message=%s", en->project,
                     log_quote(en->name), log_quote(nmz_last_error()));
        }
        meta_update(en->project, en->name, en->c);
    }
    build_release(en, 1);
done:
    plat_lock(&g_cmu);
    if (mine) g_building_now = 0;
    en->building = 0;
    en->build = NULL;
    g_builds--;
    if (en->gone && !en->readers && !en->writer && !en->writers_waiting && !en->opening) drop_entry(en);
    plat_cond_broadcast(&g_ccv);
    plat_unlock(&g_cmu);
}

/* a builder started when the collection wants its index (the caller holds the entry: its lock) */
static void maybe_build(centry *en) {
    int start = 0;
    if (!en->c || !nmz_coll_index_wanted(en->c)) return;
    plat_lock(&g_cmu);
    if (!en->building && !en->no_build && !en->gone) {
        en->building = 1;
        g_builds++;
        start = 1;
    }
    plat_unlock(&g_cmu);
    if (start && plat_thread_detached(builder, en)) {
        plat_lock(&g_cmu);
        en->building = 0;
        g_builds--;
        plat_cond_broadcast(&g_ccv);
        plat_unlock(&g_cmu);
        log_line(LOG_WARN, "collection", "project=%s collection=%s event=index message=%s", en->project, log_quote(en->name),
                 log_quote("cannot start a thread to build its index: searches stay exact"));
    }
}

/* its builder stopped and waited for (g_cmu held); no other starts */
static void stop_build(centry *en) {
    en->no_build = 1;
    if (en->build) nmz_coll_index_cancel(en->build);
    plat_cond_broadcast(&g_ccv);
    while (en->building) plat_cond_wait(&g_ccv, &g_cmu, 1000);
}

int colls_index_building(const char *project, const char *name) {
    centry *en;
    int r;
    if (!g_inited) return 0;
    plat_lock(&g_cmu);
    en = find_entry(project, name);
    r = en && en->building;
    plat_unlock(&g_cmu);
    return r;
}

void colls_give(coll_ref *r, int changed) {
    centry *en;
    if (!r) return;
    en = r->en;
    if (r->write && changed) meta_update(en->project, en->name, en->c);
    maybe_build(en);
    plat_lock(&g_cmu);
    if (r->write) en->writer = 0;
    else en->readers--;
    en->used = nmzp_clock();
    plat_cond_broadcast(&g_ccv);
    plat_unlock(&g_cmu);
    free(r);
}

/* an idle one closed: its index written when it changed, its memory freed */
void colls_sweep(double now) {
    if (!g_inited || g_srv.cfg.coll_idle_minutes <= 0) return;
    plat_lock(&g_cmu);
    for (;;) {
        centry *en;
        nmz_coll *c;
        for (en = g_open; en; en = en->next)
            if (en->c && !en->readers && !en->writer && !en->writers_waiting && !en->opening && !en->building &&
                now - en->used > 60.0 * g_srv.cfg.coll_idle_minutes)
                break;
        if (!en) break;
        c = en->c;
        en->writer = 1; /* (nobody takes it while it closes) */
        plat_unlock(&g_cmu);
        nmz_coll_close(c);
        plat_lock(&g_cmu);
        en->c = NULL;
        en->writer = 0;
        if (!en->readers && !en->writers_waiting && !en->building) drop_entry(en);
        plat_cond_broadcast(&g_ccv);
    }
    plat_unlock(&g_cmu);
}

void colls_shutdown(void) {
    centry *b;
    if (!g_inited) return;
    plat_lock(&g_cmu);
    for (b = g_open; b; b = b->next) { /* the builders stopped (an index half built is not kept) */
        b->no_build = 1;
        if (b->build) nmz_coll_index_cancel(b->build);
    }
    plat_cond_broadcast(&g_ccv);
    while (g_builds > 0) plat_cond_wait(&g_ccv, &g_cmu, 1000);
    while (g_open) {
        centry *en = g_open;
        g_open = en->next;
        if (en->c) nmz_coll_close(en->c); /* (the index written) */
        free(en);
    }
    plat_unlock(&g_cmu);
}

/* ------------------------------------------------------------ making, listing */

int colls_create(const char *project, const char *name, const user *u, const char *model, int64_t version,
                 const char *fingerprint, int64_t dim, api_error *e) {
    char path[CFG_PATH], meta[CFG_PATH], dir[CFG_PATH];
    nmz_coll_model m;
    nmz_coll_params p = colls_params();
    nmz_coll *c = NULL;
    colls_meta cm;
    nmz_status s;
    centry *en;
    if (colls_name_check(name, e)) return -1;
    if (project_dir(project, dir, sizeof dir) || colls_path(project, name, path, sizeof path) ||
        file_of(project, name, COLL_META, meta, sizeof meta))
        return api_fail(e, NMZP_E_INVALID_NAME, "the collection's path is too long");
    if (plat_mkdirs(dir)) return api_fail(e, NMZP_E_INTERNAL, "cannot create the project's collections folder");
    plat_lock(&g_cmu);
    if (find_entry(project, name) || plat_exists(meta)) {
        plat_unlock(&g_cmu);
        return api_fail(e, NMZP_E_CONFLICT, "project %s has a collection named '%s'", project, name);
    }
    { /* a file left by a creation cut short (no metadata): not a collection */
        char x[CFG_PATH + 8];
        plat_remove(path);
        snprintf(x, sizeof x, "%s.hnsw", path);
        plat_remove(x);
    }
    m.name = model;
    m.version = version;
    m.fingerprint = fingerprint;
    m.dim = dim;
    if (store_room(project, u->name, 4096, "a new collection", e)) {
        plat_unlock(&g_cmu);
        return -1;
    }
    if ((s = nmz_coll_create(path, &m, &p, &c)) != NMZ_OK) {
        plat_unlock(&g_cmu);
        return api_fail(e, NMZP_E_INTERNAL, "collection '%s' cannot be made: %s", name, nmz_last_error());
    }
    memset(&cm, 0, sizeof cm);
    snprintf(cm.owner, sizeof cm.owner, "%s", u->name);
    snprintf(cm.model, sizeof cm.model, "%s", model);
    cm.fingerprint = (char *)(fingerprint ? fingerprint : "");
    cm.created = cm.changed = nmzp_now();
    cm.dim = dim;
    cm.version_newest = cm.version_oldest = 0;
    if (meta_write(project, name, &cm)) {
        nmz_coll_close(c);
        plat_remove(path);
        plat_unlock(&g_cmu);
        return api_fail(e, NMZP_E_INTERNAL, "cannot write the collection's metadata");
    }
    if ((en = calloc(1, sizeof *en)) != NULL) { /* kept open: it is about to be filled */
        snprintf(en->project, sizeof en->project, "%s", project);
        snprintf(en->name, sizeof en->name, "%s", name);
        en->c = c;
        en->used = nmzp_clock();
        en->next = g_open;
        g_open = en;
    } else {
        nmz_coll_close(c);
    }
    plat_unlock(&g_cmu);
    log_line(LOG_INFO, "collection", "project=%s collection=%s model=%s dim=%" PRId64 " message=created user=%s", project,
             log_quote(name), log_quote(model), dim, log_quote(u->name));
    return 0;
}

/* the bytes of a collection's files (its index included) */
static long long files_size(const char *project, const char *name, long long *index) {
    char path[CFG_PATH], x[CFG_PATH + 8];
    long long a, b, m;
    if (colls_path(project, name, path, sizeof path)) return 0;
    a = plat_file_size(path);
    snprintf(x, sizeof x, "%s.hnsw", path);
    b = plat_file_size(x);
    if (file_of(project, name, COLL_META, x, sizeof x)) m = 0;
    else m = plat_file_size(x);
    if (index) *index = b > 0 ? b : 0;
    return (a > 0 ? a : 0) + (b > 0 ? b : 0) + (m > 0 ? m : 0);
}

void colls_object(const char *project, const char *name, const colls_meta *m, nmzp_mw *w) {
    long long index = 0, size = files_size(project, name, &index);
    int64_t now_version = 0;
    char writer[24] = "";
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", name);
    nmzp_mw_kstr(w, "owner", m->owner);
    nmzp_mw_kstr(w, "project", project);
    nmzp_mw_kstr(w, "model", m->model);
    nmzp_mw_kint(w, "model_version", m->version_newest);
    nmzp_mw_kint(w, "model_version_oldest", m->version_oldest);
    if (!store_model_version(project, m->model, &now_version)) nmzp_mw_kint(w, "model_now", now_version);
    else nmzp_mw_knil(w, "model_now");
    api_size(w, "dim", m->dim);
    api_size(w, "items", m->items);
    api_size(w, "removed", m->removed);
    nmzp_mw_kint(w, "size", size);
    nmzp_mw_kint(w, "index_size", index);
    nmzp_mw_kbool(w, "indexed", m->indexed != 0);
    nmzp_mw_kbool(w, "index_building", colls_index_building(project, name));
    api_size(w, "sources", m->sources);
    api_size(w, "next_id", m->next_id);
    nmzp_mw_kint(w, "created", m->created);
    nmzp_mw_kint(w, "changed", m->changed);
    if (jobs_collection_writer(project, name, writer, sizeof writer)) nmzp_mw_kstr(w, "writing", writer);
    else nmzp_mw_knil(w, "writing");
    nmzp_mw_end_map(w);
}

int colls_json(const char *project, const char *name, nmzp_mw *w, api_error *e) {
    colls_meta m;
    if (colls_meta_read(project, name, &m)) return api_fail(e, NMZP_E_NOT_FOUND, "no collection named '%s' in project %s", name, project);
    colls_object(project, name, &m, w);
    colls_meta_free(&m);
    return 0;
}

typedef struct names {
    char **v;
    size_t n, cap;
    int oom;
} names;

static void add_name(const char *file, void *ud) {
    names *ns = ud;
    size_t l = strlen(file) - strlen(COLL_META);
    char *s;
    if (l == 0 || ns->oom) return;
    if (ns->n == ns->cap) {
        size_t nc = ns->cap ? ns->cap * 2 : 64;
        char **nv = realloc(ns->v, nc * sizeof *nv);
        if (!nv) {
            ns->oom = 1;
            return;
        }
        ns->v = nv;
        ns->cap = nc;
    }
    if (!(s = malloc(l + 1))) {
        ns->oom = 1;
        return;
    }
    memcpy(s, file, l);
    s[l] = '\0';
    if (!nmzp_name_valid(s)) {
        free(s);
        return;
    }
    ns->v[ns->n++] = s;
}

static int cmp_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static void names_of(const char *project, names *ns) {
    char dir[CFG_PATH];
    memset(ns, 0, sizeof *ns);
    if (project_dir(project, dir, sizeof dir) || !plat_is_dir(dir)) return;
    plat_list_dir(dir, COLL_META, add_name, ns);
    if (ns->n) qsort(ns->v, ns->n, sizeof *ns->v, cmp_name);
}

static void names_free(names *ns) {
    size_t k;
    for (k = 0; k < ns->n; k++) free(ns->v[k]);
    free(ns->v);
    memset(ns, 0, sizeof *ns);
}

void colls_list_json(const char *project, const char *model, const char *cursor, int64_t limit, nmzp_mw *w) {
    names ns;
    size_t i, total = 0;
    int64_t shown = 0;
    const char *last = NULL, *next = NULL;
    names_of(project, &ns);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (i = 0; i < ns.n; i++) {
        colls_meta m;
        if (colls_meta_read(project, ns.v[i], &m)) continue;
        if (model && strcmp(m.model, model)) {
            colls_meta_free(&m);
            continue;
        }
        total++;
        if ((!cursor || strcmp(ns.v[i], cursor) > 0) && !next) {
            if (shown == limit) next = last;
            else {
                colls_object(project, ns.v[i], &m, w);
                shown++;
                last = ns.v[i];
            }
        }
        colls_meta_free(&m);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", next);
    nmzp_mw_kint(w, "total", (long long)total);
    nmzp_mw_end_map(w);
    names_free(&ns);
}

/* ------------------------------------------------------------ usage, deleting */

typedef struct use_scan {
    const char *owner;
    long long *bytes;
    nmzp_mw *w;
    colls_item_fn item;
} use_scan;

static void use_of_project(const char *project, const use_scan *us) {
    names ns;
    size_t i;
    names_of(project, &ns);
    for (i = 0; i < ns.n; i++) {
        colls_meta m;
        long long sz;
        if (colls_meta_read(project, ns.v[i], &m)) continue;
        if (!us->owner || !strcmp(us->owner, m.owner)) {
            sz = files_size(project, ns.v[i], NULL);
            *us->bytes += sz;
            if (us->item) us->item(us->w, "collection", project, ns.v[i], sz);
        }
        colls_meta_free(&m);
    }
    names_free(&ns);
}

static void use_each(const char *project, void *ud) { use_of_project(project, (const use_scan *)ud); }

void colls_use(const char *project, const char *owner, long long *bytes, nmzp_mw *w, colls_item_fn item) {
    use_scan us;
    us.owner = owner;
    us.bytes = bytes;
    us.w = w;
    us.item = item;
    if (project) {
        use_of_project(project, &us);
    } else { /* every project (a user's use) */
        user all;
        memset(&all, 0, sizeof all);
        all.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN;
        accounts_each_project(&all, use_each, &us);
    }
}

int colls_count(const char *project) {
    names ns;
    int n;
    names_of(project, &ns);
    n = (int)ns.n;
    names_free(&ns);
    return n;
}

/* its files removed (the entry, if open, closed first and marked gone): the bytes freed */
static long long remove_files(const char *project, const char *name) {
    static const char *const ext[] = {COLL_EXT, COLL_EXT ".hnsw", COLL_EXT ".hnsw.tmp", COLL_EXT ".compact", COLL_META};
    long long freed = files_size(project, name, NULL);
    size_t k;
    centry *en;
    plat_lock(&g_cmu);
    if ((en = find_entry(project, name)) != NULL) {
        stop_build(en);
        en->writers_waiting++;
        while (en->readers || en->writer || en->opening) plat_cond_wait(&g_ccv, &g_cmu, 1000);
        en->writers_waiting--;
        en->gone = 1;
        if (en->c) {
            nmz_coll *c = en->c;
            en->c = NULL;
            en->writer = 1;
            plat_unlock(&g_cmu);
            nmz_coll_close(c);
            plat_lock(&g_cmu);
            en->writer = 0;
        }
    }
    for (k = 0; k < sizeof ext / sizeof ext[0]; k++) {
        char p[CFG_PATH];
        if (!file_of(project, name, ext[k], p, sizeof p)) plat_remove(p);
    }
    remove_index_tmp(project, name);
    if (en) {
        plat_cond_broadcast(&g_ccv);
        if (!en->readers && !en->writers_waiting && !en->building) drop_entry(en);
    }
    plat_unlock(&g_cmu);
    return freed;
}

static int may_delete(const user *u, const char *project, const char *owner) {
    return (u->perms & PERM_ADMIN) || !strcmp(u->name, owner) || accounts_role(project, u) >= ROLE_OWNER;
}

static int pattern_match(const char *pat, const char *s) {
    size_t n = strlen(pat);
    if (n && pat[n - 1] == '*') return !strncmp(pat, s, n - 1);
    return !strcmp(pat, s);
}

int colls_delete(const char *project, const user *u, const char *const *pats, int n_pats, int dry, nmzp_mw *w,
                 api_error *e) {
    names ns;
    size_t i;
    int k, blocked = 0, any = 0;
    char **take;
    long long listed = 0;
    names_of(project, &ns);
    for (k = 0; k < n_pats; k++) {
        if (!strcmp(pats[k], "*")) {
            names_free(&ns);
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'*' alone names every collection of the project: name them, or "
                            "a pattern NAME*");
        }
        if (!strchr(pats[k], '*') && colls_name_check(pats[k], e)) {
            names_free(&ns);
            return -1;
        }
    }
    if (!(take = calloc(ns.n ? ns.n : 1, sizeof *take))) {
        names_free(&ns);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    for (k = 0; k < n_pats; k++) { /* a name that is no collection: not_found, nothing deleted */
        int found = 0;
        for (i = 0; i < ns.n; i++)
            if (pattern_match(pats[k], ns.v[i])) found = 1, take[i] = ns.v[i];
        if (!found && !strchr(pats[k], '*')) {
            free(take);
            names_free(&ns);
            return api_fail(e, NMZP_E_NOT_FOUND, "no collection named '%s' in project %s", pats[k], project);
        }
    }
    for (i = 0; i < ns.n; i++) { /* the caller may delete each one */
        colls_meta m;
        if (!take[i]) continue;
        any = 1;
        if (colls_meta_read(project, take[i], &m)) continue;
        if (!may_delete(u, project, m.owner)) {
            api_fail(e, NMZP_E_FORBIDDEN, "the collection '%s' belongs to %s", take[i], m.owner);
            colls_meta_free(&m);
            free(take);
            names_free(&ns);
            return -1;
        }
        colls_meta_free(&m);
        if (jobs_collection_users(project, take[i], NULL)) blocked++;
    }
    if (!any) {
        free(take);
        names_free(&ns);
        return api_fail(e, NMZP_E_NOT_FOUND, "no collection of project %s matches", project);
    }
    if (blocked && !dry) {
        for (i = 0; i < ns.n; i++)
            if (take[i] && jobs_collection_users(project, take[i], NULL)) break;
        api_fail(e, NMZP_E_CONFLICT, "the collection '%s' is being written by a waiting or running job: cancel it first, "
                 "or wait for it", i < ns.n ? take[i] : "");
        free(take);
        names_free(&ns);
        return -1;
    }
    nmzp_mw_map(w);
    nmzp_mw_kbool(w, "dry_run", dry);
    nmzp_mw_key(w, "deleted");
    nmzp_mw_arr(w);
    for (i = 0; i < ns.n; i++) {
        colls_meta m;
        long long size, freed;
        if (!take[i]) continue;
        memset(&m, 0, sizeof m);
        colls_meta_read(project, take[i], &m);
        size = files_size(project, take[i], NULL);
        listed += size;
        freed = dry ? size : remove_files(project, take[i]);
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "name", take[i]);
        nmzp_mw_kint(w, "size", size);
        nmzp_mw_kint(w, "freed", freed);
        api_size(w, "items", m.items);
        nmzp_mw_end_map(w);
        if (!dry)
            log_line(LOG_INFO, "collection", "project=%s collection=%s message=deleted freed=%lld user=%s", project,
                     log_quote(take[i]), freed, log_quote(u->name));
        colls_meta_free(&m);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kint(w, "listed", listed);
    nmzp_mw_kint(w, "freed", listed);
    nmzp_mw_key(w, "kept");
    nmzp_mw_arr(w);
    nmzp_mw_end_arr(w);
    if (dry) {
        nmzp_mw_key(w, "blocked");
        nmzp_mw_arr(w);
        for (i = 0; i < ns.n; i++) {
            if (!take[i] || !jobs_collection_users(project, take[i], NULL)) continue;
            nmzp_mw_map(w);
            nmzp_mw_kstr(w, "name", take[i]);
            jobs_collection_users(project, take[i], w);
            nmzp_mw_end_map(w);
        }
        nmzp_mw_end_arr(w);
    }
    nmzp_mw_end_map(w);
    free(take);
    names_free(&ns);
    return 0;
}

int colls_project_purge(const char *project) {
    names ns;
    size_t i;
    names_of(project, &ns);
    for (i = 0; i < ns.n; i++) remove_files(project, ns.v[i]);
    names_free(&ns);
    { /* the project's folder, empty now (not the default project's: the base) */
        char dir[CFG_PATH];
        if (strcmp(project, DEFAULT_PROJECT) && !project_dir(project, dir, sizeof dir)) plat_rmdir(dir);
    }
    return 0;
}
