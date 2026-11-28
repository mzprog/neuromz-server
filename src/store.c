/* store.c — models and datasets on disk.
 *
 *   models_dir/NAME.nmz + NAME.meta.json     server models (survive restarts)
 *   models_dir/.client/NAME.nmz              client models (memory index only;
 *                                            the directory is emptied at start)
 *   datasets_dir/NAME.data + NAME.meta.json  uploaded datasets
 *   datasets_dir/NAME.meta.json              datasets registered by path
 *
 * Names are checked by nmzp_name_valid before they become file names (no
 * separators, no "..", no device names), so a path is always the directory
 * plus a safe name (decision S9). Files are written whole to a temporary
 * name and renamed into place under the store's lock, so readers see the
 * old or the new version, never half of one. The .meta.json files are the
 * server's own (JSON, readable by people); they carry the model's
 * description as the encoded members of its model object (desc_mp, hex),
 * so a listing never loads a model. An older store (the HTTP server's,
 * its descriptions in JSON) is described afresh from the .nmz files at
 * start-up. */
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"

typedef struct mrec {
    char name[65], owner[64], storage[8], busy[24];
    long long created, updated, last_used, size;
    long version;
    unsigned char *desc, *desc_short; /* work_describe's members as an encoded map (full / short) */
    size_t desc_n, desc_short_n;
    struct mrec *next;
} mrec;

typedef struct drec {
    char name[65], owner[64], format[16], labels[65], sha256[65], source[8];
    char rel[CFG_PATH], file[CFG_PATH]; /* registered: the path as given and as resolved */
    long long size, created;
    struct drec *next;
} drec;

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static mrec *g_models;
static drec *g_sets;
static char g_client_dir[CFG_PATH];

static long long usage_mb_bytes(const char *owner);

/* ------------------------------------------------------------- paths */

static int model_path(const mrec *m, char *out, size_t n) {
    char file[80];
    snprintf(file, sizeof file, "%s.nmz", m->name);
    return plat_join(out, n, strcmp(m->storage, "client") ? g_srv.cfg.models_dir : g_client_dir, file);
}

static int meta_path(const char *dir, const char *name, char *out, size_t n) {
    char file[96];
    snprintf(file, sizeof file, "%s.meta.json", name);
    return plat_join(out, n, dir, file);
}

static mrec *find_model(const char *name) {
    mrec *m;
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->name, name)) return m;
    return NULL;
}

static drec *find_set(const char *name) {
    drec *d;
    for (d = g_sets; d; d = d->next)
        if (!strcmp(d->name, name)) return d;
    return NULL;
}

static int may_change(const user *u, const char *owner) { return (u->perms & PERM_ADMIN) || !strcmp(u->name, owner); }

/* --------------------------------------------------------- metadata */

static unsigned char *members_of(nmz_net *net, int full, size_t *n) {
    nmzp_buf b;
    nmzp_mw w;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    work_describe(net, full, &w);
    nmzp_mw_end_map(&w);
    if (nmzp_mw_done(&w)) {
        nmzp_buf_free(&b);
        *n = 0;
        return NULL;
    }
    *n = b.len;
    return (unsigned char *)b.data; /* the buffer's memory is the result */
}

/* the description of a model file (an older store's, or one adopted) */
static int describe_file(const char *path, mrec *m) {
    nmz_net *net = NULL;
    api_error e;
    if (work_load(path, &net, &e)) return -1;
    free(m->desc);
    free(m->desc_short);
    m->desc = members_of(net, 1, &m->desc_n);
    m->desc_short = members_of(net, 0, &m->desc_short_n);
    nmz_net_free(net);
    return m->desc && m->desc_short ? 0 : -1;
}

static void hex_member(nmzp_jw *w, const char *k, const unsigned char *p, size_t n) {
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

static void write_model_meta(const mrec *m) {
    nmzp_buf b;
    nmzp_jw w;
    char path[CFG_PATH];
    if (strcmp(m->storage, "server") || meta_path(g_srv.cfg.models_dir, m->name, path, sizeof path)) return;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "owner", m->owner);
    nmzp_jw_kint(&w, "created", m->created);
    nmzp_jw_kint(&w, "updated", m->updated);
    nmzp_jw_kint(&w, "version", m->version);
    if (m->desc) hex_member(&w, "desc_mp", m->desc, m->desc_n); /* the members of the model object, encoded */
    if (m->desc_short) hex_member(&w, "desc_short_mp", m->desc_short, m->desc_short_n);
    nmzp_jw_end_obj(&w);
    if (!b.oom && plat_write_file(path, b.data, b.len))
        log_line(LOG_ERROR, "store", "model=%s message=%s", m->name, log_quote("cannot write the metadata"));
    nmzp_buf_free(&b);
}

/* ---------------------------------------------------------- start-up */

static void load_model_meta(const char *file, void *ud) {
    char path[CFG_PATH], name[80], nmz[CFG_PATH];
    size_t n = strlen(file) - strlen(".meta.json"), len;
    char *text;
    nmzp_json *j;
    mrec *m;
    double d;
    (void)ud;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (!nmzp_name_valid(name) || plat_join(path, sizeof path, g_srv.cfg.models_dir, file)) return;
    if (!(text = plat_read_file(path, 64u << 20, &len))) return;
    j = nmzp_json_parse(text, len, 64, NULL, 0);
    free(text);
    if (!j || !(m = calloc(1, sizeof *m))) {
        nmzp_json_free(j);
        log_line(LOG_WARN, "store", "file=%s message=%s", log_quote(path), log_quote("unreadable metadata: skipped"));
        return;
    }
    snprintf(m->name, sizeof m->name, "%.64s", name); /* a valid name: at most 64 */
    snprintf(m->owner, sizeof m->owner, "%s", nmzp_json_get_str(j, "owner") ? nmzp_json_get_str(j, "owner") : "admin");
    snprintf(m->storage, sizeof m->storage, "server");
    if (nmzp_json_get_num(j, "created", &d)) m->created = (long long)d;
    if (nmzp_json_get_num(j, "updated", &d)) m->updated = (long long)d;
    if (nmzp_json_get_num(j, "version", &d)) m->version = (long)d;
    m->desc = unhex(nmzp_json_get_str(j, "desc_mp"), &m->desc_n);
    m->desc_short = unhex(nmzp_json_get_str(j, "desc_short_mp"), &m->desc_short_n);
    nmzp_json_free(j);
    model_path(m, nmz, sizeof nmz);
    m->size = plat_file_size(nmz);
    if (m->size >= 0 && (!m->desc || !m->desc_short)) { /* an older store: described afresh, once */
        if (!describe_file(nmz, m)) {
            write_model_meta(m);
            log_line(LOG_INFO, "store", "model=%s message=%s", m->name, log_quote("described afresh (an older store)"));
        }
    }
    if (m->size < 0 || !m->desc) {
        log_line(LOG_WARN, "store", "model=%s message=%s", m->name, log_quote("metadata without its .nmz file: skipped"));
        free(m->desc);
        free(m->desc_short);
        free(m);
        return;
    }
    m->last_used = m->updated;
    m->next = g_models;
    g_models = m;
}

/* a .nmz without metadata (copied in by hand): adopt it, owner admin */
static void adopt_model(const char *file, void *ud) {
    char name[80], path[CFG_PATH];
    size_t n = strlen(file) - 4;
    nmz_net *net = NULL;
    api_error e;
    mrec *m;
    (void)ud;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (!nmzp_name_valid(name) || find_model(name)) return;
    if (plat_join(path, sizeof path, g_srv.cfg.models_dir, file) || work_load(path, &net, &e)) return;
    if ((m = calloc(1, sizeof *m)) != NULL) {
        snprintf(m->name, sizeof m->name, "%.64s", name); /* a valid name: at most 64 */
        snprintf(m->owner, sizeof m->owner, "admin");
        snprintf(m->storage, sizeof m->storage, "server");
        m->created = m->updated = m->last_used = nmzp_now();
        m->version = 1;
        m->size = plat_file_size(path);
        m->desc = members_of(net, 1, &m->desc_n);
        m->desc_short = members_of(net, 0, &m->desc_short_n);
        m->next = g_models;
        g_models = m;
        write_model_meta(m);
        log_line(LOG_INFO, "store", "model=%s message=%s", name, log_quote("adopted a model file without metadata"));
    }
    nmz_net_free(net);
}

static void load_set_meta(const char *file, void *ud) {
    char path[CFG_PATH], name[80];
    size_t n = strlen(file) - strlen(".meta.json"), len;
    char *text;
    nmzp_json *j;
    drec *d;
    double v;
    (void)ud;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (!nmzp_name_valid(name) || plat_join(path, sizeof path, g_srv.cfg.datasets_dir, file)) return;
    if (!(text = plat_read_file(path, 1u << 20, &len))) return;
    j = nmzp_json_parse(text, len, 16, NULL, 0);
    free(text);
    if (!j || !(d = calloc(1, sizeof *d))) {
        nmzp_json_free(j);
        return;
    }
    snprintf(d->name, sizeof d->name, "%.64s", name); /* a valid name: at most 64 */
#define S(field, key, def)                                                                                             \
    snprintf(d->field, sizeof d->field, "%s", nmzp_json_get_str(j, key) ? nmzp_json_get_str(j, key) : def)
    S(owner, "owner", "admin");
    S(format, "format", "csv");
    S(labels, "labels", "");
    S(sha256, "sha256", "");
    S(source, "source", "upload");
    S(rel, "path", "");
    S(file, "file", "");
#undef S
    if (nmzp_json_get_num(j, "size", &v)) d->size = (long long)v;
    if (nmzp_json_get_num(j, "created", &v)) d->created = (long long)v;
    nmzp_json_free(j);
    if (!strcmp(d->source, "upload")) {
        char data[96];
        snprintf(data, sizeof data, "%s.data", name);
        plat_join(d->file, sizeof d->file, g_srv.cfg.datasets_dir, data);
    }
    if (!plat_exists(d->file)) {
        log_line(LOG_WARN, "store", "dataset=%s message=%s", name, log_quote("its file is missing: skipped"));
        free(d);
        return;
    }
    d->next = g_sets;
    g_sets = d;
}

static void wipe_client(const char *file, void *ud) {
    char path[CFG_PATH];
    (void)ud;
    if (!plat_join(path, sizeof path, g_client_dir, file)) plat_remove(path);
}

static void count_models(int *n, int *ns) {
    mrec *m;
    *n = *ns = 0;
    for (m = g_models; m; m = m->next) (*n)++, *ns += !strcmp(m->storage, "server");
}

int store_init(char *err, size_t errn) {
    int nm, ns, nd = 0;
    drec *d;
    if (plat_mkdirs(g_srv.cfg.models_dir) || plat_mkdirs(g_srv.cfg.datasets_dir)) {
        snprintf(err, errn, "cannot create %s or %s", g_srv.cfg.models_dir, g_srv.cfg.datasets_dir);
        return -1;
    }
    if (plat_join(g_client_dir, sizeof g_client_dir, g_srv.cfg.models_dir, ".client") || plat_mkdirs(g_client_dir)) {
        snprintf(err, errn, "cannot create %s", g_client_dir);
        return -1;
    }
    plat_list_dir(g_client_dir, ".nmz", wipe_client, NULL); /* client models do not survive a restart */
    plat_list_dir(g_srv.cfg.models_dir, ".meta.json", load_model_meta, NULL);
    plat_list_dir(g_srv.cfg.models_dir, ".nmz", adopt_model, NULL);
    plat_list_dir(g_srv.cfg.datasets_dir, ".meta.json", load_set_meta, NULL);
    count_models(&nm, &ns);
    for (d = g_sets; d; d = d->next) nd++;
    log_line(LOG_INFO, "store", "models=%d datasets=%d models_dir=%s datasets_dir=%s", nm, nd,
             log_quote(g_srv.cfg.models_dir), log_quote(g_srv.cfg.datasets_dir));
    return 0;
}

void store_shutdown(void) {
    plat_lock(&g_mu);
    while (g_models) {
        mrec *m = g_models;
        g_models = m->next;
        if (!strcmp(m->storage, "client")) {
            char p[CFG_PATH];
            if (!model_path(m, p, sizeof p)) plat_remove(p);
        }
        free(m->desc);
        free(m->desc_short);
        free(m);
    }
    while (g_sets) {
        drec *d = g_sets;
        g_sets = d->next;
        free(d);
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ models */

static void model_object(const mrec *m, int full, nmzp_mw *w) {
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", m->name);
    nmzp_mw_kstr(w, "owner", m->owner);
    nmzp_mw_kstr(w, "storage", m->storage);
    nmzp_mw_kint(w, "version", m->version);
    nmzp_mw_kint(w, "created", m->created);
    nmzp_mw_kint(w, "updated", m->updated);
    if (!strcmp(m->storage, "client")) {
        nmzp_mw_kint(w, "expires", m->last_used + (long long)g_srv.cfg.client_model_hours * 3600);
    } else {
        nmzp_mw_knil(w, "expires");
    }
    nmzp_mw_kint(w, "size", m->size);
    if (m->busy[0]) nmzp_mw_kstr(w, "training_job", m->busy);
    if (full ? m->desc : m->desc_short) nmzp_mw_members(w, full ? m->desc : m->desc_short, full ? m->desc_n : m->desc_short_n);
    nmzp_mw_end_map(w);
}

int store_model_json(const char *name, int full, nmzp_mw *w, api_error *e) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(name);
    if (m) model_object(m, full, w);
    plat_unlock(&g_mu);
    return m ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s'", name);
}

void store_models_json(nmzp_mw *w) {
    mrec *m;
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) model_object(m, 0, w);
    plat_unlock(&g_mu);
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
}

int store_model_exists(const char *name) {
    int r;
    plat_lock(&g_mu);
    r = find_model(name) != NULL;
    plat_unlock(&g_mu);
    return r;
}

int store_model_file(const char *name, char *path, size_t n, long *version, char *storage, api_error *e) {
    mrec *m;
    int r = 0;
    plat_lock(&g_mu);
    m = find_model(name);
    if (!m) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s'", name);
    } else {
        model_path(m, path, n);
        if (version) *version = m->version;
        if (storage) strcpy(storage, m->storage);
        m->last_used = nmzp_now();
    }
    plat_unlock(&g_mu);
    return r;
}

int store_model_claim(const char *name, const char *job, api_error *e) {
    mrec *m;
    int r = 0;
    plat_lock(&g_mu);
    m = find_model(name);
    if (!m) r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s'", name);
    else if (m->busy[0] && strcmp(m->busy, job))
        r = api_fail(e, NMZP_E_CONFLICT, "model '%s' is being trained by job %s", name, m->busy);
    else
        snprintf(m->busy, sizeof m->busy, "%s", job);
    plat_unlock(&g_mu);
    return r;
}

void store_model_unclaim(const char *name, const char *job) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(name);
    if (m && !strcmp(m->busy, job)) m->busy[0] = '\0';
    plat_unlock(&g_mu);
}

int store_put_model(const char *name, const user *u, const char *storage, nmz_net *net, int replace,
                    const char *busy_job, int *created, api_error *e) {
    char tmp[CFG_PATH], final[CFG_PATH], tname[160];
    unsigned char *desc = NULL, *desc_short = NULL;
    size_t desc_n = 0, desc_short_n = 0;
    unsigned char rnd[6];
    char hex[13];
    long long size;
    mrec *m, probe;
    int r = 0, is_new = 0;
    nmz_status s;
    if (created) *created = 0;
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid model name", name);
    /* the new file, written next to its final place */
    memset(&probe, 0, sizeof probe);
    snprintf(probe.name, sizeof probe.name, "%s", name);
    snprintf(probe.storage, sizeof probe.storage, "%s", storage);
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(tname, sizeof tname, ".%s.%s.tmp", name, hex);
    if (plat_join(tmp, sizeof tmp, strcmp(storage, "client") ? g_srv.cfg.models_dir : g_client_dir, tname) ||
        model_path(&probe, final, sizeof final))
        return api_fail(e, NMZP_E_INTERNAL, "the model path is too long");
    if ((s = nmz_net_save(net, tmp)) != NMZ_OK) {
        plat_remove(tmp);
        return api_lib_fail(e, s, "saving the model");
    }
    size = plat_file_size(tmp);
    if (size > (long long)g_srv.cfg.max_model_mb << 20) {
        plat_remove(tmp);
        return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE, "the model file is %.1f MiB; this server stores at most %d MiB",
                        size / 1048576.0, g_srv.cfg.max_model_mb);
    }
    desc = members_of(net, 1, &desc_n);
    desc_short = members_of(net, 0, &desc_short_n);
    if (!desc || !desc_short) {
        plat_remove(tmp);
        free(desc);
        free(desc_short);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    plat_lock(&g_mu);
    m = find_model(name);
    if (m && replace == 0) {
        r = api_fail(e, NMZP_E_CONFLICT, "a model named '%s' exists (\"overwrite\": true replaces it)", name);
    } else if (!m && replace == 2) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "the model '%s' was deleted while it trained", name);
    } else if (m && !may_change(u, m->owner) && replace != 2) {
        r = api_fail(e, NMZP_E_FORBIDDEN, "the model '%s' belongs to %s", name, m->owner);
    } else if (m && m->busy[0] && (!busy_job || strcmp(m->busy, busy_job))) {
        r = api_fail(e, NMZP_E_CONFLICT, "the model '%s' is being trained by job %s", name, m->busy);
    } else if (g_srv.cfg.quota_per_user_mb > 0 &&
               usage_mb_bytes(m ? m->owner : u->name) - (m ? m->size : 0) + size >
                   (long long)g_srv.cfg.quota_per_user_mb << 20) {
        r = api_fail(e, NMZP_E_QUOTA_EXCEEDED, "storing this model (%.1f MiB) would exceed the quota of %d MiB",
                     size / 1048576.0, g_srv.cfg.quota_per_user_mb);
    }
    if (!r && !m) {
        if (!(m = calloc(1, sizeof *m))) {
            r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
        } else {
            snprintf(m->name, sizeof m->name, "%.64s", name); /* a valid name: at most 64 */
            snprintf(m->owner, sizeof m->owner, "%s", u->name);
            m->created = nmzp_now();
            is_new = 1;
        }
    }
    if (!r) {
        char old[CFG_PATH] = "";
        if (!is_new && strcmp(m->storage, storage)) model_path(m, old, sizeof old); /* it moves to the other area */
        if (plat_rename_replace(tmp, final)) {
            r = api_fail(e, NMZP_E_INTERNAL, "cannot store the model file");
            if (is_new) free(m);
        } else {
            if (old[0]) {
                char meta[CFG_PATH];
                plat_remove(old);
                if (!meta_path(g_srv.cfg.models_dir, name, meta, sizeof meta)) plat_remove(meta);
            }
            snprintf(m->storage, sizeof m->storage, "%s", storage);
            m->updated = m->last_used = nmzp_now();
            m->version++;
            m->size = size;
            free(m->desc);
            free(m->desc_short);
            m->desc = desc;
            m->desc_short = desc_short;
            m->desc_n = desc_n;
            m->desc_short_n = desc_short_n;
            desc = desc_short = NULL;
            if (is_new) {
                m->next = g_models;
                g_models = m;
            }
            write_model_meta(m);
            if (created) *created = is_new;
        }
    }
    plat_unlock(&g_mu);
    if (r) plat_remove(tmp);
    free(desc);
    free(desc_short);
    return r;
}

int store_delete_model(const char *name, const user *u, api_error *e) {
    mrec **pp, *m;
    int r = 0;
    plat_lock(&g_mu);
    for (pp = &g_models; *pp && strcmp((*pp)->name, name); pp = &(*pp)->next) {
    }
    m = *pp;
    if (!m) r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s'", name);
    else if (!may_change(u, m->owner)) r = api_fail(e, NMZP_E_FORBIDDEN, "the model '%s' belongs to %s", name, m->owner);
    else if (m->busy[0]) r = api_fail(e, NMZP_E_CONFLICT, "the model '%s' is being trained by job %s", name, m->busy);
    else {
        char p[CFG_PATH];
        if (!model_path(m, p, sizeof p)) plat_remove(p);
        if (!strcmp(m->storage, "server") && !meta_path(g_srv.cfg.models_dir, name, p, sizeof p)) plat_remove(p);
        *pp = m->next;
        free(m->desc);
        free(m->desc_short);
        free(m);
    }
    plat_unlock(&g_mu);
    return r;
}

void store_sweep(long long now) {
    mrec **pp = &g_models;
    plat_lock(&g_mu);
    while (*pp) {
        mrec *m = *pp;
        if (!strcmp(m->storage, "client") && !m->busy[0] &&
            now > m->last_used + (long long)g_srv.cfg.client_model_hours * 3600) {
            char p[CFG_PATH];
            if (!model_path(m, p, sizeof p)) plat_remove(p);
            log_line(LOG_INFO, "store", "model=%s message=%s", m->name, log_quote("a client model expired"));
            *pp = m->next;
            free(m->desc);
            free(m->desc_short);
            free(m);
            continue;
        }
        pp = &m->next;
    }
    plat_unlock(&g_mu);
}

/* ---------------------------------------------------------- datasets */

static long long usage_mb_bytes(const char *owner) { /* lock held */
    long long total = 0;
    mrec *m;
    drec *d;
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->owner, owner)) total += m->size;
    for (d = g_sets; d; d = d->next)
        if (!strcmp(d->owner, owner) && !strcmp(d->source, "upload")) total += d->size;
    return total;
}

static void dataset_object(const drec *d, nmzp_mw *w) {
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", d->name);
    nmzp_mw_kstr(w, "owner", d->owner);
    nmzp_mw_kstr(w, "format", d->format);
    nmzp_mw_kint(w, "size", d->size);
    nmzp_mw_kstr(w, "sha256", d->sha256);
    nmzp_mw_kint(w, "created", d->created);
    nmzp_mw_kstr(w, "source", d->source);
    if (!strcmp(d->source, "path")) nmzp_mw_kstr(w, "path", d->rel);
    if (d->labels[0]) nmzp_mw_kstr(w, "labels", d->labels);
    else nmzp_mw_knil(w, "labels");
    nmzp_mw_end_map(w);
}

static void write_set_meta(const drec *d) {
    nmzp_buf b;
    nmzp_jw w;
    char path[CFG_PATH];
    if (meta_path(g_srv.cfg.datasets_dir, d->name, path, sizeof path)) return;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "owner", d->owner);
    nmzp_jw_kstr(&w, "format", d->format);
    nmzp_jw_kstr(&w, "labels", d->labels);
    nmzp_jw_kstr(&w, "sha256", d->sha256);
    nmzp_jw_kstr(&w, "source", d->source);
    nmzp_jw_kint(&w, "size", d->size);
    nmzp_jw_kint(&w, "created", d->created);
    if (!strcmp(d->source, "path")) {
        nmzp_jw_kstr(&w, "path", d->rel);
        nmzp_jw_kstr(&w, "file", d->file);
    }
    nmzp_jw_end_obj(&w);
    if (!b.oom) plat_write_file(path, b.data, b.len);
    nmzp_buf_free(&b);
}

static int check_format(const char *format, const char *labels, api_error *e) {
    if (strcmp(format, "csv") && strcmp(format, "text") && strcmp(format, "idx-images") && strcmp(format, "idx-labels"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "format must be csv, text, idx-images or idx-labels, got '%s'", format);
    if (labels && *labels && !nmzp_name_valid(labels))
        return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name (labels)", labels);
    return 0;
}

/* insert or replace d (lock held); 0 = ok */
static int put_set(drec *d, const user *u, int overwrite, int *created, api_error *e) {
    drec **pp;
    for (pp = &g_sets; *pp && strcmp((*pp)->name, d->name); pp = &(*pp)->next) {
    }
    if (*pp && !overwrite)
        return api_fail(e, NMZP_E_CONFLICT, "a dataset named '%s' exists (\"overwrite\": true replaces it)", d->name);
    if (*pp && !may_change(u, (*pp)->owner))
        return api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", d->name, (*pp)->owner);
    if (*pp) {
        drec *old = *pp;
        snprintf(d->owner, sizeof d->owner, "%s", old->owner);
        d->next = old->next;
        *pp = d;
        free(old);
        if (created) *created = 0;
    } else {
        d->next = g_sets;
        g_sets = d;
        if (created) *created = 1;
    }
    write_set_meta(d);
    return 0;
}

int store_put_dataset(const char *name, const user *u, const char *format, const char *labels, const void *data,
                      size_t n, int overwrite, int *created, nmzp_mw *w, api_error *e) {
    char tmp[CFG_PATH], final[CFG_PATH], file[96], tname[160], hex[13];
    unsigned char rnd[6];
    drec *d;
    int r;
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", name);
    if (check_format(format, labels, e)) return -1;
    if (!n) return api_fail(e, NMZP_E_BAD_REQUEST, "the dataset is empty");
    if (!(d = calloc(1, sizeof *d))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf(d->name, sizeof d->name, "%.64s", name); /* a valid name: at most 64 */
    snprintf(d->owner, sizeof d->owner, "%s", u->name);
    snprintf(d->format, sizeof d->format, "%s", format);
    snprintf(d->labels, sizeof d->labels, "%s", labels ? labels : "");
    snprintf(d->source, sizeof d->source, "upload");
    nmzp_sha256_hex(data, n, d->sha256);
    d->size = (long long)n;
    d->created = nmzp_now();
    snprintf(file, sizeof file, "%s.data", name);
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(tname, sizeof tname, ".%s.%s.tmp", name, hex);
    if (plat_join(final, sizeof final, g_srv.cfg.datasets_dir, file) ||
        plat_join(tmp, sizeof tmp, g_srv.cfg.datasets_dir, tname)) {
        free(d);
        return api_fail(e, NMZP_E_INTERNAL, "the dataset path is too long");
    }
    snprintf(d->file, sizeof d->file, "%s", final);
    {
        FILE *f = plat_fopen(tmp, "wb");
        int ok = f && fwrite(data, 1, n, f) == n;
        if (f && fclose(f)) ok = 0;
        if (!ok) {
            plat_remove(tmp);
            free(d);
            return api_fail(e, NMZP_E_INTERNAL, "cannot write the dataset");
        }
    }
    plat_lock(&g_mu);
    if (g_srv.cfg.quota_per_user_mb > 0) {
        drec *old = find_set(name);
        long long have = usage_mb_bytes(u->name) - (old && !strcmp(old->owner, u->name) ? old->size : 0);
        if (have + (long long)n > (long long)g_srv.cfg.quota_per_user_mb << 20) {
            plat_unlock(&g_mu);
            plat_remove(tmp);
            free(d);
            return api_fail(e, NMZP_E_QUOTA_EXCEEDED, "this upload (%.1f MiB) would exceed the quota of %d MiB",
                            n / 1048576.0, g_srv.cfg.quota_per_user_mb);
        }
    }
    {
        drec *old = find_set(name);
        if (old && !overwrite) {
            plat_unlock(&g_mu);
            plat_remove(tmp);
            free(d);
            return api_fail(e, NMZP_E_CONFLICT, "a dataset named '%s' exists (\"overwrite\": true replaces it)", name);
        }
        if (old && !may_change(u, old->owner)) {
            plat_unlock(&g_mu);
            plat_remove(tmp);
            free(d);
            return api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", name, old->owner);
        }
    }
    if (plat_rename_replace(tmp, final)) {
        plat_unlock(&g_mu);
        plat_remove(tmp);
        free(d);
        return api_fail(e, NMZP_E_INTERNAL, "cannot store the dataset");
    }
    r = put_set(d, u, 1, created, e);
    if (!r && w) dataset_object(d, w);
    plat_unlock(&g_mu);
    return r;
}

/* rel under one of the roots, as an absolute path that stays inside it */
static int resolve_rooted(const char *rel, char *out, size_t n, api_error *e) {
    const char *p = g_srv.cfg.dataset_roots;
    const char *c;
    if (!*p) return api_fail(e, NMZP_E_FORBIDDEN, "this server allows no dataset paths ([storage] dataset_roots)");
    if (!*rel || rel[0] == '/' || rel[0] == '\\' || strchr(rel, ':') || strchr(rel, '\\'))
        return api_fail(e, NMZP_E_FORBIDDEN, "a dataset path is relative, with '/' between its parts");
    for (c = rel; *c; c++) {
        if ((c == rel || c[-1] == '/') && c[0] == '.' && c[1] == '.' && (c[2] == '/' || c[2] == '\0'))
            return api_fail(e, NMZP_E_FORBIDDEN, "'..' is not allowed in a dataset path");
        if ((unsigned char)*c < ' ') return api_fail(e, NMZP_E_BAD_REQUEST, "a control character in the path");
    }
    while (*p) {
        const char *semi = strchr(p, ';');
        char root[CFG_PATH], rroot[CFG_PATH], joined[CFG_PATH * 2], real[CFG_PATH];
        size_t l = semi ? (size_t)(semi - p) : strlen(p);
        if (l && l < sizeof root) {
            size_t rl;
            memcpy(root, p, l);
            root[l] = '\0';
            if (!plat_realpath(root, rroot, sizeof rroot) && !plat_join(joined, sizeof joined, rroot, rel) &&
                !plat_realpath(joined, real, sizeof real)) {
                rl = strlen(rroot);
                if (!strncmp(real, rroot, rl) && (real[rl] == '/' || real[rl] == '\\') && plat_exists(real)) {
                    snprintf(out, n, "%s", real);
                    return 0;
                }
            }
        }
        if (!semi) break;
        p = semi + 1;
    }
    return api_fail(e, NMZP_E_NOT_FOUND, "no file '%s' under the allowed dataset roots", rel);
}

int store_register_dataset(const char *name, const user *u, const char *rel_path, const char *format,
                           const char *labels, int overwrite, int *created, nmzp_mw *w, api_error *e) {
    drec *d;
    int r;
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", name);
    if (check_format(format, labels, e)) return -1;
    if (!(d = calloc(1, sizeof *d))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    if (resolve_rooted(rel_path, d->file, sizeof d->file, e)) {
        free(d);
        return -1;
    }
    snprintf(d->name, sizeof d->name, "%.64s", name); /* a valid name: at most 64 */
    snprintf(d->owner, sizeof d->owner, "%s", u->name);
    snprintf(d->format, sizeof d->format, "%s", format);
    snprintf(d->labels, sizeof d->labels, "%s", labels ? labels : "");
    snprintf(d->source, sizeof d->source, "path");
    snprintf(d->rel, sizeof d->rel, "%s", rel_path);
    d->size = plat_file_size(d->file);
    d->created = nmzp_now();
    { /* the hash of a registered file (read once) */
        size_t n;
        char *data = plat_read_file(d->file, (size_t)1 << 32, &n);
        if (data) nmzp_sha256_hex(data, n, d->sha256);
        free(data);
    }
    plat_lock(&g_mu);
    r = put_set(d, u, overwrite, created, e);
    if (r) free(d);
    else if (w) dataset_object(d, w);
    plat_unlock(&g_mu);
    return r;
}

int store_dataset_json(const char *name, nmzp_mw *w, api_error *e) {
    drec *d;
    plat_lock(&g_mu);
    d = find_set(name);
    if (d) dataset_object(d, w);
    plat_unlock(&g_mu);
    return d ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s'", name);
}

void store_datasets_json(nmzp_mw *w) {
    drec *d;
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    plat_lock(&g_mu);
    for (d = g_sets; d; d = d->next) dataset_object(d, w);
    plat_unlock(&g_mu);
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
}

int store_delete_dataset(const char *name, const user *u, api_error *e) {
    drec **pp, *d;
    int r = 0;
    plat_lock(&g_mu);
    for (pp = &g_sets; *pp && strcmp((*pp)->name, name); pp = &(*pp)->next) {
    }
    d = *pp;
    if (!d) r = api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s'", name);
    else if (!may_change(u, d->owner)) r = api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", name, d->owner);
    else {
        char p[CFG_PATH];
        if (!strcmp(d->source, "upload")) plat_remove(d->file);
        if (!meta_path(g_srv.cfg.datasets_dir, name, p, sizeof p)) plat_remove(p);
        *pp = d->next;
        free(d);
    }
    plat_unlock(&g_mu);
    return r;
}

int store_dataset_files(const char *name, char *path, size_t n, char *format, size_t fn, char *labels_path, size_t ln,
                        api_error *e) {
    drec *d, *l = NULL;
    int r = 0;
    if (labels_path && ln) labels_path[0] = '\0';
    plat_lock(&g_mu);
    d = find_set(name);
    if (!d) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s'", name);
    } else {
        snprintf(path, n, "%s", d->file);
        snprintf(format, fn, "%s", d->format);
        if (!strcmp(d->format, "idx-images")) {
            if (d->labels[0]) {
                l = find_set(d->labels);
            } else { /* the conventional name: ...images... -> ...labels... */
                char guess[80];
                const char *at = strstr(d->name, "images");
                if (at && strlen(d->name) < sizeof guess) {
                    snprintf(guess, sizeof guess, "%.*slabels%s", (int)(at - d->name), d->name, at + 6);
                    l = find_set(guess);
                }
            }
            if (!l || strcmp(l->format, "idx-labels"))
                r = api_fail(e, NMZP_E_INVALID_ARGUMENT,
                             "the IDX images '%s' need their labels: an idx-labels dataset named by 'labels'", name);
            else
                snprintf(labels_path, ln, "%s", l->file);
        } else if (!strcmp(d->format, "idx-labels")) {
            r = api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' holds IDX labels: train or test on the images dataset", name);
        }
    }
    plat_unlock(&g_mu);
    return r;
}
