/* store.c — models and datasets on disk, by project.
 *
 *   models_dir/NAME.nmz + NAME.meta.json         project "default", server models
 *   models_dir/.projects/P/NAME.nmz + ...         project P
 *   models_dir/.client/[.projects/P/]NAME.nmz     client models, with their
 *                                                 .meta.json (they survive restarts)
 *   datasets_dir/[.projects/P/]NAME.data + NAME.meta.json   uploaded datasets
 *   datasets_dir/[.projects/P/]NAME.meta.json               datasets registered by path
 *
 * The project "default" keeps the directories of a store from before
 * projects, so an older store is the project "default" as it is: nothing
 * moves. A project's directory starts with ".", which no model, dataset or
 * project name may, so names and directories never collide.
 *
 * Names are checked by nmzp_name_valid before they become file names (no
 * separators, no "..", no device names), so a path is always a directory
 * plus a safe name; (2.3.0) of any length the file system takes, with what
 * the server adds to them (store_name_check; it was 64 characters). Files are written whole to a temporary
 * name and renamed into place under the store's lock, so readers see the
 * old or the new version, never half of one. The .meta.json files are the
 * server's own (JSON, readable by people); they carry the model's
 * description as the encoded members of its model object (desc_mp, hex),
 * so a listing never loads a model. An older store (the HTTP server's,
 * its descriptions in JSON) is described afresh from the .nmz files at
 * start-up.
 *
 * Quotas: a project's usage against its quota_mb (system → owner →
 * project), and a user's (what they created, in every project) against
 * theirs (system → user). Retention is applied by store_sweep, once a
 * minute: ttl:H after the last use, downloaded after a whole download,
 * delete_after_training once a job trained on a dataset and none uses it.
 * Settings are read before the store's lock is taken, never under it. */
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"

typedef struct mrec {
    char project[NAME_N], name[NAME_N], owner[NAME_N], storage[8], busy[24];
    long long created, updated, last_used, size, downloaded;
    int64_t version;
    char upload_sha[65]; /* the SHA-256 of the uploaded file this version is, "" when training or `new` made it */
    char job[24];        /* the job that wrote this version, "" for an upload, `new` or a request */
    unsigned long long stamp; /* changes at every write of the file (0 = not asked yet) */
    long long wseq; /* the store's count of writes when this one was written, kept (the newest version) */
    unsigned char *desc, *desc_short; /* work_describe's members as an encoded map (full / short) */
    size_t desc_n, desc_short_n;
    struct mrec *next;
} mrec;

typedef struct drec {
    char project[NAME_N], name[NAME_N], owner[NAME_N], format[16], labels[NAME_N], sha256[65], source[8];
    char rel[CFG_PATH], file[CFG_PATH]; /* registered: the path as given and as resolved */
    long long size, created, last_used, trained;
    int in_use; /* queued or running jobs that read it */
    struct drec *next;
} drec;

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static mrec *g_models;
static drec *g_sets;
static char g_client_dir[CFG_PATH];
static unsigned long long g_stamp; /* the last stamp given */
static long long g_wseq;           /* the last write's number, kept in the metadata */

/* ------------------------------------------------------------- paths */

/* base for "default", base/.projects/P for another project */
static int proj_dir(const char *base, const char *project, char *out, size_t n) {
    char sub[NAME_X];
    if (!strcmp(project, DEFAULT_PROJECT)) {
        snprintf(out, n, "%s", base);
        return strlen(base) < n ? 0 : -1;
    }
    snprintf(sub, sizeof sub, ".projects%c%s", PLAT_SEP, project);
    return plat_join(out, n, base, sub);
}

static int model_dir(const mrec *m, char *out, size_t n) {
    return proj_dir(strcmp(m->storage, "client") ? g_srv.cfg.models_dir : g_client_dir, m->project, out, n);
}

static int model_path(const mrec *m, char *out, size_t n) {
    char dir[CFG_PATH], file[NAME_X];
    snprintf(file, sizeof file, "%s.nmz", m->name);
    return model_dir(m, dir, sizeof dir) || plat_join(out, n, dir, file);
}

static int meta_path(const char *dir, const char *name, char *out, size_t n) {
    char file[NAME_X];
    snprintf(file, sizeof file, "%s.meta.json", name);
    return plat_join(out, n, dir, file);
}

static int set_dir(const char *project, char *out, size_t n) { return proj_dir(g_srv.cfg.datasets_dir, project, out, n); }

static mrec *find_model(const char *project, const char *name) {
    mrec *m;
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->name, name) && !strcmp(m->project, project)) return m;
    return NULL;
}

static drec *find_set(const char *project, const char *name) {
    drec *d;
    for (d = g_sets; d; d = d->next)
        if (!strcmp(d->name, name) && !strcmp(d->project, project)) return d;
    return NULL;
}

/* the owner of a thing, its project's owner, or an admin may change it */
static int may_change(const user *u, const char *project, const char *owner) {
    return (u->perms & PERM_ADMIN) || !strcmp(u->name, owner) || accounts_role(project, u) >= ROLE_OWNER;
}

/* ------------------------------------------------------------ usage
 * What counts against a quota is everything stored for a user: models (every version, client models too),
 * uploaded datasets (a dataset registered by path is not stored here), jobs' files, uploads not finished yet
 * and the files kept for an import until it succeeds. Each file on disk counts once, for the user who sent it
 * and its project. With no quota, the limit is the disk. */

static int partial_dir(char *out, size_t n);

long long store_use_total(const store_use *u) {
    return u->models + u->client_models + u->datasets + u->jobs + u->uploads + u->imports;
}

static void item(nmzp_mw *w, const char *kind, const char *project, const char *name, long long size) {
    if (!w) return;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "kind", kind);
    nmzp_mw_kstr(w, "project", project);
    nmzp_mw_kstr(w, "name", name);
    nmzp_mw_kint(w, "size", size);
    nmzp_mw_end_map(w);
}

static int counted(const char *want, const char *have) { return !want || !strcmp(want, have); }

/* models and uploaded datasets of a project and/or an owner (NULL: any); lock held */
static void stored_use(const char *project, const char *owner, store_use *u, nmzp_mw *w) {
    mrec *m;
    drec *d;
    for (m = g_models; m; m = m->next) {
        if (!counted(project, m->project) || !counted(owner, m->owner)) continue;
        if (!strcmp(m->storage, "client")) u->client_models += m->size;
        else u->models += m->size;
        item(w, strcmp(m->storage, "client") ? "model" : "client_model", m->project, m->name, m->size);
    }
    for (d = g_sets; d; d = d->next) {
        if (!counted(project, d->project) || !counted(owner, d->owner) || strcmp(d->source, "upload")) continue;
        u->datasets += d->size;
        item(w, "dataset", d->project, d->name, d->size);
    }
}

/* the partial folder's files: PROJECT+USER+NAME+SHA+SIZE.part (a dataset's upload), .import (a model's file
 * for an import: kept once whole), PROJECT+USER+N.upload (an upload being received) */
typedef struct pscan {
    const char *project, *owner;
    store_use *u;
    nmzp_mw *w;
} pscan;

static void partial_count(const char *file, void *ud) {
    pscan *ps = ud;
    char dir[CFG_PATH], p[CFG_PATH], project[NAME_N], who[NAME_N], name[NAME_N] = "";
    const char *a = strchr(file, '+'), *b = a ? strchr(a + 1, '+') : NULL, *c = b ? strchr(b + 1, '+') : NULL;
    const char *dot = strrchr(file, '.'), *last = strrchr(file, '+');
    long long size;
    int whole;
    /* (2.3.0) names of any length the file system takes; #H for a name too long for this file's own (partial_name):
     * shown without it, and a file of #H alone is no one's */
    if (!a || !b || a - file >= NAME_N || b - a - 1 >= NAME_N || file[0] == '#' || partial_dir(dir, sizeof dir) ||
        plat_join(p, sizeof p, dir, file))
        return;
    snprintf(project, sizeof project, "%.*s", (int)(a - file), file);
    snprintf(who, sizeof who, "%.*s", (int)(b - a - 1), a + 1);
    if (c && c - b - 1 < NAME_N && b[1] != '#') snprintf(name, sizeof name, "%.*s", (int)(c - b - 1), b + 1);
    if (!counted(ps->project, project) || !counted(ps->owner, who) || (size = plat_file_size(p)) < 0) return;
    whole = dot && !strcmp(dot, ".import") && last && size == atoll(last + 1);
    if (whole) ps->u->imports += size;
    else ps->u->uploads += size;
    item(ps->w, whole ? "import" : "upload", project, name, size);
}

static void partial_use(const char *project, const char *owner, store_use *u, nmzp_mw *w) {
    char dir[CFG_PATH];
    pscan ps;
    ps.project = project;
    ps.owner = owner;
    ps.u = u;
    ps.w = w;
    if (partial_dir(dir, sizeof dir) || !plat_is_dir(dir)) return;
    plat_list_dir(dir, ".part", partial_count, &ps);
    plat_list_dir(dir, ".import", partial_count, &ps);
    plat_list_dir(dir, ".upload", partial_count, &ps);
}

/* what is outside the store's lists: jobs' files and the partial folder (not under the store's lock) */
static void other_use(const char *project, const char *owner, store_use *u, nmzp_mw *w) {
    u->jobs += jobs_usage(project, owner, w);
    partial_use(project, owner, u, w);
}

void store_use_of(const char *project, const char *owner, store_use *u, nmzp_mw *w) {
    memset(u, 0, sizeof *u);
    plat_lock(&g_mu);
    stored_use(project, owner, u, w);
    plat_unlock(&g_mu);
    other_use(project, owner, u, w);
}

long long store_project_usage(const char *project) {
    store_use u;
    store_use_of(project, NULL, &u, NULL);
    return store_use_total(&u);
}

long long store_owner_usage(const char *owner) {
    store_use u;
    store_use_of(NULL, owner, &u, NULL);
    return store_use_total(&u);
}

int store_project_count(const char *project) {
    int n = 0;
    mrec *m;
    drec *d;
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) n += !strcmp(m->project, project);
    for (d = g_sets; d; d = d->next) n += !strcmp(d->project, project);
    plat_unlock(&g_mu);
    return n;
}

/* the quotas a write must fit, and the use outside the store's lists: read before the lock (settings take the
 * accounts lock, jobs the jobs lock) */
typedef struct quota {
    long long project_mb, owner_mb; /* 0 = no quota (MiB) */
    long long project_other, owner_other;
} quota;

static void quota_of(const char *project, const char *owner, quota *q) {
    setting_value pv, uv;
    store_use u;
    settings_of_project(project, SET_QUOTA_MB, &pv);
    settings_of_user(owner, SET_QUOTA_MB, &uv);
    q->project_mb = atoll(pv.value);
    q->owner_mb = atoll(uv.value);
    memset(&u, 0, sizeof u);
    other_use(project, NULL, &u, NULL);
    q->project_other = store_use_total(&u);
    memset(&u, 0, sizeof u);
    other_use(NULL, owner, &u, NULL);
    q->owner_other = store_use_total(&u);
}

/* the stores' disk: what is free on it */
static long long disk_free(void) {
    long long a = plat_disk_free(g_srv.cfg.models_dir), b = plat_disk_free(g_srv.cfg.datasets_dir);
    return a < 0 ? b : b < 0 ? a : a < b ? a : b;
}

/* adding `add` bytes (replacing `old` bytes): 0 = it fits the project's quota, the owner's and the disk; else
 * the error names the size, the use and what is free (lock held) */
/* a quota's MiB in bytes, past what a long long holds: a quarter of its range (the room stays countable) */
static long long quota_bytes(long long mb) { return mb > (LLONG_MAX >> 22) ? LLONG_MAX >> 2 : mb << 20; }

static int quota_fits(const quota *q, const char *project, const char *owner, long long add, long long old, api_error *e,
                      const char *what) {
    store_use pu, ou;
    long long used, room, free_disk;
    memset(&pu, 0, sizeof pu);
    memset(&ou, 0, sizeof ou);
    stored_use(project, NULL, &pu, NULL);
    used = store_use_total(&pu) + q->project_other;
    room = quota_bytes(q->project_mb) - used + old;
    if (q->project_mb && add > room)
        return api_fail(e, NMZP_E_QUOTA_EXCEEDED,
                        "%s (%.1f MiB) does not fit project %s's quota: %lld MiB, of which %.1f MiB used, %.1f MiB free",
                        what, add / 1048576.0, project, q->project_mb, used / 1048576.0,
                        room > old ? (room - old) / 1048576.0 : 0.0);
    stored_use(NULL, owner, &ou, NULL);
    used = store_use_total(&ou) + q->owner_other;
    room = quota_bytes(q->owner_mb) - used + old;
    if (q->owner_mb && add > room)
        return api_fail(e, NMZP_E_QUOTA_EXCEEDED,
                        "%s (%.1f MiB) does not fit %s's quota: %lld MiB, of which %.1f MiB used, %.1f MiB free", what,
                        add / 1048576.0, owner, q->owner_mb, used / 1048576.0, room > old ? (room - old) / 1048576.0 : 0.0);
    free_disk = disk_free();
    if (free_disk >= 0 && add - old > free_disk)
        return api_fail(e, NMZP_E_QUOTA_EXCEEDED, "%s (%.1f MiB) does not fit on the server's disk: %.1f MiB free", what,
                        add / 1048576.0, free_disk / 1048576.0);
    return 0;
}

int store_room(const char *project, const char *owner, long long add, const char *what, api_error *e) {
    quota q;
    int r;
    quota_of(project, owner, &q);
    plat_lock(&g_mu);
    r = quota_fits(&q, project, owner, add, 0, e, what);
    plat_unlock(&g_mu);
    return r;
}

/* --------------------------------------------------------- metadata */

/* (2.3.0) its sizes are noted where the members are sent (model_object), not where they are made: the thread's
 * note is kept as it was */
static unsigned char *members_of(nmz_net *net, int full, size_t *n) {
    nmzp_buf b;
    nmzp_mw w;
    size_note keep;
    api_size_take(&keep);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    work_describe(net, full, &w);
    nmzp_mw_end_map(&w);
    api_size_take(NULL);
    api_size_again(&keep);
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
    api_error e = {0};
    int r = work_load_structure(path, &net, &e); /* read whole, no values held */
    api_error_clear(&e);
    if (r) return -1;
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
    char dir[CFG_PATH], path[CFG_PATH];
    if (model_dir(m, dir, sizeof dir) || meta_path(dir, m->name, path, sizeof path)) return;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "owner", m->owner);
    nmzp_jw_kint(&w, "created", m->created);
    nmzp_jw_kint(&w, "updated", m->updated);
    nmzp_jw_kint(&w, "last_used", m->last_used);
    nmzp_jw_kint(&w, "version", m->version);
    if (m->downloaded) nmzp_jw_kint(&w, "downloaded", m->downloaded);
    if (m->upload_sha[0]) nmzp_jw_kstr(&w, "upload_sha256", m->upload_sha);
    if (m->job[0]) nmzp_jw_kstr(&w, "job", m->job);
    if (m->wseq) nmzp_jw_kint(&w, "write_seq", m->wseq);
    { /* (2.3.0) the file as it is now: at start-up, a file that differs was replaced after this was written */
        char nmz[CFG_PATH];
        if (!model_path(m, nmz, sizeof nmz)) {
            nmzp_jw_kint(&w, "file_size", plat_file_size(nmz));
            nmzp_jw_kint(&w, "file_stamp", plat_file_stamp(nmz));
        }
    }
    if (m->desc) hex_member(&w, "desc_mp", m->desc, m->desc_n); /* the members of the model object, encoded */
    if (m->desc_short) hex_member(&w, "desc_short_mp", m->desc_short, m->desc_short_n);
    nmzp_jw_end_obj(&w);
    if (!b.oom && plat_write_file(path, b.data, b.len))
        log_line(LOG_ERROR, "store", "project=%s model=%s message=%s", m->project, m->name, log_quote("cannot write the metadata"));
    nmzp_buf_free(&b);
}

static void remove_model_files(const mrec *m) {
    mcache_forget(m->project, m->name); /* a loaded copy is never served again */
    char dir[CFG_PATH], p[CFG_PATH];
    if (!model_path(m, p, sizeof p)) plat_remove(p);
    if (!model_dir(m, dir, sizeof dir) && !meta_path(dir, m->name, p, sizeof p)) plat_remove(p);
}

static void free_model(mrec *m) {
    free(m->desc);
    free(m->desc_short);
    free(m);
}

/* ---------------------------------------------------------- start-up */

typedef struct scan {
    char project[NAME_N], storage[8], dir[CFG_PATH];
} scan;

/* (2.3.0) the model's file differs from the one its metadata describes: the server stopped between the two writes
 * (or the files were copied). Described afresh; a job's file names the job (its program data): a version made by
 * a job the metadata does not name yet is that job's, one more. A copy (the same structure, the same job) keeps
 * its version */
static void repair_meta(mrec *m, const char *nmz) {
    nmz_net *net = NULL;
    api_error e = {0};
    const char *app;
    char job[24] = "";
    unsigned char *old = m->desc;
    size_t old_n = m->desc_n;
    int changed, r = work_load_structure(nmz, &net, &e);
    api_error_clear(&e);
    if (r) return; /* (skipped below when it cannot be described) */
    app = nmz_net_app_data(net);
    if (app) {
        nmzp_json *a = nmzp_json_parse(app, strlen(app), 8, NULL, 0);
        if (a && nmzp_json_get_str(a, "job")) snprintf(job, sizeof job, "%.23s", nmzp_json_get_str(a, "job"));
        nmzp_json_free(a);
    }
    m->desc = members_of(net, 1, &m->desc_n);
    free(m->desc_short);
    m->desc_short = members_of(net, 0, &m->desc_short_n);
    nmz_net_free(net);
    changed = !old || !m->desc || old_n != m->desc_n || memcmp(old, m->desc, old_n) || (job[0] && strcmp(job, m->job));
    free(old);
    if (changed) {
        m->version++;
        if (job[0]) snprintf(m->job, sizeof m->job, "%s", job);
        m->updated = plat_file_mtime(nmz) > 0 ? plat_file_mtime(nmz) : nmzp_now();
    }
    write_model_meta(m);
    log_line(changed ? LOG_WARN : LOG_INFO, "store", "project=%s model=%s version=%" PRId64 " job=%s message=%s", m->project, m->name, m->version,
             m->job[0] ? m->job : "-",
             log_quote(changed ? "its file was replaced and its metadata not yet written when the server stopped: "
                                 "described afresh, as the next version"
                               : "its file differs from its metadata (copied?): described afresh, the same version"));
}

static void load_model_meta(const char *file, void *ud) {
    const scan *sc = (const scan *)ud;
    char path[CFG_PATH], name[NAME_N], nmz[CFG_PATH];
    size_t n = strlen(file) - strlen(".meta.json"), len;
    char *text;
    nmzp_json *j;
    mrec *m;
    double d;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (!store_model_name_valid(name) || plat_join(path, sizeof path, sc->dir, file)) return;
    if (!(text = plat_read_file(path, SIZE_MAX, &len))) return; /* (2.3.0: whole; it was at most 64 MiB) */
    j = nmzp_json_parse(text, len, 64, NULL, 0);
    free(text);
    if (!j || !(m = calloc(1, sizeof *m))) {
        nmzp_json_free(j);
        log_line(LOG_WARN, "store", "file=%s message=%s", log_quote(path), log_quote("unreadable metadata: skipped"));
        return;
    }
    snprintf(m->project, sizeof m->project, "%s", sc->project);
    snprintf(m->name, sizeof m->name, "%s", name); /* (checked: it fits) */
    snprintf(m->owner, sizeof m->owner, "%s", nmzp_json_get_str(j, "owner") ? nmzp_json_get_str(j, "owner") : "admin");
    snprintf(m->storage, sizeof m->storage, "%s", sc->storage);
    if (nmzp_json_get_num(j, "created", &d)) m->created = (long long)d;
    if (nmzp_json_get_num(j, "updated", &d)) m->updated = (long long)d;
    if (nmzp_json_get_num(j, "version", &d)) m->version = (int64_t)d;
    if (nmzp_json_get_num(j, "downloaded", &d)) m->downloaded = (long long)d;
    if (nmzp_json_get_num(j, "write_seq", &d) && (m->wseq = (long long)d) > g_wseq) g_wseq = m->wseq;
    if (nmzp_json_get_str(j, "job")) snprintf(m->job, sizeof m->job, "%.23s", nmzp_json_get_str(j, "job"));
    if (nmzp_json_get_str(j, "upload_sha256") && strlen(nmzp_json_get_str(j, "upload_sha256")) == 64)
        snprintf(m->upload_sha, sizeof m->upload_sha, "%s", nmzp_json_get_str(j, "upload_sha256"));
    m->last_used = nmzp_json_get_num(j, "last_used", &d) ? (long long)d : m->updated;
    m->desc = unhex(nmzp_json_get_str(j, "desc_mp"), &m->desc_n);
    m->desc_short = unhex(nmzp_json_get_str(j, "desc_short_mp"), &m->desc_short_n);
    {
        double fs = -1, fst = 0;
        model_path(m, nmz, sizeof nmz);
        m->size = plat_file_size(nmz);
        if (m->size >= 0 && nmzp_json_get_num(j, "file_size", &fs) && nmzp_json_get_num(j, "file_stamp", &fst) &&
            ((long long)fs != m->size || (long long)fst != plat_file_stamp(nmz)))
            repair_meta(m, nmz);
    }
    nmzp_json_free(j);
    if (m->size >= 0 && (!m->desc || !m->desc_short)) { /* an older store: described afresh, once */
        if (!describe_file(nmz, m)) {
            write_model_meta(m);
            log_line(LOG_INFO, "store", "model=%s message=%s", m->name, log_quote("described afresh (an older store)"));
        }
    }
    if (m->size < 0 || !m->desc) {
        log_line(LOG_WARN, "store", "model=%s message=%s", m->name, log_quote("metadata without its .nmz file: skipped"));
        free_model(m);
        return;
    }
    m->next = g_models;
    g_models = m;
}

/* a .nmz without metadata (copied in by hand): adopt it, owner admin */
static void adopt_model(const char *file, void *ud) {
    const scan *sc = (const scan *)ud;
    char name[NAME_N], path[CFG_PATH];
    size_t n = strlen(file) - 4;
    nmz_net *net = NULL;
    api_error e = {0};
    mrec *m;
    int r;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (!store_model_name_valid(name) || find_model(sc->project, name) || plat_join(path, sizeof path, sc->dir, file))
        return;
    r = work_load_structure(path, &net, &e);
    api_error_clear(&e);
    if (r) return;
    if ((m = calloc(1, sizeof *m)) != NULL) {
        snprintf(m->project, sizeof m->project, "%s", sc->project);
        snprintf(m->name, sizeof m->name, "%s", name); /* (checked: it fits) */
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
        log_line(LOG_INFO, "store", "project=%s model=%s message=%s", sc->project, name,
                 log_quote("adopted a model file without metadata"));
    }
    nmz_net_free(net);
}

/* a client model without metadata: one of a server from before they were kept */
static void wipe_stray_client(const char *file, void *ud) {
    const scan *sc = (const scan *)ud;
    char name[NAME_N], path[CFG_PATH];
    size_t n = strlen(file) - 4;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (find_model(sc->project, name)) return;
    if (!plat_join(path, sizeof path, sc->dir, file)) plat_remove(path);
}

static void load_set_meta(const char *file, void *ud) {
    const scan *sc = (const scan *)ud;
    char path[CFG_PATH], name[NAME_N];
    size_t n = strlen(file) - strlen(".meta.json"), len;
    char *text;
    nmzp_json *j;
    drec *d;
    double v;
    if (n == 0 || n >= sizeof name) return;
    memcpy(name, file, n);
    name[n] = '\0';
    if (!name_valid(name) || plat_join(path, sizeof path, sc->dir, file)) return;
    if (!(text = plat_read_file(path, SIZE_MAX, &len))) return; /* (2.3.0: whole; it was at most 1 MiB) */
    j = nmzp_json_parse(text, len, 16, NULL, 0);
    free(text);
    if (!j || !(d = calloc(1, sizeof *d))) {
        nmzp_json_free(j);
        return;
    }
    snprintf(d->project, sizeof d->project, "%s", sc->project);
    snprintf(d->name, sizeof d->name, "%s", name); /* (checked: it fits) */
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
    d->last_used = nmzp_json_get_num(j, "last_used", &v) ? (long long)v : d->created;
    if (nmzp_json_get_num(j, "trained", &v)) d->trained = (long long)v;
    nmzp_json_free(j);
    if (!strcmp(d->source, "upload")) {
        char data[NAME_X];
        snprintf(data, sizeof data, "%s.data", name);
        plat_join(d->file, sizeof d->file, sc->dir, data);
    }
    if (!plat_exists(d->file)) {
        log_line(LOG_WARN, "store", "dataset=%s message=%s", name, log_quote("its file is missing: skipped"));
        free(d);
        return;
    }
    d->next = g_sets;
    g_sets = d;
}

static void load_project(const char *project, void *ud) {
    scan sc;
    (void)ud;
    snprintf(sc.project, sizeof sc.project, "%s", project);
    snprintf(sc.storage, sizeof sc.storage, "server");
    if (!proj_dir(g_srv.cfg.models_dir, project, sc.dir, sizeof sc.dir) && plat_is_dir(sc.dir)) {
        int n = plat_remove_stale_tmp(sc.dir); /* (2.3.0) a model or metadata write a crash cut short */
        if (n) log_line(LOG_INFO, "store", "project=%s message=%s files=%d", project,
                        log_quote("removed the temporary files of writes cut short"), n);
        plat_list_dir(sc.dir, ".meta.json", load_model_meta, &sc);
        plat_list_dir(sc.dir, ".nmz", adopt_model, &sc);
    }
    snprintf(sc.storage, sizeof sc.storage, "client");
    if (!proj_dir(g_client_dir, project, sc.dir, sizeof sc.dir) && plat_is_dir(sc.dir)) {
        plat_remove_stale_tmp(sc.dir);
        plat_list_dir(sc.dir, ".meta.json", load_model_meta, &sc);
        plat_list_dir(sc.dir, ".nmz", wipe_stray_client, &sc);
    }
    if (!set_dir(project, sc.dir, sizeof sc.dir) && plat_is_dir(sc.dir)) plat_list_dir(sc.dir, ".meta.json", load_set_meta, &sc);
}

int store_init(char *err, size_t errn) {
    int nm = 0, nd = 0;
    mrec *m;
    drec *d;
    user all;
    if (plat_mkdirs(g_srv.cfg.models_dir) || plat_mkdirs(g_srv.cfg.datasets_dir)) {
        snprintf(err, errn, "cannot create %s or %s", g_srv.cfg.models_dir, g_srv.cfg.datasets_dir);
        return -1;
    }
    if (plat_join(g_client_dir, sizeof g_client_dir, g_srv.cfg.models_dir, ".client") || plat_mkdirs(g_client_dir)) {
        snprintf(err, errn, "cannot create %s", g_client_dir);
        return -1;
    }
    memset(&all, 0, sizeof all);
    all.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN; /* every project */
    accounts_each_project(&all, load_project, NULL);
    for (m = g_models; m; m = m->next) nm++;
    for (d = g_sets; d; d = d->next) nd++;
    log_line(LOG_INFO, "store", "models=%d datasets=%d models_dir=%s datasets_dir=%s", nm, nd,
             log_quote(g_srv.cfg.models_dir), log_quote(g_srv.cfg.datasets_dir));
    return 0;
}

void store_shutdown(void) { /* client models stay (with their metadata): their retention decides */
    plat_lock(&g_mu);
    while (g_models) {
        mrec *m = g_models;
        g_models = m->next;
        free_model(m);
    }
    while (g_sets) {
        drec *d = g_sets;
        g_sets = d->next;
        free(d);
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ models */

static long long expiry(const mrec *m, const retention *r) {
    if (!(r->conds & RET_TTL)) return 0;
    return m->last_used + (long long)r->ttl_hours * 3600;
}

static void model_object(const mrec *m, int full, const retention *r, nmzp_mw *w) {
    long long exp = r ? expiry(m, r) : 0;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", m->name);
    nmzp_mw_kstr(w, "project", m->project);
    nmzp_mw_kstr(w, "owner", m->owner);
    nmzp_mw_kstr(w, "storage", m->storage);
    nmzp_mw_kint(w, "version", m->version);
    nmzp_mw_kint(w, "created", m->created);
    nmzp_mw_kint(w, "updated", m->updated);
    if (exp) nmzp_mw_kint(w, "expires", exp);
    else nmzp_mw_knil(w, "expires");
    if (r && (r->conds & RET_DOWNLOADED)) nmzp_mw_kbool(w, "deleted_when_downloaded", 1);
    nmzp_mw_kint(w, "size", m->size);
    if (m->upload_sha[0]) nmzp_mw_kstr(w, "upload_sha256", m->upload_sha); /* model-dedupe */
    if (m->job[0]) nmzp_mw_kstr(w, "job", m->job); /* the job that made this version */
    if (m->busy[0]) nmzp_mw_kstr(w, "training_job", m->busy);
    if (full ? m->desc : m->desc_short) {
        nmzp_mw_members(w, full ? m->desc : m->desc_short, full ? m->desc_n : m->desc_short_n);
        api_size_scan(full ? m->desc : m->desc_short, full ? m->desc_n : m->desc_short_n, NULL); /* (§4.5) */
    }
    nmzp_mw_end_map(w);
}

static void retentions(const char *project, retention *stored, retention *client) {
    settings_retention(project, SET_MODEL_RETENTION, stored);
    settings_retention(project, SET_CLIENT_RETENTION, client);
}

int store_model_json(const char *project, const char *name, int full, nmzp_mw *w, api_error *e) {
    mrec *m;
    retention rs, rc;
    retentions(project, &rs, &rc);
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m) model_object(m, full, strcmp(m->storage, "client") ? &rs : &rc, w);
    plat_unlock(&g_mu);
    return m ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

void store_models_json(const char *project, const char *cursor, int64_t limit, nmzp_mw *w) {
    mrec *m;
    const char **names = NULL;
    size_t n = 0, i, shown = 0;
    retention rs, rc;
    retentions(project, &rs, &rc);
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) n += !strcmp(m->project, project);
    names = calloc(n ? n : 1, sizeof *names);
    n = 0;
    for (m = g_models; names && m; m = m->next)
        if (!strcmp(m->project, project)) names[n++] = m->name;
    if (names) qsort(names, n, sizeof *names, cmp_str);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (i = 0; names && i < n; i++) {
        if (cursor && strcmp(names[i], cursor) <= 0) continue;
        if ((int64_t)shown == limit) break;
        m = find_model(project, names[i]);
        model_object(m, 0, strcmp(m->storage, "client") ? &rs : &rc, w);
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", names && i < n && (int64_t)shown == limit ? names[i - 1] : NULL);
    nmzp_mw_kint(w, "total", (long long)n);
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    free(names);
}

int store_model_stage_max(const char *project, const char *model) {
    mrec *m;
    size_t n = strlen(model);
    int best = 0;
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) {
        const char *v = m->name + n + 6, *p;
        long long k;
        if (strcmp(m->project, project) || strncmp(m->name, model, n) || strncmp(m->name + n, "@stage", 6) || !*v) continue;
        for (p = v; *p >= '0' && *p <= '9'; p++) {
        }
        if (*p || p - v > 10) continue; /* (2.3.0) an int's digits: it stopped at 6, so stage 1000000 on was missed */
        k = strtoll(v, NULL, 10);
        if (k > best && k <= INT_MAX) best = (int)k;
    }
    plat_unlock(&g_mu);
    return best;
}

int store_model_exists(const char *project, const char *name) {
    int r;
    plat_lock(&g_mu);
    r = find_model(project, name) != NULL;
    plat_unlock(&g_mu);
    return r;
}

/* from the description the store keeps (work_describe's "image_output", a diffusion model's not: it draws its own
 * noise): no file is read */
int store_model_image_output(const char *project, const char *name) {
    mrec *m;
    nmzp_val *v = NULL;
    char err[64];
    int r;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m && m->desc_short) v = nmzp_decode(m->desc_short, m->desc_short_n, err, sizeof err);
    plat_unlock(&g_mu);
    r = v && !nmzp_is_nil(nmzp_get(v, "image_output")) && !nmzp_get(v, "diffusion");
    nmzp_val_free(v);
    return r;
}

int store_model_file(const char *project, const char *name, char *path, size_t n, int64_t *version, char *storage,
                     api_error *e) {
    mrec *m;
    int r = 0;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (!m) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
    } else {
        model_path(m, path, n);
        if (version) *version = m->version;
        if (storage) strcpy(storage, m->storage);
        m->last_used = nmzp_now();
    }
    plat_unlock(&g_mu);
    return r;
}

int store_model_job(const char *project, const char *name, char job[24]) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(project, name);
    snprintf(job, 24, "%s", m ? m->job : "");
    plat_unlock(&g_mu);
    return m ? 0 : -1;
}

void store_model_downloaded(const char *project, const char *name, int64_t version) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m && m->version == version) {
        m->downloaded = nmzp_now();
        write_model_meta(m);
    }
    plat_unlock(&g_mu);
}

int store_model_claim(const char *project, const char *name, const char *job, api_error *e) {
    mrec *m;
    int r = 0;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (!m) r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
    else if (m->busy[0] && strcmp(m->busy, job))
        r = api_fail(e, NMZP_E_CONFLICT, "model '%s' is being trained by job %s", name, m->busy);
    else
        snprintf(m->busy, sizeof m->busy, "%s", job);
    plat_unlock(&g_mu);
    return r;
}

/* the model's claim goes from one job straight to the next in its queue: never unclaimed between */
int store_model_handover(const char *project, const char *name, const char *from, const char *to) {
    mrec *m;
    int r = -1;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m && !strcmp(m->busy, from)) {
        snprintf(m->busy, sizeof m->busy, "%s", to);
        r = 0;
    }
    plat_unlock(&g_mu);
    return r;
}

void store_model_unclaim(const char *project, const char *name, const char *job) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m && !strcmp(m->busy, job)) m->busy[0] = '\0';
    plat_unlock(&g_mu);
}

int name_valid(const char *s) { return s && strlen(s) <= PLAT_NAME_MAX && nmzp_name_valid(s); }

/* NAME, or NAME@VERSION (a saved version: both parts names; 2.3.0: of any length the file system takes, it was 64 in
 * all) */
int store_model_name_valid(const char *s) {
    const char *at = strchr(s, '@');
    char base[NAME_N];
    if (!at) return name_valid(s);
    if (strchr(at + 1, '@') || strlen(s) > PLAT_NAME_MAX || at == s) return 0;
    snprintf(base, sizeof base, "%.*s", (int)(at - s), s);
    return name_valid(base) && name_valid(at + 1);
}

/* what the server adds to a name of each kind in its longest file name */
#define ROOM_MODEL "@checkpoint.meta.json"
#define ROOM_VERSION ".meta.json"
#define ROOM_DATASET ".meta.json"

int store_name_room(char kind) {
    int m = plat_name_max(g_srv.cfg.models_dir), d = plat_name_max(g_srv.cfg.datasets_dir), c = plat_name_max(g_client_dir);
    int r;
    if (c < m) m = c; /* (client models: their own folder, on the same disk as a rule) */
    switch (kind) {
    case 'm': r = m - (int)strlen(ROOM_MODEL); break;
    case 'v': r = m - (int)strlen(ROOM_VERSION); break;
    case 'd': r = d - (int)strlen(ROOM_DATASET); break;
    default: r = m < d ? m : d; break; /* a project: a folder in both */
    }
    return r > 0 ? r : 0;
}

/* §1's characters, at any length: NAME, or for a model NAME@VERSION too */
static int chars_ok(const char *s, int model) {
    const char *at = model ? strchr(s, '@') : NULL;
    char *base;
    int ok;
    if (!at) return nmzp_name_valid(s);
    if (strchr(at + 1, '@') || at == s || !(base = malloc((size_t)(at - s) + 1))) return 0;
    memcpy(base, s, (size_t)(at - s));
    base[at - s] = '\0';
    ok = nmzp_name_valid(base) && nmzp_name_valid(at + 1);
    free(base);
    return ok;
}

int store_name_check(const char *what, const char *s, api_error *e) {
    int model = !strcmp(what, "model"), version = model && strchr(s, '@') != NULL;
    char kind = version ? 'v' : model ? 'm' : !strcmp(what, "dataset") ? 'd' : 'p';
    int room, fs;
    size_t n = strlen(s);
    char adds[120];
    if (!chars_ok(s, model)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid %s name (PROTOCOL.md §1)", s, what);
    if (n <= (size_t)(room = store_name_room(kind))) return 0;
    if (kind == 'm' || kind == 'v') {
        const char *ext = kind == 'm' ? ROOM_MODEL : ROOM_VERSION;
        fs = room + (int)strlen(ext);
        snprintf(adds, sizeof adds, ", and %s longest file name (%s%s) adds %d characters to its name",
                 kind == 'm' ? "a model's" : "a saved version's", kind == 'm' ? "NAME" : "NAME@VERSION", ext, (int)strlen(ext));
    } else if (kind == 'd') {
        fs = room + (int)strlen(ROOM_DATASET);
        snprintf(adds, sizeof adds, ", and a dataset's longest (NAME%s) adds %d characters to its name", ROOM_DATASET,
                 (int)strlen(ROOM_DATASET));
    } else {
        fs = room;
        snprintf(adds, sizeof adds, "%s", !strcmp(what, "user") ? " (every user has a project, a folder, of their name)"
                                                               : " (a project is a folder of its name)");
    }
    return api_fail(e, NMZP_E_INVALID_NAME,
                    "a %s name of %zu characters is longer than the server's file system takes for a file name: it "
                    "takes up to %d characters%s, so a %s name has at most %d characters here",
                    what, n, fs, adds, what, room);
}

/* net: written to the new file; or from: a checked model file moved (or, on another file system, copied) there,
 * net then being its structure (nmz_net_load_structure), for the description */
static int put_model(const char *project, const char *name, const user *u, const char *storage, nmz_net *net,
                     const char *from, int replace, const char *busy_job, const char *upload_sha, int *created,
                     api_error *e) {
    char tmp[CFG_PATH], final[CFG_PATH], tname[NAME_X], dir[CFG_PATH], crash_renamed[32] = "";
    unsigned char *desc = NULL, *desc_short = NULL;
    size_t desc_n = 0, desc_short_n = 0;
    unsigned char rnd[6];
    char hex[13];
    long long size;
    mrec *m, probe;
    int r = 0, is_new = 0;
    nmz_status s = NMZ_OK; /* set where it is read (MSVC C4701 cannot see that) */
    quota q;
    if (created) *created = 0;
    if (!store_model_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid model name", name);
    /* (2.3.0) a request's model whose answer a client without wide_sizes cannot read: refused before it is kept */
    if (api_commit_check(net, e)) return -1;
    /* the new file, written next to its final place */
    memset(&probe, 0, sizeof probe);
    snprintf(probe.project, sizeof probe.project, "%s", project);
    snprintf(probe.name, sizeof probe.name, "%s", name);
    snprintf(probe.storage, sizeof probe.storage, "%s", storage);
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    if (model_dir(&probe, dir, sizeof dir)) return api_fail(e, NMZP_E_INTERNAL, "the model path is too long");
    snprintf(tname, sizeof tname, ".%s.%s.tmp", name, hex);
    if (strlen(tname) > (size_t)plat_name_max(dir)) snprintf(tname, sizeof tname, ".%s.tmp", hex); /* (2.3.0) a long name */
    if (plat_join(tmp, sizeof tmp, dir, tname) || model_path(&probe, final, sizeof final))
        return api_fail(e, NMZP_E_INTERNAL, "the model path is too long");
    if (plat_mkdirs(dir)) return api_fail(e, NMZP_E_INTERNAL, "cannot create the project's directory");
    if (from ? plat_rename_replace(from, tmp) && (s = nmz_file_copy(from, tmp, 0)) != NMZ_OK
             : (s = nmz_net_save(net, tmp)) != NMZ_OK) {
        plat_remove(tmp);
        return api_lib_fail(e, s, "storing the model");
    }
    { /* (2.3.0) on the disk before it replaces the old version: a power cut leaves one or the other whole */
        const size_t nl = strlen(name);
        const char *point = nl > 11 && !strcmp(name + nl - 11, "@checkpoint") ? "ckpt" : busy_job ? "final" : "model";
        char cp[32];
        snprintf(cp, sizeof cp, "%s_partial", point);
        plat_test_crash(cp, tmp);
        if (plat_sync_file(tmp)) {
            plat_remove(tmp);
            return api_fail(e, NMZP_E_INTERNAL, "cannot write the model file to the disk");
        }
        snprintf(cp, sizeof cp, "%s_tmp", point);
        plat_test_crash(cp, NULL);
        snprintf(crash_renamed, sizeof crash_renamed, "%s_renamed", point);
    }
    size = plat_file_size(tmp);
    desc = members_of(net, 1, &desc_n);
    desc_short = members_of(net, 0, &desc_short_n);
    if (!desc || !desc_short) {
        plat_remove(tmp);
        free(desc);
        free(desc_short);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    {
        char owner[NAME_N];
        plat_lock(&g_mu);
        m = find_model(project, name);
        snprintf(owner, sizeof owner, "%s", m ? m->owner : u->name);
        plat_unlock(&g_mu);
        quota_of(project, owner, &q);
    }
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m && replace == 0) {
        r = api_fail(e, NMZP_E_CONFLICT, "a model named '%s' exists in project %s (\"overwrite\": true replaces it)", name, project);
    } else if (!m && replace == 2) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "the model '%s' was deleted while it trained", name);
    } else if (!m && replace == 3) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
    } else if (m && replace != 2 && !may_change(u, project, m->owner)) {
        r = api_fail(e, NMZP_E_FORBIDDEN, "the model '%s' belongs to %s", name, m->owner);
    } else if (m && m->busy[0] && (!busy_job || strcmp(m->busy, busy_job))) {
        r = api_fail(e, NMZP_E_CONFLICT, "the model '%s' is being trained by job %s", name, m->busy);
    } else {
        r = quota_fits(&q, project, m ? m->owner : u->name, size, m ? m->size : 0, e, "storing this model");
    }
    if (!r && !m) {
        if (!(m = calloc(1, sizeof *m))) {
            r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
        } else {
            snprintf(m->project, sizeof m->project, "%s", project);
            snprintf(m->name, sizeof m->name, "%s", name); /* (checked: it fits) */
            snprintf(m->owner, sizeof m->owner, "%s", u->name);
            snprintf(m->storage, sizeof m->storage, "%s", storage);
            m->created = nmzp_now();
            is_new = 1;
        }
    }
    if (!r) {
        mrec old_place = *m;
        int moves = !is_new && strcmp(m->storage, storage); /* it moves to the other area */
        if (plat_rename_replace(tmp, final)) {
            r = api_fail(e, NMZP_E_INTERNAL, "cannot store the model file");
            if (is_new) free(m);
        } else {
            (void)plat_sync_parent(final);
            plat_test_crash(crash_renamed, NULL); /* (tests: the file in place, its metadata not yet) */
            if (moves) remove_model_files(&old_place);
            snprintf(m->storage, sizeof m->storage, "%s", storage);
            m->updated = m->last_used = nmzp_now();
            m->downloaded = 0; /* a new version (or a version changed in place): not downloaded yet */
            if (replace != 3) m->version++; /* 3: the current version, changed in place */
            snprintf(m->upload_sha, sizeof m->upload_sha, "%s", upload_sha ? upload_sha : ""); /* the file it was uploaded as */
            /* the job that wrote it (a job's result: replace 2); a step changes it in place: it keeps it */
            if (replace == 2 && busy_job) snprintf(m->job, sizeof m->job, "%.23s", busy_job);
            else if (replace != 3) m->job[0] = '\0';
            m->stamp = ++g_stamp; /* the cached copies are stale now */
            m->wseq = ++g_wseq;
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
    if (!r) mcache_forget(project, name);
    if (r) plat_remove(tmp);
    free(desc);
    free(desc_short);
    return r;
}

int store_put_model(const char *project, const char *name, const user *u, const char *storage, nmz_net *net, int replace,
                    const char *busy_job, const char *upload_sha, int *created, api_error *e) {
    return put_model(project, name, u, storage, net, NULL, replace, busy_job, upload_sha, created, e);
}

int store_put_model_file(const char *project, const char *name, const user *u, const char *storage, const char *from,
                         nmz_net *structure, int replace, const char *upload_sha, int *created, api_error *e) {
    return put_model(project, name, u, storage, structure, from, replace, NULL, upload_sha, created, e);
}

/* the job that wrote a model's current version */
void store_model_set_job(const char *project, const char *name, const char *job) {
    mrec *m;
    plat_lock(&g_mu);
    if ((m = find_model(project, name)) != NULL) {
        snprintf(m->job, sizeof m->job, "%.23s", job);
        write_model_meta(m);
    }
    plat_unlock(&g_mu);
}

/* s is a saved version of model base (base@LABEL) */
static int version_of(const char *s, const char *base) {
    size_t n = strlen(base);
    return !strncmp(s, base, n) && s[n] == '@';
}

/* the record name, and with all every saved version of it too (name@*); every one is checked (owner,
 * a training claim) before any is deleted, so it is all or nothing. w (optional) gets the names deleted. */
int store_delete_model(const char *project, const char *name, const user *u, int all, nmzp_mw *w, api_error *e) {
    mrec **pp, *m;
    int r = 0, found = 0;
    plat_lock(&g_mu);
    for (m = g_models; m && !r; m = m->next) {
        if (strcmp(m->project, project) || (strcmp(m->name, name) && !(all && version_of(m->name, name)))) continue;
        found++;
        if (!may_change(u, project, m->owner)) r = api_fail(e, NMZP_E_FORBIDDEN, "the model '%s' belongs to %s", m->name, m->owner);
        else if (m->busy[0]) r = api_fail(e, NMZP_E_CONFLICT, "the model '%s' is being trained by job %s", m->name, m->busy);
    }
    if (!r && !found) r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
    if (!r) {
        if (w) nmzp_mw_arr(w);
        for (pp = &g_models; *pp;) {
            m = *pp;
            if (strcmp(m->project, project) || (strcmp(m->name, name) && !(all && version_of(m->name, name)))) {
                pp = &m->next;
                continue;
            }
            if (w) nmzp_mw_str(w, m->name);
            remove_model_files(m);
            *pp = m->next;
            free_model(m);
        }
        if (w) nmzp_mw_end_arr(w);
    }
    plat_unlock(&g_mu);
    return r;
}

/* a file to its new place: renamed, or (another file system) copied and the original removed */
static int move_file(const char *from, const char *to) {
    if (!plat_rename_replace(from, to)) return 0;
    if (nmz_file_copy(from, to, 0) != NMZ_OK) {
        plat_remove(to);
        return -1;
    }
    plat_remove(from);
    return 0;
}

/* model name and every saved version of it (name@LABEL) become to and to@LABEL, kept in the storage area given
 * ("server" or "client"). All or nothing: every record is checked first (its owner, a training claim, no model
 * of the new name), then the files are moved, each one moved back if a later one fails; the metadata is written
 * under the new names last. w gets [{"from", "to"}] for each. */
int store_rename_model(const char *project, const char *name, const char *to, const user *u, const char *storage,
                       nmzp_mw *w, api_error *e) {
    mrec *m, **list = NULL;
    char (*from_path)[CFG_PATH] = NULL, (*to_path)[CFG_PATH] = NULL;
    size_t len = strlen(name);
    int r = 0, n = 0, k, moved = 0;
    long long now;
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->project, project) && (!strcmp(m->name, name) || version_of(m->name, name))) n++;
    if (!n || !find_model(project, name)) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
        goto out;
    }
    list = calloc((size_t)n, sizeof *list);
    from_path = calloc((size_t)n, sizeof *from_path);
    to_path = calloc((size_t)n, sizeof *to_path);
    if (!list || !from_path || !to_path) {
        r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    for (k = 0, m = g_models; m && !r; m = m->next) {
        mrec moved_to;
        char dir[CFG_PATH];
        if (strcmp(m->project, project) || (strcmp(m->name, name) && !version_of(m->name, name))) continue;
        char *full = malloc(strlen(to) + strlen(m->name + len) + 1); /* NAME@LABEL: TO@LABEL */
        moved_to = *m;
        if (full) sprintf(full, "%s%s", to, m->name + len);
        snprintf(moved_to.name, sizeof moved_to.name, "%s", full ? full : "");
        snprintf(moved_to.storage, sizeof moved_to.storage, "%s", storage);
        if (!full)
            r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
        else if (store_name_check("model", full, e)) /* (2.3.0: any length the file system takes; it was 64) */
            r = -1;
        else if (!may_change(u, project, m->owner))
            r = api_fail(e, NMZP_E_FORBIDDEN, "the model '%s' belongs to %s", m->name, m->owner);
        else if (m->busy[0])
            r = api_fail(e, NMZP_E_CONFLICT, "the model '%s' is being trained by job %s", m->name, m->busy);
        else if (find_model(project, moved_to.name))
            r = api_fail(e, NMZP_E_CONFLICT, "a model named '%s' exists in project %s", moved_to.name, project);
        else if (model_path(m, from_path[k], sizeof from_path[k]) || model_path(&moved_to, to_path[k], sizeof to_path[k]) ||
                 model_dir(&moved_to, dir, sizeof dir))
            r = api_fail(e, NMZP_E_INTERNAL, "the model path is too long");
        else if (plat_mkdirs(dir))
            r = api_fail(e, NMZP_E_INTERNAL, "cannot create the project's directory");
        free(full);
        list[k++] = m;
    }
    for (moved = 0; !r && moved < n; moved++)
        if (move_file(from_path[moved], to_path[moved]))
            r = api_fail(e, NMZP_E_INTERNAL, "cannot move the file of model '%s'", list[moved]->name);
    if (r) {
        while (moved-- > 0) move_file(to_path[moved], from_path[moved]); /* back as it was */
        goto out;
    }
    if (w) nmzp_mw_arr(w);
    now = nmzp_now(); /* (one time for all of them: a second that ends meanwhile would make an older version the
                       * newest, which `models delete --latest` then restores) */
    for (k = 0; k < n; k++) {
        char dir[CFG_PATH], meta[CFG_PATH], old_name[NAME_N];
        plat_test_pause("rename_record");
        m = list[k];
        snprintf(old_name, sizeof old_name, "%s", m->name);
        if (!model_dir(m, dir, sizeof dir) && !meta_path(dir, m->name, meta, sizeof meta)) plat_remove(meta);
        mcache_forget(project, old_name); /* a loaded copy under the old name is never served again */
        snprintf(m->name, sizeof m->name, "%s%s", to, old_name + len);
        snprintf(m->storage, sizeof m->storage, "%s", storage);
        m->updated = now;
        m->stamp = ++g_stamp;
        write_model_meta(m);
        if (w) {
            nmzp_mw_map(w);
            nmzp_mw_kstr(w, "from", old_name);
            nmzp_mw_kstr(w, "to", m->name);
            nmzp_mw_end_map(w);
        }
    }
    if (w) nmzp_mw_end_arr(w);
out:
    plat_unlock(&g_mu);
    free(list);
    free(from_path);
    free(to_path);
    return r;
}

/* name's newest saved version (the last written: updated, then the write's number) into out, "" when it
 * has none; with its storage area of name, and the version's upload hash and job. 0 = name exists */
int store_newest_version(const char *project, const char *name, char *out, size_t n, char storage[8], char upload_sha[65],
                         char job[24], api_error *e) {
    const mrec *m, *best = NULL, *base;
    int r = 0;
    out[0] = '\0';
    plat_lock(&g_mu);
    if (!(base = find_model(project, name))) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
    } else {
        snprintf(storage, 8, "%s", base->storage);
        for (m = g_models; m; m = m->next)
            if (!strcmp(m->project, project) && version_of(m->name, name) &&
                (!best || m->updated > best->updated || (m->updated == best->updated && m->wseq > best->wseq)))
                best = m;
        if (best) {
            snprintf(out, n, "%s", best->name);
            snprintf(upload_sha, 65, "%s", best->upload_sha);
            snprintf(job, 24, "%s", best->job);
        }
    }
    plat_unlock(&g_mu);
    return r;
}

/* ---------------------------------------------------------- datasets */

static void dataset_object(const drec *d, const retention *r, nmzp_mw *w) {
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", d->name);
    nmzp_mw_kstr(w, "project", d->project);
    nmzp_mw_kstr(w, "owner", d->owner);
    nmzp_mw_kstr(w, "format", d->format);
    nmzp_mw_kint(w, "size", d->size);
    nmzp_mw_kstr(w, "sha256", d->sha256);
    nmzp_mw_kint(w, "created", d->created);
    nmzp_mw_kstr(w, "source", d->source);
    if (!strcmp(d->source, "path")) nmzp_mw_kstr(w, "path", d->rel);
    if (d->labels[0]) nmzp_mw_kstr(w, "labels", d->labels);
    else nmzp_mw_knil(w, "labels");
    if (r && (r->conds & RET_TTL)) nmzp_mw_kint(w, "expires", d->last_used + (long long)r->ttl_hours * 3600);
    else nmzp_mw_knil(w, "expires");
    if (r && (r->conds & RET_AFTER_TRAINING)) nmzp_mw_kbool(w, "deleted_after_training", 1);
    nmzp_mw_end_map(w);
}

static void write_set_meta(const drec *d) {
    nmzp_buf b;
    nmzp_jw w;
    char dir[CFG_PATH], path[CFG_PATH];
    if (set_dir(d->project, dir, sizeof dir) || meta_path(dir, d->name, path, sizeof path)) return;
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
    nmzp_jw_kint(&w, "last_used", d->last_used);
    if (d->trained) nmzp_jw_kint(&w, "trained", d->trained);
    if (!strcmp(d->source, "path")) {
        nmzp_jw_kstr(&w, "path", d->rel);
        nmzp_jw_kstr(&w, "file", d->file);
    }
    nmzp_jw_end_obj(&w);
    if (!b.oom) plat_write_file(path, b.data, b.len);
    nmzp_buf_free(&b);
}

static void remove_set_files(const drec *d) { /* lock held */
    char dir[CFG_PATH], p[CFG_PATH];
    const drec *o;
    if (!strcmp(d->source, "upload")) plat_remove(d->file);
    if (!set_dir(d->project, dir, sizeof dir) && !meta_path(dir, d->name, p, sizeof p)) plat_remove(p);
    for (o = g_sets; o; o = o->next) /* the parsed copy is shared by every dataset of this content */
        if (o != d && !strcmp(o->sha256, d->sha256)) return;
    dcache_forget(d->sha256);
}

static int check_format(const char *format, const char *labels, api_error *e) {
    if (strcmp(format, "csv") && strcmp(format, "nmzd") && strcmp(format, "text") && strcmp(format, "idx-images") &&
        strcmp(format, "idx-labels"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "format must be csv, nmzd, text, idx-images or idx-labels, got '%s'", format);
    if (labels && *labels && !nmzp_name_valid(labels))
        return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name (labels)", labels);
    if (labels && *labels && store_name_check("dataset", labels, e)) return -1; /* (2.3.0: any length its files take) */
    return 0;
}

/* insert or replace d (lock held); 0 = ok */
static int put_set(drec *d, const user *u, int overwrite, int *created, api_error *e) {
    drec **pp;
    for (pp = &g_sets; *pp && (strcmp((*pp)->name, d->name) || strcmp((*pp)->project, d->project)); pp = &(*pp)->next) {
    }
    if (*pp && !overwrite)
        return api_fail(e, NMZP_E_CONFLICT, "a dataset named '%s' exists in project %s (\"overwrite\": true replaces it)", d->name,
                        d->project);
    if (*pp && !may_change(u, d->project, (*pp)->owner))
        return api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", d->name, (*pp)->owner);
    if (*pp) {
        drec *old = *pp;
        snprintf(d->owner, sizeof d->owner, "%s", old->owner);
        d->in_use = old->in_use;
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

/* the file at `from` (an upload in the partial folder, counted there until now) becomes the dataset */
int store_put_dataset(const char *project, const char *name, const user *u, const char *format, const char *labels,
                      const char *from, int overwrite, int *created, nmzp_mw *w, api_error *e) {
    char final[CFG_PATH], file[NAME_X], dir[CFG_PATH];
    long long n = plat_file_size(from);
    drec *d, *old;
    int r;
    quota q;
    retention rt;
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", name);
    if (store_name_check("dataset", name, e)) return -1; /* (2.3.0) any length its files take: it was 64 */
    if (check_format(format, labels, e)) return -1;
    if (n <= 0) return api_fail(e, NMZP_E_BAD_REQUEST, "the dataset is empty");
    if (set_dir(project, dir, sizeof dir) || plat_mkdirs(dir)) return api_fail(e, NMZP_E_INTERNAL, "cannot create the project's directory");
    if (!(d = calloc(1, sizeof *d))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    snprintf(d->project, sizeof d->project, "%s", project);
    snprintf(d->name, sizeof d->name, "%s", name); /* (checked: it fits) */
    snprintf(d->owner, sizeof d->owner, "%s", u->name);
    snprintf(d->format, sizeof d->format, "%s", format);
    snprintf(d->labels, sizeof d->labels, "%s", labels ? labels : "");
    snprintf(d->source, sizeof d->source, "upload");
    if (file_sha256(from, d->sha256)) {
        free(d);
        return api_fail(e, NMZP_E_INTERNAL, "cannot read the uploaded dataset");
    }
    d->size = n;
    d->created = d->last_used = nmzp_now();
    snprintf(file, sizeof file, "%s.data", name);
    if (plat_join(final, sizeof final, dir, file)) {
        free(d);
        return api_fail(e, NMZP_E_INTERNAL, "the dataset path is too long");
    }
    snprintf(d->file, sizeof d->file, "%s", final);
    quota_of(project, u->name, &q);
    settings_retention(project, SET_DATASET_RETENTION, &rt);
    plat_lock(&g_mu);
    old = find_set(project, name);
    r = quota_fits(&q, project, u->name, n, n + (old && !strcmp(old->owner, u->name) ? old->size : 0), e, "this dataset");
    if (!r && old && !overwrite)
        r = api_fail(e, NMZP_E_CONFLICT, "a dataset named '%s' exists in project %s (\"overwrite\": true replaces it)", name, project);
    if (!r && old && !may_change(u, project, old->owner)) r = api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", name, old->owner);
    if (!r && plat_rename_replace(from, final)) r = api_fail(e, NMZP_E_INTERNAL, "cannot store the dataset");
    if (r) {
        plat_unlock(&g_mu);
        free(d);
        return -1;
    }
    r = put_set(d, u, 1, created, e);
    if (!r && w) dataset_object(d, &rt, w);
    plat_unlock(&g_mu);
    return r;
}

/* rel under one of the roots, as an absolute path that stays inside it */
static int resolve_rooted(const char *rel, char *out, size_t n, api_error *e) {
    const char *p = CFG_TEXT(g_srv.cfg.dataset_roots);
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

int store_register_dataset(const char *project, const char *name, const user *u, const char *rel_path, const char *format,
                           const char *labels, int overwrite, int *created, nmzp_mw *w, api_error *e) {
    drec *d;
    int r;
    char dir[CFG_PATH];
    retention rt;
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", name);
    if (store_name_check("dataset", name, e)) return -1; /* (2.3.0) any length its files take: it was 64 */
    if (check_format(format, labels, e)) return -1;
    if (set_dir(project, dir, sizeof dir) || plat_mkdirs(dir)) return api_fail(e, NMZP_E_INTERNAL, "cannot create the project's directory");
    if (strlen(rel_path) >= sizeof d->rel) /* (refused, never cut: a path of the system's length at most) */
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the dataset path is longer than %d bytes, the system's limit",
                        (int)sizeof d->rel - 1);
    if (!(d = calloc(1, sizeof *d))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    if (resolve_rooted(rel_path, d->file, sizeof d->file, e)) {
        free(d);
        return -1;
    }
    snprintf(d->project, sizeof d->project, "%s", project);
    snprintf(d->name, sizeof d->name, "%s", name); /* (checked: it fits) */
    snprintf(d->owner, sizeof d->owner, "%s", u->name);
    snprintf(d->format, sizeof d->format, "%s", format);
    snprintf(d->labels, sizeof d->labels, "%s", labels ? labels : "");
    snprintf(d->source, sizeof d->source, "path");
    snprintf(d->rel, sizeof d->rel, "%s", rel_path);
    d->size = plat_file_size(d->file);
    d->created = d->last_used = nmzp_now();
    /* the hash of a registered file, read once as a stream (2.3.0: it was read whole into memory, and a file of
     * 4 GiB or more had none) */
    if (file_sha256(d->file, d->sha256)) d->sha256[0] = '\0';
    settings_retention(project, SET_DATASET_RETENTION, &rt);
    plat_lock(&g_mu);
    r = put_set(d, u, overwrite, created, e);
    if (r) free(d);
    else if (w) dataset_object(d, &rt, w);
    plat_unlock(&g_mu);
    return r;
}

int store_dataset_json(const char *project, const char *name, nmzp_mw *w, api_error *e) {
    drec *d;
    retention rt;
    settings_retention(project, SET_DATASET_RETENTION, &rt);
    plat_lock(&g_mu);
    d = find_set(project, name);
    if (d) dataset_object(d, &rt, w);
    plat_unlock(&g_mu);
    return d ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s' in project %s", name, project);
}

void store_datasets_json(const char *project, const char *sha, const char *cursor, int64_t limit, nmzp_mw *w) {
    drec *d;
    const char **names = NULL;
    size_t n = 0, i, shown = 0;
    retention rt;
    settings_retention(project, SET_DATASET_RETENTION, &rt);
    plat_lock(&g_mu);
    for (d = g_sets; d; d = d->next) n += !strcmp(d->project, project);
    names = calloc(n ? n : 1, sizeof *names);
    n = 0;
    for (d = g_sets; names && d; d = d->next) /* sha = the datasets holding that file only */
        if (!strcmp(d->project, project) && (!sha || !strcmp(d->sha256, sha))) names[n++] = d->name;
    if (names) qsort(names, n, sizeof *names, cmp_str);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (i = 0; names && i < n; i++) {
        if (cursor && strcmp(names[i], cursor) <= 0) continue;
        if ((int64_t)shown == limit) break;
        dataset_object(find_set(project, names[i]), &rt, w);
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", names && i < n && (int64_t)shown == limit ? names[i - 1] : NULL);
    nmzp_mw_kint(w, "total", (long long)n);
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    free(names);
}

int store_delete_dataset(const char *project, const char *name, const user *u, api_error *e) {
    drec **pp, *d;
    int r = 0;
    plat_lock(&g_mu);
    for (pp = &g_sets; *pp && (strcmp((*pp)->name, name) || strcmp((*pp)->project, project)); pp = &(*pp)->next) {
    }
    d = *pp;
    if (!d) r = api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s' in project %s", name, project);
    else if (!may_change(u, project, d->owner)) r = api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", name, d->owner);
    else if (d->in_use) r = api_fail(e, NMZP_E_CONFLICT, "the dataset '%s' is used by %d queued or running job(s)", name, d->in_use);
    else {
        remove_set_files(d);
        *pp = d->next;
        free(d);
    }
    plat_unlock(&g_mu);
    return r;
}

int store_dataset_files(const char *project, const char *name, char *path, size_t n, char *format, size_t fn,
                        char *labels_path, size_t ln, api_error *e) {
    drec *d, *l = NULL;
    int r = 0;
    if (labels_path && ln) labels_path[0] = '\0';
    plat_lock(&g_mu);
    d = find_set(project, name);
    if (!d) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s' in project %s", name, project);
    } else {
        d->last_used = nmzp_now();
        snprintf(path, n, "%s", d->file);
        snprintf(format, fn, "%s", d->format);
        if (!strcmp(d->format, "idx-images")) {
            if (d->labels[0]) {
                l = find_set(project, d->labels);
            } else { /* the conventional name: ...images... -> ...labels... */
                char guess[NAME_X];
                const char *at = strstr(d->name, "images");
                if (at && strlen(d->name) < sizeof guess) {
                    snprintf(guess, sizeof guess, "%.*slabels%s", (int)(at - d->name), d->name, at + 6);
                    l = find_set(project, guess);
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

void store_dataset_use(const char *project, const char *name, int delta, int trained) {
    drec *d;
    plat_lock(&g_mu);
    d = find_set(project, name);
    if (d) {
        d->in_use += delta;
        if (d->in_use < 0) d->in_use = 0;
        if (trained) {
            d->trained = nmzp_now();
            write_set_meta(d);
        }
    }
    plat_unlock(&g_mu);
}

/* ------------------------------------------------------------ projects */

int store_project_purge(const char *project, api_error *e) {
    mrec **pm;
    drec **pd;
    int busy = 0;
    plat_lock(&g_mu);
    for (pm = &g_models; *pm; pm = &(*pm)->next) busy |= !strcmp((*pm)->project, project) && (*pm)->busy[0];
    if (busy) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_CONFLICT, "a model of project '%s' is being trained", project);
    }
    for (pm = &g_models; *pm;) {
        mrec *m = *pm;
        if (strcmp(m->project, project)) {
            pm = &m->next;
            continue;
        }
        remove_model_files(m);
        *pm = m->next;
        free_model(m);
    }
    for (pd = &g_sets; *pd;) {
        drec *d = *pd;
        if (strcmp(d->project, project)) {
            pd = &d->next;
            continue;
        }
        remove_set_files(d);
        *pd = d->next;
        free(d);
    }
    plat_unlock(&g_mu);
    return 0;
}

/* ------------------------------------------------------------- retention */

typedef struct pret {
    char project[NAME_N];
    retention model, client, set;
} pret;

/* the retention policies of every project with something in it, read before the lock */
static pret *policies(int *n) {
    mrec *m;
    drec *d;
    pret *p = NULL;
    int i, cap = 0, k;
    char (*names)[NAME_N] = NULL;
    *n = 0;
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) cap++;
    for (d = g_sets; d; d = d->next) cap++;
    names = calloc((size_t)(cap ? cap : 1), sizeof *names);
    for (m = g_models; names && m; m = m->next) {
        for (k = 0; k < *n && strcmp(names[k], m->project); k++) {
        }
        if (k == *n) snprintf(names[(*n)++], NAME_N, "%s", m->project);
    }
    for (d = g_sets; names && d; d = d->next) {
        for (k = 0; k < *n && strcmp(names[k], d->project); k++) {
        }
        if (k == *n) snprintf(names[(*n)++], NAME_N, "%s", d->project);
    }
    plat_unlock(&g_mu);
    if (names) p = calloc((size_t)(*n ? *n : 1), sizeof *p);
    for (i = 0; p && i < *n; i++) {
        snprintf(p[i].project, sizeof p[i].project, "%s", names[i]);
        settings_retention(names[i], SET_MODEL_RETENTION, &p[i].model);
        settings_retention(names[i], SET_CLIENT_RETENTION, &p[i].client);
        settings_retention(names[i], SET_DATASET_RETENTION, &p[i].set);
    }
    free(names);
    if (!p) *n = 0;
    return p;
}

static const pret *policy_of(const pret *p, int n, const char *project) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(p[i].project, project)) return &p[i];
    return NULL;
}

void store_sweep(long long now) {
    int np;
    pret *pol = policies(&np);
    mrec **pp;
    drec **pd;
    plat_lock(&g_mu);
    for (pp = &g_models; *pp;) {
        mrec *m = *pp;
        const pret *p = policy_of(pol, np, m->project);
        const retention *r = p ? (strcmp(m->storage, "client") ? &p->model : &p->client) : NULL;
        const char *why = NULL;
        if (r && !m->busy[0]) {
            if ((r->conds & RET_TTL) && now > m->last_used + (long long)r->ttl_hours * 3600) why = "unused for its ttl";
            else if ((r->conds & RET_DOWNLOADED) && m->downloaded) why = "downloaded";
        }
        if (why) {
            remove_model_files(m);
            log_line(LOG_INFO, "store", "project=%s model=%s storage=%s message=%s", m->project, m->name, m->storage,
                     log_quote(why[0] == 'd' ? "retention: deleted after its download" : "retention: deleted, unused for its ttl"));
            *pp = m->next;
            free_model(m);
            continue;
        }
        pp = &m->next;
    }
    for (pd = &g_sets; *pd;) {
        drec *d = *pd;
        const pret *p = policy_of(pol, np, d->project);
        const char *why = NULL;
        if (p && !d->in_use) {
            if ((p->set.conds & RET_TTL) && now > d->last_used + (long long)p->set.ttl_hours * 3600) why = "unused for its ttl";
            else if ((p->set.conds & RET_AFTER_TRAINING) && d->trained) why = "trained on";
        }
        if (why) {
            remove_set_files(d);
            log_line(LOG_INFO, "store", "project=%s dataset=%s message=%s", d->project, d->name,
                     log_quote(why[0] == 't' && why[1] == 'r' ? "retention: deleted after training" : "retention: deleted, unused for its ttl"));
            *pd = d->next;
            free(d);
            continue;
        }
        pd = &d->next;
    }
    plat_unlock(&g_mu);
    free(pol);
}

int store_dataset_sha(const char *project, const char *name, char out[65]) {
    drec *d;
    plat_lock(&g_mu);
    d = find_set(project, name);
    if (d) snprintf(out, 65, "%s", d->sha256);
    plat_unlock(&g_mu);
    return d ? 0 : -1;
}

int store_model_version(const char *project, const char *name, int64_t *version) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m) *version = m->version;
    plat_unlock(&g_mu);
    return m ? 0 : -1;
}

int store_model_file_stamp(const char *project, const char *name, char *path, size_t n, unsigned long long *stamp,
                           api_error *e) {
    mrec *m;
    int r = 0;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (!m) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no model named '%s' in project %s", name, project);
    } else {
        model_path(m, path, n);
        if (!m->stamp) m->stamp = ++g_stamp;
        *stamp = m->stamp;
        m->last_used = nmzp_now();
    }
    plat_unlock(&g_mu);
    return r;
}

int store_model_stamp(const char *project, const char *name, unsigned long long *stamp) {
    mrec *m;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m) {
        if (!m->stamp) m->stamp = ++g_stamp;
        *stamp = m->stamp;
    }
    plat_unlock(&g_mu);
    return m ? 0 : -1;
}

/* ---------------------------------------------- resumable uploads */


static int partial_dir(char *out, size_t n) { return plat_join(out, n, g_srv.cfg.datasets_dir, ".partial"); }

/* (2.3.0) a partial file's name in dir: PROJECT+USER+NAME+TAIL (TAIL "+SHA+SIZE.part", ".stage", ...) as before 2.3.0
 * when the file system takes one that long there; else PROJECT+USER+#H+TAIL, H the SHA-256 of NAME (names of any
 * length), or #H+TAIL, H of PROJECT+USER+NAME, when even that is too long (counted then for no one's use) */
static void partial_name(const char *dir, const char *project, const char *who, const char *name, const char *tail,
                         char *out, size_t n) {
    int max = plat_name_max(dir);
    char h[65], *all;
    size_t an = strlen(project) + strlen(who) + strlen(name) + 3;
    snprintf(out, n, "%s+%s+%s%s", project, who, name, tail);
    if (strlen(out) <= (size_t)max) return;
    nmzp_sha256_hex(name, strlen(name), h);
    snprintf(out, n, "%s+%s+#%s%s", project, who, h, tail);
    if (strlen(out) <= (size_t)max || !(all = malloc(an))) return;
    snprintf(all, an, "%s+%s+%s", project, who, name);
    nmzp_sha256_hex(all, strlen(all), h);
    free(all);
    snprintf(out, n, "#%s%s", h, tail);
}

int partial_path(const char *project, const char *who, const char *name, const char *sha, long long size, int model,
                 char *out, size_t n) {
    char dir[CFG_PATH], file[NAME_N * 3 + 128], tail[100];
    size_t k;
    if (!name_valid(project) || !name_valid(name) || !sha || strlen(sha) != 64 || size < 0) return -1;
    for (k = 0; k < 64; k++)
        if (!((sha[k] >= '0' && sha[k] <= '9') || (sha[k] >= 'a' && sha[k] <= 'f'))) return -1;
    if (!who || !name_valid(who)) who = "-";
    if (partial_dir(dir, sizeof dir)) return -1;
    /* '+' is in no name: project+user+name+sha+size; a dataset's upload (.part) or a model's file (.import) */
    snprintf(tail, sizeof tail, "+%s+%lld.%s", sha, size, model ? "import" : "part");
    partial_name(dir, project, who, name, tail, file, sizeof file);
    return plat_join(out, n, dir, file);
}

long long partial_held(const char *project, const char *who, const char *name, const char *sha, long long size, int model) {
    char p[CFG_PATH];
    long long n;
    if (partial_path(project, who, name, sha, size, model, p, sizeof p)) return 0;
    n = plat_file_size(p);
    return n > 0 && n <= size ? n : 0;
}

void partial_remove(const char *project, const char *who, const char *name, const char *sha, long long size, int model) {
    char p[CFG_PATH];
    if (!partial_path(project, who, name, sha, size, model, p, sizeof p)) plat_remove(p);
}

/* an upload that cannot be resumed, while it is received: PROJECT+USER+N.upload in the partial folder (counted
 * as the user's); 0 = the path in out */
int upload_temp_path(const char *project, const char *who, char *out, size_t n) {
    char dir[CFG_PATH], file[NAME_N * 3 + 128], hex[17];
    unsigned char r[8];
    if (!name_valid(project) || partial_dir(dir, sizeof dir) || plat_mkdirs(dir)) return -1;
    if (!who || !name_valid(who)) who = "-";
    nmzp_random(r, sizeof r);
    nmzp_hex(r, sizeof r, hex);
    partial_name(dir, project, who, hex, ".upload", file, sizeof file); /* (2.3.0: names of any length) */
    return plat_join(out, n, dir, file);
}

/* who writes an interrupted upload's file now: a resumed upload takes it
 * over from a connection that is not yet known to be gone */
typedef struct pclaim {
    char path[CFG_PATH];
    const void *owner;
    struct pclaim *next;
} pclaim;
static pclaim *g_claims;
static plat_mutex g_pmu = PLAT_MUTEX_INIT;

FILE *partial_open(const char *project, const char *who, const char *name, const char *sha, long long size, int model,
                   long long offset, const void *owner, char *path, size_t pn) {
    char dir[CFG_PATH];
    FILE *f;
    pclaim *c;
    if (partial_path(project, who, name, sha, size, model, path, pn) || partial_dir(dir, sizeof dir) || plat_mkdirs(dir))
        return NULL;
    plat_lock(&g_pmu);
    for (c = g_claims; c && strcmp(c->path, path); c = c->next) {
    }
    if (!c && (c = calloc(1, sizeof *c)) != NULL) {
        snprintf(c->path, sizeof c->path, "%s", path);
        c->next = g_claims;
        g_claims = c;
    }
    if (c) c->owner = owner; /* the new upload writes it from now on */
    f = offset > 0 ? plat_fopen_shared(path, "r+b") : plat_fopen_shared(path, "wb");
    if (f && offset > 0 && (plat_file_size(path) < offset || plat_ftruncate(f, offset) || fseek(f, 0, SEEK_END))) {
        fclose(f);
        f = NULL;
    }
    plat_unlock(&g_pmu);
    return f;
}

int partial_write(const char *path, const void *owner, FILE *f, const void *p, size_t n) {
    pclaim *c;
    int r = -1;
    plat_lock(&g_pmu);
    for (c = g_claims; c && strcmp(c->path, path); c = c->next) {
    }
    if (c && c->owner == owner) /* else another connection resumed it */
        r = fwrite(p, 1, n, f) == n && fflush(f) == 0 ? 0 : -2;
    plat_unlock(&g_pmu);
    return r;
}

void partial_release(const char *path, const void *owner) {
    pclaim **pp;
    plat_lock(&g_pmu);
    for (pp = &g_claims; *pp; pp = &(*pp)->next)
        if (!strcmp((*pp)->path, path)) {
            pclaim *c = *pp;
            if (c->owner == owner) {
                *pp = c->next;
                free(c);
            }
            break;
        }
    plat_unlock(&g_pmu);
}

int file_sha256(const char *path, char hex[65]) {
    char buf[1 << 16];
    unsigned char d[32];
    nmzp_sha256 sh;
    FILE *f;
    size_t got;
    int bad;
    if (!(f = plat_fopen_shared(path, "rb"))) return -1;
    nmzp_sha256_init(&sh);
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) nmzp_sha256_update(&sh, buf, got);
    bad = ferror(f);
    fclose(f);
    nmzp_sha256_final(&sh, d);
    nmzp_hex(d, 32, hex);
    return bad ? -1 : 0;
}

/* ------------------------------------------------ an import's files */

/* the folder an import's files are placed in while the library reads them: beside the partial files, one per
 * project, user and model */
int import_stage_dir(const char *project, const char *who, const char *name, char *out, size_t n) {
    char dir[CFG_PATH], sub[NAME_N * 3 + 128];
    if (!name_valid(project) || !name_valid(name) || partial_dir(dir, sizeof dir)) return -1;
    if (!who || !name_valid(who)) who = "-";
    partial_name(dir, project, who, name, ".stage", sub, sizeof sub); /* (2.3.0: names of any length) */
    return plat_join(out, n, dir, sub);
}

static void partial_old(const char *file, void *ud) {
    char dir[CFG_PATH], p[CFG_PATH];
    long long now = *(long long *)ud, t;
    if (partial_dir(dir, sizeof dir) || plat_join(p, sizeof p, dir, file)) return;
    t = plat_file_mtime(p);
    /* an interrupted upload's bytes wait [storage] partial_upload_hours for the client to come back (it was 24, fixed) */
    if (t >= 0 && now - t > g_srv.cfg.partial_upload_hours * 3600LL) {
        char m[96];
        snprintf(m, sizeof m, "an interrupted upload's bytes, not resumed within %d hours: deleted",
                 g_srv.cfg.partial_upload_hours);
        plat_remove(p);
        log_line(LOG_INFO, "store", "file=%s message=%s", log_quote(file), log_quote(m));
    }
}

void partial_sweep(long long now) {
    char dir[CFG_PATH];
    if (partial_dir(dir, sizeof dir) || !plat_is_dir(dir)) return;
    plat_list_dir(dir, ".part", partial_old, &now);
    plat_list_dir(dir, ".import", partial_old, &now);
    plat_list_dir(dir, ".upload", partial_old, &now);
}

/* ------------------------------------------------------------- images */

/* DATASETS[/.projects/P]/.images/HEX.png (no dataset's file: theirs end in .data) */
static int image_dir(const char *project, char *out, size_t n) {
    char dir[CFG_PATH];
    return set_dir(project, dir, sizeof dir) || plat_join(out, n, dir, ".images");
}

int store_image_path(const char *project, const char *hex, char *out, size_t n) {
    char dir[CFG_PATH], file[80];
    size_t i;
    for (i = 0; i < 64; i++)
        if (!hex[i] || !strchr("0123456789abcdef", hex[i])) return -1;
    if (hex[64]) return -1;
    snprintf(file, sizeof file, "%s.png", hex);
    return image_dir(project, dir, sizeof dir) || plat_join(out, n, dir, file);
}

int store_put_image(const char *project, const char *hex, const void *p, size_t n) {
    char dir[CFG_PATH], path[CFG_PATH], tmp[CFG_PATH + 8];
    if (store_image_path(project, hex, path, sizeof path) || image_dir(project, dir, sizeof dir) || plat_mkdirs(dir))
        return -1;
    if (plat_exists(path)) return 0; /* the same bytes */
    snprintf(tmp, sizeof tmp, "%s.part", path);
    if (plat_write_file(tmp, p, n) || plat_rename_replace(tmp, path)) {
        plat_remove(tmp);
        return -1;
    }
    return 0;
}
