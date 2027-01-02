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
#include <stdarg.h>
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
    int wonly; /* (round 5e: weights-only-versions) its file holds its weights only, no optimizer state (0: not known) */
    int strip_failed; /* (round 5e) its strip failed: not tried again before a restart */
    int no_kind; /* (round 6a: model-summary) its description is an older store's, without "kind": described again */
    struct mrec *next;
} mrec;

typedef struct drec {
    char project[NAME_N], name[NAME_N], owner[NAME_N], format[16], labels[NAME_N], sha256[65], source[8];
    char rel[CFG_PATH], file[CFG_PATH]; /* registered: the path as given and as resolved */
    long long size, created, last_used, trained;
    int in_use; /* queued or running jobs that read it */
    /* (round 5e) the models it trained or validated (their names without @, comma-separated; NULL: none known), kept
     * in its metadata from 2.3.0 on: `datasets delete -m MODEL` */
    char *models;
    /* (round 5e) a part cut for a plan's stage (g_cuts, not a dataset of the store): the job it is for, and the
     * dataset it is cut from */
    char cut_job[24], cut_of[NAME_N];
    long long cut_off, cut_len, cut_head; /* its bytes in that dataset's file: its header's, then from cut_off */
    char cut_src_sha[65];                 /* that dataset's content when the plan was made */
    int on_disk;                          /* 0 not cut now, 1 cut (its file is there), 2 being cut */
    int cut_users;                        /* (a dataset) the parts registered on it: no upload replaces it */
    int cut_gone;                         /* its job is released: it goes once its cutter is done with it */
    struct drec *next;
} drec;

static void free_set(drec *d) {
    if (d) free(d->models);
    free(d);
}

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static mrec *g_models;
static drec *g_sets;
static drec *g_cuts; /* (round 5e) the parts cut for plans' stages now (each its job's: store_part_scope) */
static NMZS_TLS char t_scope[24]; /* (round 5e) the job this thread reads data for: its parts are found by name */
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

/* a dataset of the store (not a part cut for a stage) */
static drec *find_stored(const char *project, const char *name) {
    drec *d;
    for (d = g_sets; d; d = d->next)
        if (!strcmp(d->name, name) && !strcmp(d->project, project)) return d;
    return NULL;
}

/* the dataset a job reads by that name: (round 5e) the part cut for this thread's job first, then the store's */
static drec *find_set(const char *project, const char *name) {
    drec *d;
    if (t_scope[0])
        for (d = g_cuts; d; d = d->next)
            if (!strcmp(d->name, name) && !strcmp(d->project, project) && !strcmp(d->cut_job, t_scope) && !d->cut_gone)
                return d;
    return find_stored(project, name);
}

/* (round 5e) NAME.pNN (two digits or more): the name of a part of dataset NAME, the old way's (stored) or a stage's;
 * base gets NAME. 1 = it is one */
static int part_name(const char *name, char *base, size_t bn) {
    const char *p = strrchr(name, '.');
    const char *q;
    if (!p || p == name || p[1] != 'p' || !p[2] || !p[3]) return 0;
    for (q = p + 2; *q; q++)
        if (*q < '0' || *q > '9') return 0;
    if ((size_t)(p - name) >= bn) return 0;
    memcpy(base, name, (size_t)(p - name));
    base[p - name] = '\0';
    return 1;
}

/* (round 5e) a model's name in a comma-separated list */
static int in_list(const char *list, const char *name) {
    size_t n = strlen(name);
    const char *p = list;
    while (p && *p) {
        const char *c = strchr(p, ',');
        size_t l = c ? (size_t)(c - p) : strlen(p);
        if (l == n && !memcmp(p, name, n)) return 1;
        p = c ? c + 1 : NULL;
    }
    return 0;
}

/* (round 5e) name added to the list (0), or it is there (0), or out of memory (-1) */
static int list_add(char **list, const char *name) {
    size_t a, b;
    char *n;
    if (in_list(*list, name)) return 0;
    a = *list ? strlen(*list) : 0;
    b = strlen(name);
    if (!(n = realloc(*list, a + b + 2))) return -1;
    if (a) n[a++] = ',';
    memcpy(n + a, name, b + 1);
    *list = n;
    return 0;
}

/* (round 5e) name taken out of the list (1 = it was in it); an empty list is NULL */
static int list_drop(char **list, const char *name) {
    size_t n = strlen(name);
    char *p = *list;
    while (p && *p) {
        char *c = strchr(p, ',');
        size_t l = c ? (size_t)(c - p) : strlen(p);
        if (l == n && !memcmp(p, name, n)) {
            if (c) memmove(p, c + 1, strlen(c + 1) + 1);
            else if (p > *list) p[-1] = '\0';
            else p[0] = '\0';
            if (!(*list)[0]) {
                free(*list);
                *list = NULL;
            }
            return 1;
        }
        p = c ? c + 1 : NULL;
    }
    return 0;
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
    return u->models + u->client_models + u->datasets + u->jobs + u->uploads + u->imports + u->collections;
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
    colls_use(project, owner, &u->collections, w, w ? item : NULL); /* (round 6d) */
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

/* (round 6a: project-info) its use by kind, and when it was last used: the latest time a model or dataset of it was
 * made, changed or read, or a job of it was submitted, started or finished (0: never) */
long long store_project_info(const char *project, store_use *u) {
    mrec *m;
    drec *d;
    long long last = 0;
    store_use_of(project, NULL, u, NULL);
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) {
        if (strcmp(m->project, project)) continue;
        if (m->created > last) last = m->created;
        if (m->updated > last) last = m->updated;
        if (m->last_used > last) last = m->last_used;
    }
    for (d = g_sets; d; d = d->next) {
        if (strcmp(d->project, project)) continue;
        if (d->created > last) last = d->created;
        if (d->last_used > last) last = d->last_used;
        if (d->trained > last) last = d->trained;
    }
    plat_unlock(&g_mu);
    {
        long long j = jobs_project_last(project);
        if (j > last) last = j;
    }
    return last;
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
    return n + colls_count(project); /* (round 6d) its collections too */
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
    if (m->wonly) nmzp_jw_kbool(&w, "weights_only", 1); /* (round 5e) */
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

/* ------------------------------------------------- what a deletion frees (round 5e)
 * A file removed frees its bytes only when it has no other name on the disk (a hard link) and the removal
 * happened: a removal that fails (Windows: another program has the file open without sharing its deletion) is
 * kept in g_left and tried again at every sweep, and said in "kept"; it was ignored, and the file stayed for good */

typedef struct gone_file {
    char *path;
    long long bytes;
    struct gone_file *next;
} gone_file;
static gone_file *g_left; /* (g_mu) */

static int still_there(const char *path) {
    plat_fid id;
    return !plat_file_id(path, &id);
}

/* path removed (0), or kept to try again (-1); lock held */
static int rm_path(const char *path) {
    plat_fid id;
    gone_file *l;
    if (plat_file_id(path, &id)) return 0; /* absent */
    if (!plat_remove(path) || !still_there(path)) return 0;
    for (l = g_left; l; l = l->next)
        if (!strcmp(l->path, path)) return -1;
    if ((l = calloc(1, sizeof *l)) != NULL && (l->path = malloc(strlen(path) + 1)) != NULL) {
        strcpy(l->path, path);
        l->bytes = id.size;
        l->next = g_left;
        g_left = l;
        log_line(LOG_WARN, "store", "file=%s message=%s", log_quote(path),
                 log_quote("could not be removed (another program has it open?): tried again at every sweep"));
    } else {
        free(l);
    }
    return -1;
}

void store_tally_kept(store_tally *t, long long bytes, const char *why, const char *fmt, ...) {
    va_list ap;
    char what[512];
    store_kept *k;
    if (!t) return;
    va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    va_end(ap);
    for (k = t->k; k && k < t->k + t->n; k++)
        if (!strcmp(k->what, what) && !strcmp(k->why, why)) return; /* (said once) */
    if (t->n == t->cap) {
        int cap = t->cap ? t->cap * 2 : 8;
        store_kept *nk = realloc(t->k, (size_t)cap * sizeof *nk);
        if (!nk) return;
        t->k = nk;
        t->cap = cap;
    }
    k = &t->k[t->n];
    k->what = malloc(strlen(what) + 1);
    k->why = malloc(strlen(why) + 1);
    if (!k->what || !k->why) {
        free(k->what);
        free(k->why);
        return;
    }
    strcpy(k->what, what);
    strcpy(k->why, why);
    k->bytes = bytes;
    t->n++;
}

void store_tally_json(const store_tally *t, nmzp_mw *w) {
    int i;
    nmzp_mw_kint(w, "listed", t->listed);
    nmzp_mw_kint(w, "freed", t->freed);
    nmzp_mw_key(w, "kept");
    nmzp_mw_arr(w);
    for (i = 0; i < t->n; i++) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "what", t->k[i].what);
        nmzp_mw_kint(w, "bytes", t->k[i].bytes);
        nmzp_mw_kstr(w, "why", t->k[i].why);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
}

void store_tally_free(store_tally *t) {
    int i;
    for (i = 0; t && i < t->n; i++) {
        free(t->k[i].what);
        free(t->k[i].why);
    }
    if (t) free(t->k);
    if (t) memset(t, 0, sizeof *t);
}

#define WHY_LINK "the file has another name on the server's disk (a hard link): its bytes stay until that one goes"
#define WHY_OPEN "it could not be removed (another program has the file open?): the server tries again at every sweep"

/* one file of a deletion: counted (listed: in what the list says the thing takes), removed unless dry, and what it
 * frees added; lock held */
static void tally_file(store_tally *t, const char *path, int listed, int dry, const char *what) {
    plat_fid id;
    if (plat_file_id(path, &id)) return; /* absent */
    if (t && listed) t->listed += id.size;
    if (dry) {
        if (t && id.links > 1) store_tally_kept(t, id.size, WHY_LINK, "%s", what);
        else if (t) t->freed += id.size;
        return;
    }
    if (rm_path(path)) {
        if (t) store_tally_kept(t, id.size, WHY_OPEN, "%s", what);
    } else if (t && id.links > 1) {
        store_tally_kept(t, id.size, WHY_LINK, "%s", what);
    } else if (t) {
        t->freed += id.size;
    }
}

/* the sweep: removals that failed, tried again (a few calls, no reading) */
static void retry_removals(void) {
    gone_file **pp = &g_left;
    while (*pp) {
        gone_file *l = *pp;
        if (!plat_remove(l->path) || !still_there(l->path)) {
            log_line(LOG_INFO, "store", "file=%s message=%s", log_quote(l->path), log_quote("removed at last"));
            *pp = l->next;
            free(l->path);
            free(l);
        } else {
            pp = &l->next;
        }
    }
}

/* (round 5e) the bytes of removals that failed, still on the disk */
long long store_left_bytes(void) {
    long long n = 0;
    gone_file *l;
    plat_lock(&g_mu);
    for (l = g_left; l; l = l->next) n += l->bytes;
    plat_unlock(&g_mu);
    return n;
}

static void remove_model_files_t(const mrec *m, store_tally *t, int dry) {
    char dir[CFG_PATH], p[CFG_PATH];
    if (!dry) mcache_forget(m->project, m->name); /* a loaded copy is never served again */
    if (!model_path(m, p, sizeof p)) tally_file(t, p, 1, dry, m->name);
    if (!model_dir(m, dir, sizeof dir) && !meta_path(dir, m->name, p, sizeof p)) tally_file(t, p, 0, dry, m->name);
}

static void remove_model_files(const mrec *m) { remove_model_files_t(m, NULL, 0); }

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
    {
        int wo = 0;
        if (nmzp_json_get_bool(j, "weights_only", &wo)) m->wonly = wo != 0;
    }
    if (nmzp_json_get_str(j, "upload_sha256") && strlen(nmzp_json_get_str(j, "upload_sha256")) == 64)
        snprintf(m->upload_sha, sizeof m->upload_sha, "%s", nmzp_json_get_str(j, "upload_sha256"));
    m->last_used = nmzp_json_get_num(j, "last_used", &d) ? (long long)d : m->updated;
    m->desc = unhex(nmzp_json_get_str(j, "desc_mp"), &m->desc_n);
    m->desc_short = unhex(nmzp_json_get_str(j, "desc_short_mp"), &m->desc_short_n);
    if (m->desc) mp_repair(&m->desc, &m->desc_n); /* (round 6a: text not UTF-8, kept before it was repaired) */
    if (m->desc_short) mp_repair(&m->desc_short, &m->desc_short_n);
    {
        double fs = -1, fst = 0;
        model_path(m, nmz, sizeof nmz);
        m->size = plat_file_size(nmz);
        if (m->size >= 0 && nmzp_json_get_num(j, "file_size", &fs) && nmzp_json_get_num(j, "file_stamp", &fst) &&
            ((long long)fs != m->size || (long long)fst != plat_file_stamp(nmz)))
            repair_meta(m, nmz);
    }
    nmzp_json_free(j);
    if (m->desc_short) { /* (round 6a) an older store's description, without the kind: described again, after start */
        nmzp_val *v = nmzp_decode_ex(m->desc_short, m->desc_short_n, 0, 0, NULL, 0);
        m->no_kind = v && !nmzp_get(v, "kind");
        nmzp_val_free(v);
    }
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
    { /* (round 5e) the models it trained or validated */
        const nmzp_json *ms = nmzp_json_get(j, "models");
        size_t k;
        for (k = 0; ms && ms->type == NMZP_JSON_ARRAY && k < ms->n; k++) {
            const char *mn = nmzp_json_str(nmzp_json_at(ms, k));
            if (mn && store_model_name_valid(mn) && list_add(&d->models, mn)) break;
        }
    }
    nmzp_json_free(j);
    if (!strcmp(d->source, "upload")) {
        char data[NAME_X];
        snprintf(data, sizeof data, "%s.data", name);
        plat_join(d->file, sizeof d->file, sc->dir, data);
    }
    if (!plat_exists(d->file)) {
        log_line(LOG_WARN, "store", "dataset=%s message=%s", name, log_quote("its file is missing: skipped"));
        free_set(d);
        return;
    }
    d->next = g_sets;
    g_sets = d;
}

static int parts_dir(const char *project, char *out, size_t n);

static void remove_in(const char *file, void *ud) {
    char p[CFG_PATH];
    if (!plat_join(p, sizeof p, (const char *)ud, file)) plat_remove(p);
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
    { /* (round 5e) the parts cut for stages before a stop: cut again when their stages run */
        char pd[CFG_PATH];
        if (!parts_dir(project, pd, sizeof pd) && plat_is_dir(pd)) {
            plat_list_dir(pd, ".data", remove_in, pd);
            plat_list_dir(pd, ".tmp", remove_in, pd);
        }
    }
}

/* (round 6a: model-summary) the descriptions of an older store, which say no kind nor context, made again from their
 * files, one at a time after the start (a file is read whole: a big store takes a while, and the server answers
 * meanwhile; such a model lists without them until its turn) */
static plat_thread g_redescribe;
static volatile int g_redescribe_stop, g_redescribe_on;

static void redescribe_thread(void *arg) {
    (void)arg;
    while (!g_redescribe_stop) {
        mrec *m;
        char path[CFG_PATH], project[NAME_N], name[NAME_N];
        unsigned char *desc = NULL, *desc_short = NULL;
        size_t dn = 0, dsn = 0;
        long long wseq;
        nmz_net *net = NULL;
        api_error e = {0};
        plat_lock(&g_mu);
        for (m = g_models; m && !(m->no_kind && m->size >= 0); m = m->next) {
        }
        if (m) {
            snprintf(project, sizeof project, "%s", m->project);
            snprintf(name, sizeof name, "%s", m->name);
            model_path(m, path, sizeof path);
            wseq = m->wseq;
            m->no_kind = 0; /* (tried once) */
        }
        plat_unlock(&g_mu);
        if (!m) break;
        if (!work_load_structure(path, &net, &e)) {
            desc = members_of(net, 1, &dn);
            desc_short = members_of(net, 0, &dsn);
        }
        api_error_clear(&e);
        nmz_net_free(net);
        plat_lock(&g_mu);
        if (desc && desc_short && (m = find_model(project, name)) && m->wseq == wseq) { /* (not written since) */
            free(m->desc);
            free(m->desc_short);
            m->desc = desc, m->desc_n = dn;
            m->desc_short = desc_short, m->desc_short_n = dsn;
            desc = desc_short = NULL;
            write_model_meta(m);
        }
        plat_unlock(&g_mu);
        free(desc);
        free(desc_short);
    }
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
    {
        int old = 0;
        for (m = g_models; m; m = m->next) old += m->no_kind;
        if (old) {
            log_line(LOG_INFO, "store", "models=%d message=%s", old,
                     log_quote("described again in the background: their kind and context"));
            g_redescribe_stop = 0;
            g_redescribe_on = !plat_thread_start(&g_redescribe, redescribe_thread, NULL);
        }
    }
    return 0;
}

void store_shutdown(void) { /* client models stay (with their metadata): their retention decides */
    if (g_redescribe_on) { /* (it stops after the model it reads) */
        g_redescribe_stop = 1;
        plat_thread_join(&g_redescribe);
        g_redescribe_on = 0;
    }
    plat_lock(&g_mu);
    while (g_models) {
        mrec *m = g_models;
        g_models = m->next;
        free_model(m);
    }
    while (g_sets) {
        drec *d = g_sets;
        g_sets = d->next;
        free_set(d);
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
    if (m->wonly) nmzp_mw_kbool(w, "weights_only", 1); /* (round 5e) no optimizer state: training it starts that anew */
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

/* (round 6a) the saved versions of a model (NAME@LABEL, a checkpoint too); one: the first's name */
int store_model_versions(const char *project, const char *model, char *one, size_t n) {
    mrec *m;
    size_t len = strlen(model);
    int count = 0;
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->project, project) && !strncmp(m->name, model, len) && m->name[len] == '@') {
            if (!count && one && n) snprintf(one, n, "%s", m->name);
            count++;
        }
    plat_unlock(&g_mu);
    return count;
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
    if (m && m->desc_short) v = nmzp_decode_ex(m->desc_short, m->desc_short_n, 0, 0, err, sizeof err);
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
    if (!chars_ok(s, model)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid %s name: a name has letters, digits, '.', '_' and '-', starts with a letter or digit, does not end with '.' and is not a device name such as con or nul", s, what);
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
            m->wonly = 0; /* (round 5e: a new file: not known) */
            m->strip_failed = 0;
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
    if (!r && strchr(name, '@')) versions_poke(); /* (round 5e) a version saved: the older ones lose their state */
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
    return store_delete_model_t(project, name, u, all, 0, NULL, w, e);
}

/* (round 5e: delete-preview) dry: nothing deleted, what it would free counted in t */
int store_delete_model_t(const char *project, const char *name, const user *u, int all, int dry, store_tally *t,
                         nmzp_mw *w, api_error *e) {
    mrec **pp, *m;
    int r = 0, found = 0;
    plat_lock(&g_mu);
    for (m = g_models; m && !r; m = m->next) {
        if (strcmp(m->project, project) || (strcmp(m->name, name) && !(all && version_of(m->name, name)))) continue;
        found++;
        if (!may_change(u, project, m->owner)) r = api_fail(e, NMZP_E_FORBIDDEN, "the model '%s' belongs to %s", m->name, m->owner);
        else if (m->busy[0] && !dry) /* (a dry run says it: "blocked_by") */
            r = api_fail(e, NMZP_E_CONFLICT, "the model '%s' is being trained by job %s", m->name, m->busy);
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
            remove_model_files_t(m, t, dry);
            if (dry) {
                pp = &m->next;
                continue;
            }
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

/* (round 5e) a list's names as an array */
static void list_array(nmzp_mw *w, const char *list) {
    const char *p = list;
    nmzp_mw_arr(w);
    while (p && *p) {
        const char *c = strchr(p, ',');
        nmzp_mw_strn(w, p, c ? (size_t)(c - p) : strlen(p));
        p = c ? c + 1 : NULL;
    }
    nmzp_mw_end_arr(w);
}

/* (round 5e) the parts on disk of dataset d: the old way's (stored datasets NAME.pNN) and those cut for stages now
 * (lock held) */
static void parts_of(const drec *d, int64_t *count, long long *size) {
    const drec *o;
    char base[NAME_N];
    *count = 0;
    *size = 0;
    for (o = g_sets; o; o = o->next)
        if (o != d && !strcmp(o->project, d->project) && part_name(o->name, base, sizeof base) && !strcmp(base, d->name)) {
            ++*count;
            *size += strcmp(o->source, "upload") ? 0 : o->size;
        }
    for (o = g_cuts; o; o = o->next)
        if (!strcmp(o->project, d->project) && !strcmp(o->cut_of, d->name)) {
            ++*count;
            *size += o->size;
        }
}

/* (round 5e: datasets-delete-many) "models", "part_of", "parts", each when it applies (lock held) */
static void set_extras(const drec *d, nmzp_mw *w) {
    char base[NAME_N];
    int64_t np;
    long long ps;
    if (d->models) {
        nmzp_mw_key(w, "models");
        list_array(w, d->models);
    }
    if (d->cut_of[0]) nmzp_mw_kstr(w, "part_of", d->cut_of);
    else if (part_name(d->name, base, sizeof base) && find_stored(d->project, base)) nmzp_mw_kstr(w, "part_of", base);
    parts_of(d, &np, &ps);
    if (np) {
        nmzp_mw_key(w, "parts");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "count", np);
        nmzp_mw_kint(w, "size", ps);
        nmzp_mw_end_map(w);
    }
}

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
    set_extras(d, w);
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
    if (d->models) { /* (round 5e) */
        const char *p = d->models;
        nmzp_jw_key(&w, "models");
        nmzp_jw_arr(&w);
        while (*p) {
            const char *c = strchr(p, ',');
            nmzp_jw_strn(&w, p, c ? (size_t)(c - p) : strlen(p));
            if (!c) break;
            p = c + 1;
        }
        nmzp_jw_end_arr(&w);
    }
    if (!strcmp(d->source, "path")) {
        nmzp_jw_kstr(&w, "path", d->rel);
        nmzp_jw_kstr(&w, "file", d->file);
    }
    nmzp_jw_end_obj(&w);
    if (!b.oom) plat_write_file(path, b.data, b.len);
    nmzp_buf_free(&b);
}

/* (round 5e) the datasets going with d in one deletion (skip: 1 = going too; NULL = d alone) say which datasets'
 * content is shared; lock held */
static void remove_set_files_t(const drec *d, store_tally *t, int dry, int (*going)(const drec *, void *), void *ud) {
    char dir[CFG_PATH], p[CFG_PATH], cf[CFG_PATH];
    const drec *o;
    if (!strcmp(d->source, "upload")) {
        tally_file(t, d->file, 1, dry, d->name);
    } else if (t) { /* registered by path: the server never removes the file it points to */
        long long sz = plat_file_size(d->file);
        if (sz > 0) {
            t->listed += sz;
            store_tally_kept(t, sz, "registered by its path (datasets.register): the server never deletes that file",
                             "%s", d->name);
        }
    }
    if (!set_dir(d->project, dir, sizeof dir) && !meta_path(dir, d->name, p, sizeof p)) tally_file(t, p, 0, dry, d->name);
    for (o = g_sets; o; o = o->next) /* the parsed copy is shared by every dataset of this content */
        if (o != d && !strcmp(o->sha256, d->sha256) && !(going && going(o, ud))) {
            if (t && d->sha256[0] && !dcache_copy_path(d->sha256, cf, sizeof cf) && plat_file_size(cf) > 0)
                store_tally_kept(t, plat_file_size(cf), "another dataset holds the same content and still uses it",
                                 "the parsed copy of %s, shared with %s", d->name, o->name);
            return;
        }
    if (t && d->sha256[0] && !dcache_copy_path(d->sha256, cf, sizeof cf)) {
        plat_fid id;
        if (!plat_file_id(cf, &id)) t->freed += id.size; /* (not listed: the server's own copy) */
    }
    if (!dry) dcache_forget(d->sha256);
}

static void remove_set_files(const drec *d) { remove_set_files_t(d, NULL, 0, NULL, NULL); }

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
/* (round 5e) an upload or a registration over a dataset whose parts a plan's stages still cut */
static const char k_cut_conflict[] = "the dataset '%s' is cut into parts for the stages of a plan still to run: replaced, "
                                     "they would not be the data the plan cut (upload it under another name, or cancel "
                                     "the plan's stages first)";

static int put_set(drec *d, const user *u, int overwrite, int *created, api_error *e) {
    drec **pp;
    for (pp = &g_sets; *pp && (strcmp((*pp)->name, d->name) || strcmp((*pp)->project, d->project)); pp = &(*pp)->next) {
    }
    if (*pp && !overwrite)
        return api_fail(e, NMZP_E_CONFLICT, "a dataset named '%s' exists in project %s (\"overwrite\": true replaces it)", d->name,
                        d->project);
    if (*pp && !may_change(u, d->project, (*pp)->owner))
        return api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", d->name, (*pp)->owner);
    if (*pp && (*pp)->cut_users && strcmp((*pp)->sha256, d->sha256)) return api_fail(e, NMZP_E_CONFLICT, k_cut_conflict, d->name);
    if (*pp) {
        drec *old = *pp;
        snprintf(d->owner, sizeof d->owner, "%s", old->owner);
        d->in_use = old->in_use;
        d->cut_users = old->cut_users;
        if (!d->models && !strcmp(old->sha256, d->sha256)) { /* (round 5e) the same content: its models stay */
            d->models = old->models;
            old->models = NULL;
        }
        d->next = old->next;
        *pp = d;
        free_set(old);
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
        free_set(d);
        return api_fail(e, NMZP_E_INTERNAL, "cannot read the uploaded dataset");
    }
    d->size = n;
    d->created = d->last_used = nmzp_now();
    snprintf(file, sizeof file, "%s.data", name);
    if (plat_join(final, sizeof final, dir, file)) {
        free_set(d);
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
    if (!r && old && old->cut_users && strcmp(old->sha256, d->sha256)) /* (round 5e) before its file is replaced */
        r = api_fail(e, NMZP_E_CONFLICT, k_cut_conflict, name);
    if (!r && plat_rename_replace(from, final)) r = api_fail(e, NMZP_E_INTERNAL, "cannot store the dataset");
    if (r) {
        plat_unlock(&g_mu);
        free_set(d);
        return -1;
    }
    r = put_set(d, u, 1, created, e);
    if (r) free_set(d);
    else if (w) dataset_object(d, &rt, w);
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
        free_set(d);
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
    if (r) free_set(d);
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
        free_set(d);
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
    if (d && d->cut_of[0]) { /* (round 5e) a stage's part: its dataset is in use (trained: the part was, as before) */
        d = find_stored(project, d->cut_of);
        trained = 0;
    }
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
        free_set(d);
    }
    plat_unlock(&g_mu);
    colls_project_purge(project); /* (round 6d) */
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
    retry_removals(); /* (round 5e) */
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
            free_set(d);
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
    return store_model_file_revision(project, name, path, n, stamp, NULL, 0, e);
}

/* (round 6b) the stored model's revision, read with its file under the one lock: its creation, its version and the
 * store's count of writes when it was written (each kept in its metadata, so a restart keeps them), as one opaque
 * str. Every write of the model changes it: a new version, a change in place (models.step, models.set, a reinit), an
 * upload, a vocab_remove, a model of the name deleted and made again; a model whose metadata has no write count (an
 * older store's) keeps a steady one until it is next written */
int store_model_file_revision(const char *project, const char *name, char *path, size_t n, unsigned long long *stamp,
                              char *rev, size_t rn, api_error *e) {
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
        if (rev && rn) snprintf(rev, rn, "%lld.%lld.%lld", m->created, (long long)m->version, m->wseq);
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

/* ------------------------------------------------- the parts of a plan's stages (round 5e: split-on-demand)
 * A plan splits a dataset by its cut points only: each stage's part is cut from the dataset just before the stage
 * reads it (its header, then its bytes), into a file of the server's own (DATASETS/.projects/P/.parts/JOB.K.data,
 * not a dataset of the store), and deleted once it is read: on the disk a dataset takes its own size and one part.
 * No two parts of one dataset are on the disk at once: a job (or the prefetch of the next stage) cuts its parts
 * when no other part of their datasets is there. */

static plat_cond g_cut_cv;
static int g_cut_cv_made;

static void cut_cv(void) {
    if (!g_cut_cv_made) {
        plat_cond_init(&g_cut_cv);
        g_cut_cv_made = 1;
    }
}

void store_part_scope(const char *job, char saved[24]) {
    if (saved) snprintf(saved, 24, "%s", t_scope);
    snprintf(t_scope, sizeof t_scope, "%s", job ? job : "");
}

static int parts_dir(const char *project, char *out, size_t n) {
    char dir[CFG_PATH];
    return set_dir(project, dir, sizeof dir) || plat_join(out, n, dir, ".parts");
}

int store_parts_register(const char *project, const char *job, const store_part_spec *p, int n) {
    int k, r = 0;
    drec *d;
    char dir[CFG_PATH];
    if (n <= 0 || parts_dir(project, dir, sizeof dir)) return n <= 0 ? 0 : -1;
    plat_lock(&g_mu);
    for (d = g_cuts; d; d = d->next)
        if (!strcmp(d->cut_job, job) && !strcmp(d->project, project) && !d->cut_gone) break;
    for (k = 0; !d && k < n && !r; k++) { /* (once: a job held again keeps its parts) */
        drec *src = find_stored(project, p[k].dataset), *c;
        char file[48];
        if (!src || !(c = calloc(1, sizeof *c))) {
            r = -1;
            break;
        }
        snprintf(c->project, sizeof c->project, "%s", project);
        snprintf(c->name, sizeof c->name, "%s", p[k].name);
        snprintf(c->owner, sizeof c->owner, "%s", src->owner);
        snprintf(c->format, sizeof c->format, "%s", src->format);
        snprintf(c->sha256, sizeof c->sha256, "%s", p[k].sha256);
        snprintf(c->source, sizeof c->source, "part");
        snprintf(c->cut_job, sizeof c->cut_job, "%s", job);
        snprintf(c->cut_of, sizeof c->cut_of, "%s", src->name);
        snprintf(c->cut_src_sha, sizeof c->cut_src_sha, "%s", p[k].source_sha256);
        c->cut_off = p[k].offset;
        c->cut_len = p[k].bytes;
        c->cut_head = p[k].header;
        c->size = p[k].header + p[k].bytes;
        c->created = c->last_used = nmzp_now();
        snprintf(file, sizeof file, "%s.%d.data", job, k + 1);
        plat_join(c->file, sizeof c->file, dir, file);
        src->cut_users++;
        c->next = g_cuts;
        g_cuts = c;
    }
    plat_unlock(&g_mu);
    return r;
}

/* the parts cut now of that dataset other than the job's; lock held */
static int other_cut_on_disk(const char *project, const char *dataset, const char *job) {
    const drec *o;
    for (o = g_cuts; o; o = o->next)
        if (o->on_disk && !strcmp(o->project, project) && !strcmp(o->cut_of, dataset) && strcmp(o->cut_job, job)) return 1;
    return 0;
}

/* a part's file gone (lock held); its parsed copy too when no dataset of the store has its content */
static void drop_cut(drec *c) {
    const drec *o;
    int shared = 0;
    if (!c->on_disk) return;
    rm_path(c->file);
    c->on_disk = 0;
    for (o = g_sets; o && !shared; o = o->next) shared = !strcmp(o->sha256, c->sha256);
    for (o = g_cuts; o && !shared; o = o->next) shared = o != c && o->on_disk && !strcmp(o->sha256, c->sha256);
    if (!shared) dcache_forget(c->sha256);
}

/* the parts of released jobs, done with: gone (lock held) */
static void reap_cuts(void) {
    drec **pp = &g_cuts;
    while (*pp) {
        drec *c = *pp;
        if (c->cut_gone && c->on_disk != 2) {
            drec *src = find_stored(c->project, c->cut_of);
            drop_cut(c);
            if (src && src->cut_users > 0) src->cut_users--;
            *pp = c->next;
            free_set(c);
        } else {
            pp = &c->next;
        }
    }
}

void store_parts_drop(const char *project, const char *job) {
    drec *c;
    int any = 0;
    plat_lock(&g_mu);
    reap_cuts();
    for (c = g_cuts; c; c = c->next)
        if (c->on_disk == 1 && !strcmp(c->cut_job, job) && !strcmp(c->project, project)) {
            drop_cut(c);
            any = 1;
        }
    if (any && g_cut_cv_made) plat_cond_broadcast(&g_cut_cv);
    plat_unlock(&g_mu);
}

void store_parts_forget(const char *project, const char *job) {
    drec **pp;
    int any = 0;
    plat_lock(&g_mu);
    for (pp = &g_cuts; *pp;) {
        drec *c = *pp;
        if (strcmp(c->cut_job, job) || strcmp(c->project, project)) {
            pp = &c->next;
            continue;
        }
        if (c->on_disk == 2) { /* being cut (the prefetch): it goes when its cutter is done */
            c->cut_gone = 1;
            pp = &c->next;
            continue;
        }
        drop_cut(c);
        {
            drec *src = find_stored(project, c->cut_of);
            if (src && src->cut_users > 0) src->cut_users--;
        }
        *pp = c->next;
        free_set(c);
        any = 1;
    }
    if (any && g_cut_cv_made) plat_cond_broadcast(&g_cut_cv);
    plat_unlock(&g_mu);
}

void store_parts_on_disk(const char *project, const char *job, const char *name, int *on_disk) {
    const drec *c;
    *on_disk = 0;
    plat_lock(&g_mu);
    for (c = g_cuts; c; c = c->next)
        if (!strcmp(c->cut_job, job) && !strcmp(c->project, project) && !strcmp(c->name, name)) *on_disk = c->on_disk == 1;
    plat_unlock(&g_mu);
}

int store_dataset_cut_users(const char *project, const char *name) {
    const drec *d;
    int n;
    plat_lock(&g_mu);
    d = find_stored(project, name);
    n = d ? d->cut_users : 0;
    plat_unlock(&g_mu);
    return n;
}

typedef struct cut_job_part {
    drec *c;
    char name[NAME_N], dataset[NAME_N], file[CFG_PATH], from[CFG_PATH], sha[65];
    long long off, len, head;
} cut_job_part;

/* the bytes of one part written to its file (its header first), and their SHA-256 checked */
static int write_part(const cut_job_part *p, api_error *e) {
    char tmp[CFG_PATH + 8], dir[CFG_PATH], hex[65];
    FILE *in = plat_fopen(p->from, "rb"), *out = NULL;
    unsigned char buf[65536], dig[32];
    nmzp_sha256 h;
    long long left;
    int bad = 0;
    snprintf(dir, sizeof dir, "%s", p->file);
    {
        char *sl = strrchr(dir, PLAT_SEP);
        if (sl) *sl = '\0';
    }
    snprintf(tmp, sizeof tmp, "%s.tmp", p->file);
    if (!in) return api_fail(e, NMZP_E_INTERNAL, "dataset %s cannot be read to cut its part %s", p->dataset, p->name);
    if (plat_mkdirs(dir) || !(out = plat_fopen(tmp, "wb"))) {
        fclose(in);
        return api_fail(e, NMZP_E_INTERNAL, "the part %s of dataset %s cannot be written", p->name, p->dataset);
    }
    nmzp_sha256_init(&h);
    for (left = p->head; left > 0 && !bad;) { /* the header */
        size_t want = left < (long long)sizeof buf ? (size_t)left : sizeof buf, got = fread(buf, 1, want, in);
        if (!got) bad = 1;
        else if (fwrite(buf, 1, got, out) != got) bad = 2;
        nmzp_sha256_update(&h, buf, got);
        left -= (long long)got;
    }
    if (!bad && plat_fseek64(in, p->off)) bad = 1;
    for (left = p->len; left > 0 && !bad;) {
        size_t want = left < (long long)sizeof buf ? (size_t)left : sizeof buf, got = fread(buf, 1, want, in);
        if (!got) bad = 1;
        else if (fwrite(buf, 1, got, out) != got) bad = 2;
        nmzp_sha256_update(&h, buf, got);
        left -= (long long)got;
    }
    fclose(in);
    if (fclose(out) && !bad) bad = 2;
    nmzp_sha256_final(&h, dig);
    nmzp_hex(dig, 32, hex);
    if (!bad && strcmp(hex, p->sha)) bad = 3;
    if (!bad && plat_rename_replace(tmp, p->file)) bad = 2;
    if (bad) plat_remove(tmp);
    if (bad == 2) return api_fail(e, NMZP_E_INTERNAL, "the part %s of dataset %s cannot be written (disk full?)", p->name, p->dataset);
    if (bad)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "dataset %s changed since the plan was made: its part %s is not the "
                        "data the plan cut; make the plan again", p->dataset, p->name);
    return 0;
}

int store_parts_cut(const char *project, const char *job, int wait_ms, api_error *e) {
    cut_job_part *ps = NULL;
    drec *c;
    int n = 0, k, r = 0, waited = 0;
    cut_cv();
    plat_lock(&g_mu);
    for (;;) {
        int busy = 0;
        n = 0;
        for (c = g_cuts; c; c = c->next)
            if (!strcmp(c->cut_job, job) && !strcmp(c->project, project) && !c->cut_gone) {
                if (c->on_disk == 2) busy = 1; /* this job's own, being cut by the prefetch */
                else if (!c->on_disk) {
                    n++;
                    busy |= other_cut_on_disk(project, c->cut_of, job);
                }
            }
        if (!n && !busy) {
            plat_unlock(&g_mu);
            return 0;
        }
        if (!busy) break;
        if (waited || wait_ms <= 0) {
            plat_unlock(&g_mu);
            return 1;
        }
        plat_cond_wait(&g_cut_cv, &g_mu, wait_ms);
        waited = 1;
    }
    if (!(ps = calloc((size_t)n, sizeof *ps))) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    for (k = 0, c = g_cuts; c && !r; c = c->next) {
        drec *src;
        if (strcmp(c->cut_job, job) || strcmp(c->project, project) || c->on_disk || c->cut_gone) continue;
        src = find_stored(project, c->cut_of);
        if (!src) {
            r = api_fail(e, NMZP_E_NOT_FOUND, "dataset %s is gone: its part %s cannot be cut", c->cut_of, c->name);
            break;
        }
        if (strcmp(src->sha256, c->cut_src_sha)) {
            r = api_fail(e, NMZP_E_INVALID_ARGUMENT, "dataset %s changed since the plan was made: its part %s is not the "
                         "data the plan cut; make the plan again", c->cut_of, c->name);
            break;
        }
        ps[k].c = c;
        snprintf(ps[k].name, sizeof ps[k].name, "%s", c->name);
        snprintf(ps[k].dataset, sizeof ps[k].dataset, "%s", c->cut_of);
        snprintf(ps[k].file, sizeof ps[k].file, "%s", c->file);
        snprintf(ps[k].from, sizeof ps[k].from, "%s", src->file);
        snprintf(ps[k].sha, sizeof ps[k].sha, "%s", c->sha256);
        ps[k].off = c->cut_off;
        ps[k].len = c->cut_len;
        ps[k].head = c->cut_head;
        c->on_disk = 2;
        k++;
    }
    n = k;
    plat_unlock(&g_mu);
    for (k = 0; k < n; k++) {
        if (!r) r = write_part(&ps[k], e);
        plat_lock(&g_mu);
        ps[k].c->on_disk = r ? 0 : 1; /* (registered until its job is released: the entry stays) */
        if (r) rm_path(ps[k].file);
        plat_unlock(&g_mu);
        if (!r)
            log_line(LOG_INFO, "dataset", "project=%s job=%s part=%s dataset=%s bytes=%lld message=%s", project, job,
                     ps[k].name, ps[k].dataset, ps[k].head + ps[k].len, log_quote("cut for its stage"));
    }
    if (r) { /* none of them stays: the job fails, or tries again */
        plat_lock(&g_mu);
        for (k = 0; k < n; k++)
            if (ps[k].c->on_disk == 1) drop_cut(ps[k].c);
        plat_unlock(&g_mu);
    }
    plat_lock(&g_mu);
    reap_cuts();
    plat_cond_broadcast(&g_cut_cv);
    plat_unlock(&g_mu);
    free(ps);
    return r;
}

int store_part_ensure(const char *project, const char *name, api_error *e) {
    drec *c;
    char job[24];
    int want = 0, r;
    plat_lock(&g_mu);
    snprintf(job, sizeof job, "%s", t_scope);
    for (c = g_cuts; c && job[0]; c = c->next)
        if (!strcmp(c->cut_job, job) && !strcmp(c->project, project) && !strcmp(c->name, name) && !c->cut_gone &&
            c->on_disk != 1)
            want = 1;
    plat_unlock(&g_mu);
    if (!want) return 0;
    while ((r = store_parts_cut(project, job, 250, e)) == 1) { /* (another part of its dataset is read now: soon gone) */
    }
    return r ? -1 : 0;
}

/* ------------------------------------------------- the models of a dataset (round 5e: datasets-delete-many) */

static void model_base(const char *model, char *out, size_t n) {
    const char *at = strchr(model, '@');
    size_t l = at ? (size_t)(at - model) : strlen(model);
    if (l >= n) l = n - 1;
    memcpy(out, model, l);
    out[l] = '\0';
}

static void link_one(drec *d, const char *model) {
    if (d && !in_list(d->models, model) && !list_add(&d->models, model)) write_set_meta(d);
}

void store_dataset_link(const char *project, const char *name, const char *model) {
    drec *d;
    char base[NAME_N], mb[NAME_N];
    model_base(model, mb, sizeof mb);
    if (!mb[0]) return;
    plat_lock(&g_mu);
    d = find_set(project, name);
    if (d && d->cut_of[0]) d = find_stored(project, d->cut_of); /* a stage's part: its dataset */
    link_one(d, mb);
    if (d && part_name(d->name, base, sizeof base)) link_one(find_stored(project, base), mb); /* an old part: NAME */
    plat_unlock(&g_mu);
}

void store_datasets_relink(const char *project, const char *from, const char *to) {
    drec *d;
    plat_lock(&g_mu);
    for (d = g_sets; d; d = d->next)
        if (!strcmp(d->project, project) && list_drop(&d->models, from)) {
            if (to) list_add(&d->models, to);
            write_set_meta(d);
        }
    plat_unlock(&g_mu);
}

static int backfill_marker(char *out, size_t n) { return plat_join(out, n, g_srv.cfg.datasets_dir, ".models-linked"); }

int store_links_backfilled(void) {
    char p[CFG_PATH];
    return !backfill_marker(p, sizeof p) && plat_exists(p);
}

void store_links_backfill_done(void) {
    char p[CFG_PATH];
    static const char text[] = "the datasets' models were linked from the kept job records once (2.3.0's round 5e)\n";
    if (!backfill_marker(p, sizeof p)) plat_write_file(p, text, sizeof text - 1);
}

/* ------------------------------------------------- deleting datasets (round 5e: datasets-delete-many) */

static store_dsel_item *sel_find(store_dsel *s, const char *name) {
    int i;
    for (i = 0; i < s->n; i++)
        if (!strcmp(s->it[i].name, name)) return &s->it[i];
    return NULL;
}

static store_dsel_item *sel_add(store_dsel *s, const drec *d) {
    store_dsel_item *it = sel_find(s, d->name);
    if (it) return it;
    if (s->n == s->cap) {
        int cap = s->cap ? s->cap * 2 : 16;
        store_dsel_item *ni = realloc(s->it, (size_t)cap * sizeof *ni);
        if (!ni) return NULL;
        s->it = ni;
        s->cap = cap;
    }
    it = &s->it[s->n++];
    memset(it, 0, sizeof *it);
    snprintf(it->name, sizeof it->name, "%s", d->name);
    it->size = strcmp(d->source, "upload") ? plat_file_size(d->file) : d->size;
    if (d->models) {
        it->models = malloc(strlen(d->models) + 1);
        if (it->models) strcpy(it->models, d->models);
    }
    return it;
}

void store_dsel_free(store_dsel *s) {
    int i;
    for (i = 0; i < s->n; i++) {
        free(s->it[i].parts);
        free(s->it[i].models);
        free(s->it[i].drop);
        free(s->it[i].kept_for);
    }
    for (i = 0; i < s->nm; i++) free(s->m[i].datasets);
    free(s->it);
    free(s->m);
    memset(s, 0, sizeof *s);
}

/* is name (a model) one of the request's */
static int named(const char *const *models, int n, const char *name) {
    int k;
    char mb[NAME_N];
    for (k = 0; k < n; k++) {
        model_base(models[k], mb, sizeof mb);
        if (!strcmp(mb, name)) return 1;
    }
    return 0;
}

static int has_history(const char *project, const char *model) {
    const mrec *m;
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->project, project) && (!strcmp(m->name, model) || version_of(m->name, model)) && m->job[0]) return 1;
    return 0;
}

static int model_known(const char *project, const char *model) {
    const mrec *m;
    for (m = g_models; m; m = m->next)
        if (!strcmp(m->project, project) && (!strcmp(m->name, model) || version_of(m->name, model))) return 1;
    return 0;
}

int store_datasets_select(const char *project, const user *u, const char *const *names, int n_names,
                          const char *const *models, int n_models, int truncate, store_dsel *sel, api_error *e) {
    drec *d;
    int k, r = 0, i;
    memset(sel, 0, sizeof *sel);
    plat_lock(&g_mu);
    if (truncate)
        for (d = g_sets; d && !r; d = d->next)
            if (!strcmp(d->project, project) && !sel_add(sel, d)) r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
    for (k = 0; k < n_names && !r; k++) {
        const char *nm = names[k];
        size_t l = strlen(nm);
        if (l && nm[l - 1] == '*') { /* NAME*: every dataset whose name starts with NAME */
            char *seen = NULL;
            int hits = 0;
            if (l == 1) {
                r = api_fail(e, NMZP_E_INVALID_ARGUMENT, "a pattern is the start of a name and *: * alone would be "
                             "every dataset of the project (it would delete them all)");
                break;
            }
            for (d = g_sets; d && !r; d = d->next) {
                const char *p;
                if (strcmp(d->project, project) || strncmp(d->name, nm, l - 1)) continue;
                hits++;
                for (p = d->models; p && *p;) { /* the models they belong to */
                    const char *c = strchr(p, ',');
                    char one[NAME_N];
                    size_t ol = c ? (size_t)(c - p) : strlen(p);
                    if (ol < sizeof one) {
                        memcpy(one, p, ol);
                        one[ol] = '\0';
                        if (list_add(&seen, one)) r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
                    }
                    p = c ? c + 1 : NULL;
                }
            }
            if (!r && !hits) r = api_fail(e, NMZP_E_NOT_FOUND, "no dataset's name in project %s starts with '%.*s'",
                                          project, (int)(l - 1), nm);
            if (!r && seen && strchr(seen, ','))
                r = api_fail(e, NMZP_E_INVALID_ARGUMENT, "the datasets %s matches belong to more than one model (%s): "
                             "name them, or delete one model's datasets (models)", nm, seen);
            free(seen);
            for (d = g_sets; d && !r; d = d->next)
                if (!strcmp(d->project, project) && !strncmp(d->name, nm, l - 1) && !sel_add(sel, d))
                    r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
        } else {
            d = find_stored(project, nm);
            if (!d) r = api_fail(e, NMZP_E_NOT_FOUND, "no dataset named '%s' in project %s", nm, project);
            else if (!sel_add(sel, d)) r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
    }
    if (!r && n_models && !(sel->m = calloc((size_t)n_models, sizeof *sel->m))) r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
    for (k = 0; k < n_models && !r; k++) { /* a model's datasets: every one it trained or validated */
        store_dsel_model *m = &sel->m[sel->nm];
        model_base(models[k], m->name, sizeof m->name);
        for (i = 0; i < sel->nm && strcmp(sel->m[i].name, m->name); i++) {
        }
        if (i < sel->nm) continue; /* (named twice) */
        sel->nm++;
        for (d = g_sets; d && !r; d = d->next) {
            store_dsel_item *it;
            const char *p;
            int others = 0;
            if (strcmp(d->project, project) || !in_list(d->models, m->name)) continue;
            m->known = 1;
            if (list_add(&m->datasets, d->name) || !(it = sel_add(sel, d))) {
                r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
                break;
            }
            for (p = d->models; p && *p;) { /* a model not named keeps it: unlinked only */
                const char *c = strchr(p, ',');
                char one[NAME_N];
                size_t ol = c ? (size_t)(c - p) : strlen(p);
                if (ol < sizeof one) {
                    memcpy(one, p, ol);
                    one[ol] = '\0';
                    if (!named(models, n_models, one)) {
                        others = 1;
                        list_add(&it->kept_for, one);
                    }
                }
                p = c ? c + 1 : NULL;
            }
            if (others) {
                it->unlink = 1;
                list_add(&it->drop, m->name);
            }
        }
        if (!m->known)
            m->note = !model_known(project, m->name) ? "no such model, and no dataset is linked to it"
                      : has_history(project, m->name)
                          ? "its datasets are not known: it trained before the server kept which datasets a model "
                            "trained on (2.3.0's round 5e), or they are deleted; delete them by name"
                          : "no dataset is linked to it: it was not trained on this server";
    }
    for (k = 0; k < n_names && !r; k++) { /* a dataset named is deleted for every model */
        store_dsel_item *it;
        size_t l = strlen(names[k]);
        for (i = 0; i < sel->n; i++) {
            it = &sel->it[i];
            if ((l && names[k][l - 1] == '*') ? !strncmp(it->name, names[k], l - 1) : !strcmp(it->name, names[k])) {
                it->unlink = 0;
            }
        }
    }
    for (i = 0; i < sel->n && !r; i++) { /* each one's parts go with it (NAME.pNN), and who may delete it */
        store_dsel_item *it = &sel->it[i];
        char base[NAME_N];
        d = find_stored(project, it->name);
        if (!d) continue;
        it->in_use = d->in_use;
        if (!may_change(u, project, d->owner)) {
            r = api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", d->name, d->owner);
            break;
        }
        if (it->unlink) continue;
        for (d = g_sets; d && !r; d = d->next)
            if (!strcmp(d->project, project) && part_name(d->name, base, sizeof base) && !strcmp(base, it->name) &&
                !sel_find(sel, d->name)) {
                if (!may_change(u, project, d->owner))
                    r = api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", d->name, d->owner);
                else if (list_add(&it->parts, d->name))
                    r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
                else
                    it->in_use += d->in_use;
            }
    }
    plat_unlock(&g_mu);
    if (r) store_dsel_free(sel);
    return r;
}

static int going(const drec *o, void *ud) {
    store_dsel *s = (store_dsel *)ud;
    int i;
    for (i = 0; i < s->n; i++) {
        if (s->it[i].unlink) continue;
        if (!strcmp(s->it[i].name, o->name) || in_list(s->it[i].parts, o->name)) return 1;
    }
    return 0;
}

int store_datasets_apply(const char *project, const user *u, store_dsel *sel, int dry, store_tally *t, api_error *e) {
    int i, r = 0;
    drec **pp, *d;
    plat_lock(&g_mu);
    for (i = 0; i < sel->n && !r; i++) { /* checked again: a job may have taken one since */
        store_dsel_item *it = &sel->it[i];
        if (it->unlink) continue;
        for (d = g_sets; d; d = d->next) {
            if (strcmp(d->project, project)) continue;
            if (strcmp(d->name, it->name) && !in_list(it->parts, d->name)) continue;
            if (d->in_use && !dry) {
                r = api_fail(e, NMZP_E_CONFLICT, "the dataset '%s' is used by %d queued or running job(s)", d->name, d->in_use);
                break;
            }
            if (!may_change(u, project, d->owner)) {
                r = api_fail(e, NMZP_E_FORBIDDEN, "the dataset '%s' belongs to %s", d->name, d->owner);
                break;
            }
        }
    }
    for (i = 0; i < sel->n && !r; i++) {
        store_dsel_item *it = &sel->it[i];
        long long before = t ? t->freed : 0;
        if (it->unlink) {
            if (!dry && (d = find_stored(project, it->name)) != NULL) {
                const char *p = it->drop;
                while (p && *p) {
                    const char *c = strchr(p, ',');
                    char one[NAME_N];
                    size_t ol = c ? (size_t)(c - p) : strlen(p);
                    if (ol < sizeof one) {
                        memcpy(one, p, ol);
                        one[ol] = '\0';
                        list_drop(&d->models, one);
                    }
                    p = c ? c + 1 : NULL;
                }
                write_set_meta(d);
            }
            continue;
        }
        for (pp = &g_sets; *pp;) {
            d = *pp;
            if (strcmp(d->project, project) || (strcmp(d->name, it->name) && !in_list(it->parts, d->name))) {
                pp = &d->next;
                continue;
            }
            remove_set_files_t(d, t, dry, going, sel);
            if (dry) {
                pp = &d->next;
                continue;
            }
            *pp = d->next;
            free_set(d);
        }
        it->freed = t ? t->freed - before : 0;
    }
    plat_unlock(&g_mu);
    return r;
}

long long store_model_size(const char *project, const char *name) {
    mrec *m;
    long long n = -1;
    plat_lock(&g_mu);
    m = find_model(project, name);
    if (m) n = m->size;
    plat_unlock(&g_mu);
    return n;
}

/* ------------------------------------------------- older versions keep their weights only (round 5e)
 * [storage] version_optimizer_state = newest: only the newest version of a model (MODEL@x), MODEL@checkpoint and the
 * model itself keep the optimizer's state; the others are copied without it (nmz_file_copy NMZ_SAVE_NO_OPTIMIZER)
 * by a thread of their own (jobs_versions.c), each one when no waiting or running job names it */

static int is_checkpoint(const char *name) {
    size_t n = strlen(name);
    return n > 11 && !strcmp(name + n - 11, "@checkpoint");
}

int store_strip_candidates(store_strip **out, int *n) {
    mrec *m, *o;
    int cap = 0;
    *out = NULL;
    *n = 0;
    plat_lock(&g_mu);
    for (m = g_models; m; m = m->next) {
        const char *at = strchr(m->name, '@');
        char base[NAME_N];
        int newest = 1;
        if (!at || m->wonly || m->strip_failed || m->busy[0] || is_checkpoint(m->name)) continue;
        model_base(m->name, base, sizeof base);
        for (o = g_models; o && newest; o = o->next) /* a newer version of its model: it is not the newest */
            if (o != m && !strcmp(o->project, m->project) && version_of(o->name, base) && !is_checkpoint(o->name) &&
                (o->updated > m->updated || (o->updated == m->updated && o->wseq > m->wseq)))
                newest = 0;
        if (newest) continue;
        if (*n == cap) {
            int nc = cap ? cap * 2 : 16;
            store_strip *ns = realloc(*out, (size_t)nc * sizeof *ns);
            if (!ns) break;
            *out = ns;
            cap = nc;
        }
        memset(&(*out)[*n], 0, sizeof **out);
        snprintf((*out)[*n].project, sizeof (*out)[*n].project, "%s", m->project);
        snprintf((*out)[*n].name, sizeof (*out)[*n].name, "%s", m->name);
        model_path(m, (*out)[*n].path, sizeof (*out)[*n].path);
        (*out)[*n].file_stamp = plat_file_stamp((*out)[*n].path);
        (*out)[*n].size = m->size;
        ++*n;
    }
    plat_unlock(&g_mu);
    return 0;
}

int store_strip_done(const store_strip *c, const char *tmp, int had_state, int failed) {
    mrec *m;
    int r = -1;
    plat_lock(&g_mu);
    m = find_model(c->project, c->name);
    if (m && failed) {
        m->strip_failed = 1;
    } else if (m && plat_file_stamp(c->path) == c->file_stamp && !m->busy[0]) { /* the same file: not written since */
        if (!had_state) {
            m->wonly = 1;
            write_model_meta(m);
            r = 0;
        } else if (!plat_rename_replace(tmp, c->path)) {
            (void)plat_sync_parent(c->path);
            m->wonly = 1;
            m->size = plat_file_size(c->path);
            m->upload_sha[0] = '\0'; /* not the file it was uploaded as any more */
            m->stamp = ++g_stamp;     /* the cached copies are stale (its updated time, its newness, stay) */
            write_model_meta(m);
            r = 0;
        } else {
            m->strip_failed = 1; /* (Windows: the file is open; tried again after a restart) */
        }
    }
    plat_unlock(&g_mu);
    if (tmp && r) plat_remove(tmp);
    if (!r && had_state) mcache_forget(c->project, c->name);
    return r;
}
