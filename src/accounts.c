/* accounts.c — users, their API tokens, projects and their members, and the
 * settings users and projects set, kept in one JSON file
 * (`[auth] accounts_file`) that is written whole and atomically on every
 * change. Also: the password login's server side (PROTOCOL §5.5, §6.2),
 * failed logins and locks, the audit log, `--create-admin`, the import of
 * the tokens file, and the protocol's operations users.*, tokens.*,
 * projects.* and settings.* (§12.7–§12.9).
 *
 * A user keeps a salt, an iteration count, StoredKey and ServerKey: never
 * the password, never ClientKey. An unknown name gets a salt derived from
 * the file's secret and the name (HMAC), the same at every attempt and
 * after a restart, so the challenge does not tell which names exist; its
 * check always fails, along the same code path. */
#include <limits.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"

typedef struct a_user {
    char name[NAME_N], default_project[NAME_N];
    int admin, has_pw;
    unsigned char salt[16], stored_key[32], server_key[32];
    uint32_t iterations; /* (the protocol's u32: an unsigned long before 2.3.0's round 5d) */
    long long created;
} a_user;

typedef struct a_token {
    char user[NAME_N];
    char *name; /* (2.3.0) any length, in memory of its own: it was at most 64 */
    unsigned perms;
    unsigned char key[32], kid[8];
    long long created, expires, last_used;
} a_token;

typedef struct a_member {
    char user[NAME_N];
    int role;
} a_member;

typedef struct a_project {
    char name[NAME_N], owner[NAME_N];
    long long created;
    a_member *members;
    int n_members;
    char set[SET_N][64]; /* "" = not set here */
    char *description;   /* (round 6a: project-info) its owner's words about it, malloc'd; NULL: none */
} a_project;

typedef struct a_uset { /* a user's settings (any name: tokens-mode users have no account) */
    char name[NAME_N];
    char set[SET_N][64];
} a_uset;

static plat_mutex g_mu = PLAT_MUTEX_INIT;

static char *dup_str(const char *s) { /* malloc'd copy, NULL when out of memory */
    char *d = malloc(strlen(s) + 1);
    return d ? strcpy(d, s) : NULL;
}
static a_user *g_users;
static int g_nu;
static a_token *g_tokens;
static int g_nt;
static a_project *g_projects;
static int g_np;
static a_uset *g_usets;
static int g_nus;
static char **g_imported; /* names of tokens-file entries already imported */
static int g_nimp;
static unsigned char g_secret[32];
static int g_loaded;

#define GROW(arr, n, extra)                                                                                            \
    ((void *)((arr) = realloc((arr), (size_t)((n) + (extra)) * sizeof *(arr))))

int accounts_users_mode(void) { return strcmp(g_srv.cfg.mode, "tokens") != 0; }
int accounts_tokens_mode(void) { return strcmp(g_srv.cfg.mode, "users") != 0; }

const char *accounts_role_name(int r) { return r == ROLE_OWNER ? "owner" : r == ROLE_TRAINER ? "trainer" : r == ROLE_READER ? "reader" : "none"; }

static const char *role_name(int r) {
    return r == ROLE_OWNER ? "owner" : r == ROLE_TRAINER ? "trainer" : r == ROLE_READER ? "reader" : "none";
}

static int role_parse(const char *s) {
    if (!s) return ROLE_NONE;
    if (!strcmp(s, "owner")) return ROLE_OWNER;
    if (!strcmp(s, "trainer")) return ROLE_TRAINER;
    if (!strcmp(s, "reader")) return ROLE_READER;
    return ROLE_NONE;
}

/* ---------------------------------------------------------- lookups */

static a_user *find_user(const char *name) {
    int i;
    for (i = 0; i < g_nu; i++)
        if (!strcmp(g_users[i].name, name)) return &g_users[i];
    return NULL;
}

static a_project *find_project(const char *name) {
    int i;
    for (i = 0; i < g_np; i++)
        if (!strcmp(g_projects[i].name, name)) return &g_projects[i];
    return NULL;
}

static a_member *find_member(a_project *p, const char *who) {
    int i;
    for (i = 0; i < p->n_members; i++)
        if (!strcmp(p->members[i].user, who)) return &p->members[i];
    return NULL;
}

static a_uset *find_uset(const char *name, int create) {
    int i;
    for (i = 0; i < g_nus; i++)
        if (!strcmp(g_usets[i].name, name)) return &g_usets[i];
    if (!create || !GROW(g_usets, g_nus, 1)) return NULL;
    memset(&g_usets[g_nus], 0, sizeof g_usets[g_nus]);
    snprintf(g_usets[g_nus].name, sizeof g_usets[g_nus].name, "%s", name);
    return &g_usets[g_nus++];
}

static int count_admins(void) {
    int i, n = 0;
    for (i = 0; i < g_nu; i++) n += g_users[i].admin;
    return n;
}

/* --------------------------------------------------------- the file */

static void hexkey(nmzp_jw *w, const char *k, const unsigned char *p, size_t n) {
    char h[129];
    nmzp_hex(p, n, h);
    nmzp_jw_kstr(w, k, h);
}

static int unhex_into(const char *h, unsigned char *out, size_t n) {
    size_t i;
    if (!h || strlen(h) != n * 2) return -1;
    for (i = 0; i < n; i++) {
        unsigned v = 0;
        int k;
        for (k = 0; k < 2; k++) {
            char c = h[2 * i + (size_t)k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
            else return -1;
        }
        out[i] = (unsigned char)v;
    }
    return 0;
}

static void settings_obj(nmzp_jw *w, char set[SET_N][64]) {
    int k;
    nmzp_jw_key(w, "settings");
    nmzp_jw_obj(w);
    for (k = 0; k < SET_N; k++)
        if (set[k][0]) nmzp_jw_kstr(w, settings_name(k), set[k]);
    nmzp_jw_end_obj(w);
}

static void settings_read(const nmzp_json *o, char set[SET_N][64]) {
    size_t i;
    if (!o || o->type != NMZP_JSON_OBJECT) return;
    for (i = 0; i < o->n; i++) {
        int k = settings_key(o->items[i]->key);
        if (k >= 0 && nmzp_json_str(o->items[i])) snprintf(set[k], 64, "%.63s", nmzp_json_str(o->items[i]));
    }
}

static int save(void) { /* lock held */
    nmzp_buf b;
    nmzp_jw w;
    int i, j, r;
    nmzp_buf_init(&b);
    nmzp_jw_init(&w, &b);
    nmzp_jw_obj(&w);
    nmzp_jw_kint(&w, "version", 1);
    hexkey(&w, "secret", g_secret, 32);
    nmzp_jw_key(&w, "imported_tokens");
    nmzp_jw_arr(&w);
    for (i = 0; i < g_nimp; i++) nmzp_jw_str(&w, g_imported[i]);
    nmzp_jw_end_arr(&w);
    nmzp_jw_key(&w, "users");
    nmzp_jw_arr(&w);
    for (i = 0; i < g_nu; i++) {
        const a_user *u = &g_users[i];
        nmzp_jw_obj(&w);
        nmzp_jw_kstr(&w, "name", u->name);
        nmzp_jw_kbool(&w, "admin", u->admin);
        nmzp_jw_kint(&w, "created", u->created);
        nmzp_jw_kstr(&w, "default_project", u->default_project);
        if (u->has_pw) {
            hexkey(&w, "salt", u->salt, 16);
            nmzp_jw_kint(&w, "iterations", (long long)u->iterations);
            hexkey(&w, "stored_key", u->stored_key, 32);
            hexkey(&w, "server_key", u->server_key, 32);
        }
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_end_arr(&w);
    nmzp_jw_key(&w, "tokens");
    nmzp_jw_arr(&w);
    for (i = 0; i < g_nt; i++) {
        const a_token *t = &g_tokens[i];
        char perms[32];
        nmzp_jw_obj(&w);
        nmzp_jw_kstr(&w, "user", t->user);
        nmzp_jw_kstr(&w, "name", t->name);
        auth_perms_text(t->perms, perms, sizeof perms);
        nmzp_jw_kstr(&w, "scope", perms);
        hexkey(&w, "key", t->key, 32);
        nmzp_jw_kint(&w, "created", t->created);
        nmzp_jw_kint(&w, "expires", t->expires);
        nmzp_jw_kint(&w, "last_used", t->last_used);
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_end_arr(&w);
    nmzp_jw_key(&w, "projects");
    nmzp_jw_arr(&w);
    for (i = 0; i < g_np; i++) {
        a_project *p = &g_projects[i];
        nmzp_jw_obj(&w);
        nmzp_jw_kstr(&w, "name", p->name);
        nmzp_jw_kstr(&w, "owner", p->owner);
        nmzp_jw_kint(&w, "created", p->created);
        if (p->description) nmzp_jw_kstr(&w, "description", p->description); /* (round 6a; an older server ignores it) */
        nmzp_jw_key(&w, "members");
        nmzp_jw_arr(&w);
        for (j = 0; j < p->n_members; j++) {
            nmzp_jw_obj(&w);
            nmzp_jw_kstr(&w, "user", p->members[j].user);
            nmzp_jw_kstr(&w, "role", role_name(p->members[j].role));
            nmzp_jw_end_obj(&w);
        }
        nmzp_jw_end_arr(&w);
        settings_obj(&w, p->set);
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_end_arr(&w);
    nmzp_jw_key(&w, "user_settings");
    nmzp_jw_obj(&w);
    for (i = 0; i < g_nus; i++) {
        int k, any = 0;
        for (k = 0; k < SET_N; k++) any |= g_usets[i].set[k][0] != 0;
        if (!any) continue;
        nmzp_jw_key(&w, g_usets[i].name);
        nmzp_jw_obj(&w);
        for (k = 0; k < SET_N; k++)
            if (g_usets[i].set[k][0]) nmzp_jw_kstr(&w, settings_name(k), g_usets[i].set[k]);
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_end_obj(&w);
    nmzp_jw_end_obj(&w);
    nmzp_buf_str(&b, "\n");
    r = b.oom ? -1 : plat_write_file(g_srv.cfg.accounts_file, b.data, b.len);
    if (r) log_line(LOG_ERROR, "accounts", "file=%s message=%s", log_quote(g_srv.cfg.accounts_file), log_quote("cannot write"));
    nmzp_buf_free(&b);
    return r;
}

static int load(char *err, size_t errn) {
    size_t n, i, j;
    char *text, perr[200];
    nmzp_json *root;
    const nmzp_json *a;
    if (!plat_exists(g_srv.cfg.accounts_file)) return 1; /* none yet */
    if (!(text = plat_read_file(g_srv.cfg.accounts_file, SIZE_MAX, &n))) { /* (2.3.0: whole; it was at most 64 MiB) */
        snprintf(err, errn, "cannot read %s", g_srv.cfg.accounts_file);
        return -1;
    }
    root = nmzp_json_parse(text, n, 16, perr, sizeof perr);
    free(text);
    if (!root || root->type != NMZP_JSON_OBJECT || unhex_into(nmzp_json_get_str(root, "secret"), g_secret, 32)) {
        snprintf(err, errn, "%s is not an accounts file (%s)", g_srv.cfg.accounts_file, root ? "no secret" : perr);
        nmzp_json_free(root);
        return -1;
    }
    if ((a = nmzp_json_get(root, "imported_tokens")) && a->type == NMZP_JSON_ARRAY)
        for (i = 0; i < a->n; i++)
            if (nmzp_json_str(a->items[i]) && GROW(g_imported, g_nimp, 1)) {
                g_imported[g_nimp] = malloc(strlen(nmzp_json_str(a->items[i])) + 1);
                if (g_imported[g_nimp]) strcpy(g_imported[g_nimp++], nmzp_json_str(a->items[i]));
            }
    if ((a = nmzp_json_get(root, "users")) && a->type == NMZP_JSON_ARRAY)
        for (i = 0; i < a->n; i++) {
            const nmzp_json *o = a->items[i];
            a_user u;
            double d;
            int b = 0;
            memset(&u, 0, sizeof u);
            if (!nmzp_json_get_str(o, "name") || !name_valid(nmzp_json_get_str(o, "name"))) continue;
            snprintf(u.name, sizeof u.name, "%s", nmzp_json_get_str(o, "name"));
            if (nmzp_json_get_bool(o, "admin", &b)) u.admin = b;
            if (nmzp_json_get_num(o, "created", &d)) u.created = (long long)d;
            snprintf(u.default_project, sizeof u.default_project, "%s",
                     nmzp_json_get_str(o, "default_project") ? nmzp_json_get_str(o, "default_project") : "");
            if (!unhex_into(nmzp_json_get_str(o, "salt"), u.salt, 16) && nmzp_json_get_num(o, "iterations", &d) &&
                d >= 1 && d <= (double)NMZP_PW_MAX_ITERATIONS &&
                !unhex_into(nmzp_json_get_str(o, "stored_key"), u.stored_key, 32) &&
                !unhex_into(nmzp_json_get_str(o, "server_key"), u.server_key, 32)) {
                u.iterations = (uint32_t)d;
                u.has_pw = 1;
            }
            if (GROW(g_users, g_nu, 1)) g_users[g_nu++] = u;
        }
    if ((a = nmzp_json_get(root, "tokens")) && a->type == NMZP_JSON_ARRAY)
        for (i = 0; i < a->n; i++) {
            const nmzp_json *o = a->items[i];
            a_token t;
            double d;
            memset(&t, 0, sizeof t);
            if (!nmzp_json_get_str(o, "user") || !nmzp_json_get_str(o, "name") ||
                unhex_into(nmzp_json_get_str(o, "key"), t.key, 32) || !nmzp_json_get_str(o, "scope") ||
                auth_parse_perms(nmzp_json_get_str(o, "scope"), &t.perms))
                continue;
            snprintf(t.user, sizeof t.user, "%s", nmzp_json_get_str(o, "user"));
            if (!(t.name = dup_str(nmzp_json_get_str(o, "name")))) continue;
            if (nmzp_json_get_num(o, "created", &d)) t.created = (long long)d;
            if (nmzp_json_get_num(o, "expires", &d)) t.expires = (long long)d;
            if (nmzp_json_get_num(o, "last_used", &d)) t.last_used = (long long)d;
            nmzp_auth_key_id(t.key, t.kid);
            if (GROW(g_tokens, g_nt, 1)) g_tokens[g_nt++] = t;
            else free(t.name);
        }
    if ((a = nmzp_json_get(root, "projects")) && a->type == NMZP_JSON_ARRAY)
        for (i = 0; i < a->n; i++) {
            const nmzp_json *o = a->items[i], *m;
            a_project p;
            double d;
            memset(&p, 0, sizeof p);
            if (!nmzp_json_get_str(o, "name") || !name_valid(nmzp_json_get_str(o, "name"))) continue;
            snprintf(p.name, sizeof p.name, "%s", nmzp_json_get_str(o, "name"));
            snprintf(p.owner, sizeof p.owner, "%s", nmzp_json_get_str(o, "owner") ? nmzp_json_get_str(o, "owner") : "");
            if (nmzp_json_get_num(o, "created", &d)) p.created = (long long)d;
            if (nmzp_json_get_str(o, "description") && *nmzp_json_get_str(o, "description"))
                p.description = dup_str(nmzp_json_get_str(o, "description"));
            if ((m = nmzp_json_get(o, "members")) && m->type == NMZP_JSON_ARRAY && m->n)
                for (j = 0; j < m->n; j++) {
                    const char *mu = nmzp_json_get_str(m->items[j], "user");
                    int role = role_parse(nmzp_json_get_str(m->items[j], "role"));
                    if (!mu || !role || !GROW(p.members, p.n_members, 1)) continue;
                    snprintf(p.members[p.n_members].user, NAME_N, "%s", mu);
                    p.members[p.n_members++].role = role;
                }
            settings_read(nmzp_json_get(o, "settings"), p.set);
            if (GROW(g_projects, g_np, 1)) g_projects[g_np++] = p;
            else free(p.members), free(p.description);
        }
    if ((a = nmzp_json_get(root, "user_settings")) && a->type == NMZP_JSON_OBJECT)
        for (i = 0; i < a->n; i++) {
            a_uset *us = find_uset(a->items[i]->key, 1);
            if (us) settings_read(a->items[i], us->set);
        }
    nmzp_json_free(root);
    return 0;
}

/* --------------------------------------------------- projects, inside */

/* a new project (lock held): 0 = ok */
static int add_project(const char *name, const char *owner) {
    a_project *p;
    if (find_project(name) || !GROW(g_projects, g_np, 1)) return -1;
    p = &g_projects[g_np++];
    memset(p, 0, sizeof *p);
    snprintf(p->name, sizeof p->name, "%s", name);
    snprintf(p->owner, sizeof p->owner, "%s", owner ? owner : "");
    p->created = nmzp_now();
    if (owner && *owner && GROW(p->members, 0, 1)) {
        snprintf(p->members[0].user, sizeof p->members[0].user, "%s", owner);
        p->members[0].role = ROLE_OWNER;
        p->n_members = 1;
    }
    return 0;
}

static int set_member(a_project *p, const char *who, int role) { /* lock held */
    a_member *m = find_member(p, who);
    if (m) {
        m->role = role;
        return 0;
    }
    if (!GROW(p->members, p->n_members, 1)) return -1;
    snprintf(p->members[p->n_members].user, NAME_N, "%s", who);
    p->members[p->n_members++].role = role;
    return 0;
}

/* a free project name for a user's own project: NAME, NAME-2, ... (lock held); NAME cut to 52 bytes leaves room for
   any "-K" in the 64 */
static void free_project_name(const char *base, char *out, size_t n) {
    int k, room = store_name_room('p');
    snprintf(out, n, "%s", base);
    for (k = 2; find_project(out) && k < INT_MAX; k++) { /* (2.3.0: past 999 too) */
        char suffix[16];
        int keep;
        snprintf(suffix, sizeof suffix, "-%d", k);
        keep = room - (int)strlen(suffix); /* (2.3.0) the name cut only as far as its folder needs: it was cut at 52 */
        snprintf(out, n, "%.*s%s", keep > 1 ? keep : 1, base, suffix);
    }
}

/* ------------------------------------------------------------ start */

/* each tokens-file entry not yet imported becomes a user of "default"
 * (its token one of the user's API tokens, its permissions its role) */
static void import_tokens(void) { /* lock held */
    int i, n = auth_count(), changed = 0;
    a_project *def = find_project(DEFAULT_PROJECT);
    for (i = 0; i < n; i++) {
        char name[NAME_N];
        unsigned perms;
        unsigned char key[32];
        int k, done = 0;
        if (auth_entry(i, name, sizeof name, &perms, key)) continue;
        for (k = 0; k < g_nimp; k++) done |= !strcmp(g_imported[k], name);
        if (done || !name_valid(name)) continue;
        if (!find_user(name) && GROW(g_users, g_nu, 1)) {
            a_user *u = &g_users[g_nu++];
            memset(u, 0, sizeof *u);
            snprintf(u->name, sizeof u->name, "%s", name);
            u->admin = (perms & PERM_ADMIN) != 0;
            u->created = nmzp_now();
            snprintf(u->default_project, sizeof u->default_project, "%s", DEFAULT_PROJECT);
        }
        if (GROW(g_tokens, g_nt, 1)) {
            a_token *t = &g_tokens[g_nt];
            memset(t, 0, sizeof *t);
            snprintf(t->user, sizeof t->user, "%s", name);
            if ((t->name = dup_str("imported")) != NULL) g_nt++;
            t->perms = perms;
            memcpy(t->key, key, 32);
            nmzp_auth_key_id(t->key, t->kid);
            t->created = nmzp_now();
        }
        if (def && strcmp(def->owner, name))
            set_member(def, name, perms & PERM_ADMIN ? ROLE_OWNER : perms & PERM_TRAIN ? ROLE_TRAINER : ROLE_READER);
        if (GROW(g_imported, g_nimp, 1) && (g_imported[g_nimp] = malloc(strlen(name) + 1)) != NULL)
            strcpy(g_imported[g_nimp++], name);
        audit_line("token_imported", "user=%s permissions=%s", log_quote(name), perms & PERM_ADMIN ? "admin" : perms & PERM_TRAIN ? "train" : "read");
        log_line(LOG_INFO, "accounts", "user=%s message=%s", log_quote(name),
                 log_quote("imported from the tokens file: its token keeps working, in the project default"));
        changed = 1;
    }
    if (changed) save();
}

int accounts_init(char *err, size_t errn) {
    int r, i;
    {
        char dir[CFG_PATH];
        snprintf(dir, sizeof dir, "%s", g_srv.cfg.accounts_file);
        plat_dirname(dir);
        if (dir[0] && plat_mkdirs(dir)) {
            snprintf(err, errn, "cannot create the directory of %s", g_srv.cfg.accounts_file);
            return -1;
        }
    }
    plat_lock(&g_mu);
    r = g_loaded ? 0 : load(err, errn);
    if (r < 0) {
        plat_unlock(&g_mu);
        return -1;
    }
    if (r == 1 && nmzp_random(g_secret, sizeof g_secret)) {
        plat_unlock(&g_mu);
        snprintf(err, errn, "the system's random generator failed");
        return -1;
    }
    g_loaded = 1;
    if (!find_project(DEFAULT_PROJECT)) { /* the project every store has: the data from before projects */
        const char *owner = "";
        for (i = 0; i < g_nu; i++)
            if (g_users[i].admin) {
                owner = g_users[i].name;
                break;
            }
        add_project(DEFAULT_PROJECT, owner);
        r = 1;
    } else if (!find_project(DEFAULT_PROJECT)->owner[0]) { /* tokens mode before: the first admin owns it now */
        for (i = 0; i < g_nu; i++)
            if (g_users[i].admin) {
                a_project *d = find_project(DEFAULT_PROJECT);
                snprintf(d->owner, sizeof d->owner, "%s", g_users[i].name);
                set_member(d, g_users[i].name, ROLE_OWNER);
                r = 1;
                break;
            }
    }
    if (accounts_users_mode()) {
        if (!count_admins()) {
            plat_unlock(&g_mu);
            snprintf(err, errn,
                     "[auth] mode = %s needs an admin account first: run `neuromz-server --create-admin NAME` (the "
                     "password is read from the terminal or standard input)",
                     g_srv.cfg.mode);
            return -1;
        }
        import_tokens();
    }
    if (r == 1) save();
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "accounts", "mode=%s users=%d tokens=%d projects=%d file=%s", g_srv.cfg.mode, g_nu, g_nt, g_np,
             log_quote(g_srv.cfg.accounts_file));
    return 0;
}

typedef struct fail_rec fail_rec;
static fail_rec *g_fail; /* the failures, locks (below) */
static int g_nfail;
static plat_mutex g_fail_mu = PLAT_MUTEX_INIT;

void accounts_shutdown(void) {
    int i;
    plat_lock(&g_mu);
    for (i = 0; i < g_np; i++) free(g_projects[i].members), free(g_projects[i].description);
    for (i = 0; i < g_nimp; i++) free(g_imported[i]);
    for (i = 0; i < g_nt; i++) free(g_tokens[i].name);
    free(g_projects);
    free(g_users);
    free(g_tokens);
    free(g_usets);
    free(g_imported);
    g_projects = NULL, g_users = NULL, g_tokens = NULL, g_usets = NULL, g_imported = NULL;
    g_np = g_nu = g_nt = g_nus = g_nimp = 0;
    g_loaded = 0;
    memset(g_secret, 0, sizeof g_secret);
    plat_unlock(&g_mu);
    plat_lock(&g_fail_mu);
    free(g_fail);
    g_fail = NULL;
    g_nfail = 0;
    plat_unlock(&g_fail_mu);
}

int accounts_create_admin(const char *name, const char *password, char *err, size_t errn) {
    a_user *u;
    int r, created = 0;
    if (!nmzp_name_valid(name)) {
        snprintf(err, errn, "'%s' is not a valid user name (A-Z a-z 0-9 . _ -, PROTOCOL §1)", name);
        return -1;
    }
    { /* (2.3.0) any length the file system takes for their project's folder: it was 64 */
        api_error le = {0};
        if (store_name_check("user", name, &le)) {
            snprintf(err, errn, "%s", api_error_text(&le));
            api_error_clear(&le);
            return -1;
        }
    }
    if (strlen(password) < 8) {
        snprintf(err, errn, "the password needs at least 8 characters");
        return -1;
    }
    plat_lock(&g_mu);
    r = g_loaded ? 0 : load(err, errn);
    if (r < 0) {
        plat_unlock(&g_mu);
        return -1;
    }
    if (r == 1 && nmzp_random(g_secret, sizeof g_secret)) {
        plat_unlock(&g_mu);
        snprintf(err, errn, "the system's random generator failed");
        return -1;
    }
    g_loaded = 1;
    if (!(u = find_user(name))) {
        if (!GROW(g_users, g_nu, 1)) {
            plat_unlock(&g_mu);
            snprintf(err, errn, "out of memory");
            return -1;
        }
        u = &g_users[g_nu++];
        memset(u, 0, sizeof *u);
        snprintf(u->name, sizeof u->name, "%s", name);
        u->created = nmzp_now();
        created = 1;
    }
    u->admin = 1;
    if (nmzp_random(u->salt, sizeof u->salt)) {
        plat_unlock(&g_mu);
        snprintf(err, errn, "the system's random generator failed");
        return -1;
    }
    {
        nmzp_pw_key k;
        u->iterations = (uint32_t)g_srv.cfg.password_iterations;
        nmzp_pw_keys(password, strlen(password), u->salt, 16, u->iterations, &k);
        memcpy(u->stored_key, k.stored_key, 32);
        memcpy(u->server_key, k.server_key, 32);
        memset(&k, 0, sizeof k);
        u->has_pw = 1;
    }
    if (!find_project(DEFAULT_PROJECT)) add_project(DEFAULT_PROJECT, name);
    if (!find_project(DEFAULT_PROJECT)->owner[0]) {
        snprintf(find_project(DEFAULT_PROJECT)->owner, NAME_N, "%s", name);
        set_member(find_project(DEFAULT_PROJECT), name, ROLE_OWNER);
    }
    if (!u->default_project[0]) { /* an admin works in "default" unless told otherwise */
        snprintf(u->default_project, sizeof u->default_project, "%s", DEFAULT_PROJECT);
        set_member(find_project(DEFAULT_PROJECT), name, ROLE_OWNER);
    }
    r = save();
    plat_unlock(&g_mu);
    if (r) {
        snprintf(err, errn, "cannot write %s", g_srv.cfg.accounts_file);
        return -1;
    }
    audit_line(created ? "admin_created" : "admin_password", "user=%s via=--create-admin", log_quote(name));
    return 0;
}

/* -------------------------------------------------- login (§5.5, §6.2) */

static void fake(const char *name, const char *label, unsigned char *out, size_t n) {
    unsigned char mac[32];
    nmzp_hmac h;
    nmzp_hmac_init(&h, g_secret, 32);
    nmzp_hmac_update(&h, label, strlen(label));
    nmzp_hmac_update(&h, name, strlen(name));
    nmzp_hmac_final(&h, mac);
    memcpy(out, mac, n);
}

void accounts_challenge(const char *name, unsigned char salt[16], uint32_t *iterations) {
    a_user *u;
    plat_lock(&g_mu);
    u = find_user(name);
    if (u && u->has_pw) {
        memcpy(salt, u->salt, 16);
        *iterations = u->iterations;
    } else { /* an unknown name, or one without a password: the same answer every time */
        fake(name, "neuromz fake salt", salt, 16);
        *iterations = (uint32_t)g_srv.cfg.password_iterations;
    }
    plat_unlock(&g_mu);
}

/* (2.3.0) a session's token name (user.token), kept for the process's life: a session's user is copied into its
 * requests and jobs, so the name outlives the token's record (a token deleted while its session lasts) */
static const char *token_name(const char *name) {
    static plat_mutex mu = PLAT_MUTEX_INIT;
    static char **names;
    static size_t n;
    const char *r = NULL;
    size_t i;
    plat_lock(&mu);
    for (i = 0; i < n && !r; i++)
        if (!strcmp(names[i], name)) r = names[i];
    if (!r) {
        char **nn = realloc(names, (n + 1) * sizeof *nn);
        if (nn && (nn[n] = dup_str(name)) != NULL) r = nn[n++];
        if (nn) names = nn;
    }
    plat_unlock(&mu);
    return r;
}

static void fill_user(const a_user *a, unsigned perms, const char *via, const char *token, user *u) {
    memset(u, 0, sizeof *u);
    snprintf(u->name, sizeof u->name, "%s", a->name);
    u->perms = perms & (a->admin ? (PERM_READ | PERM_TRAIN | PERM_ADMIN) : (PERM_READ | PERM_TRAIN));
    if (!u->perms) u->perms = PERM_READ;
    snprintf(u->via, sizeof u->via, "%s", via);
    u->token = token ? token_name(token) : NULL;
    snprintf(u->project, sizeof u->project, "%s", a->default_project[0] ? a->default_project : DEFAULT_PROJECT);
}

int accounts_check_password(const char *name, const unsigned char ns[32], const unsigned char nc[32],
                            const unsigned char proof[32], user *u, unsigned char server_key[32]) {
    a_user *a;
    unsigned char salt[16], stored[32];
    uint32_t it;
    int known, ok;
    plat_lock(&g_mu);
    a = find_user(name);
    known = a && a->has_pw;
    if (known) {
        memcpy(salt, a->salt, 16);
        memcpy(stored, a->stored_key, 32);
        it = a->iterations;
    } else { /* the same work for a name that cannot log in: a StoredKey nobody has a preimage of */
        fake(name, "neuromz fake salt", salt, 16);
        fake(name, "neuromz fake key", stored, 32);
        it = (uint32_t)g_srv.cfg.password_iterations;
    }
    ok = nmzp_pw_check(stored, ns, nc, salt, 16, it, name, proof) && known;
    if (ok) {
        fill_user(a, PERM_READ | PERM_TRAIN | PERM_ADMIN, "password", NULL, u);
        memcpy(server_key, a->server_key, 32);
    }
    plat_unlock(&g_mu);
    return ok;
}

int accounts_check_token(const unsigned char key_id[8], const unsigned char ns[32], const unsigned char nc[32],
                         const unsigned char proof[32], user *u, unsigned char key[32]) {
    int i, found = -1;
    long long now = nmzp_now();
    plat_lock(&g_mu);
    for (i = 0; i < g_nt; i++) { /* every entry, no early exit (as auth.c does) */
        unsigned char expect[32];
        int ok;
        if (!nmzp_ct_equal(key_id, g_tokens[i].kid, 8)) continue;
        nmzp_auth_proof(g_tokens[i].key, 0, ns, nc, expect);
        ok = nmzp_ct_equal(expect, proof, 32) && (!g_tokens[i].expires || g_tokens[i].expires > now);
        found = ok && found < 0 ? i : found;
    }
    if (found >= 0) {
        a_token *t = &g_tokens[found];
        a_user *a = find_user(t->user);
        if (!a) {
            found = -1;
        } else {
            fill_user(a, t->perms, "hmac-sha256", t->name, u);
            memcpy(key, t->key, 32);
            t->last_used = now; /* written with the next change: not worth a write per login */
        }
    }
    plat_unlock(&g_mu);
    return found >= 0;
}

/* --------------------------------------------------- failures, locks */

struct fail_rec {
    char key[NAME_X]; /* "u:" or "ip:" and a valid name (it fits NAME_N) or an address (at most 63) */
    int count, lockouts;
    long long first, until, last;
};
/* (2.3.0) g_fail: [auth] failure_records of them (it was 1024, fixed): when all are taken, the oldest goes */

static fail_rec *fail_find(const char *key, int create) { /* g_fail_mu held */
    int i, oldest = 0;
    if (!g_fail) {
        if (!create || !(g_fail = calloc((size_t)g_srv.cfg.failure_records, sizeof *g_fail))) return NULL;
        g_nfail = g_srv.cfg.failure_records;
    }
    for (i = 0; i < g_nfail; i++) {
        if (g_fail[i].key[0] && !strcmp(g_fail[i].key, key)) return &g_fail[i];
        if (g_fail[i].last < g_fail[oldest].last) oldest = i;
    }
    if (!create) return NULL;
    memset(&g_fail[oldest], 0, sizeof g_fail[oldest]);
    snprintf(g_fail[oldest].key, sizeof g_fail[oldest].key, "%s", key);
    return &g_fail[oldest];
}

int accounts_locked(const char *name, const char *ip, int64_t *retry_after) {
    char k[NAME_X];
    long long now = nmzp_now(), until = 0;
    fail_rec *f;
    plat_lock(&g_fail_mu);
    if (name && *name) {
        snprintf(k, sizeof k, "u:%.80s", name);
        if ((f = fail_find(k, 0)) && f->until > now) until = f->until;
    }
    snprintf(k, sizeof k, "ip:%.80s", ip ? ip : "");
    if ((f = fail_find(k, 0)) && f->until > now && f->until > until) until = f->until;
    plat_unlock(&g_fail_mu);
    if (retry_after) *retry_after = until > now ? (int64_t)(until - now) : 0;
    return until > now;
}

static void fail_one(const char *key, int max) { /* g_fail_mu held */
    long long now = nmzp_now();
    fail_rec *f = fail_find(key, 1);
    long long window = (long long)g_srv.cfg.lockout_s * 2;
    if (!f) return; /* out of memory: not counted */
    if (now - f->first > window) f->count = 0, f->first = now; /* the window: twice the lockout */
    if (!f->count) f->first = now;
    f->count++;
    f->last = now;
    if (f->count >= max) {
        long long d = g_srv.cfg.lockout_s, cap = g_srv.cfg.max_lockout_s; /* (2.3.0: the cap was a day, fixed) */
        int k;
        for (k = 0; k < f->lockouts && d < cap; k++) d *= 2; /* doubling for each lockout in a row */
        if (d > cap) d = cap;
        f->until = now + d;
        f->lockouts++;
        f->count = 0;
        audit_line("locked", "what=%s seconds=%lld", log_quote(key), d);
    }
}

void accounts_failed(const char *name, const char *ip) {
    char k[NAME_X];
    plat_lock(&g_fail_mu);
    if (name && *name) {
        snprintf(k, sizeof k, "u:%.80s", name);
        fail_one(k, g_srv.cfg.max_failures);
    }
    snprintf(k, sizeof k, "ip:%.80s", ip ? ip : "");
    fail_one(k, g_srv.cfg.ip_max_failures);
    plat_unlock(&g_fail_mu);
}

void accounts_succeeded(const char *name, const char *ip) {
    char k[NAME_X];
    fail_rec *f;
    plat_lock(&g_fail_mu);
    if (name && *name) {
        snprintf(k, sizeof k, "u:%.80s", name);
        if ((f = fail_find(k, 0))) f->count = 0, f->lockouts = 0;
    }
    (void)ip; /* an address's failures count on: one good login must not hide a guessing run */
    plat_unlock(&g_fail_mu);
}

/* ----------------------------------------------------------- audit */

static plat_mutex g_audit_mu = PLAT_MUTEX_INIT;

void audit_line(const char *event, const char *fmt, ...) {
    char small[1200], *body = small, ts[32];
    va_list ap;
    int len;
    va_start(ap, fmt);
    len = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (len >= (int)sizeof small && (body = malloc((size_t)len + 1)) != NULL) { /* (2.3.0) whole: it was cut */
        va_start(ap, fmt);
        vsnprintf(body, (size_t)len + 1, fmt, ap);
        va_end(ap);
    } else if (!body) {
        body = small;
    }
    log_line(LOG_INFO, "audit", "action=%s %s", event, body);
    if (!g_srv.cfg.audit_file[0]) {
        if (body != small) free(body);
        return;
    }
    nmzp_time_rfc3339(nmzp_now(), ts);
    plat_lock(&g_audit_mu);
    {
        FILE *f = plat_fopen(g_srv.cfg.audit_file, "ab");
        if (f) {
            fprintf(f, "ts=%s action=%s %s\n", ts, event, body);
            fclose(f);
        }
    }
    plat_unlock(&g_audit_mu);
    if (body != small) free(body);
}

/* ------------------------------------------------------------- roles */

static unsigned legacy_role(unsigned perms) {
    return perms & PERM_ADMIN ? ROLE_OWNER : perms & PERM_TRAIN ? ROLE_TRAINER : ROLE_READER;
}

int accounts_role(const char *project, const user *u) {
    int role = ROLE_NONE;
    a_project *p;
    if (!project || !name_valid(project)) return ROLE_NONE;
    plat_lock(&g_mu);
    p = find_project(project);
    if (p) {
        if (u->perms & PERM_ADMIN) role = ROLE_OWNER;
        else if (!accounts_users_mode() || u->legacy) role = strcmp(project, DEFAULT_PROJECT) ? ROLE_NONE : (int)legacy_role(u->perms);
        else {
            a_member *m = find_member(p, u->name);
            role = m ? m->role : ROLE_NONE;
        }
    }
    plat_unlock(&g_mu);
    /* the session's scope caps the role: a read token reads, even in its owner's project */
    if (role > ROLE_READER && !(u->perms & PERM_TRAIN)) role = ROLE_READER;
    return role;
}

int accounts_project_exists(const char *project) {
    int r;
    plat_lock(&g_mu);
    r = find_project(project) != NULL;
    plat_unlock(&g_mu);
    return r;
}

void accounts_project_owner(const char *project, char *owner, size_t n) {
    a_project *p;
    plat_lock(&g_mu);
    p = find_project(project);
    snprintf(owner, n, "%s", p ? p->owner : "");
    plat_unlock(&g_mu);
}

void accounts_setting_get(int level, const char *target, int k, char *v, size_t n) {
    v[0] = '\0';
    if (k < 0 || k >= SET_N || !target) return;
    plat_lock(&g_mu);
    if (level == 1) {
        a_project *p = find_project(target);
        if (p) snprintf(v, n, "%s", p->set[k]);
    } else {
        a_uset *us = find_uset(target, 0);
        if (us) snprintf(v, n, "%s", us->set[k]);
    }
    plat_unlock(&g_mu);
}

void accounts_each_project(const user *u, void (*fn)(const char *project, void *ud), void *ud) {
    int i, n;
    char (*names)[NAME_N];
    plat_lock(&g_mu);
    n = g_np;
    names = calloc((size_t)(n ? n : 1), sizeof *names);
    for (i = 0; names && i < n; i++) snprintf(names[i], NAME_N, "%s", g_projects[i].name);
    plat_unlock(&g_mu);
    for (i = 0; names && i < n; i++)
        if (accounts_role(names[i], u)) fn(names[i], ud);
    free(names);
}

/* =================================================== the operations */

static int need_users(api_error *e) {
    return accounts_users_mode()
               ? 0
               : api_fail(e, NMZP_E_FORBIDDEN, "this server authenticates with its tokens file only ([auth] mode = tokens): "
                                               "users and projects need mode users or both");
}

static int is_admin(const request *rq) { return (rq->u.perms & PERM_ADMIN) != 0; }

/* paging over names (sorted): limit (1 or more, a page of [limits] max_page at most, default 100 or max_page when
 * smaller; 2.3.0: max_page was 1000, fixed, and a larger limit refused) and cursor of the request; (round 5e) a
 * client of round 4a or older (no wide_sizes) keeps a page of up to 1000, as api.c's lists */
static int page_args(const request *rq, int64_t *limit, const char **cursor, api_error *e) {
    int64_t most = g_srv.cfg.max_page;
    long long l = 100;
    const nmzp_val *c = nmzp_get(rq->args, "cursor");
    if (!conn_wide_sizes(rq->conn) && most < MAX_PAGE_LEAST) most = MAX_PAGE_LEAST;
    else if (l > most) l = (long long)most;
    if (nmzp_get(rq->args, "limit") && (!nmzp_get_int(rq->args, "limit", &l) || l < 1))
        return api_fail(e, NMZP_E_BAD_REQUEST, "limit is 1 or more (a page holds up to %lld here)", (long long)most);
    if (!nmzp_is_nil(c) && !nmzp_str(c)) return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is a str (an answer's \"next\")");
    if (l > most) l = (long long)most; /* (round 5e) the server's page: the rest follows "next" */
    *limit = (int64_t)l;
    *cursor = nmzp_str(c);
    return 0;
}

static int cmp_names(const void *a, const void *b) { return strcmp((const char *)a, (const char *)b); }

/* -------------------------------------------------------------- users */

static void user_object(const a_user *a, nmzp_mw *w) { /* lock held */
    int i, nt = 0;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", a->name);
    nmzp_mw_kbool(w, "admin", a->admin);
    nmzp_mw_kbool(w, "password", a->has_pw);
    nmzp_mw_kint(w, "created", a->created);
    nmzp_mw_kstr(w, "default_project", a->default_project[0] ? a->default_project : DEFAULT_PROJECT);
    nmzp_mw_key(w, "projects");
    nmzp_mw_arr(w);
    for (i = 0; i < g_np; i++) {
        a_member *m = find_member(&g_projects[i], a->name);
        if (!m) continue;
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "name", g_projects[i].name);
        nmzp_mw_kstr(w, "role", role_name(m->role));
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    for (i = 0; i < g_nt; i++) nt += !strcmp(g_tokens[i].user, a->name);
    nmzp_mw_kint(w, "tokens", nt);
    nmzp_mw_end_map(w);
}

/* the verifier of users.create / users.passwd (salt, iterations, stored_key, server_key): 1 = present, -1 = bad */
static int read_verifier(const request *rq, a_user *a, api_error *e) {
    size_t sn = 0, kn = 0, vn = 0;
    const unsigned char *salt = nmzp_bin(nmzp_get(rq->args, "salt"), &sn);
    const unsigned char *sk = nmzp_bin(nmzp_get(rq->args, "stored_key"), &kn);
    const unsigned char *vk = nmzp_bin(nmzp_get(rq->args, "server_key"), &vn);
    long long it = 0;
    if (!salt && !sk && !vk) return 0;
    if (!salt || sn != 16 || !sk || kn != 32 || !vk || vn != 32 || !nmzp_get_int(rq->args, "iterations", &it))
        return api_fail(e, NMZP_E_BAD_REQUEST,
                        "a password is set by its verifier: salt (bin, 16 bytes), iterations (int), stored_key and "
                        "server_key (bin, 32 bytes each), computed by the client from the password"),
               -1;
    if (it < g_srv.cfg.password_iterations || it > (long long)NMZP_PW_MAX_ITERATIONS)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "this server takes %d to %lld PBKDF2 iterations, got %lld",
                        g_srv.cfg.password_iterations, (long long)NMZP_PW_MAX_ITERATIONS, it),
               -1;
    memcpy(a->salt, salt, 16);
    memcpy(a->stored_key, sk, 32);
    memcpy(a->server_key, vk, 32);
    a->iterations = (uint32_t)it;
    a->has_pw = 1;
    return 1;
}

int op_users_list(request *rq, nmzp_mw *w, api_error *e) {
    int64_t limit;
    const char *cursor;
    int i, n = 0, shown = 0;
    char (*names)[NAME_N];
    if (need_users(e) || page_args(rq, &limit, &cursor, e)) return -1;
    if (!is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "listing users is for admins");
    plat_lock(&g_mu);
    names = calloc((size_t)(g_nu ? g_nu : 1), sizeof *names);
    for (i = 0; names && i < g_nu; i++) snprintf(names[n++], NAME_N, "%s", g_users[i].name);
    if (names) qsort(names, (size_t)n, sizeof *names, cmp_names);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (i = 0; names && i < n; i++) {
        if (cursor && strcmp(names[i], cursor) <= 0) continue;
        if (shown == limit) break;
        user_object(find_user(names[i]), w);
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", names && i < n && shown == limit ? names[i - 1] : NULL);
    nmzp_mw_kint(w, "total", n);
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    free(names);
    return 0;
}

int op_users_describe(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name");
    a_user *a;
    if (need_users(e)) return -1;
    if (!name) name = rq->u.name;
    if (strcmp(name, rq->u.name) && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "only admins describe other users");
    plat_lock(&g_mu);
    a = find_user(name);
    if (a) user_object(a, w);
    plat_unlock(&g_mu);
    return a ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no user named '%s'", name);
}

int op_users_create(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name");
    a_user a;
    int admin = 0, r;
    char proj[NAME_N];
    if (need_users(e)) return -1;
    if (!is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "creating users is for admins");
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str) is required");
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid user name: a name has letters, digits, '.', '_' and '-', starts with a letter or digit, does not end with '.' and is not a device name such as con or nul", name);
    if (store_name_check("user", name, e)) return -1; /* (2.3.0) any length the file system takes: it was 64 */
    memset(&a, 0, sizeof a);
    snprintf(a.name, sizeof a.name, "%s", name);
    nmzp_get_bool(rq->args, "admin", &admin);
    a.admin = admin;
    a.created = nmzp_now();
    if (read_verifier(rq, &a, e) < 0) return -1;
    plat_lock(&g_mu);
    if (find_user(name)) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_CONFLICT, "a user named '%s' exists", name);
    }
    free_project_name(name, proj, sizeof proj); /* every user has a project of their own */
    r = add_project(proj, name) || !GROW(g_users, g_nu, 1);
    if (!r) {
        snprintf(a.default_project, sizeof a.default_project, "%s", proj);
        g_users[g_nu++] = a;
        r = save();
        user_object(&g_users[g_nu - 1], w);
    }
    plat_unlock(&g_mu);
    if (r) return api_fail(e, NMZP_E_INTERNAL, "cannot store the user");
    audit_line("user_created", "by=%s user=%s admin=%d password=%d project=%s", log_quote(rq->u.name), log_quote(name), admin,
               a.has_pw, log_quote(proj));
    return 0;
}

int op_users_passwd(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name");
    a_user v, *a;
    int r = 0; /* set when the user is found (MSVC C4701 cannot see that) */
    if (need_users(e)) return -1;
    if (!name) name = rq->u.name;
    if (strcmp(name, rq->u.name) ? !is_admin(rq) : (!is_admin(rq) && strcmp(rq->u.via, "password")))
        return api_fail(e, NMZP_E_FORBIDDEN,
                        strcmp(name, rq->u.name) ? "only admins set other users' passwords"
                                                 : "a password is changed from a session that logged in with it (or by an admin)");
    memset(&v, 0, sizeof v);
    if (read_verifier(rq, &v, e) <= 0) return v.has_pw ? -1 : (e->code ? -1 : api_fail(e, NMZP_E_BAD_REQUEST, "the new password's verifier is required"));
    plat_lock(&g_mu);
    a = find_user(name);
    if (a) {
        memcpy(a->salt, v.salt, 16);
        memcpy(a->stored_key, v.stored_key, 32);
        memcpy(a->server_key, v.server_key, 32);
        a->iterations = v.iterations;
        a->has_pw = 1;
        r = save();
        user_object(a, w);
    }
    plat_unlock(&g_mu);
    if (!a) return api_fail(e, NMZP_E_NOT_FOUND, "no user named '%s'", name);
    if (r) return api_fail(e, NMZP_E_INTERNAL, "cannot store the password");
    audit_line("password_changed", "by=%s user=%s", log_quote(rq->u.name), log_quote(name));
    return 0;
}

int op_users_delete(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name");
    int i, j, r = 0;
    a_user *a;
    if (need_users(e)) return -1;
    if (!is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "deleting users is for admins");
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str) is required");
    plat_lock(&g_mu);
    a = find_user(name);
    if (!a) r = api_fail(e, NMZP_E_NOT_FOUND, "no user named '%s'", name);
    else if (a->admin && count_admins() == 1) r = api_fail(e, NMZP_E_CONFLICT, "'%s' is the last admin", name);
    if (!r) {
        /* their tokens go; their projects (and the data in them) pass to the admin who deletes them */
        for (i = 0; i < g_nt;)
            if (!strcmp(g_tokens[i].user, name)) {
                free(g_tokens[i].name);
                g_tokens[i] = g_tokens[--g_nt];
            } else {
                i++;
            }
        for (i = 0; i < g_np; i++) {
            a_project *p = &g_projects[i];
            for (j = 0; j < p->n_members;)
                if (!strcmp(p->members[j].user, name)) p->members[j] = p->members[--p->n_members];
                else j++;
            if (!strcmp(p->owner, name)) {
                snprintf(p->owner, sizeof p->owner, "%s", rq->u.name);
                set_member(p, rq->u.name, ROLE_OWNER);
            }
        }
        *a = g_users[--g_nu];
        r = save() ? api_fail(e, NMZP_E_INTERNAL, "cannot store the change") : 0;
    }
    plat_unlock(&g_mu);
    if (r) return -1;
    nmzp_mw_map(w);
    nmzp_mw_end_map(w);
    audit_line("user_deleted", "by=%s user=%s", log_quote(rq->u.name), log_quote(name));
    return 0;
}

/* ------------------------------------------------------------- tokens */

static void token_object(const a_token *t, nmzp_mw *w) {
    char perms[32], kid[17];
    auth_perms_text(t->perms, perms, sizeof perms);
    nmzp_hex(t->kid, 8, kid);
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "user", t->user);
    nmzp_mw_kstr(w, "name", t->name);
    nmzp_mw_kstr(w, "scope", perms);
    nmzp_mw_kstr(w, "key_id", kid);
    nmzp_mw_kint(w, "created", t->created);
    if (t->expires) nmzp_mw_kint(w, "expires", t->expires);
    else nmzp_mw_knil(w, "expires");
    if (t->last_used) nmzp_mw_kint(w, "last_used", t->last_used);
    else nmzp_mw_knil(w, "last_used");
    nmzp_mw_end_map(w);
}

/* the user a tokens.* request acts for: "user" (admin), else the caller */
static const char *token_owner(request *rq, api_error *e) {
    const char *who = nmzp_get_str(rq->args, "user");
    if (!who) return rq->u.name;
    if (strcmp(who, rq->u.name) && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "only admins manage other users' tokens"), NULL;
    return who;
}

int op_tokens_create(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *scope = nmzp_get_str(rq->args, "scope"), *who;
    size_t kn = 0;
    const unsigned char *key = nmzp_bin(nmzp_get(rq->args, "key"), &kn);
    long long hours = 0;
    a_token t;
    a_user *a;
    char token[80] = "";
    int i, r = 0;
    if (need_users(e) || !(who = token_owner(rq, e))) return -1;
    if (!name || !nmzp_name_valid(name)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a valid name) is required");
    memset(&t, 0, sizeof t);
    if (auth_parse_perms(scope ? scope : "train", &t.perms))
        return api_fail(e, NMZP_E_BAD_REQUEST, "scope is read, train or admin");
    /* (2.3.0) any number of hours (it was at most 876000, 100 years) */
    if (nmzp_get(rq->args, "expires_hours") &&
        (!nmzp_get_int(rq->args, "expires_hours", &hours) || hours < 1 || hours > (LLONG_MAX - nmzp_now()) / 3600))
        return api_fail(e, NMZP_E_BAD_REQUEST, "expires_hours is a whole number of hours, at least 1");
    if ((t.perms & PERM_TRAIN) && !(rq->u.perms & PERM_TRAIN))
        return api_fail(e, NMZP_E_FORBIDDEN, "a session of scope read makes read tokens only");
    if (key && kn == 32) {
        memcpy(t.key, key, 32); /* the client drew the token and sends its SHA-256: the token never travels */
    } else if (key) {
        return api_fail(e, NMZP_E_BAD_REQUEST, "key is the token's SHA-256 (bin, 32 bytes)");
    } else { /* the server draws it, and the answer carries it once */
        unsigned char rnd[24];
        char hex[49];
        if (nmzp_random(rnd, sizeof rnd)) return api_fail(e, NMZP_E_INTERNAL, "the random generator failed");
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(token, sizeof token, "nmz_%s", hex);
        nmzp_auth_key(token, strlen(token), t.key);
    }
    nmzp_auth_key_id(t.key, t.kid);
    snprintf(t.user, sizeof t.user, "%s", who);
    if (!(t.name = dup_str(name))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    t.created = nmzp_now();
    if (hours) t.expires = t.created + hours * 3600;
    plat_lock(&g_mu);
    a = find_user(who);
    if (!a) r = api_fail(e, NMZP_E_NOT_FOUND, "no user named '%s'", who);
    else if ((t.perms & PERM_ADMIN) && !a->admin) r = api_fail(e, NMZP_E_FORBIDDEN, "admin tokens are for admins");
    for (i = 0; !r && i < g_nt; i++)
        if (!strcmp(g_tokens[i].user, who) && !strcmp(g_tokens[i].name, name))
            r = api_fail(e, NMZP_E_CONFLICT, "%s has a token named '%s'", who, name);
        else if (nmzp_ct_equal(g_tokens[i].key, t.key, 32))
            r = api_fail(e, NMZP_E_CONFLICT, "that token is in use already");
    if (!r && !GROW(g_tokens, g_nt, 1)) r = api_fail(e, NMZP_E_INTERNAL, "out of memory");
    if (!r) {
        g_tokens[g_nt++] = t;
        if (save()) r = api_fail(e, NMZP_E_INTERNAL, "cannot store the token");
    } else {
        free(t.name);
    }
    if (!r) {
        nmzp_mw_map(w);
        nmzp_mw_key(w, "token");
        token_object(&t, w);
        if (token[0]) nmzp_mw_kstr(w, "secret", token);
        nmzp_mw_end_map(w);
    }
    plat_unlock(&g_mu);
    if (r) return -1;
    audit_line("token_created", "by=%s user=%s token=%s scope=%s expires=%lld", log_quote(rq->u.name), log_quote(who),
               log_quote(name), scope ? scope : "train", t.expires);
    return 0;
}

int op_tokens_list(request *rq, nmzp_mw *w, api_error *e) {
    const char *who = nmzp_get_str(rq->args, "user");
    int i, all = 0;
    if (need_users(e)) return -1;
    if (who && strcmp(who, rq->u.name) && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "only admins list other users' tokens");
    if (!who) who = rq->u.name;
    nmzp_get_bool(rq->args, "all", &all);
    if (all && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "\"all\" is for admins");
    plat_lock(&g_mu);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (i = 0; i < g_nt; i++)
        if (all || !strcmp(g_tokens[i].user, who)) token_object(&g_tokens[i], w);
    nmzp_mw_end_arr(w);
    nmzp_mw_knil(w, "next");
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    return 0;
}

int op_tokens_delete(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *who;
    int i, found = 0, r = 0;
    if (need_users(e) || !(who = token_owner(rq, e))) return -1;
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str) is required");
    plat_lock(&g_mu);
    for (i = 0; i < g_nt; i++)
        if (!strcmp(g_tokens[i].user, who) && !strcmp(g_tokens[i].name, name)) {
            free(g_tokens[i].name);
            g_tokens[i] = g_tokens[--g_nt];
            found = 1;
            break;
        }
    if (found && save()) r = -1;
    plat_unlock(&g_mu);
    if (!found) return api_fail(e, NMZP_E_NOT_FOUND, "%s has no token named '%s'", who, name);
    if (r) return api_fail(e, NMZP_E_INTERNAL, "cannot store the change");
    nmzp_mw_map(w);
    nmzp_mw_end_map(w);
    audit_line("token_deleted", "by=%s user=%s token=%s", log_quote(rq->u.name), log_quote(who), log_quote(name));
    return 0;
}

/* ------------------------------------------------------------ projects */

/* (usage first, outside the lock: the store may ask for settings, which take this lock) */
/* (round 6a: project-info) what the project object says of its use: computed before the lock */
typedef struct p_info {
    int have;
    store_use use;
    long long last_used;
} p_info;

static void p_info_of(const char *project, p_info *pi) {
    pi->last_used = store_project_info(project, &pi->use);
    pi->have = 1;
}

static void project_object(const a_project *p, const request *rq, const p_info *pi, nmzp_mw *w) { /* lock held */
    int i;
    long long usage = pi && pi->have ? store_use_total(&pi->use) : -1;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", p->name);
    nmzp_mw_kstr(w, "owner", p->owner[0] ? p->owner : NULL);
    nmzp_mw_kint(w, "created", p->created);
    nmzp_mw_kbool(w, "default", !strcmp(p->name, rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT));
    nmzp_mw_key(w, "members");
    nmzp_mw_arr(w);
    for (i = 0; i < p->n_members; i++) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "user", p->members[i].user);
        nmzp_mw_kstr(w, "role", role_name(p->members[i].role));
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    if (usage >= 0) nmzp_mw_kint(w, "usage", usage);
    else nmzp_mw_knil(w, "usage");
    if (pi && pi->have) { /* (round 6a: project-info) the use by kind ("the rest": jobs, uploads, imports) */
        nmzp_mw_key(w, "usage_detail");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "models", pi->use.models);
        nmzp_mw_kint(w, "client_models", pi->use.client_models);
        nmzp_mw_kint(w, "datasets", pi->use.datasets);
        nmzp_mw_kint(w, "jobs", pi->use.jobs);
        nmzp_mw_kint(w, "uploads", pi->use.uploads);
        nmzp_mw_kint(w, "imports", pi->use.imports);
        nmzp_mw_kint(w, "collections", pi->use.collections); /* (round 6d) */
        nmzp_mw_end_map(w);
        if (pi->last_used > 0) nmzp_mw_kint(w, "last_used", pi->last_used);
        else nmzp_mw_knil(w, "last_used");
    }
    nmzp_mw_kstr(w, "description", p->description); /* (NULL: nil) */
    nmzp_mw_end_map(w);
}

int op_projects_list(request *rq, nmzp_mw *w, api_error *e) {
    int64_t limit;
    const char *cursor;
    int i, n = 0, shown = 0;
    char (*names)[NAME_N];
    if (page_args(rq, &limit, &cursor, e)) return -1;
    plat_lock(&g_mu);
    names = calloc((size_t)(g_np ? g_np : 1), sizeof *names);
    for (i = 0; names && i < g_np; i++) snprintf(names[n++], NAME_N, "%s", g_projects[i].name);
    plat_unlock(&g_mu);
    if (names) qsort(names, (size_t)n, sizeof *names, cmp_names);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (i = 0; names && i < n; i++) {
        a_project *p;
        if ((cursor && strcmp(names[i], cursor) <= 0) || !accounts_role(names[i], &rq->u)) continue;
        if (shown == limit) break;
        {
            p_info pi;
            p_info_of(names[i], &pi);
            plat_lock(&g_mu);
            if ((p = find_project(names[i]))) project_object(p, rq, &pi, w);
        }
        plat_unlock(&g_mu);
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", names && i < n && shown == limit ? names[i - 1] : NULL);
    nmzp_mw_end_map(w);
    free(names);
    return 0;
}

int op_projects_describe(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name");
    a_project *p;
    p_info pi;
    if (!name) name = rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT;
    if (!accounts_role(name, &rq->u)) return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' (or not yours)", name);
    p_info_of(name, &pi);
    plat_lock(&g_mu);
    p = find_project(name);
    if (p) project_object(p, rq, &pi, w);
    plat_unlock(&g_mu);
    return p ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s'", name);
}

/* (round 6a: project-info) "description": a str (any length; "" or nil: none) */
static int description_arg(const request *rq, const char **out, int *given, api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, "description");
    *out = NULL;
    *given = v != NULL;
    if (nmzp_is_nil(v)) return 0;
    if (!nmzp_str(v) || strlen(nmzp_str(v)) != v->len)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"description\" is a str (\"\" or nil: none)");
    *out = *nmzp_str(v) ? nmzp_str(v) : NULL;
    return 0;
}

int op_projects_create(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *owner = nmzp_get_str(rq->args, "owner"), *desc;
    int r = 0, given;
    if (description_arg(rq, &desc, &given, e)) return -1;
    if (need_users(e)) return -1;
    if (!(rq->u.perms & PERM_TRAIN)) return api_fail(e, NMZP_E_FORBIDDEN, "a session of scope read creates no projects");
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str) is required");
    if (!nmzp_name_valid(name)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid project name: a name has letters, digits, '.', '_' and '-', starts with a letter or digit, does not end with '.' and is not a device name such as con or nul", name);
    if (store_name_check("project", name, e)) return -1; /* (2.3.0) any length its folder takes: it was 64 */
    if (owner && strcmp(owner, rq->u.name) && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "only admins create projects for others");
    if (!owner) owner = rq->u.name;
    plat_lock(&g_mu);
    if (!find_user(owner)) r = api_fail(e, NMZP_E_NOT_FOUND, "no user named '%s'", owner);
    else if (find_project(name)) r = api_fail(e, NMZP_E_CONFLICT, "a project named '%s' exists", name);
    else if (add_project(name, owner) || (desc && !(find_project(name)->description = dup_str(desc))) || save())
        r = api_fail(e, NMZP_E_INTERNAL, "cannot store the project");
    else {
        p_info pi;
        memset(&pi, 0, sizeof pi);
        pi.have = 1; /* (a new project: nothing in it) */
        project_object(find_project(name), rq, &pi, w);
    }
    plat_unlock(&g_mu);
    if (r) return -1;
    audit_line("project_created", "by=%s project=%s owner=%s", log_quote(rq->u.name), log_quote(name), log_quote(owner));
    return 0;
}

int op_projects_delete(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name");
    int force = 0, i, r = 0;
    if (need_users(e)) return -1;
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str) is required");
    nmzp_get_bool(rq->args, "force", &force);
    if (accounts_role(name, &rq->u) < ROLE_OWNER) return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' that you own", name);
    if (!strcmp(name, DEFAULT_PROJECT)) return api_fail(e, NMZP_E_FORBIDDEN, "the project default stays");
    if (jobs_active_in(name)) return api_fail(e, NMZP_E_CONFLICT, "jobs of project '%s' are queued or running: cancel them first", name);
    if (store_project_usage(name) > 0 || store_project_count(name) > 0) {
        if (!force) return api_fail(e, NMZP_E_CONFLICT, "project '%s' holds models, datasets or collections (\"force\": true deletes them too)", name);
        if (store_project_purge(name, e)) return -1;
    }
    jobs_forget_project(name);
    plat_lock(&g_mu);
    for (i = 0; i < g_np; i++)
        if (!strcmp(g_projects[i].name, name)) {
            free(g_projects[i].members);
            free(g_projects[i].description);
            g_projects[i] = g_projects[--g_np];
            break;
        }
    for (i = 0; i < g_nu; i++)
        if (!strcmp(g_users[i].default_project, name)) snprintf(g_users[i].default_project, NAME_N, "%s", DEFAULT_PROJECT);
    if (save()) r = api_fail(e, NMZP_E_INTERNAL, "cannot store the change");
    plat_unlock(&g_mu);
    if (r) return -1;
    nmzp_mw_map(w);
    nmzp_mw_end_map(w);
    audit_line("project_deleted", "by=%s project=%s force=%d", log_quote(rq->u.name), log_quote(name), force);
    return 0;
}

/* (round 6a: project-info) projects.set: a project's description, by its owner or an admin */
int op_projects_set(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *desc;
    int r = 0, given;
    a_project *p;
    char *copy = NULL;
    p_info pi;
    if (need_users(e)) return -1;
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str) is required");
    if (description_arg(rq, &desc, &given, e)) return -1;
    if (!given) return api_fail(e, NMZP_E_BAD_REQUEST, "\"description\": what to set");
    if (accounts_role(name, &rq->u) < ROLE_OWNER && !(is_admin(rq) && accounts_role(name, &rq->u)))
        return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' that you own", name);
    if (desc && !(copy = dup_str(desc))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    p_info_of(name, &pi);
    plat_lock(&g_mu);
    if (!(p = find_project(name))) {
        r = api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s'", name);
        free(copy);
    } else {
        char *old = p->description;
        p->description = copy;
        if (save()) {
            p->description = old;
            free(copy);
            r = api_fail(e, NMZP_E_INTERNAL, "cannot store the change");
        } else {
            free(old);
            project_object(p, rq, &pi, w);
        }
    }
    plat_unlock(&g_mu);
    if (r) return -1;
    audit_line("project_described", "by=%s project=%s", log_quote(rq->u.name), log_quote(name));
    return 0;
}

int op_projects_grant(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *who = nmzp_get_str(rq->args, "user");
    const char *rs = nmzp_get_str(rq->args, "role");
    int role = role_parse(rs), r = 0;
    a_project *p;
    if (need_users(e)) return -1;
    if (!name || !who || !role) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\", \"user\" and \"role\" (owner, trainer, reader) are required");
    if (accounts_role(name, &rq->u) < ROLE_OWNER) return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' that you own", name);
    plat_lock(&g_mu);
    p = find_project(name);
    if (!find_user(who)) r = api_fail(e, NMZP_E_NOT_FOUND, "no user named '%s'", who);
    else if (!p) r = api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s'", name);
    else if (!strcmp(p->owner, who) && role != ROLE_OWNER) r = api_fail(e, NMZP_E_CONFLICT, "'%s' owns project '%s'", who, name);
    else if (set_member(p, who, role) || save()) r = api_fail(e, NMZP_E_INTERNAL, "cannot store the change");
    else project_object(p, rq, NULL, w);
    plat_unlock(&g_mu);
    if (r) return -1;
    audit_line("granted", "by=%s project=%s user=%s role=%s", log_quote(rq->u.name), log_quote(name), log_quote(who), rs);
    return 0;
}

int op_projects_revoke(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *who = nmzp_get_str(rq->args, "user");
    int i, r = 0, found = 0;
    a_project *p;
    if (need_users(e)) return -1;
    if (!name || !who) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" and \"user\" are required");
    if (accounts_role(name, &rq->u) < ROLE_OWNER) return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' that you own", name);
    plat_lock(&g_mu);
    p = find_project(name);
    if (p && !strcmp(p->owner, who)) r = api_fail(e, NMZP_E_CONFLICT, "'%s' owns project '%s' and stays its member", who, name);
    for (i = 0; p && !r && i < p->n_members; i++)
        if (!strcmp(p->members[i].user, who)) {
            p->members[i] = p->members[--p->n_members];
            found = 1;
            break;
        }
    if (!r && !found) r = api_fail(e, NMZP_E_NOT_FOUND, "'%s' is not a member of '%s'", who, name);
    if (!r && save()) r = api_fail(e, NMZP_E_INTERNAL, "cannot store the change");
    if (!r) project_object(p, rq, NULL, w);
    plat_unlock(&g_mu);
    if (r) return -1;
    audit_line("revoked", "by=%s project=%s user=%s", log_quote(rq->u.name), log_quote(name), log_quote(who));
    return 0;
}

/* ------------------------------------------------------------ settings */

/* the level a settings request targets: 1 project, 0 user, -1 system */
static int settings_target(request *rq, char *target, size_t n, int writing, api_error *e) {
    const char *proj = nmzp_get_str(rq->args, "project"), *who = nmzp_get_str(rq->args, "user");
    int sys = 0;
    nmzp_get_bool(rq->args, "system", &sys);
    if ((proj != NULL) + (who != NULL) + sys > 1) return api_fail(e, NMZP_E_BAD_REQUEST, "one of project, user or system"), -2;
    if (sys) {
        if (writing) return api_fail(e, NMZP_E_FORBIDDEN, "the system's settings are the configuration file's"), -2;
        snprintf(target, n, "system");
        return -1;
    }
    if (who) {
        if (strcmp(who, rq->u.name) && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "only admins see or set other users' settings"), -2;
        if (writing && !is_admin(rq)) return api_fail(e, NMZP_E_FORBIDDEN, "a user's settings are set by an admin"), -2;
        snprintf(target, n, "%s", who);
        return 0;
    }
    if (!proj) proj = rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT;
    {
        int role = accounts_role(proj, &rq->u);
        if (!role) return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' (or not yours)", proj), -2;
        if (writing && role < ROLE_OWNER) return api_fail(e, NMZP_E_FORBIDDEN, "a project's settings are set by its owner or an admin"), -2;
    }
    snprintf(target, n, "%s", proj);
    return 1;
}

static void settings_answer(int level, const char *target, nmzp_mw *w) {
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "level", level == 1 ? "project" : level == 0 ? "user" : "system");
    nmzp_mw_kstr(w, "target", level < 0 ? NULL : target);
    nmzp_mw_key(w, "settings");
    nmzp_mw_map(w);
    settings_json(level, target, w);
    nmzp_mw_end_map(w);
    if (level == 1) nmzp_mw_kint(w, "usage", store_project_usage(target));
    else if (level == 0) nmzp_mw_kint(w, "usage", store_owner_usage(target));
    nmzp_mw_end_map(w);
}

int op_settings_show(request *rq, nmzp_mw *w, api_error *e) {
    char target[NAME_X];
    int level = settings_target(rq, target, sizeof target, 0, e);
    if (level == -2) return -1;
    settings_answer(level, target, w);
    return 0;
}

int op_settings_set(request *rq, nmzp_mw *w, api_error *e) {
    char target[NAME_X], value[64], num[32];
    const char *key = nmzp_get_str(rq->args, "key"), *sv = NULL;
    const nmzp_val *v = nmzp_get(rq->args, "value");
    int level, k = settings_key(key);
    long long iv;
    /* the request first (what it asks is the same for everyone), then who may ask it */
    if (k < 0) return api_fail(e, NMZP_E_BAD_REQUEST, "\"key\" names a setting (quota_mb, max_concurrent_jobs, ...), got '%s'", key ? key : "");
    level = settings_target(rq, target, sizeof target, 1, e);
    if (level == -2) return -1;
    if (nmzp_is_nil(v)) sv = ""; /* nil: inherit again */
    else if (nmzp_str(v)) sv = nmzp_str(v);
    else if (nmzp_int(v, &iv)) snprintf(num, sizeof num, "%lld", iv), sv = num;
    else return api_fail(e, NMZP_E_BAD_REQUEST, "\"value\" is an int, a str (retention) or nil (inherit)");
    if (sv[0]) { /* checked whole, then kept as its plain form (2.3.0: a longer text was cut to 63 bytes first) */
        size_t mn = strlen(sv) + 400;
        char *msg = malloc(mn);
        int bad;
        if (!msg) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        bad = settings_set_allowed(level, target, k, sv, msg, mn);
        if (bad) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", msg);
            free(msg);
            return -1;
        }
        free(msg);
        if (settings_is_retention(k)) {
            retention r;
            char re[8];
            if (retention_parse(sv, &r, re, sizeof re)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "a bad retention");
            retention_text(&r, value, sizeof value); /* keep, or each condition once: within 64 */
        } else {
            snprintf(value, sizeof value, "%lld", strtoll(sv, NULL, 10)); /* (checked: a whole number an int holds) */
        }
    } else {
        value[0] = '\0';
    }
    plat_lock(&g_mu);
    if (level == 1) {
        a_project *p = find_project(target);
        if (p) snprintf(p->set[k], sizeof p->set[k], "%s", value);
    } else {
        a_uset *us = find_uset(target, 1);
        if (us) snprintf(us->set[k], sizeof us->set[k], "%s", value);
    }
    if (save()) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_INTERNAL, "cannot store the setting");
    }
    plat_unlock(&g_mu);
    audit_line("setting", "by=%s %s=%s key=%s value=%s", log_quote(rq->u.name), level ? "project" : "user", log_quote(target), key,
               value[0] ? log_quote(value) : "inherit");
    settings_answer(level, target, w);
    return 0;
}
