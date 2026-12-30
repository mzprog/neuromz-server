/* settings.c — limits and retention policies, inherited system → user →
 * project. The system level is the configuration file; users
 * and projects store values of their own in the accounts file, and a
 * lower level may only tighten what the level above allows:
 *
 *   quota_mb, gpu_minutes_per_day      0 = unlimited; a lower level may not
 *                                      be unlimited (or larger) when the
 *                                      level above has a limit
 *   max_concurrent_jobs, max_queued_jobs, max_epochs
 *                                      at least 1; never above the level above
 *   dataset_retention, model_retention, client_model_retention
 *                                      "keep", or conditions any of which
 *                                      deletes: delete_after_training,
 *                                      downloaded, ttl:HOURS; a lower level
 *                                      keeps every condition of the level
 *                                      above (a ttl as short or shorter)
 *
 * A project's chain is system → its owner → the project; a user's, system
 * → the user. What is enforced on a request is the stricter of the
 * project's value and the acting user's. */
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"

static const struct {
    const char *name, *what;
    int kind; /* 0 = int (0 unlimited), 1 = int >= 1, 2 = retention */
    unsigned allow; /* retention: the conditions that apply */
} k_set[SET_N] = {
    {"quota_mb", "storage of everything stored, MiB (0 = unlimited: the disk)", 0, 0},
    {"max_concurrent_jobs", "jobs that train at once", 1, 0},
    {"max_queued_jobs", "jobs that may wait", 1, 0},
    {"max_epochs", "epochs one job may run", 1, 0},
    {"gpu_minutes_per_day", "GPU time per day, minutes (0 = unlimited)", 0, 0},
    {"max_keep_alive_minutes", "the longest keep_alive a request may ask, minutes (0 = unlimited)", 0, 0},
    {"dataset_retention", "when datasets are deleted", 2, RET_AFTER_TRAINING | RET_TTL},
    {"model_retention", "when stored models are deleted", 2, RET_DOWNLOADED | RET_TTL},
    {"client_model_retention", "when save=client models are deleted", 2, RET_DOWNLOADED | RET_TTL},
};

const char *settings_name(int k) { return k >= 0 && k < SET_N ? k_set[k].name : NULL; }
const char *settings_what(int k) { return k >= 0 && k < SET_N ? k_set[k].what : NULL; }
int settings_is_retention(int k) { return k >= 0 && k < SET_N && k_set[k].kind == 2; }

int settings_key(const char *name) {
    int k;
    for (k = 0; name && k < SET_N; k++)
        if (!strcmp(k_set[k].name, name)) return k;
    return -1;
}

/* ------------------------------------------------------------ retention */

int retention_parse(const char *s, retention *r, char *err, size_t errn) {
    const char *p = s;
    memset(r, 0, sizeof *r);
    if (!s || !*s) {
        snprintf(err, errn, "a retention policy is keep, or delete_after_training, downloaded, ttl:HOURS (comma-separated)");
        return -1;
    }
    if (!strcmp(s, "keep")) return 0;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t l = comma ? (size_t)(comma - p) : strlen(p);
        if (l == 21 && !strncmp(p, "delete_after_training", 21)) {
            r->conds |= RET_AFTER_TRAINING;
        } else if (l == 10 && !strncmp(p, "downloaded", 10)) {
            r->conds |= RET_DOWNLOADED;
        } else if (l > 4 && !strncmp(p, "ttl:", 4) && p[4] >= '0' && p[4] <= '9') {
            char *end;
            int64_t h;
            errno = 0; /* (2.3.0) any number of hours an int holds (it was at most 1000000) */
            h = strtol(p + 4, &end, 10);
            if (end != p + l || errno || h < 1 || h > INT_MAX) goto bad;
            if (!(r->conds & RET_TTL) || h < r->ttl_hours) r->ttl_hours = (int)h;
            r->conds |= RET_TTL;
        } else {
        bad:
            snprintf(err, errn, "'%.*s' is not a retention condition (keep, delete_after_training, downloaded, ttl:HOURS)",
                     (int)(l < INT_MAX ? l : INT_MAX), p);
            return -1;
        }
        if (!comma) break;
        p = comma + 1;
    }
    return 0;
}

void retention_text(const retention *r, char *out, size_t n) {
    size_t w = 0;
    out[0] = '\0';
    if (!r->conds) {
        snprintf(out, n, "keep");
        return;
    }
    if (r->conds & RET_AFTER_TRAINING) w += (size_t)snprintf(out + w, w < n ? n - w : 0, "delete_after_training");
    if (r->conds & RET_DOWNLOADED) w += (size_t)snprintf(out + w, w < n ? n - w : 0, "%sdownloaded", w ? "," : "");
    if (r->conds & RET_TTL) snprintf(out + w, w < n ? n - w : 0, "%sttl:%d", w ? "," : "", r->ttl_hours);
}

/* lower keeps every condition of upper (as strict or stricter): 1 */
static int retention_within(const retention *lower, const retention *upper) {
    if ((upper->conds & lower->conds) != upper->conds) return 0;
    if ((upper->conds & RET_TTL) && lower->ttl_hours > upper->ttl_hours) return 0;
    return 1;
}

/* ------------------------------------------------------------- values */

static void system_value(int k, char *out, size_t n) {
    const server_config *c = &g_srv.cfg;
    switch (k) {
    case SET_QUOTA_MB: snprintf(out, n, "%" PRId64, c->quota_per_user_mb); break;
    case SET_MAX_CONCURRENT: snprintf(out, n, "%d", c->max_concurrent); break;
    case SET_MAX_QUEUED: snprintf(out, n, "%d", c->queue_size > 0 ? c->queue_size : 1); break;
    case SET_MAX_EPOCHS: snprintf(out, n, "%d", c->max_epochs); break;
    case SET_GPU_MINUTES: snprintf(out, n, "%d", c->gpu_minutes_per_day); break;
    case SET_KEEP_ALIVE: snprintf(out, n, "%d", c->max_keep_alive_minutes); break;
    /* (their plain form, config_load's: within 64) */
    case SET_DATASET_RETENTION: snprintf(out, n, "%s", CFG_TEXT(c->dataset_retention)); break;
    case SET_MODEL_RETENTION: snprintf(out, n, "%s", CFG_TEXT(c->model_retention)); break;
    case SET_CLIENT_RETENTION: snprintf(out, n, "%s", CFG_TEXT(c->client_model_retention)); break;
    default: snprintf(out, n, "?");
    }
}

/* parse v for key k into an int (kinds 0, 1): 0 = ok */
static int int_value(int k, const char *v, long long *out, char *err, size_t errn) {
    char *end;
    long long n;
    errno = 0;
    /* (2.3.0) up to what an int holds, as the configuration's keys (it was 100000000); quota_mb, a size, to what an
     * int64_t holds (as [storage] quota_per_user_mb) */
    n = strtoll(v, &end, 10);
    if (!*v || *end || errno || n < (k_set[k].kind == 1 ? 1 : 0) || (k != SET_QUOTA_MB && n > INT_MAX)) {
        snprintf(err, errn, "%s is %s, got '%s'", k_set[k].name,
                 k_set[k].kind == 1 ? "a whole number of at least 1" : "a whole number (0 = unlimited)", v);
        return -1;
    }
    *out = n;
    return 0;
}

/* v (for key k) within the upper value u: 1 = yes (kinds 0 and 1: smaller; 0 = unlimited) */
static int within(int k, const char *v, const char *u) {
    if (k_set[k].kind == 2) {
        retention a, b;
        char e[8];
        return !retention_parse(v, &a, e, sizeof e) && !retention_parse(u, &b, e, sizeof e) && retention_within(&a, &b);
    } else {
        long long a = atoll(v), b = atoll(u);
        if (b == 0 && k_set[k].kind == 0) return 1; /* above: unlimited */
        if (a == 0 && k_set[k].kind == 0) return 0; /* unlimited under a limit */
        return a <= b;
    }
}

int settings_check(int k, const char *v, char *err, size_t errn) {
    if (k < 0 || k >= SET_N) {
        snprintf(err, errn, "no such setting");
        return -1;
    }
    if (k_set[k].kind == 2) {
        retention r;
        char text[64];
        if (retention_parse(v, &r, err, errn)) return -1;
        if (r.conds & ~k_set[k].allow) {
            retention ok;
            memset(&ok, 0, sizeof ok);
            ok.conds = (int)k_set[k].allow;
            ok.ttl_hours = 1;
            retention_text(&ok, text, sizeof text);
            snprintf(err, errn, "%s takes keep or %s (with HOURS for ttl)", k_set[k].name, text);
            return -1;
        }
        return 0;
    } else {
        long long n;
        return int_value(k, v, &n, err, errn);
    }
}

int settings_init(char *err, size_t errn) {
    int k;
    for (k = 0; k < SET_N; k++) {
        char v[64], e[200];
        system_value(k, v, sizeof v);
        if (settings_check(k, v, e, sizeof e)) {
            snprintf(err, errn, "the configuration's %s: %s", k_set[k].name, e);
            return -1;
        }
    }
    return 0;
}

/* --------------------------------------------------------- resolution */

/* the chain (system, then each level that set it) and its strictest value */
static void resolve(int k, const char *const *levels, const char *const *names, int nlev, setting_value *out) {
    int i;
    char sys[64];
    system_value(k, sys, sizeof sys);
    snprintf(out->value, sizeof out->value, "%s", sys);
    snprintf(out->source, sizeof out->source, "system");
    out->here[0] = '\0';
    for (i = 0; i < nlev; i++) {
        if (!levels[i] || !*levels[i]) continue;
        if (within(k, levels[i], out->value)) { /* stored values were checked when set; a later system change wins */
            snprintf(out->value, sizeof out->value, "%s", levels[i]);
            snprintf(out->source, sizeof out->source, "%s", names[i]);
        }
        if (i == nlev - 1) snprintf(out->here, sizeof out->here, "%s", levels[i]);
    }
}

void settings_of_user(const char *who, int k, setting_value *out) {
    char uv[64] = "", un[NAME_X];
    const char *lv[1], *ln[1];
    accounts_setting_get(0, who, k, uv, sizeof uv);
    snprintf(un, sizeof un, "user:%s", who);
    lv[0] = uv;
    ln[0] = un;
    resolve(k, lv, ln, 1, out);
}

void settings_of_project(const char *project, int k, setting_value *out) {
    char owner[NAME_N] = "", uv[64] = "", pv[64] = "", un[NAME_X], pn[NAME_X];
    const char *lv[2], *ln[2];
    accounts_project_owner(project, owner, sizeof owner);
    if (owner[0]) accounts_setting_get(0, owner, k, uv, sizeof uv);
    accounts_setting_get(1, project, k, pv, sizeof pv);
    snprintf(un, sizeof un, "user:%s", owner);
    snprintf(pn, sizeof pn, "project:%s", project);
    lv[0] = uv, ln[0] = un;
    lv[1] = pv, ln[1] = pn;
    resolve(k, lv, ln, 2, out);
}

/* what the level above a user or a project allows (its value is checked against it) */
static void upper_of(int level, const char *target, int k, setting_value *out) {
    if (level == 0) {
        resolve(k, NULL, NULL, 0, out);
    } else {
        char owner[NAME_N] = "";
        accounts_project_owner(target, owner, sizeof owner);
        settings_of_user(owner, k, out);
    }
}

int settings_set_allowed(int level, const char *target, int k, const char *v, char *err, size_t errn) {
    setting_value up;
    if (settings_check(k, v, err, errn)) return -1;
    upper_of(level, target, k, &up);
    if (!within(k, v, up.value)) {
        snprintf(err, errn, "%s %s would exceed what %s allows (%s): a %s may only tighten it", k_set[k].name, v,
                 up.source, up.value, level ? "project" : "user");
        return -1;
    }
    return 0;
}

long long settings_int(const char *project, const char *who, int k) {
    setting_value a, b;
    long long x, y;
    settings_of_project(project, k, &a);
    settings_of_user(who, k, &b);
    x = atoll(a.value), y = atoll(b.value);
    if (k_set[k].kind == 0) { /* 0 = unlimited */
        if (!x) return y;
        if (!y) return x;
    }
    return x < y ? x : y;
}

void settings_retention(const char *project, int k, retention *r) {
    setting_value v;
    char e[8];
    settings_of_project(project, k, &v);
    if (retention_parse(v.value, r, e, sizeof e)) memset(r, 0, sizeof *r);
}

/* {"key": {"value", "source", "set", "what"}} for a user or a project, into an open map */
void settings_json(int level, const char *target, nmzp_mw *w) {
    int k;
    for (k = 0; k < SET_N; k++) {
        setting_value v;
        if (level == 1) settings_of_project(target, k, &v);
        else if (level == 0) settings_of_user(target, k, &v);
        else resolve(k, NULL, NULL, 0, &v);
        nmzp_mw_key(w, k_set[k].name);
        nmzp_mw_map(w);
        if (k_set[k].kind == 2) nmzp_mw_kstr(w, "value", v.value);
        else nmzp_mw_kint(w, "value", atoll(v.value));
        nmzp_mw_kstr(w, "source", v.source);
        if (level >= 0 && v.here[0]) {
            if (k_set[k].kind == 2) nmzp_mw_kstr(w, "set", v.here);
            else nmzp_mw_kint(w, "set", atoll(v.here));
        } else {
            nmzp_mw_knil(w, "set");
        }
        nmzp_mw_kstr(w, "what", k_set[k].what);
        nmzp_mw_end_map(w);
    }
}
