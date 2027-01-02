/* api.c — the operations of PROTOCOL.md §12. conn.c has checked the frame,
 * the payload, the permission and (for uploads) the file's size and hash;
 * here every argument is checked (types, names, limits) before anything
 * reaches the library, the operation runs, and its answer
 * goes out: one RESPONSE, a download (RESPONSE, DATA, END), a subscription
 * (RESPONSE, EVENTs), or an ERROR with the protocol's code. */
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"

static char *str_vprintf(const char *fmt, va_list ap) {
    va_list again;
    char *s;
    int n;
    va_copy(again, ap);
    n = vsnprintf(NULL, 0, fmt, again);
    va_end(again);
    if (n < 0 || !(s = malloc((size_t)n + 1))) return NULL;
    vsnprintf(s, (size_t)n + 1, fmt, ap);
    return s;
}

char *str_printf(const char *fmt, ...) {
    va_list ap;
    char *s;
    va_start(ap, fmt);
    s = str_vprintf(fmt, ap);
    va_end(ap);
    return s;
}

int api_fail(api_error *e, int code, const char *fmt, ...) {
    va_list ap;
    char *m;
    e->code = code;
    va_start(ap, fmt);
    m = str_vprintf(fmt, ap); /* fmt's arguments may be the old message: freed after */
    va_end(ap);
    free(e->message);
    e->message = m ? m : str_printf("out of memory");
    return -1;
}

const char *api_error_text(const api_error *e) { return e->message ? e->message : ""; }

void api_error_clear(api_error *e) {
    free(e->message);
    memset(e, 0, sizeof *e);
}

const char *api_error_name(const api_error *e) {
    const char *n = nmzp_error_name(e->code);
    return n ? n : "internal";
}

#define CHUNK (256u * 1024u) /* DATA frames we send */

/* ------------------------------------------- sizes past 2^31-1 (§4.5) */

static NMZS_TLS size_note t_wide; /* the first size of data past 2^31-1 written on this thread since the last take */

static char k_size_key[] = "size"; /* the name when a copy of the key could not be made (never freed) */

void api_size_note_free(size_note *n) {
    if (!n) return;
    if (n->key != k_size_key) free(n->key);
    n->key = NULL;
    n->v = 0;
}

void api_size_seen(const char *what, long long v) {
    const char *k = what && *what ? what : "size";
    size_t len = strlen(k);
    if (t_wide.key || (v <= NMZP_NARROW_MAX && v >= -NMZP_NARROW_MAX - 1)) return;
    if ((t_wide.key = malloc(len + 1)) != NULL) memcpy(t_wide.key, k, len + 1);
    else t_wide.key = k_size_key;
    t_wide.v = v;
}

static NMZS_TLS int t_leave_out; /* (2.3.0) api_size_leave_out: sizes past 2^31-1 left out, not noted */

static int wide_value(long long v) { return v > NMZP_NARROW_MAX || v < -NMZP_NARROW_MAX - 1; }

void api_size_leave_out(int on) { t_leave_out = on; }

void api_size(nmzp_mw *w, const char *key, long long v) {
    if (t_leave_out && wide_value(v)) return;
    nmzp_mw_kint(w, key, v);
    api_size_seen(key, v);
}

void api_size_item(nmzp_mw *w, const char *what, long long v) {
    if (t_leave_out && wide_value(v)) {
        nmzp_mw_nil(w);
        return;
    }
    nmzp_mw_int(w, v);
    api_size_seen(what, v);
}

void api_size_take(size_note *out) {
    if (out) *out = t_wide;
    else api_size_note_free(&t_wide);
    memset(&t_wide, 0, sizeof t_wide);
}

void api_size_again(const size_note *n) {
    if (n && n->key) api_size_seen(n->key, n->v);
}

static void scan_val(const nmzp_val *v, const char *key, const char *const *skip) {
    size_t i;
    if (!v || t_wide.key) return;
    for (i = 0; skip && key && skip[i]; i++)
        if (!strcmp(key, skip[i])) return; /* (and what it holds) */
    if (v->type == NMZP_INT) api_size_seen(key, v->i);
    else if (v->type == NMZP_ARRAY || v->type == NMZP_MAP)
        for (i = 0; i < v->n; i++) scan_val(v->items[i], v->type == NMZP_MAP ? v->items[i]->key : key, skip);
}

void api_size_scan(const void *mp, size_t n, const char *const *skip) {
    char err[64];
    nmzp_val *v;
    if (!mp || !n || t_wide.key) return;
    if ((v = nmzp_decode_ex(mp, n, 0, 0, err, sizeof err)) != NULL) {
        scan_val(v, NULL, skip);
        nmzp_val_free(v);
    }
}

void api_size_raw(nmzp_mw *w, const char *key, const void *mp, size_t n, const char *const *skip) {
    if (t_leave_out) { /* the whole value left out when a size in it is past 2^31-1 */
        size_note keep = t_wide;
        memset(&t_wide, 0, sizeof t_wide);
        api_size_scan(mp, n, skip);
        if (t_wide.key) {
            api_size_note_free(&t_wide);
            t_wide = keep;
            return;
        }
        t_wide = keep;
    }
    nmzp_mw_key(w, key);
    nmzp_mw_raw(w, mp, n);
    api_size_scan(mp, n, skip);
}

int api_size_refuse(const size_note *n, api_error *e) {
    return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE,
                    "the answer's \"%s\" is %lld, larger than 2147483647, the largest number this program reads: "
                    "a newer program reads it",
                    n->key ? n->key : "size", n->v);
}

/* (2.3.0) a request that changes something, from a client without wide_sizes: what it would make is checked
 * before anything changes (api_commit_check), so that a refused request leaves the server as it was */
static NMZS_TLS int t_narrow;

static int refuse_change(const char *whose, api_error *e) {
    size_note n;
    int r;
    api_size_take(&n);
    r = api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE,
                    "the %s's \"%s\" is %lld, larger than 2147483647, the largest number this program reads: "
                    "nothing was changed (a newer program reads it)",
                    whose, n.key ? n.key : "size", n.v);
    api_size_note_free(&n);
    return r;
}

int api_commit_check(nmz_net *net, api_error *e) {
    if (!t_narrow) return 0;
    if (net && !t_wide.key) { /* the description the answer will carry, noted */
        nmzp_buf b;
        nmzp_mw w;
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        work_describe(net, 1, &w);
        nmzp_mw_end_map(&w);
        nmzp_buf_free(&b);
    }
    return t_wide.key ? refuse_change("answer", e) : 0;
}

/* a request's numbers that are not sizes of data (§4.5): bytes, offsets, seeds, times, ids of events, settings'
 * values (MiB, counts of jobs), and what a job's own state holds */
static const char *const k_request_not_sizes[] = {
    "size",       "offset",  "request_size",       "max_message",   "max_frame", "seed",    "noise_seed",
    "older_than", "after",   "checkpoint_minutes", "expires_hours", "iterations", "value",  "version",
    "created",    "started", "finished",           "seeds",         "attempt",   "code",    "times",
    NULL};

/* what this request's thread noted: 0 = it may go to the client (none, or the client reads them whole), -1 = e
 * says why not */
static int size_check(const request *rq, api_error *e) {
    size_note n;
    int r = 0;
    api_size_take(&n);
    if (n.key && !conn_wide_sizes(rq->conn)) r = api_size_refuse(&n, e);
    api_size_note_free(&n);
    return r;
}

/* ------------------------------------------------------- the helpers */

static int name_arg(const request *rq, const char *key, const char *what, const char **out, api_error *e) {
    const char *s = nmzp_get_str(rq->args, key);
    *out = NULL; /* set on every path, as flag_arg does: GCC cannot see that api_fail is never 0 */
    if (!s) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" (a str) is required", key);
    if (store_name_check(what, s, e)) return -1; /* (2.3.0) any length the file system takes: it was 64 */
    *out = s;
    return 0;
}

/* a saved version (NAME@VERSION) is read-only: what changes a model names the model */
static int writable_model(const char *name, api_error *e) {
    const char *at = strchr(name, '@');
    if (!at) return 0;
    return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s is a saved version of model %.*s: it is read-only (train, step, set or "
                    "upload %.*s; `models delete %s` removes the version)", name, (int)(at - name), name, (int)(at - name),
                    name, name);
}

static int flag_arg(const request *rq, const char *key, int *out, api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, key);
    *out = 0;
    if (nmzp_is_nil(v)) return 0;
    if (!nmzp_bool(v, out)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is a bool", key);
    return 0;
}

static int save_choice(const char *save, char *out, api_error *e) {
    if (!save || !*save) save = g_srv.cfg.default_save;
    if (strcmp(save, "server") && strcmp(save, "client"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "save must be server or client, got '%s'", save);
    if (!strcmp(save, "server") ? !g_srv.cfg.allow_server : !g_srv.cfg.allow_client)
        return api_fail(e, NMZP_E_SAVE_NOT_ALLOWED, "this server does not allow save=%s", save);
    strcpy(out, save);
    return 0;
}

static int save_arg(const request *rq, char *out, api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, "save");
    if (!nmzp_is_nil(v) && !nmzp_str(v)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"save\" is a str");
    return save_choice(nmzp_str(v), out, e);
}

int api_project(const request *rq, int role, char project[NAME_N], api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, "project");
    const char *p = nmzp_str(v);
    int have;
    if (!nmzp_is_nil(v) && !p) return api_fail(e, NMZP_E_BAD_REQUEST, "\"project\" is a str");
    if (!p) p = rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT;
    if (!nmzp_name_valid(p)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid project name", p);
    if (store_name_check("project", p, e)) return -1; /* (2.3.0) any length its folder takes: it was 64 */
    have = accounts_role(p, &rq->u);
    /* a project one is not a member of does not exist, as far as one can tell */
    if (!have) return api_fail(e, NMZP_E_NOT_FOUND, "no project named '%s' (or you are not one of its members)", p);
    if (have < role)
        return api_fail(e, NMZP_E_FORBIDDEN, "you are %s in project %s; this needs %s", have == ROLE_READER ? "a reader" : "a trainer",
                        p, role == ROLE_OWNER ? "its owner" : "a trainer (read and train)");
    snprintf(project, NAME_N, "%s", p);
    work_project(project);
    return 0;
}

/* a list's page: "limit" (1 or more: past [limits] max_page, a page of max_page, with "next"; default def or
 * max_page when smaller) and "cursor" (an answer's "next"). 2.3.0: max_page was 1000, fixed, and a larger limit was
 * refused. (round 5e) A client of round 4a or older, known by its HELLO (no wide_sizes), asks for 1000 at once and
 * may read one page only: it keeps a page of up to 1000, the default def, whatever max_page is; for every other
 * client max_page is the page's limit, any from 1, and a larger "limit" gets that page (the client follows "next") */
static int page_args(const request *rq, int64_t def, int64_t *limit, const char **cursor, api_error *e) {
    int64_t most = g_srv.cfg.max_page;
    long long l;
    const nmzp_val *c = nmzp_get(rq->args, "cursor");
    if (!conn_wide_sizes(rq->conn) && most < MAX_PAGE_LEAST) most = MAX_PAGE_LEAST;
    else if (def > most) def = most;
    l = def;
    if (!nmzp_is_nil(nmzp_get(rq->args, "limit")) && (!nmzp_get_int(rq->args, "limit", &l) || l < 1))
        return api_fail(e, NMZP_E_BAD_REQUEST, "limit is 1 or more (a page holds up to %lld here)", (long long)most);
    if (!nmzp_is_nil(c) && !nmzp_str(c)) return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is a str (an answer's \"next\")");
    if (l > most) l = (long long)most; /* (round 5e) the server's page: the rest follows "next" */
    *limit = (int64_t)l;
    *cursor = nmzp_str(c);
    return 0;
}

/* a file's bytes from offset on as a download's stream (§8.2), read in chunks as they are sent: the server's
 * memory does not grow with the file. The head (already written) says the whole file; END has the stream's
 * size and SHA-256. 0 = its last frame went out; 1 = stopped (e: answer it); -1 = the client is gone */
static int send_file_stream(request *rq, const nmzp_buf *head, FILE *f, long long offset, long long n, api_error *e) {
    size_t chunk = conn_max_out(rq->conn) < CHUNK ? conn_max_out(rq->conn) : CHUNK;
    unsigned char *buf = malloc(chunk), digest[32];
    nmzp_sha256 sh;
    nmzp_buf end;
    nmzp_mw w;
    long long sent = 0;
    int r;
    if (!buf) return api_fail(e, NMZP_E_INTERNAL, "out of memory"), 1;
    if (size_check(rq, e)) { /* the head's sizes (§4.5) */
        free(buf);
        return 1;
    }
    if (plat_fseek64(f, offset)) {
        free(buf);
        return api_fail(e, NMZP_E_INTERNAL, "cannot read the model file"), 1;
    }
    if (conn_send(rq->conn, NMZP_RESPONSE, NMZP_MORE, rq->id, head->data, head->len)) {
        free(buf);
        return -1;
    }
    nmzp_sha256_init(&sh);
    while (sent < n) {
        size_t k = n - sent < (long long)chunk ? (size_t)(n - sent) : chunk;
        if (rq->abort) {
            free(buf);
            return api_fail(e, NMZP_E_CANCELLED, "the download was aborted"), 1;
        }
        if (fread(buf, 1, k, f) != k) { /* the file is the one measured (still open): it cannot end early */
            free(buf);
            return api_fail(e, NMZP_E_INTERNAL, "cannot read the model file"), 1;
        }
        nmzp_sha256_update(&sh, buf, k);
        if (conn_send(rq->conn, NMZP_DATA, NMZP_MORE, rq->id, buf, k)) {
            free(buf);
            return -1;
        }
        sent += (long long)k;
        rq->streamed += k;
    }
    free(buf);
    nmzp_sha256_final(&sh, digest);
    nmzp_buf_init(&end);
    nmzp_mw_init(&w, &end);
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "size", n);
    nmzp_mw_kbin(&w, "sha256", digest, 32);
    nmzp_mw_end_map(&w);
    r = conn_send(rq->conn, NMZP_END, 0, rq->id, end.data, end.len) ? -1 : 0;
    nmzp_buf_free(&end);
    return r;
}

/* an open file's size and SHA-256 (hex), read from its start in chunks; 0 = read */
static int file_hash(FILE *f, long long *n, char hex[65]) {
    unsigned char buf[1 << 16], d[32];
    nmzp_sha256 sh;
    size_t got;
    *n = 0;
    if (plat_fseek64(f, 0)) return -1;
    nmzp_sha256_init(&sh);
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) {
        nmzp_sha256_update(&sh, buf, got);
        *n += (long long)got;
    }
    if (ferror(f)) return -1;
    nmzp_sha256_final(&sh, d);
    nmzp_hex(d, 32, hex);
    return 0;
}

/* a temporary file in the datasets directory (uploads, traces) */
static int temp_path(char *out, size_t n, const char *kind) {
    unsigned char rnd[6];
    char hex[13], tname[80];
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(tname, sizeof tname, ".%s.%s.tmp", kind, hex);
    return plat_join(out, n, g_srv.cfg.datasets_dir, tname);
}

/* a download (§8.2): head (an encoded map), the bytes, END. 0 = its last
 * frame went out; 1 = stopped (e: answer it); -1 = the client is gone */
static int send_stream(request *rq, const nmzp_buf *head, const void *data, size_t n, api_error *e) {
    const unsigned char *p = (const unsigned char *)data;
    size_t off = 0, chunk = conn_max_out(rq->conn) < CHUNK ? conn_max_out(rq->conn) : CHUNK;
    unsigned char digest[32];
    nmzp_buf end;
    nmzp_mw w;
    int r;
    if (size_check(rq, e)) return 1; /* the head's sizes, and the stream's (§4.5) */
    r = api_send_message(rq->conn, NMZP_RESPONSE, NMZP_MORE, rq->id, NULL, head->data, head->len, &rq->abort, e);
    if (r) return r < 0 ? -1 : 1; /* (round 6a: a head past the client's limits goes split, or is refused) */
    while (off < n) {
        size_t k = n - off < chunk ? n - off : chunk;
        if (rq->abort) return api_fail(e, NMZP_E_CANCELLED, "the download was aborted"), 1;
        if (conn_send(rq->conn, NMZP_DATA, NMZP_MORE, rq->id, p + off, k)) return -1;
        off += k;
        rq->streamed += k;
    }
    nmzp_sha256_of(data, n, digest);
    nmzp_buf_init(&end);
    nmzp_mw_init(&w, &end);
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "size", (long long)n);
    nmzp_mw_kbin(&w, "sha256", digest, 32);
    nmzp_mw_end_map(&w);
    r = conn_send(rq->conn, NMZP_END, 0, rq->id, end.data, end.len) ? -1 : 0;
    nmzp_buf_free(&end);
    return r;
}

/* -------------------------------------------------------- the server */

static int op_health(request *rq, nmzp_mw *w, api_error *e) {
    (void)e;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "status", g_srv.stop ? "stopping" : "ok");
    nmzp_mw_kstr(w, "protocol", conn_protocol(rq->conn));
    nmzp_mw_end_map(w);
    return 0;
}

static void perms_list(nmzp_mw *w, unsigned p) {
    nmzp_mw_arr(w);
    if (p & PERM_READ) nmzp_mw_str(w, "read");
    if (p & PERM_TRAIN) nmzp_mw_str(w, "train");
    if (p & PERM_ADMIN) nmzp_mw_str(w, "admin");
    nmzp_mw_end_arr(w);
}

/* (round 5e) "max_page", a list's page for this client (one of round 4a or older keeps 1000: page_args), and
 * "max_payload_values" and "max_payload_depth", what one request may hold */
static void page_limits(const request *rq, nmzp_mw *w) {
    nmzp_mw_kint(w, "max_page", !conn_wide_sizes(rq->conn) && g_srv.cfg.max_page < MAX_PAGE_LEAST ? MAX_PAGE_LEAST
                                                                                                 : g_srv.cfg.max_page);
    nmzp_mw_kint(w, "max_payload_values", g_srv.cfg.max_payload_values);
    nmzp_mw_kint(w, "max_payload_depth", g_srv.cfg.max_payload_depth);
}

static int op_info(request *rq, nmzp_mw *w, api_error *e) {
    (void)e;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", SERVER_NAME);
    nmzp_mw_kstr(w, "version", SERVER_VERSION);
    nmzp_mw_kstr(w, "build", server_build_id()); /* "SHA DATE" */
    nmzp_mw_kstr(w, "protocol", conn_protocol(rq->conn));
    nmzp_mw_kstr(w, "library", NMZ_VERSION_STRING);
    nmzp_mw_kstr(w, "library_build", nmz_build_id());
    nmzp_mw_kstr(w, "protocol_build", nmzp_build_id());
    nmzp_mw_kint(w, "started", g_srv.started);
    nmzp_mw_kint(w, "uptime_s", nmzp_now() - g_srv.started);
    nmzp_mw_kstr(w, "session", rq->session);
    nmzp_mw_key(w, "user");
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", rq->u.name);
    nmzp_mw_key(w, "permissions");
    perms_list(w, rq->u.perms);
    nmzp_mw_kstr(w, "auth", rq->u.via[0] ? rq->u.via : "none");
    nmzp_mw_kstr(w, "token", rq->u.token);
    nmzp_mw_kstr(w, "project", rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT);
    nmzp_mw_kbool(w, "admin", (rq->u.perms & PERM_ADMIN) != 0);
    { /* the caller's role in a project ("project", else the default one) and storage, for a short `show server` */
        const char *pj = nmzp_get_str(rq->args, "project");
        if (!pj || !name_valid(pj)) pj = rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT;
        nmzp_mw_kstr(w, "role_project", pj);
        nmzp_mw_kstr(w, "role", accounts_role_name(accounts_role(pj, &rq->u)));
        nmzp_mw_kint(w, "usage", store_owner_usage(rq->u.name));
    }
    nmzp_mw_end_map(w);
    nmzp_mw_kstr(w, "mode", g_srv.cfg.auth_enabled ? g_srv.cfg.mode : "none");
    nmzp_mw_key(w, "storage"); /* (round 5e: weights-only-versions) */
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "version_optimizer_state", g_srv.cfg.version_optimizer_state);
    nmzp_mw_kint(w, "left_bytes", store_left_bytes()); /* removals that failed, tried again at every sweep */
    nmzp_mw_end_map(w);
    nmzp_mw_key(w, "collections"); /* (round 6d) the server's [collections] settings */
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "hnsw_min_items", g_srv.cfg.coll_hnsw_min_items);
    nmzp_mw_kint(w, "hnsw_m", g_srv.cfg.coll_hnsw_m);
    nmzp_mw_kint(w, "hnsw_ef_construction", g_srv.cfg.coll_hnsw_efc);
    nmzp_mw_kint(w, "hnsw_ef_search", g_srv.cfg.coll_hnsw_efs);
    nmzp_mw_kint(w, "hnsw_rebuild_removed", g_srv.cfg.coll_rebuild_removed);
    nmzp_mw_kint(w, "compact_removed", g_srv.cfg.coll_compact_removed);
    nmzp_mw_kint(w, "chunk_tokens", g_srv.cfg.coll_chunk_tokens);
    nmzp_mw_kint(w, "chunk_overlap", g_srv.cfg.coll_chunk_overlap);
    nmzp_mw_kint(w, "search_k", g_srv.cfg.coll_search_k);
    nmzp_mw_kint(w, "batch_tokens", g_srv.cfg.coll_batch_tokens);
    nmzp_mw_end_map(w);
    nmzp_mw_key(w, "limits"); /* (round 5e) a list's page for this client, and what one request may hold (the same
                               * in server.capabilities' limits) */
    nmzp_mw_map(w);
    page_limits(rq, w);
    nmzp_mw_end_map(w);
    nmzp_mw_end_map(w);
    return 0;
}

void api_capability_list(nmzp_mw *w) {
    nmzp_mw_arr(w);
    nmzp_mw_str(w, "events");
    nmzp_mw_str(w, "generate");
    if (g_srv.cfg.trace_enabled) nmzp_mw_str(w, "trace");
    if (CFG_TEXT(g_srv.cfg.dataset_roots)[0]) nmzp_mw_str(w, "server-paths");
    nmzp_mw_str(w, "f32");
    /* users, projects, settings, the persistent queue (PROTOCOL §16.1) */
    nmzp_mw_str(w, "paging");
    nmzp_mw_str(w, "heartbeat");
    nmzp_mw_str(w, "settings");
    nmzp_mw_str(w, "retention");
    nmzp_mw_str(w, "persistent-jobs");
    nmzp_mw_str(w, "batches");
    /* PROTOCOL §16: data and jobs for real studies */
    nmzp_mw_str(w, "datasets-nmzd");   /* datasets.upload format nmzd; parsed tables cached */
    nmzp_mw_str(w, "data-columns");    /* inputs, targets: columns by name, index or range */
    nmzp_mw_str(w, "data-windows");    /* window: samples cut from a series on the server */
    nmzp_mw_str(w, "train-datasets");  /* jobs.train datasets [...], shuffle_files, seed, normalize_from/groups */
    nmzp_mw_str(w, "predict-jobs");    /* jobs.predict and jobs.output */
    nmzp_mw_str(w, "importance-jobs"); /* jobs.importance */
    nmzp_mw_str(w, "gpu-release");     /* keep_alive, server.release, holding in the devices */
    /* jobs, uploads and data, continued */
    nmzp_mw_str(w, "jobs-delete");        /* jobs.delete, batches.delete */
    nmzp_mw_str(w, "job-preparing");      /* the state preparing and setup_s; predict/importance progress in rows/passes */
    nmzp_mw_str(w, "upload-resume");      /* datasets.upload_offset; datasets.upload resume, offset, sha256 */
    nmzp_mw_str(w, "importance-outputs"); /* overlapping groups; seeds, repeats and per-target terms in the result */
    nmzp_mw_str(w, "data-windows-2");     /* window: scale_range, scale_only, a mode per target, rows */
    nmzp_mw_str(w, "train-curriculum");   /* jobs.train shuffle_files_from */
    nmzp_mw_str(w, "model-queue");        /* jobs on one model run in order */
    nmzp_mw_str(w, "build-id");           /* server.info and server.capabilities say the build */
    nmzp_mw_str(w, "gpu-driver");         /* gpu_driver in requests and jobs; the cuda backend's driver and cuDNN */
    nmzp_mw_str(w, "nmzd-f64");           /* .nmzd version 2: float64 columns read, kept in the cache, windows in double */
    nmzp_mw_str(w, "generate-2");         /* models.generate: BPE models, top_p, stop (a list), repetition_penalty, end */
    nmzp_mw_str(w, "generate-stream");    /* models.generate_stream: the text as it is produced */
    nmzp_mw_str(w, "model-cache"); /* models kept loaded for inference; server.capabilities "model_cache" */
    nmzp_mw_str(w, "model-structure"); /* models.download "parameters": false, models.parameters */
    nmzp_mw_str(w, "model-dedupe");    /* a model's upload_sha256: a client skips uploading a file it holds */
    nmzp_mw_str(w, "model-ops");       /* models.step, .gradcheck, .reinit, .set; models.trace last_only */
    nmzp_mw_str(w, "text-rows");       /* a text model trains on a csv dataset's input,output rows */
    nmzp_mw_str(w, "download-resume"); /* models.download "offset"; the head's sha256 of the whole file */
    nmzp_mw_str(w, "model-versions");  /* "as" in jobs.train; MODEL@LABEL, read-only */
    nmzp_mw_str(w, "train-validations"); /* jobs.train "validations": several validation datasets, joined */
    nmzp_mw_str(w, "model-delete");    /* models.delete: a model with its versions, "latest", "deleted" */
    nmzp_mw_str(w, "model-rename");    /* models.rename: a model with its versions */
    nmzp_mw_str(w, "model-copy");      /* 2.2: models.copy: a model or a saved version as a new, writable model */
    nmzp_mw_str(w, "model-grow");      /* 2.2: models.grow: Transformer blocks added, the outputs unchanged */
    nmzp_mw_str(w, "importance-partial"); /* jobs.importance sample, targets_ci95, a cancel's repeats */
    nmzp_mw_str(w, "storage");         /* storage.usage; datasets.list "sha256"; nothing deleted by default */
    nmzp_mw_str(w, "job-metrics");     /* checkpoint_every, "checkpoint"; val_auc in epoch events; jobs.status history */
    nmzp_mw_str(w, "train-updates");   /* 2.2: jobs.train always updates its model (save "client" too: no NAME.jID);
                                        * "output_model" trains a copy; a job's "from_model", "model_gone" */
    nmzp_mw_str(w, "job-phases");      /* 2.2: a running job's progress and batch events: "phase", "phase_done" */
    nmzp_mw_str(w, "checkpoint-minutes"); /* 2.2: jobs.train "checkpoint_minutes" (within an epoch too); "checkpoint" "batch" */
    nmzp_mw_str(w, "job-queue");       /* jobs.pause, jobs.resume, jobs.move; "order", "paused" */
    nmzp_mw_str(w, "job-tags");        /* "tags" in job requests and objects; jobs.list "tag" */
    nmzp_mw_str(w, "val-window-rows"); /* window.val_rows: the validation dataset's window ends */
    nmzp_mw_str(w, "train-plans");     /* 2.2: jobs.train "stages", "split" (a plan), "labels"; one schedule; stage numbers go on */
    nmzp_mw_str(w, "train-accumulate"); /* 2.2: --accumulate in "args"; a result's "batch_size", "accumulate" */
    nmzp_mw_str(w, "train-resume");    /* 2.2: a job resumes from its checkpoint after a restart: "resumed" */
    nmzp_mw_str(w, "train-sample");    /* 2.2: jobs.train "sample", "sample_length"; a job's "sample"; "sample" events */
    nmzp_mw_str(w, "test-batch");      /* 2.2: models.test "batch": the passes' rows */
    nmzp_mw_str(w, "jobs-prune");      /* 2.2: jobs.prune */
    nmzp_mw_str(w, "image-text");      /* 2.2: images.missing, images.upload; image,text CSVs; models.generate "image" */
    nmzp_mw_str(w, "image-output");    /* 2.2: image-output models: "noise" and "noise_seed", "psnr", models.generate's PNG */
    nmzp_mw_str(w, "diffusion");       /* 2.2: diffusion models: text,image CSVs, "noise_seed"; generate's "steps", "guidance", PNGs */
    nmzp_mw_str(w, "importance-groups"); /* 2.2: a group at a time; a running job's "partial"; a cancel's "groups_total" */
    nmzp_mw_str(w, "output-accuracy"); /* 2.2: epoch "val_output_accuracy", models.test "output_accuracy" */
    nmzp_mw_str(w, "class-match");     /* 2.2: class labels matched by name to the model's classes */
    nmzp_mw_str(w, "checkpoint-batches"); /* 2.3: jobs.train "checkpoint_batches"; a checkpoint holds its job's position */
    nmzp_mw_str(w, "plan-pause-failed");  /* 2.3: a training job that fails with training jobs behind it is paused */
    if (g_srv.cfg.upload_zstd_window_mb > 0)
        nmzp_mw_str(w, "upload-zstd"); /* datasets.upload "encoding": "zstd": one zstd frame per stream */
    if (g_srv.cfg.max_held > 0) nmzp_mw_str(w, "queue-hold"); /* a batch's jobs beyond the queue's limits are held */
    if (g_srv.cfg.max_message_mb > 0)
        nmzp_mw_str(w, "large-messages"); /* a request or an answer larger than a frame as a stream of its map */
    nmzp_mw_str(w, "datasets-derive"); /* datasets.derive: a new CSV dataset with columns added or replaced */
    nmzp_mw_str(w, "job-warnings"); /* epoch events' and job objects' "warnings": collapse checks of training */
    nmzp_mw_str(w, "generate-settings"); /* a text model's length, temperature, end: models.set, models.generate; new text's
                                          * syntax; models.create "line" */
    nmzp_mw_str(w, "hold-limits"); /* max_held_per_user; held jobs count against max_queued_jobs; batches.create jobs */
    nmzp_mw_str(w, "training-settings"); /* models.set "settings" by name; its reply's "training" */
    nmzp_mw_str(w, "model-import"); /* models.import_offset, models.import_upload, models.import */
    nmzp_mw_str(w, "model-inspect"); /* models.gates, models.attention: what a text model does over a text, computed here */
    if (g_srv.cfg.trace_enabled) nmzp_mw_str(w, "trace-views"); /* models.trace/models.step "view": the lines; models.survival */
    if (g_srv.cfg.chat_sessions_per_user > 0)
        nmzp_mw_str(w, "chat"); /* chat.open, chat.turn, chat.close; models.set chat_user, chat_agent */
    if (g_srv.cfg.auth_enabled && accounts_users_mode()) {
        nmzp_mw_str(w, "users");
        nmzp_mw_str(w, "projects");
        nmzp_mw_str(w, "api-tokens");
    }
    /* Capabilities newer than 2.3.0's round 4a come last, new ones after them: a round-4a client keeps the first
     * 1023 bytes of the list joined by commas and drops the rest, so what it knows has to stay within them (the list
     * above is round 4a's, in its order: 1009 bytes with every one the configuration decides). */
    /* (2.3.0's round 5e) */
    nmzp_mw_str(w, "datasets-delete-many"); /* datasets.delete names (NAME*), models; datasets.truncate; "models" */
    nmzp_mw_str(w, "delete-preview");  /* dry_run in datasets.delete, .truncate, models.delete; listed, freed, kept */
    nmzp_mw_str(w, "split-on-demand"); /* a plan cuts each stage's part when it runs, and deletes it after */
    nmzp_mw_str(w, "weights-only-versions"); /* older versions keep their weights only ([storage]) */
    nmzp_mw_str(w, "payload-limits");  /* HELLO and WELCOME max_values, max_depth ([limits] max_payload_*) */
    nmzp_mw_str(w, "wide-sizes"); /* 2.3: sizes of data past 2^31-1 read whole, and sent to a HELLO with wide_sizes */
    nmzp_mw_str(w, "no-fixed-limits"); /* 2.3: tags, validations, an import's files, names: any number and length (§1) */
    /* (2.3.0's round 6a) */
    nmzp_mw_str(w, "split-messages"); /* HELLO/WELCOME "split": a message past the other's limits goes split (§8.3) */
    nmzp_mw_str(w, "tokenize");       /* models.tokenize: how a model's tokenizer cuts a text */
    nmzp_mw_str(w, "vocab-review");   /* models.vocab (the listing), models.vocab_remove (before the model trains) */
    nmzp_mw_str(w, "model-summary");  /* a model's "kind" and a text model's "context" in lists and descriptions */
    nmzp_mw_str(w, "batch-pause");    /* batches.pause, batches.resume; a batch's "paused"; plan items' "version" */
    nmzp_mw_str(w, "project-info");   /* a project's "usage_detail", "description", "last_used"; projects.set */
    nmzp_mw_str(w, "val-per-file");   /* "val_losses", "val_accuracies": each validation dataset's */
    nmzp_mw_str(w, "count-options");  /* models.predict "top", models.test "confusion_max", jobs.train "health_rows" */
    /* (2.3.0's round 6b) */
    nmzp_mw_str(w, "predict-ids"); /* models.predict "ids", "special"; the answer's "ids", each unit's "bytes", "label" */
    /* (2.3.0's round 6c) */
    nmzp_mw_str(w, "explore"); /* models.stages, models.stage_weights, models.stage_values: the network explorer */
    /* (2.3.0's round 6d) */
    nmzp_mw_str(w, "collections"); /* models.embed, collections.*, the collect job; models.set context_*; stage_values
                                    * "pos" resolved for every model */
    nmzp_mw_end_arr(w);
}

/* a device info's text: "" for none (2.3.0's round 5d: they are pointers; one zeroed, never filled, is NULL: after a
 * release without a look before it, or a query that failed early) */
#define DI_TEXT(s) ((s) ? (s) : "")

static void backend_mp(nmzp_mw *w, const char *name) {
    nmz_device_info di;
    int cuda = !strcmp(name, "cuda") && g_srv.cuda_usable, released = 0;
    memset(&di, 0, sizeof di);
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "name", name);
    if (cuda) { /* what the server holds there; after a release, the last look */
        nmzp_mw_key(w, "holding");
        nmzp_mw_map(w);
        released = work_gpu_state(w, &di);
        nmzp_mw_end_map(w);
    }
    if (released) {
        nmzp_mw_kbool(w, "available", 1);
        nmzp_mw_kstr(w, "device", DI_TEXT(di.device));
        if (di.cc_major > 0) { /* from the last look, like the total */
            char cc[16];
            snprintf(cc, sizeof cc, "%d.%d", di.cc_major, di.cc_minor);
            nmzp_mw_kstr(w, "compute_capability", cc);
        }
        nmzp_mw_kint(w, "memory_total_mb", (long long)(di.mem_total >> 20));
        nmzp_mw_knil(w, "memory_free_mb"); /* asking would start the device again */
        nmzp_mw_kint(w, "memory_limit_mb", (long long)(di.mem_limit >> 20));
        nmzp_mw_kfloat(w, "memory_used_mb", 0.0);
        nmzp_mw_kfloat(w, "memory_peak_mb", (double)di.mem_peak / 1048576.0);
        nmzp_mw_kint(w, "jobs_running", 0);
        nmzp_mw_kint(w, "thread_states", 0); /* the release took them */
        nmzp_mw_kint(w, "thread_states_busy", 0);
        nmzp_mw_kfloat(w, "thread_states_mb", 0.0);
        /* the GPU driver and cuDNN as a live answer has them, without starting the device: the
         * driver in force here (the server's [compute] gpu_driver: a request's own lasts only while it
         * computes), and cuDNN from the last look (it is loaded once per process, so what that look saw
         * still holds; no GPU work has run since, or the GPU would not be released) */
        nmzp_mw_kstr(w, "gpu_driver", nmz_gpu_driver_name(nmz_gpu_driver_get()));
        nmzp_mw_kstr(w, "cudnn", DI_TEXT(di.cudnn)[0] ? DI_TEXT(di.cudnn) : NULL);
        if (!DI_TEXT(di.cudnn)[0])
            nmzp_mw_kstr(w, "cudnn_reason",
                         DI_TEXT(di.cudnn_reason)[0] ? DI_TEXT(di.cudnn_reason) : "not known: no look at the GPU before its release");
        nmzp_mw_kint(w, "cudnn_convs", (long long)di.cudnn_convs);
    } else if (nmz_backend_query(name, &di) != NMZ_OK) {
        nmzp_mw_kbool(w, "available", 0);
        nmzp_mw_kstr(w, "reason", DI_TEXT(di.note));
    } else {
        nmzp_mw_kbool(w, "available", 1);
        nmzp_mw_kstr(w, "device", DI_TEXT(di.device));
        if (di.mem_total) {
            char cc[16];
            work_gpu_remember_cc(di.cc_major, di.cc_minor); /* kept for after a release */
            snprintf(cc, sizeof cc, "%d.%d", di.cc_major, di.cc_minor);
            nmzp_mw_kstr(w, "compute_capability", cc);
            nmzp_mw_kint(w, "memory_total_mb", (long long)(di.mem_total >> 20));
            nmzp_mw_kint(w, "memory_free_mb", (long long)(di.mem_free >> 20));
            nmzp_mw_kint(w, "memory_limit_mb", (long long)(di.mem_limit >> 20));
            nmzp_mw_kfloat(w, "memory_used_mb", (double)di.mem_used / 1048576.0);
            nmzp_mw_kfloat(w, "memory_peak_mb", (double)di.mem_peak / 1048576.0);
            nmzp_mw_kint(w, "jobs_running", jobs_running_on_gpu());
            /* the per-thread states: as many as threads compute at once; their memory is in memory_used_mb */
            nmzp_mw_kint(w, "thread_states", di.thread_states);
            nmzp_mw_kint(w, "thread_states_busy", di.thread_states_busy);
            nmzp_mw_kfloat(w, "thread_states_mb", (double)di.mem_thread_states / 1048576.0);
            /* the GPU driver of requests that name none, and cuDNN */
            nmzp_mw_kstr(w, "gpu_driver", DI_TEXT(di.gpu_driver)[0] ? DI_TEXT(di.gpu_driver) : "native");
            nmzp_mw_kstr(w, "cudnn", DI_TEXT(di.cudnn)[0] ? DI_TEXT(di.cudnn) : NULL);
            if (!DI_TEXT(di.cudnn)[0]) nmzp_mw_kstr(w, "cudnn_reason", DI_TEXT(di.cudnn_reason));
            nmzp_mw_kint(w, "cudnn_convs", (long long)di.cudnn_convs);
        } else {
            nmzp_mw_kint(w, "threads", di.threads);
            /* which CPU code runs: fast or reference, and the fast kernels' instruction set */
            nmzp_mw_kstr(w, "cpu_kernels", nmz_cpu_kernels_name(nmz_cpu_kernels_get()));
            nmzp_mw_kstr(w, "cpu_isa", nmz_cpu_kernels_get() == NMZ_CPU_FAST ? nmz_cpu_fast_isa() : "reference loops");
        }
    }
    nmzp_mw_end_map(w);
}

static int op_capabilities(request *rq, nmzp_mw *w, api_error *e) {
    (void)e;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "protocol", conn_protocol(rq->conn));
    nmzp_mw_kstr(w, "version", SERVER_VERSION);
    nmzp_mw_kstr(w, "build", server_build_id()); /* the server's build: older ones send none */
    nmzp_mw_kstr(w, "library_build", nmz_build_id());
    nmzp_mw_kbool(w, "auth", g_srv.cfg.auth_enabled);
    nmzp_mw_key(w, "authentication");
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "mode", g_srv.cfg.auth_enabled ? g_srv.cfg.mode : "none");
    nmzp_mw_key(w, "methods");
    nmzp_mw_arr(w);
    if (g_srv.cfg.auth_enabled) {
        nmzp_mw_str(w, "hmac-sha256");
        if (accounts_users_mode()) nmzp_mw_str(w, "password");
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kint(w, "password_iterations", g_srv.cfg.password_iterations);
    nmzp_mw_kint(w, "max_failures", g_srv.cfg.max_failures);
    nmzp_mw_kint(w, "lockout_s", g_srv.cfg.lockout_s);
    nmzp_mw_end_map(w);
    nmzp_mw_key(w, "backends");
    nmzp_mw_arr(w);
    backend_mp(w, "cpu");
    backend_mp(w, "cuda");
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "default_device", g_srv.default_device);
    nmzp_mw_key(w, "model_cache"); /* counts and MiB only, no names (they may be other projects') */
    mcache_stats(w);
    nmzp_mw_key(w, "save");
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "default", g_srv.cfg.default_save);
    nmzp_mw_key(w, "allowed");
    nmzp_mw_arr(w);
    if (g_srv.cfg.allow_server) nmzp_mw_str(w, "server");
    if (g_srv.cfg.allow_client) nmzp_mw_str(w, "client");
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    nmzp_mw_key(w, "limits");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "max_frame_mb", g_srv.cfg.max_frame_mb);
    nmzp_mw_kint(w, "max_message_mb", g_srv.cfg.max_message_mb);
    nmzp_mw_kfloat(w, "memory_available_mb", (double)nmz_memory_available() / 1048576.0); /* what models and data may take */
    nmzp_mw_kint(w, "max_epochs", g_srv.cfg.max_epochs);
    nmzp_mw_kint(w, "max_concurrent_jobs", g_srv.cfg.max_concurrent);
    nmzp_mw_kint(w, "queue_size", g_srv.cfg.queue_size);
    nmzp_mw_kint(w, "quota_per_user_mb", g_srv.cfg.quota_per_user_mb);
    nmzp_mw_kint(w, "keep_finished_hours", g_srv.cfg.keep_finished_hours);
    nmzp_mw_kint(w, "max_inflight", g_srv.cfg.max_inflight);
    nmzp_mw_kint(w, "idle_timeout_s", g_srv.cfg.idle_timeout_s);
    nmzp_mw_kint(w, "max_connections", g_srv.cfg.max_connections);
    nmzp_mw_kint(w, "heartbeat_s", g_srv.cfg.heartbeat_s);
    nmzp_mw_kint(w, "gpu_minutes_per_day", g_srv.cfg.gpu_minutes_per_day);
    page_limits(rq, w); /* (round 5e) */
    nmzp_mw_end_map(w);
    { /* what applies to the caller now: the settings of its default project (system -> user -> project) */
        const char *proj = rq->u.project[0] ? rq->u.project : DEFAULT_PROJECT;
        nmzp_mw_key(w, "settings");
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "project", proj);
        nmzp_mw_key(w, "values");
        nmzp_mw_map(w);
        if (accounts_role(proj, &rq->u)) settings_json(1, proj, w);
        nmzp_mw_end_map(w);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_key(w, "trace");
    nmzp_mw_map(w);
    nmzp_mw_kbool(w, "enabled", g_srv.cfg.trace_enabled);
    nmzp_mw_kint(w, "max_events", g_srv.cfg.trace_max_events);
    nmzp_mw_end_map(w);
    nmzp_mw_key(w, "datasets"); /* in memory now, and the limit for one job's */
    work_datasets_json(w);
    nmzp_mw_key(w, "dataset_formats");
    nmzp_mw_arr(w);
    nmzp_mw_str(w, "csv");
    nmzp_mw_str(w, "nmzd"); /* datasets.upload takes it (capability datasets-nmzd); it was left out of this list */
    nmzp_mw_str(w, "text");
    nmzp_mw_str(w, "idx-images");
    nmzp_mw_str(w, "idx-labels");
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "capabilities");
    api_capability_list(w);
    nmzp_mw_end_map(w);
    return 0;
}

/* ------------------------------------------------------------ models */

/* "line": a text model in one line (nmz_net_text_line), whole (2.3.0: it was cut at 511 bytes); nothing for
 * another model */
static void text_line_member(nmzp_mw *w, const nmz_net *net) {
    char small[512], *big = NULL;
    int n = nmz_net_text_line(net, small, sizeof small);
    if (n <= 0) return;
    if ((size_t)n >= sizeof small && (big = malloc((size_t)n + 1)) != NULL) nmz_net_text_line(net, big, (size_t)n + 1);
    nmzp_mw_kstr(w, "line", big ? big : small); /* (out of memory: what fitted) */
    free(big);
}

int arg_push(arg_list *a, const char *s, api_error *e) {
    size_t n = strlen(s) + 1;
    if (a->ac == a->cap) {
        int nc = a->cap ? (a->cap > INT_MAX / 2 ? INT_MAX : a->cap * 2) : 16;
        char **nav = nc > a->cap && (size_t)nc <= SIZE_MAX / sizeof *nav ? realloc(a->av, (size_t)nc * sizeof *nav) : NULL;
        if (!nav) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        a->av = nav;
        a->cap = nc;
    }
    if (!(a->av[a->ac] = malloc(n))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    memcpy(a->av[a->ac], s, n);
    a->ac++;
    return 0;
}

void arg_list_free(arg_list *a) {
    int i;
    for (i = 0; i < a->ac; i++) free(a->av[i]);
    free(a->av);
    memset(a, 0, sizeof *a);
}

static int str_list(const nmzp_val *v, const char *what, arg_list *av, api_error *e) {
    size_t i;
    if (v->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is an array of str", what);
    for (i = 0; i < v->n; i++) {
        const char *s = nmzp_str(v->items[i]);
        if (!s || strlen(s) != v->items[i]->len) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is an array of str", what);
        if (arg_push(av, s, e)) return -1;
    }
    return 0;
}

static int pair(arg_list *av, const char *flag, const nmzp_val *j, const char *key, api_error *e) {
    const nmzp_val *v = nmzp_get(j, key);
    if (nmzp_is_nil(v)) return 0;
    if (!nmzp_str(v)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is a str", key);
    return arg_push(av, flag, e) || arg_push(av, nmzp_str(v), e) ? -1 : 0;
}

/* the arguments of `new` from a models.create request */
static int create_args(const nmzp_val *j, arg_list *av, api_error *e) {
    const nmzp_val *args = nmzp_get(j, "args"), *layers = nmzp_get(j, "layers");
    const char *keys[] = {"input", "layers", "dataset", "loss", "normalize", "seed", "items",
                          "strip_diacritics", "unify_alef", "options", "length", "temperature", "end", NULL};
    int k, structured = 0, bv;
    for (k = 0; keys[k]; k++) structured |= !nmzp_is_nil(nmzp_get(j, keys[k]));
    if (!nmzp_is_nil(nmzp_get(j, "preset")))
        return api_fail(e, NMZP_E_BAD_REQUEST, "presets are files of the program, not the server's: send the preset's "
                                               "arguments (\"args\", or \"input\" and \"layers\")");
    for (k = 0; args && k < (int)args->n; k++) /* an older program sends --preset NAME as it was typed */
        if (nmzp_str(args->items[k]) && !strcmp(nmzp_str(args->items[k]), "--preset"))
            return api_fail(e, NMZP_E_BAD_REQUEST, "presets are files of the program, not the server's: a program "
                                                   "of NeuroMZ 2.1 sends the preset's arguments");
    if (!nmzp_is_nil(args) && structured)
        return api_fail(e, NMZP_E_BAD_REQUEST, "send \"args\" or the fields (input, layers, ...), not both");
    if (!nmzp_is_nil(args)) return str_list(args, "args", av, e);
    if (!nmzp_is_nil(nmzp_get(j, "input"))) {
        if (!nmzp_get_str(j, "input")) return api_fail(e, NMZP_E_BAD_REQUEST, "\"input\" is a str");
        if (arg_push(av, nmzp_get_str(j, "input"), e)) return -1;
    }
    if (!nmzp_is_nil(layers) && str_list(layers, "layers", av, e)) return -1;
    if (pair(av, "--vocab", j, "dataset", e) || /* the vocabulary's text */
        pair(av, "--loss", j, "loss", e) || pair(av, "--normalize", j, "normalize", e) ||
        pair(av, "--end", j, "end", e))
        return -1;
    { /* the generation settings stored with a text model */
        static const char *const nk[2][2] = {{"length", "--length"}, {"temperature", "--temperature"}};
        for (k = 0; k < 2; k++) {
            double d;
            char s[40];
            if (nmzp_is_nil(nmzp_get(j, nk[k][0]))) continue;
            if (!nmzp_get_num(j, nk[k][0], &d)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is a number", nk[k][0]);
            snprintf(s, sizeof s, "%.17g", d);
            if (arg_push(av, nk[k][1], e) || arg_push(av, s, e)) return -1;
        }
    }
    if (!nmzp_is_nil(nmzp_get(j, "seed"))) {
        long long sv;
        char s[32];
        if (!nmzp_get_int(j, "seed", &sv) || sv < 0) return api_fail(e, NMZP_E_BAD_REQUEST, "seed is a non-negative integer");
        snprintf(s, sizeof s, "%lld", sv);
        if (arg_push(av, "--seed", e) || arg_push(av, s, e)) return -1;
    }
    if (nmzp_get_bool(j, "items", &bv) && arg_push(av, bv ? "--items" : "--no-items", e)) return -1;
    if (nmzp_get_bool(j, "strip_diacritics", &bv) && bv && arg_push(av, "--strip-diacritics", e)) return -1;
    if (nmzp_get_bool(j, "unify_alef", &bv) && bv && arg_push(av, "--unify-alef", e)) return -1;
    if (!nmzp_is_nil(nmzp_get(j, "options")) && work_option_tokens(nmzp_get(j, "options"), av, e)) return -1;
    return 0;
}

static int op_create(request *rq, nmzp_mw *w, api_error *e) {
    arg_list av = {0};
    char save[8];
    int overwrite = 0, created = 0, r = -1;
    nmz_net *net = NULL;
    nmzp_buf lines;
    nmzp_mw lw;
    const char *name;
    char proj[NAME_N];
    nmzp_buf_init(&lines);
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        flag_arg(rq, "overwrite", &overwrite, e) || save_arg(rq, save, e) || create_args(rq->args, &av, e))
        goto out;
    if (writable_model(name, e)) goto out;
    nmzp_mw_init(&lw, &lines);
    nmzp_mw_arr(&lw);
    if (work_build(av.av, av.ac, &rq->u, &net, &lw, e) ||
        store_put_model(proj, name, &rq->u, save, net, overwrite ? 1 : 0, NULL, NULL, &created, e))
        goto out;
    if (!created) jobs_model_gone(proj, name); /* a new model in the old one's place: the old one's jobs are not its */
    nmzp_mw_end_arr(&lw);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "model");
    if (store_model_json(proj, name, 1, w, e)) goto out;
    nmzp_mw_key(w, "explanation");
    nmzp_mw_raw(w, lines.data, lines.len);
    text_line_member(w, net); /* a text model */
    nmzp_mw_kbool(w, "created", created);
    nmzp_mw_end_map(w);
    r = 0;
out:
    arg_list_free(&av);
    nmz_net_free(net);
    nmzp_buf_free(&lines);
    return r;
}

static int op_list_models(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    int64_t limit;
    const char *cursor;
    if (api_project(rq, ROLE_READER, proj, e) || page_args(rq, 1000, &limit, &cursor, e)) return -1;
    store_models_json(proj, cursor, limit, w);
    return 0;
}

static int op_describe(request *rq, nmzp_mw *w, api_error *e) {
    const char *name;
    char proj[NAME_N];
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e)) return -1;
    return store_model_json(proj, name, 1, w, e);
}

/* model `to` as a copy of model (or version) `from`: its file as it is (weights, optimizer state, settings), kept
 * as `storage`; replace and sha as store_put_model_file's */
int api_copy_model(const char *project, const char *from, const char *to, const user *u, const char *storage, int replace,
                   const char *sha, api_error *e) {
    char path[CFG_PATH], copy[CFG_PATH];
    nmz_net *net = NULL;
    int r = -1;
    if (store_model_file(project, from, path, sizeof path, NULL, NULL, e) || work_load_structure(path, &net, e)) goto out;
    if (temp_path(copy, sizeof copy, "copy") || nmz_file_copy(path, copy, 0) != NMZ_OK) {
        api_fail(e, NMZP_E_INTERNAL, "cannot copy the model %s: %s", from, nmz_last_error());
        goto out;
    }
    if (store_put_model_file(project, to, u, storage, copy, net, replace, sha, NULL, e)) {
        plat_remove(copy);
        goto out;
    }
    r = 0;
out:
    nmz_net_free(net);
    return r;
}

/* NAME deletes the model and its saved versions, NAME@LABEL one version, latest only the current NAME,
 * which then continues from its newest version (that version's content, writable; the version stays) */
static int op_delete_model(request *rq, nmzp_mw *w, api_error *e) {
    const char *name;
    char proj[NAME_N], job[24], ver[NAME_N], storage[8], sha[65], vjob[24];
    int latest = 0, versions, dry = 0;
    store_tally t;
    memset(&t, 0, sizeof t);
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) || flag_arg(rq, "latest", &latest, e) ||
        flag_arg(rq, "dry_run", &dry, e)) /* (round 5e: delete-preview) */
        return -1;
    versions = !strchr(name, '@') && !latest;
    if (latest && strchr(name, '@'))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"latest\" takes a model's name, not a saved version (%s)", name);
    if (!dry && jobs_using_model(proj, name, versions, job, sizeof job))
        return api_fail(e, NMZP_E_CONFLICT, "job %s uses %s%s: cancel it or wait for it to end", job, name,
                        versions ? " or one of its saved versions" : "");
    if (!latest) {
        nmzp_mw_map(w);
        nmzp_mw_key(w, "deleted");
        if (store_delete_model_t(proj, name, &rq->u, versions, dry, &t, w, e)) return store_tally_free(&t), -1;
        if (dry) { /* (round 5e) what a delete now would be refused for */
            int busy = jobs_using_model(proj, name, versions, job, sizeof job);
            nmzp_mw_kbool(w, "dry_run", 1);
            nmzp_mw_kstr(w, "blocked_by", busy ? job : NULL);
        } else {
            jobs_model_gone(proj, name);
            if (versions) store_datasets_relink(proj, name, NULL); /* (round 5e) the whole model: its datasets' links */
        }
        store_tally_json(&t, w);
        nmzp_mw_end_map(w);
    } else {
        if (store_newest_version(proj, name, ver, sizeof ver, storage, sha, vjob, e)) return -1;
        if (!ver[0]) { /* no version left: the model goes */
            nmzp_mw_map(w);
            nmzp_mw_key(w, "deleted");
            if (store_delete_model_t(proj, name, &rq->u, 0, dry, &t, w, e)) return store_tally_free(&t), -1;
            if (!dry) jobs_model_gone(proj, name);
            else {
                nmzp_mw_kbool(w, "dry_run", 1);
                nmzp_mw_kstr(w, "blocked_by", jobs_using_model(proj, name, 0, job, sizeof job) ? job : NULL);
            }
            store_tally_json(&t, w);
            nmzp_mw_end_map(w);
        } else {
            /* (round 5e) the model becomes a copy of its newest version, which stays: what it frees is the
             * difference of their sizes */
            long long old_size = store_model_size(proj, name), new_size = store_model_size(proj, ver);
            if (!dry) {
                if (api_copy_model(proj, ver, name, &rq->u, storage, 1, sha[0] ? sha : NULL, e)) return -1;
                if (vjob[0]) store_model_set_job(proj, name, vjob); /* made by the job that made the version */
            }
            t.listed = old_size > 0 ? old_size : 0;
            t.freed = old_size > new_size && new_size >= 0 ? old_size - new_size : 0;
            if (new_size > 0)
                store_tally_kept(&t, old_size < new_size ? old_size : new_size,
                                 "it is a copy of its newest version now (that version stays)", "%s (%s)", name, ver);
            nmzp_mw_map(w);
            nmzp_mw_key(w, "deleted");
            nmzp_mw_arr(w);
            nmzp_mw_end_arr(w);
            nmzp_mw_kstr(w, "restored_from", ver);
            if (dry) {
                nmzp_mw_kbool(w, "dry_run", 1);
                nmzp_mw_kstr(w, "blocked_by", jobs_using_model(proj, name, 0, job, sizeof job) ? job : NULL);
            }
            nmzp_mw_key(w, "model");
            if (store_model_json(proj, name, 0, w, e)) nmzp_mw_nil(w); /* deleted meanwhile */
            store_tally_json(&t, w);
            nmzp_mw_end_map(w);
        }
    }
    store_tally_free(&t);
    if (!dry && (rq->u.perms & PERM_ADMIN))
        audit_line("model_deleted", "by=%s project=%s model=%s%s", log_quote(rq->u.name), proj, name,
                   latest ? " latest=true" : versions ? " versions=true" : "");
    return 0;
}

/* (2.3.0) a model as the answer to a change of it carries it (its short description), for a client without
 * wide_sizes: checked before the change */
static int model_fits(const char *proj, const char *name, api_error *e) {
    nmzp_buf b;
    nmzp_mw w;
    api_error ignored;
    if (!t_narrow) return 0;
    memset(&ignored, 0, sizeof ignored);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    (void)store_model_json(proj, name, 0, &w, &ignored); /* (no such model: the change says so itself) */
    nmzp_buf_free(&b);
    api_error_clear(&ignored);
    return api_commit_check(NULL, e);
}

/* models.rename: a model and every saved version of it (NAME@LABEL: NEW@LABEL), stored where "save" says (the
 * server's default without it); refused while a job uses any of them, and when a model of a new name exists */
static int op_rename_model(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *to;
    char proj[NAME_N], save[8], job[24];
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        name_arg(rq, "new_name", "model", &to, e) || save_arg(rq, save, e))
        return -1;
    if (strchr(name, '@') || strchr(to, '@'))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "a saved version (%s) is not renamed by itself: rename its model, "
                        "and the versions go with it", strchr(name, '@') ? name : to);
    if (!strcmp(name, to)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' is the model's name already", name);
    if (jobs_using_model(proj, name, 1, job, sizeof job))
        return api_fail(e, NMZP_E_CONFLICT, "job %s uses %s or one of its saved versions: cancel it or wait for it to end",
                        job, name);
    if (model_fits(proj, name, e)) return -1;
    nmzp_mw_map(w);
    nmzp_mw_key(w, "renamed");
    if (store_rename_model(proj, name, to, &rq->u, save, w, e)) return -1;
    store_datasets_relink(proj, name, to); /* (round 5e) the datasets it trained on are the renamed one's */
    jobs_model_renamed(proj, name, to); /* its jobs go with it */
    nmzp_mw_key(w, "model");
    if (store_model_json(proj, to, 0, w, e)) nmzp_mw_nil(w); /* deleted meanwhile */
    nmzp_mw_end_map(w);
    if (rq->u.perms & PERM_ADMIN)
        audit_line("model_renamed", "by=%s project=%s model=%s to=%s", log_quote(rq->u.name), proj, name, to);
    return 0;
}

/* models.copy: a model, or a saved version (NAME@LABEL), as a new model of its own: writable, its file copied whole
 * (its optimizer state too), none of the source's versions */
static int op_copy_model(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *to;
    char proj[NAME_N], save[8], path[CFG_PATH], tmp[CFG_PATH];
    nmz_net *net = NULL;
    nmz_status s;
    int overwrite = 0, created = 0, r = -1;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        name_arg(rq, "new_name", "model", &to, e) || flag_arg(rq, "overwrite", &overwrite, e) || save_arg(rq, save, e))
        return -1;
    if (writable_model(to, e)) return -1;
    if (!strcmp(name, to)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' is the model's own name", name);
    if (store_model_file(proj, name, path, sizeof path, NULL, NULL, e)) return -1;
    if (temp_path(tmp, sizeof tmp, "copy")) return api_fail(e, NMZP_E_INTERNAL, "the temporary path is too long");
    s = nmz_file_copy(path, tmp, 0); /* (a new version of the source meanwhile replaces its name, not these bytes) */
    if (s != NMZ_OK) {
        plat_remove(tmp);
        return api_lib_fail(e, s, "copying the model");
    }
    if (!work_load_structure(tmp, &net, e) &&
        !store_put_model_file(proj, to, &rq->u, save, tmp, net, overwrite, NULL, &created, e)) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "copied_from", name);
        nmzp_mw_kbool(w, "created", created);
        nmzp_mw_key(w, "model");
        if (store_model_json(proj, to, 1, w, e)) nmzp_mw_nil(w);
        nmzp_mw_end_map(w);
        r = 0;
        if (rq->u.perms & PERM_ADMIN)
            audit_line("model_copied", "by=%s project=%s model=%s to=%s", log_quote(rq->u.name), proj, name, to);
    }
    plat_remove(tmp); /* (moved into the store when it was put) */
    nmz_net_free(net);
    return r;
}

static int op_upload_model(request *rq, nmzp_mw *w, api_error *e) {
    char save[8], sha[65];
    nmz_net *net = NULL;
    int created = 0, overwrite = 0, r = -1;
    const char *name;
    char proj[NAME_N];
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        flag_arg(rq, "overwrite", &overwrite, e) || save_arg(rq, save, e))
        return -1;
    if (writable_model(name, e)) return -1;
    if (plat_file_size(rq->file) <= 0) return api_fail(e, NMZP_E_BAD_REQUEST, "the stream is the model file (.nmz): it is empty");
    if (file_sha256(rq->file, sha)) return api_fail(e, NMZP_E_INTERNAL, "cannot read the upload");
    /* sha: the file as sent (a client that has it asks first). The file is checked whole as it is read (layout,
     * sizes, checksum) without holding its values, and stored as it is: loaded when it is used */
    if (!work_load_structure(rq->file, &net, e) &&
        !store_put_model_file(proj, name, &rq->u, save, rq->file, net, overwrite, sha, &created, e)) {
        nmzp_mw_map(w);
        nmzp_mw_key(w, "model");
        if (!store_model_json(proj, name, 1, w, e)) {
            nmzp_mw_kbool(w, "created", created);
            nmzp_mw_end_map(w);
            r = 0;
        }
    }
    nmz_net_free(net);
    return r;
}

/* "optimizer": false asks for the model without its optimizer state (velocity, Adam moments): smaller, and
 * enough to predict, test and fine-tune with a fresh optimizer. 1 = with it (the default), 0 = without */
static int optimizer_arg(const request *rq, int *with, api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, "optimizer");
    *with = 1;
    if (nmzp_is_nil(v)) return 0;
    if (!nmzp_bool(v, with)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"optimizer\" is a bool");
    return 0;
}

/* an error of the request itself (its arguments), found before anything was computed: the net is unchanged */
static int request_error(const api_error *e) {
    return e->code == NMZP_E_BAD_REQUEST || e->code == NMZP_E_INVALID_ARGUMENT;
}

/* the model file as it is (optimizer 1), without its optimizer state (0), or its structure alone (structure 1:
 * no parameter values) */
static int stream_file(request *rq, const char *path, const char *name, int64_t version, const char *storage,
                       const char *job, int optimizer, int structure, api_error *e) {
    long long offset = 0, n = 0;
    char tmp[CFG_PATH] = "", hex[65];
    nmzp_buf head;
    nmzp_mw w;
    FILE *f;
    int r;
    if (!optimizer || structure) { /* the file copied without its state or values, piece by piece: not loaded */
        nmz_status s;
        if (temp_path(tmp, sizeof tmp, structure ? "structure" : "slim"))
            return api_fail(e, NMZP_E_INTERNAL, "the temporary path is too long"), 1;
        s = nmz_file_copy(path, tmp, structure ? NMZ_SAVE_STRUCTURE : NMZ_SAVE_NO_OPTIMIZER);
        if (s != NMZ_OK) {
            plat_remove(tmp);
            return api_lib_fail(e, s, structure ? "saving the model's structure" : "saving the model without its optimizer"), 1;
        }
        path = tmp;
        if (structure) optimizer = 0;
    }
    /* the file stays open from its hashing to its last byte sent: a new version written meanwhile replaces
     * the name, not these bytes */
    f = plat_fopen_shared(path, "rb");
    if (tmp[0]) plat_remove(tmp); /* (open: its bytes stay readable) */
    if (!f || file_hash(f, &n, hex)) {
        if (f) fclose(f);
        return api_fail(e, NMZP_E_INTERNAL, "cannot read the model file"), 1;
    }
    /* "offset" resumes a download that broke off; the head says the whole file's size and SHA-256, the
     * stream is the bytes from offset on */
    if (!nmzp_is_nil(nmzp_get(rq->args, "offset")) &&
        (!nmzp_get_int(rq->args, "offset", &offset) || offset < 0 || offset > n)) {
        fclose(f);
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"offset\" is 0..%lld (the file's size)", n), 1;
    }
    nmzp_buf_init(&head);
    nmzp_mw_init(&w, &head);
    nmzp_mw_map(&w);
    if (job) nmzp_mw_kstr(&w, "id", job);
    nmzp_mw_kstr(&w, "name", name);
    if (version > 0) nmzp_mw_kint(&w, "version", version);
    if (storage) nmzp_mw_kstr(&w, "storage", storage);
    nmzp_mw_kint(&w, "size", n);
    nmzp_mw_kstr(&w, "sha256", hex);
    nmzp_mw_kint(&w, "offset", offset);
    nmzp_mw_kbool(&w, "optimizer", optimizer); /* what the file holds */
    if (structure) nmzp_mw_kbool(&w, "parameters", 0); /* names and shapes, no values */
    nmzp_mw_end_map(&w);
    r = send_file_stream(rq, &head, f, offset, n - offset, e);
    nmzp_buf_free(&head);
    fclose(f);
    return r;
}

static int op_download(request *rq, api_error *e) {
    char path[CFG_PATH], storage[8] = "", proj[NAME_N];
    int64_t version = 0;
    const char *name;
    int r, optimizer, params = 1;
    const nmzp_val *pv;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) || optimizer_arg(rq, &optimizer, e))
        return 1;
    pv = nmzp_get(rq->args, "parameters"); /* false: the structure alone, to describe the model */
    if (!nmzp_is_nil(pv) && !nmzp_bool(pv, &params)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"parameters\" is a bool"), 1;
    if (store_model_file(proj, name, path, sizeof path, &version, storage, e)) return 1;
    r = stream_file(rq, path, name, version, storage, NULL, optimizer, !params, e);
    /* a whole download, with the training state: its retention may delete it now (a slim copy cannot replace it) */
    if (r == 0 && optimizer && params) store_model_downloaded(proj, name, version);
    return r;
}

/* models.parameters: the values of chosen parameters, for a program that holds the model's structure
 * (a remote `show weights`, `show filters`): "layers" (0-based indices; absent = every layer), "max_columns"
 * (0 or absent = every column; else the first N of each row, a row being the last dimension). The stream: per
 * tensor, u32 layer, u32 parameter, u32 rank, rank x u32 shape, u32 columns kept, then rows x columns float32,
 * all little-endian; the head says "tensors" and "max_columns". (2.3.0) A dimension of 2^32 or more: rank, shape
 * and columns kept are u64 instead, and the head says "wide": true (PROTOCOL §12.2), for a client with wide_sizes;
 * one past 2^31-1 is refused to a client without (§4.5), which reads them as int32 */
void *api_keep_bin(const int64_t *n, int64_t T, int *wide) {
    unsigned char *b;
    int64_t i;
    int k, w = 0;
    for (i = 0; i < T; i++) {
        w |= n[i] > INT32_MAX || n[i] < INT32_MIN;
        api_size_seen("n_keep", n[i]);
    }
    if (!(b = malloc((size_t)T * (w ? 8 : 4) + 1))) return NULL;
    for (i = 0; i < T; i++) {
        uint64_t u = (uint64_t)n[i];
        for (k = 0; k < (w ? 8 : 4); k++) b[(size_t)i * (w ? 8 : 4) + (size_t)k] = (unsigned char)(u >> (8 * k));
    }
    *wide = w;
    return b;
}

void api_param_head(nmzp_buf *out, int wide, int layer, int param, int rank, const int64_t *shape, int64_t keep) {
    unsigned char b[8];
    int d, k;
#define PUT(x, n)                                                                                                      \
    do {                                                                                                               \
        uint64_t u_ = (uint64_t)(x);                                                                                   \
        for (k = 0; k < (n); k++) b[k] = (unsigned char)(u_ >> (8 * k));                                               \
        nmzp_buf_add(out, b, (size_t)(n));                                                                             \
    } while (0)
    PUT(layer, 4);
    PUT(param, 4);
    PUT(rank, wide ? 8 : 4);
    for (d = 0; d < rank; d++) PUT(shape[d], wide ? 8 : 4);
    PUT(keep, wide ? 8 : 4);
#undef PUT
}

static int op_parameters(request *rq, api_error *e) {
    char path[CFG_PATH], storage[8] = "", proj[NAME_N];
    int64_t version = 0;
    const char *name;
    const nmzp_val *lv, *mv;
    long long maxc = 0;
    nmz_net *net = NULL;
    nmzp_buf out, head;
    nmzp_mw w;
    int i, j, d, nl, tensors = 0, r, wide = 0;
    char *want = NULL;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e)) return 1;
    mv = nmzp_get(rq->args, "max_columns");
    if (!nmzp_is_nil(mv) && (!nmzp_int(mv, &maxc) || maxc < 0)) /* (2.3.0: any; it was at most 10^9) */
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"max_columns\" is an integer >= 0 (0 = every column)"), 1;
    if (store_model_file(proj, name, path, sizeof path, &version, storage, e) || work_load(path, &net, e)) return 1;
    nl = nmz_net_layer_count(net);
    lv = nmzp_get(rq->args, "layers");
    if (!(want = calloc((size_t)nl + 1, 1))) {
        nmz_net_free(net);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory"), 1;
    }
    if (nmzp_is_nil(lv)) {
        memset(want, 1, (size_t)nl);
    } else if (lv->type != NMZP_ARRAY) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"layers\" is an array of layer indices (0-based)");
        goto done_err;
    } else {
        size_t k;
        for (k = 0; k < lv->n; k++) {
            long long li;
            if (!nmzp_int(lv->items[k], &li) || li < 0 || li >= nl) {
                api_fail(e, NMZP_E_BAD_REQUEST, "\"layers\": layer %lld does not exist (the model has %d)", li, nl);
                goto done_err;
            }
            want[li] = 1;
        }
    }
    /* (2.3.0) the layout: u32 when every number fits, else u64 for rank, shape and columns kept ("wide": true), to
     * a client that reads sizes past 2^31-1 whole; to another one, refused before anything is made (§4.5) */
    for (i = 0; i < nl; i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; want[i] && j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *t = nmz_layer_param_value(l, j);
            for (d = 0; d < t->rank; d++) {
                wide |= (uint64_t)t->shape[d] > UINT32_MAX;
                api_size_seen("shape", t->shape[d]); /* (columns kept: at most the last one) */
            }
        }
    }
    if (size_check(rq, e)) goto done_err;
    nmzp_buf_init(&out);
    for (i = 0; i < nl; i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        if (!want[i]) continue;
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *t = nmz_layer_param_value(l, j);
            size_t rows, cols, keep, rr;
            const float *v = t->data;
            cols = t->rank ? (size_t)t->shape[t->rank - 1] : 1;
            rows = cols ? (size_t)t->size / cols : 0;
            keep = maxc > 0 && (uint64_t)maxc < (uint64_t)cols ? (size_t)maxc : cols;
            api_param_head(&out, wide, i, j, t->rank, t->shape, (int64_t)keep);
            for (rr = 0; rr < rows && !out.oom; rr++) { /* little-endian float32, in pieces */
                unsigned char le[4096];
                size_t c, n;
                for (c = 0; c < keep; c += n) {
                    n = keep - c < sizeof le / 4 ? keep - c : sizeof le / 4;
                    nmzp_f32_write(v + rr * cols + c, n, le);
                    nmzp_buf_add(&out, le, n * 4);
                }
            }
            tensors++;
        }
    }
    free(want);
    nmz_net_free(net);
    if (out.oom) {
        nmzp_buf_free(&out);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory"), 1;
    }
    nmzp_buf_init(&head);
    nmzp_mw_init(&w, &head);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "name", name);
    if (version > 0) nmzp_mw_kint(&w, "version", version);
    nmzp_mw_kint(&w, "tensors", tensors);
    nmzp_mw_kint(&w, "max_columns", maxc);
    if (wide) nmzp_mw_kbool(&w, "wide", 1); /* (2.3.0) u64 rank, shape and columns kept */
    nmzp_mw_kint(&w, "size", (long long)out.len);
    nmzp_mw_end_map(&w);
    r = send_stream(rq, &head, out.data, out.len, e);
    nmzp_buf_free(&head);
    nmzp_buf_free(&out);
    return r;
done_err:
    free(want);
    nmz_net_free(net);
    return 1;
}

/* where a request's net came from: "model_cache" hit, miss or off, and the seconds it took */
static void cache_fields(nmzp_mw *w, const mcache_ref *ref) {
    nmzp_mw_kstr(w, "model_cache", ref->hit ? "hit" : mcache_enabled() ? "miss" : "off");
    nmzp_mw_kfloat(w, "load_s", ref->load_s);
}

/* inference: the model for this request (the model cache's, else loaded for it), on the device asked for */
typedef int (*infer_fn)(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e);

static int infer(request *rq, infer_fn fn, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], used[8];
    nmz_net *net = NULL;
    const char *name, *device = nmzp_get_str(rq->args, "device");
    char proj[NAME_N];
    int r = -1;
    int64_t keep = -1;
    unsigned long long stamp = 0;
    char rev[80] = "";
    mcache_ref ref;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        work_keep_alive(rq->args, proj, rq->u.name, &keep, e))
        return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "device")) && !device) return api_fail(e, NMZP_E_BAD_REQUEST, "\"device\" is a str");
    if (store_model_file_revision(proj, name, path, sizeof path, &stamp, rev, sizeof rev, e) || work_gpu_driver(rq->args, e) ||
        work_device(device, used, sizeof used, e))
        return -1;
    work_device_keep(keep); /* the GPU stays this long after the request */
    if (!mcache_load(proj, name, path, stamp, used, &net, &ref, e)) {
        nmzp_mw_map(w);
        if (!fn(net, rq->args, w, e)) {
            nmzp_mw_kstr(w, "device", used);
            cache_fields(w, &ref);
            /* (round 6b, predict-ids) the stored model's revision: a client building a text step by step sees the
             * model change between two steps */
            if (fn == work_predict || fn == work_stage_values) nmzp_mw_kstr(w, "revision", rev);
            nmzp_mw_end_map(w);
            r = 0;
        }
        /* a refused request (bad or invalid arguments: a stream asked of a model of items, a count, a length) never
         * changed the net: it stays cached, so the request that follows hits it */
        mcache_done(&ref, net, keep, r == 0 || request_error(e)); /* before the GPU's count drops: its release never
                                                                    * meets this net */
    }
    work_device_done();
    return r;
}

static int op_predict(request *rq, nmzp_mw *w, api_error *e) { return infer(rq, work_predict, w, e); }
static int op_stage_values(request *rq, nmzp_mw *w, api_error *e) { return infer(rq, work_stage_values, w, e); }
static int op_test(request *rq, nmzp_mw *w, api_error *e) { return infer(rq, work_test, w, e); }
static int op_generate(request *rq, nmzp_mw *w, api_error *e) { return infer(rq, work_generate, w, e); }

/* models.generate_stream: RESPONSE MORE {"kind": "text", "device"}, the text as DATA frames as it is produced,
 * END {size, sha256} of all of it, as a download (§8.2) */
typedef struct gen_stream {
    request *rq;
    nmzp_sha256 sha;
    uint64_t size;
    int started, gone;
    char used[8];
    const mcache_ref *ref;
    int chat;                /* a chat turn: END says what the session's cache gave and holds */
    int64_t reused, cached;  /* (2.3.0: sizes, 64-bit) */
    int64_t window;          /* the window the text slides past (nmz_gen_window), in the head; 0 none */
    int refused;             /* the head carried a size a client without wide_sizes cannot read (§4.5) */
    size_note note;
} gen_stream;

/* the head (1 when it was not sent: the connection is gone, or refused when gs->refused) */
static int gen_head(gen_stream *gs) {
    nmzp_buf head;
    nmzp_mw w;
    int r;
    api_size_take(NULL); /* (what the generation noted before its first piece is not the head's) */
    nmzp_buf_init(&head);
    nmzp_mw_init(&w, &head);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "kind", "text");
    nmzp_mw_kstr(&w, "device", gs->used);
    if (gs->window) api_size(&w, "window", gs->window);
    if (gs->ref) cache_fields(&w, gs->ref);
    nmzp_mw_end_map(&w);
    api_size_note_free(&gs->note);
    api_size_take(&gs->note);
    if (gs->note.key && !conn_wide_sizes(gs->rq->conn)) {
        nmzp_buf_free(&head);
        gs->refused = 1;
        return 1;
    }
    r = conn_send(gs->rq->conn, NMZP_RESPONSE, NMZP_MORE, gs->rq->id, head.data, head.len);
    nmzp_buf_free(&head);
    gs->started = 1;
    return r;
}

static int gen_piece(void *arg, const char *p, size_t n) {
    gen_stream *gs = (gen_stream *)arg;
    if (gs->rq->abort || gs->refused) return 1; /* the client stopped listening: the generation ends */
    if (!gs->started && gen_head(gs)) {
        if (!gs->refused) gs->gone = 1;
        return 1;
    }
    if (n && conn_send(gs->rq->conn, NMZP_DATA, NMZP_MORE, gs->rq->id, p, n)) {
        gs->gone = 1;
        return 1;
    }
    nmzp_sha256_update(&gs->sha, p, n);
    gs->size += n;
    return 0;
}

/* after the generation (failed: it returned an error): END {size, sha256[, reused, cached]}, or the error (also
 * after the head and some text: an ERROR ends a stream). 0 sent, 1 an error to answer, -1 the connection is gone */
static int gen_finish(gen_stream *gs, int failed, api_error *e) {
    request *rq = gs->rq;
    unsigned char digest[32];
    nmzp_buf end;
    nmzp_mw w;
    int r;
    if (gs->gone) return -1; /* the connection is gone: nothing more can be sent */
    if (gs->refused) { /* its head would carry a size this client cannot read (§4.5): refused, before any text */
        return api_size_refuse(&gs->note, e), 1;
    }
    if (rq->abort) api_fail(e, NMZP_E_CANCELLED, "the generation was aborted");
    if (failed || rq->abort) return 1; /* the ERROR ends the stream, after its head too (§7.4): the client reads to it */
    if (!gs->started && gen_head(gs)) {
        if (gs->refused) return api_size_refuse(&gs->note, e), 1;
        return -1;
    }
    nmzp_sha256_final(&gs->sha, digest);
    nmzp_buf_init(&end);
    nmzp_mw_init(&w, &end);
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "size", (long long)gs->size);
    nmzp_mw_kbin(&w, "sha256", digest, 32);
    if (gs->chat) {
        api_size(&w, "reused", gs->reused);
        api_size(&w, "cached", gs->cached);
    }
    nmzp_mw_end_map(&w);
    {
        size_note n;
        api_size_take(&n);
        if (n.key && !conn_wide_sizes(rq->conn)) { /* the ERROR ends the stream instead of END (§4.5) */
            nmzp_buf_free(&end);
            api_size_refuse(&n, e);
            api_size_note_free(&n);
            return 1;
        }
        api_size_note_free(&n);
    }
    r = conn_send(rq->conn, NMZP_END, 0, rq->id, end.data, end.len) ? -1 : 0;
    nmzp_buf_free(&end);
    return r;
}

static int op_generate_stream(request *rq, api_error *e) {
    char path[CFG_PATH], proj[NAME_N];
    nmz_net *net = NULL;
    const char *name, *device = nmzp_get_str(rq->args, "device");
    int64_t keep = -1;
    gen_stream gs;
    int r = 1;
    unsigned long long stamp = 0;
    mcache_ref ref;
    memset(&gs, 0, sizeof gs);
    gs.rq = rq;
    nmzp_sha256_init(&gs.sha);
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        work_keep_alive(rq->args, proj, rq->u.name, &keep, e))
        return 1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "device")) && !device) return api_fail(e, NMZP_E_BAD_REQUEST, "\"device\" is a str"), 1;
    if (store_model_file_stamp(proj, name, path, sizeof path, &stamp, e) || work_gpu_driver(rq->args, e) ||
        work_device(device, gs.used, sizeof gs.used, e))
        return 1;
    work_device_keep(keep);
    if (!mcache_load(proj, name, path, stamp, gs.used, &net, &ref, e)) {
        gs.ref = &ref;
        r = gen_finish(&gs, work_generate_stream(net, rq->args, gen_piece, &gs, &gs.window, e) != 0, e);
        api_size_note_free(&gs.note);
        /* a generation the client stopped ended cleanly (the library resets the net): the net stays usable */
        mcache_done(&ref, net, keep, r == 0 || rq->abort || gs.gone || (!gs.started && request_error(e)));
    }
    work_device_done();
    return r;
}

/* chat.open: the model loaded for this connection with its generation session (chat.c); a text model with its
 * chat format. Its turns compute on `device` (the server's default without it), where the model and its cache
 * stay */
static int op_chat_open(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], id[40], used[8];
    const char *name, *device = nmzp_get_str(rq->args, "device");
    nmz_net *net = NULL;
    int driver;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e)) return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "device")) && !device) return api_fail(e, NMZP_E_BAD_REQUEST, "\"device\" is a str");
    if (work_device_resolve(device, used, sizeof used, e) || work_gpu_driver_parse(rq->args, &driver, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, NULL, e) || work_load(path, &net, e))
        return -1;
    if ((!nmz_net_vocab(net) && !nmz_net_tokenizer(net)) || !nmz_net_is_sequence(net)) {
        nmz_net_free(net);
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "chat needs a text model (a vocabulary or a BPE tokenizer)");
    }
    if (!nmz_net_chat_user(net) || !nmz_net_chat_agent(net)) {
        nmz_net_free(net);
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "model '%s' has no chat format: set its chat user and chat agent "
                                                     "to the format it was trained on",
                        name);
    }
    if (g_srv.cfg.chat_sessions_per_user < 1) {
        nmz_net_free(net);
        return api_fail(e, NMZP_E_FORBIDDEN, "chat sessions are off on this server ([chat] sessions_per_user = 0)");
    }
    if (chat_open(rq->session, rq->u.name, net, used, driver, id, sizeof id, e)) {
        nmz_net_free(net);
        return -1;
    }
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "session", id);
    nmzp_mw_kstr(w, "device", used);
    nmzp_mw_kint(w, "idle_minutes", g_srv.cfg.chat_idle_minutes);
    nmzp_mw_end_map(w);
    return 0;
}

/* chat.turn: the answer to the conversation in "prime" as a download while it is generated (as
 * models.generate_stream); END adds "reused" and "cached" */
static int op_chat_turn(request *rq, api_error *e) {
    const char *sid = nmzp_get_str(rq->args, "session");
    nmz_net *net = NULL;
    nmz_gen_session *gen = NULL;
    chat_session *cs;
    gen_stream gs;
    int r;
    memset(&gs, 0, sizeof gs);
    gs.rq = rq;
    gs.chat = 1;
    nmzp_sha256_init(&gs.sha);
    if (!sid) return api_fail(e, NMZP_E_BAD_REQUEST, "\"session\" is required: the one opening the chat returned"), 1;
    if (!(cs = chat_take(sid, rq->session, &net, &gen, e))) return 1;
    if (work_device(chat_device(cs), gs.used, sizeof gs.used, e)) { /* where its model and cache are */
        chat_give_back(cs);
        return 1;
    }
    nmz_gpu_driver_set_thread(chat_driver(cs)); /* (work_device_done puts the server's back) */
    r = gen_finish(&gs, work_chat_turn(net, gen, rq->args, gen_piece, &gs, &gs.reused, &gs.cached, e) != 0, e);
    api_size_note_free(&gs.note);
    work_device_done();
    chat_give_back(cs);
    return r;
}

static int op_chat_close(request *rq, nmzp_mw *w, api_error *e) {
    const char *sid = nmzp_get_str(rq->args, "session");
    if (!sid) return api_fail(e, NMZP_E_BAD_REQUEST, "\"session\" is required: the one opening the chat returned");
    if (chat_close(sid, rq->session, e)) return -1;
    nmzp_mw_map(w);
    nmzp_mw_end_map(w);
    return 0;
}

static int op_trace(request *rq, api_error *e) {
    char path[CFG_PATH], used[8];
    nmz_net *net = NULL;
    nmzp_buf lines, head;
    nmzp_mw w;
    const char *name, *device = nmzp_get_str(rq->args, "device");
    char proj[NAME_N];
    int64_t events = 0;
    int truncated = 0, r = 1;
    if (!g_srv.cfg.trace_enabled)
        return api_fail(e, NMZP_E_FORBIDDEN, "traces are disabled on this server ([trace] enabled = false)"), 1;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, NULL, e) || work_gpu_driver(rq->args, e) ||
        work_device(device, used, sizeof used, e))
        return 1;
    nmzp_buf_init(&lines);
    nmzp_buf_init(&head);
    if (nmzp_get(rq->args, "view")) { /* the program's view, made here: only its lines go back */
        if (!work_load(path, &net, e)) {
            nmzp_mw_init(&w, &head);
            nmzp_mw_map(&w);
            if (!work_explain(net, rq->args, 0, &lines, &w, e)) {
                work_device_done();
                nmzp_mw_kstr(&w, "device", used);
                nmzp_mw_end_map(&w);
                r = send_stream(rq, &head, lines.data ? lines.data : "", lines.len, e);
            } else {
                work_device_done();
            }
        } else {
            work_device_done();
        }
    } else if (!work_load(path, &net, e) && !work_trace(net, rq->args, &lines, &events, &truncated, e)) {
        work_device_done();
        nmzp_mw_init(&w, &head);
        nmzp_mw_map(&w);
        api_size(&w, "events", events);
        nmzp_mw_kbool(&w, "truncated", truncated);
        nmzp_mw_kstr(&w, "format", "jsonl");
        nmzp_mw_kint(&w, "size", (long long)lines.len);
        nmzp_mw_kstr(&w, "device", used);
        nmzp_mw_end_map(&w);
        r = send_stream(rq, &head, lines.data ? lines.data : "", lines.len, e);
    } else {
        work_device_done();
    }
    nmz_net_free(net);
    nmzp_buf_free(&lines);
    nmzp_buf_free(&head);
    return r;
}

/* ------------------------------------------- what a text model does over a text
 * models.gates and models.attention (capability model-inspect): the library's statistics of a character model
 * over a text, computed here on the request's device; the answer is the numbers, never the model. The text is
 * "text", or "from" and "chars" (characters) of the model's training data: the dataset of the job that
 * trained its current version, as the program uses the file a model of its own was trained on. */

#define INSPECT_AUTO_CHARS 2000 /* without a text: at most this much of the training data */

static int inspect_text(request *rq, const char *proj, const char *name, int64_t default_chars, char **text, size_t *len,
                        char *source, size_t sn, api_error *e) {
    const nmzp_val *tv = nmzp_get(rq->args, "text");
    char job[24], set[NAME_N], path[CFG_PATH], format[16];
    long long from = 0, chars = 0;
    size_t i, start, end, n = 0;
    int64_t c = 0;
    char *all;
    *text = NULL;
    source[0] = '\0';
    if (!nmzp_is_nil(tv)) {
        const char *t = nmzp_str(tv);
        if (!t || !*t) return api_fail(e, NMZP_E_BAD_REQUEST, "\"text\" is a non-empty str");
        *len = strlen(t);
        if (!(*text = malloc(*len + 1))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        memcpy(*text, t, *len + 1);
        return 0;
    }
    if ((!nmzp_is_nil(nmzp_get(rq->args, "from")) && (!nmzp_get_int(rq->args, "from", &from) || from < 0)) ||
        (!nmzp_is_nil(nmzp_get(rq->args, "chars")) && (!nmzp_get_int(rq->args, "chars", &chars) || chars < 2)))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"from\" is an int >= 0 and \"chars\" an int >= 2 (characters)");
    if (store_model_job(proj, name, job) || jobs_dataset(job, proj, set))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT,
                        "the model '%s' has no training data on this server (it was not trained by a job here, or the "
                        "job was deleted): send a text (\"text\")",
                        name);
    if (store_dataset_files(proj, set, path, sizeof path, format, sizeof format, NULL, 0, e)) return -1;
    if (!(all = plat_read_file(path, (size_t)-1 / 2, &n)))
        return api_fail(e, NMZP_E_INTERNAL, "cannot read the dataset '%s'", set);
    if (!chars) chars = INSPECT_AUTO_CHARS < default_chars ? INSPECT_AUTO_CHARS : default_chars;
    /* character offsets to byte offsets (UTF-8 lead bytes start characters) */
    for (i = 0; i < n; i++)
        if (((unsigned char)all[i] & 0xC0) != 0x80 && c++ == from) break;
    start = i;
    c = 0;
    for (end = start; end < n; end++)
        if (((unsigned char)all[end] & 0xC0) != 0x80 && c++ == chars) break;
    if (start >= n) {
        free(all);
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"from\" is beyond the end of the dataset '%s'", set);
    }
    memmove(all, all + start, end - start);
    all[end - start] = '\0';
    *text = all;
    *len = end - start;
    snprintf(source, sn, "%s", set);
    return 0;
}

static void floats(nmzp_mw *w, const char *k, const double *v, size_t n) {
    size_t i;
    nmzp_mw_key(w, k);
    nmzp_mw_arr(w);
    for (i = 0; i < n; i++) nmzp_mw_float(w, v[i]);
    nmzp_mw_end_arr(w);
}

static void gates_mp(const nmz_gate_stats *g, nmzp_mw *w) {
    int i, k, b;
    nmzp_mw_key(w, "layers");
    nmzp_mw_arr(w);
    for (i = 0; i < g->n; i++) {
        const nmz_gate_layer *a = &g->layers[i];
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "layer", a->layer);
        nmzp_mw_kbool(w, "lstm", a->lstm);
        api_size(w, "units", a->units);
        api_size(w, "steps", a->steps);
        floats(w, "sums", a->unit_sum, (size_t)4 * (size_t)a->units);
        nmzp_mw_key(w, "hist");
        nmzp_mw_arr(w);
        for (k = 0; k < 4; k++) {
            nmzp_mw_arr(w);
            for (b = 0; b < 4; b++) api_size_item(w, "hist", a->hist[k][b]);
            nmzp_mw_end_arr(w);
        }
        nmzp_mw_end_arr(w);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
}

static void attention_mp(const nmz_attn_stats *s, const int *ids, nmzp_mw *w) {
    int64_t i;
    api_size(w, "window", s->window);
    nmzp_mw_kint(w, "heads", s->heads);
    nmzp_mw_key(w, "ids"); /* the first window's: the heatmap's axes */
    nmzp_mw_arr(w);
    for (i = 0; i < s->T; i++) nmzp_mw_int(w, ids[i]);
    nmzp_mw_end_arr(w);
    if (s->weights) {
        nmzp_mw_key(w, "weights");
        nmzp_mw_f32(w, s->weights, (size_t)s->T * (size_t)s->T);
    } else {
        nmzp_mw_knil(w, "weights");
    }
    nmzp_mw_key(w, "layers");
    nmzp_mw_arr(w);
    for (i = 0; i < s->n; i++) {
        const nmz_attn_layer *a = &s->layers[i];
        size_t hp = (size_t)a->heads * NMZ_ATTN_PATTERNS;
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "layer", a->layer);
        nmzp_mw_kint(w, "heads", a->heads);
        api_size(w, "queries", a->queries);
        floats(w, "mass", a->mass, hp);
        floats(w, "base", a->base, hp);
        floats(w, "entropy", a->entropy, (size_t)a->heads);
        floats(w, "top", a->top, (size_t)a->heads);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
}

static int inspect(request *rq, int attention, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], used[8], proj[NAME_N], source[NAME_N];
    const char *name, *device = nmzp_get_str(rq->args, "device");
    long long layer_n = 1, head_n = 1;
    nmz_net *net = NULL;
    char *text = NULL;
    size_t len = 0;
    int *ids = NULL, r = -1, i, layer = -1;
    int64_t n = 0;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, NULL, e) || work_gpu_driver(rq->args, e))
        return -1;
    if (attention && ((!nmzp_is_nil(nmzp_get(rq->args, "layer")) && (!nmzp_get_int(rq->args, "layer", &layer_n) || layer_n < 1)) ||
                      (!nmzp_is_nil(nmzp_get(rq->args, "head")) && (!nmzp_get_int(rq->args, "head", &head_n) || head_n < 1))))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"layer\" (the attention layer, from 1) and \"head\" (from 1) are ints >= 1");
    if (inspect_text(rq, proj, name, attention ? 4000 : 20000, &text, &len, source, sizeof source, e)) return -1;
    if (work_device(device, used, sizeof used, e)) goto out;
    if (work_load(path, &net, e)) goto done;
    if (!nmz_net_unit_count(net)) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model '%s' is not a text model (no vocabulary or tokenizer)", name);
        goto done;
    }
    if (nmz_net_encode(net, text, len, &ids, &n, NULL) != NMZ_OK) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        goto done;
    }
    nmzp_mw_map(w);
    api_size(w, nmz_net_unit_name(net, 1), n); /* the text's length in the model's units: "characters", "tokens" */
    nmzp_mw_kstr(w, "dataset", source[0] ? source : NULL); /* the training data's, when no text was sent */
    nmzp_mw_kstr(w, "device", used);
    if (attention) {
        nmz_attn_stats as;
        for (i = 0, layer = -1; i < nmz_net_layer_count(net) && layer < 0; i++)
            if (nmz_layer_has_attention(nmz_net_layer(net, i)) && --layer_n == 0) layer = i;
        if (layer < 0) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"layer\": the model has fewer attention layers (blocks)");
            goto done;
        }
        if (nmz_net_attention_stats(net, ids, n, layer, (int)head_n - 1, &as) != NMZ_OK) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
            goto done;
        }
        attention_mp(&as, ids, w);
        nmz_attn_stats_free(&as);
    } else {
        nmz_gate_stats gs;
        if (nmz_net_gate_stats(net, ids, n, &gs) != NMZ_OK) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
            goto done;
        }
        gates_mp(&gs, w);
        nmz_gate_stats_free(&gs);
    }
    nmzp_mw_end_map(w);
    r = 0;
done:
    work_device_done();
out:
    nmz_net_free(net);
    free(ids);
    free(text);
    return r;
}

/* models.survival (capability trace-views): a comparison's numbers for one model, computed here: "ids" the
 * text (the program's encoding, a bin of int32, at least 3), "layer" the recurrent layer from 1: how much of the
 * last prediction's loss gradient reaches each step (nmz_net_survival), each a bin of one number per step */
static void doubles_or_nil(nmzp_mw *w, const char *k, const double *v, int64_t n) {
    nmzp_mw_key(w, k);
    if (v) nmzp_mw_f64(w, v, (size_t)n);
    else nmzp_mw_nil(w);
}

static int op_survival(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], used[8], proj[NAME_N];
    const char *name, *device = nmzp_get_str(rq->args, "device");
    size_t ni = 0;
    const unsigned char *ib = nmzp_bin(nmzp_get(rq->args, "ids"), &ni);
    long long layer = 1;
    nmz_net *net = NULL;
    nmz_survival sv;
    double loss = 0;
    int32_t *ids = NULL;
    void *keep = NULL;
    int r = -1, wide = 0;
    int64_t i, n = (int64_t)(ni / 4);
    nmz_status s;
    memset(&sv, 0, sizeof sv);
    if (!g_srv.cfg.trace_enabled) return api_fail(e, NMZP_E_FORBIDDEN, "traces are disabled on this server ([trace] enabled = false)");
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, NULL, e) || work_gpu_driver(rq->args, e))
        return -1;
    /* (2.3.0) any number of ids: they were at most an int's; "layer" is a layer's number (an int) */
    if (!ib || ni % 4 || ni / 4 < 3 ||
        (!nmzp_is_nil(nmzp_get(rq->args, "layer")) && (!nmzp_get_int(rq->args, "layer", &layer) || layer < 1 || layer > INT_MAX)))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\" is the text's ids (a bin of int32, at least 3) and \"layer\" "
                                               "an int from 1");
    if (!(ids = malloc(ni))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " ids", n);
    nmzp_i32_read(ib, (size_t)n, ids);
    if (work_device(device, used, sizeof used, e)) goto out;
    if (work_load(path, &net, e)) goto done;
    for (i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= nmz_net_unit_count(net)) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"ids\"[%" PRId64 "] is not an id of the model's vocabulary or tokenizer", i);
            goto done;
        }
    if ((s = nmz_net_survival(net, ids, n - 1, (int)layer, &sv, &loss)) != NMZ_OK) {
        api_lib_fail(e, s, "compare");
        goto done;
    }
    /* the units kept at each step, as the answer's bin (i32): each at most the layer's units. (2.3.0) One past
     * 2^31-1: a bin (i64) and "wide": true, for a client with wide_sizes; refused to another one (§4.5) */
    if (sv.n_keep && !(keep = api_keep_bin(sv.n_keep, sv.T, &wide))) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        goto done;
    }
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "kind", sv.kind);
    nmzp_mw_kint(w, "layer", sv.layer);
    api_size(w, "steps", sv.T);
    api_size(w, "units", sv.units);
    nmzp_mw_kfloat(w, "loss", loss);
    doubles_or_nil(w, "h", sv.h, sv.T);
    doubles_or_nil(w, "c", sv.c, sv.T);
    doubles_or_nil(w, "gate_prod", sv.gate_prod, sv.T);
    doubles_or_nil(w, "x", sv.x, sv.T);
    nmzp_mw_key(w, "n_keep");
    if (keep) nmzp_mw_bin(w, keep, (size_t)sv.T * (wide ? 8 : 4));
    else nmzp_mw_nil(w);
    if (wide) nmzp_mw_kbool(w, "wide", 1); /* (2.3.0) n_keep is a bin (i64) */
    nmzp_mw_kstr(w, "device", used);
    nmzp_mw_end_map(w);
    r = 0;
done:
    work_device_done();
out:
    nmz_survival_free(&sv);
    nmz_net_free(net);
    free(ids);
    free(keep);
    return r;
}

static int op_gates(request *rq, nmzp_mw *w, api_error *e) { return inspect(rq, 0, w, e); }
static int op_attention(request *rq, nmzp_mw *w, api_error *e) { return inspect(rq, 1, w, e); }

/* --------------------------------------- step, gradcheck, reinit, set */

/* a model a request changes: refused while a train job of it waits or runs; claimed for the request, so that a
 * job or another change waits for it (claim: the label, unclaimed by the caller) */
static int change_begin(const char *proj, const char *name, const char *what, char claim[48], api_error *e) {
    char job[48];
    unsigned char rnd[6];
    char hex[13];
    if (jobs_training(proj, name, job, sizeof job))
        return api_fail(e, NMZP_E_CONFLICT,
                        "model '%s' has a training job queued or running (%s): %s changes the model, so it waits until "
                        "the job ends (jobs wait %s)",
                        name, job, what, job);
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(claim, 48, "%s-%s", what, hex);
    return store_model_claim(proj, name, claim, e);
}

/* models.step: one training step on the current version, in place (no new version); the optimizer state is
 * stored with the model, so the next step goes on from it. The answer is a download (the trace's lines when
 * "trace" is true, else none) whose head has the step's numbers */
static int op_step(request *rq, api_error *e) {
    char path[CFG_PATH], used[8], proj[NAME_N], storage[8], claim[48];
    nmz_net *net = NULL;
    nmzp_buf lines, head;
    nmzp_mw w;
    const char *name, *device = nmzp_get_str(rq->args, "device");
    int64_t version = 0;
    int64_t events = 0;
    int truncated = 0, r = 1, want_trace = 0;
    nmzp_get_bool(rq->args, "trace", &want_trace);
    if ((want_trace || nmzp_get(rq->args, "view")) && !g_srv.cfg.trace_enabled)
        return api_fail(e, NMZP_E_FORBIDDEN, "traces are disabled on this server ([trace] enabled = false)"), 1;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, &version, storage, e) || work_gpu_driver(rq->args, e))
        return 1;
    if (writable_model(name, e)) return 1;
    if (change_begin(proj, name, "step", claim, e)) return 1;
    nmzp_buf_init(&lines);
    nmzp_buf_init(&head);
    nmzp_mw_init(&w, &head);
    nmzp_mw_map(&w);
    if (work_device(device, used, sizeof used, e)) goto out;
    if (!work_load(path, &net, e) &&
        !(nmzp_get(rq->args, "view") ? work_explain(net, rq->args, 1, &lines, &w, e)
                                    : work_step(net, rq->args, &lines, &events, &truncated, &w, e))) {
        work_device_done();
        if (!nmzp_get(rq->args, "view")) api_size_seen("events", events); /* (the head's, checked as it is put) */
        if (store_put_model(proj, name, &rq->u, storage, net, 3, claim, NULL, NULL, e)) goto out;
        nmzp_mw_kint(&w, "version", version);
        if (!nmzp_get(rq->args, "view")) { /* (the view's head has its format and size) */
            api_size(&w, "events", events);
            nmzp_mw_kbool(&w, "truncated", truncated);
            nmzp_mw_kstr(&w, "format", "jsonl");
            nmzp_mw_kint(&w, "size", (long long)lines.len);
        }
        nmzp_mw_kstr(&w, "device", used);
        nmzp_mw_end_map(&w);
        store_model_unclaim(proj, name, claim);
        claim[0] = '\0';
        r = send_stream(rq, &head, lines.data ? lines.data : "", lines.len, e);
    } else {
        work_device_done();
    }
out:
    if (claim[0]) store_model_unclaim(proj, name, claim);
    nmz_net_free(net);
    nmzp_buf_free(&lines);
    nmzp_buf_free(&head);
    return r;
}

/* models.gradcheck: it only reads the model */
static int op_gradcheck(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], used[8], proj[NAME_N];
    nmz_net *net = NULL;
    const char *name, *device = nmzp_get_str(rq->args, "device");
    int r = -1;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, NULL, e) || work_gpu_driver(rq->args, e) ||
        work_device(device, used, sizeof used, e))
        return -1;
    nmzp_mw_map(w);
    if (!work_load(path, &net, e) && !work_gradcheck(net, rq->args, w, e)) {
        nmzp_mw_kstr(w, "device", used);
        nmzp_mw_end_map(w);
        r = 0;
    }
    work_device_done();
    nmz_net_free(net);
    return r;
}

/* models.reinit: new random weights, the training steps and the optimizer state reset: a new version */
static int op_reinit(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], storage[8], claim[48];
    nmz_net *net = NULL;
    const char *name;
    long long seed = (long long)nmz_random_seed(); /* without "seed": new weights each time */
    int r = -1;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, storage, e))
        return -1;
    if (writable_model(name, e)) return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "seed")) && (!nmzp_get_int(rq->args, "seed", &seed) || seed < 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"seed\" is an int >= 0");
    if (change_begin(proj, name, "reinit", claim, e)) return -1;
    if (!work_load(path, &net, e)) {
        nmz_status s = nmz_net_reinit(net, (uint64_t)seed);
        if (s != NMZ_OK) {
            api_lib_fail(e, s, "reinit");
        } else if (!store_put_model(proj, name, &rq->u, storage, net, 1, claim, NULL, NULL, e)) {
            nmzp_mw_map(w);
            nmzp_mw_key(w, "model");
            if (!store_model_json(proj, name, 1, w, e)) {
                nmzp_mw_kint(w, "seed", seed);
                nmzp_mw_end_map(w);
                r = 0;
            }
        }
    }
    store_model_unclaim(proj, name, claim);
    nmz_net_free(net);
    return r;
}

/* models.grow: "add" Transformer blocks after the model's last, each passing its input through (the model computes what
 * it did), the old weights' optimizer state kept: a new version of the model, or with "new_name" a new model (the
 * source as it was) */
static int op_grow_model(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], storage[8], save[8], claim[48] = "";
    nmz_net *net = NULL;
    const char *name, *to = NULL, *out;
    long long add = 0;
    int r = -1;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) || save_arg(rq, save, e))
        return -1;
    if (!nmzp_get_int(rq->args, "add", &add) || add < 1 || add > INT_MAX) /* (the library checks their memory) */
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"add\" is an int, 1 or more");
    if (!nmzp_is_nil(nmzp_get(rq->args, "new_name")) && name_arg(rq, "new_name", "model", &to, e)) return -1;
    out = to ? to : name;
    if (writable_model(out, e)) return -1;
    if (to && !strcmp(name, to)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' is the model's own name", name);
    if (store_model_file(proj, name, path, sizeof path, NULL, storage, e)) return -1;
    if (!to && change_begin(proj, name, "grow", claim, e)) return -1;
    if (!work_load(path, &net, e)) {
        nmz_status s = nmz_net_grow(net, (int)add);
        if (s != NMZ_OK) {
            api_lib_fail(e, s, "grow");
        } else if (!store_put_model(proj, out, &rq->u, to ? save : storage, net, !to, to ? NULL : claim, NULL, NULL, e)) {
            nmzp_mw_map(w);
            nmzp_mw_kint(w, "added", add);
            nmzp_mw_key(w, "model");
            if (store_model_json(proj, out, 1, w, e)) nmzp_mw_nil(w);
            text_line_member(w, net); /* a text model, as models.create */
            nmzp_mw_end_map(w);
            r = 0;
        }
    }
    if (!to) store_model_unclaim(proj, name, claim);
    nmz_net_free(net);
    return r;
}

/* models.set's generation settings: "length" (0: none), "temperature" (0: none, generation uses 0.7), "end"
 * ("": none), and the chat format "chat_user", "chat_agent" ("": none) */
static int set_generation(nmz_net *net, const nmzp_val *a, api_error *e) {
    double d;
    const nmzp_val *ev = nmzp_get(a, "end"), *cu = nmzp_get(a, "chat_user"), *ca = nmzp_get(a, "chat_agent");
    const nmzp_val *cl = nmzp_get(a, "context_layout"), *ci = nmzp_get(a, "context_item"); /* (round 6d) */
    if (!nmz_net_vocab(net) && !nmz_net_tokenizer(net))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT,
                        "length, temperature, end, chat_user, chat_agent and the context settings are a text model's "
                        "generation settings");
    if ((!nmzp_is_nil(cl) && !nmzp_str(cl)) || (!nmzp_is_nil(ci) && !nmzp_str(ci)))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"context_layout\" and \"context_item\" are str (\"\": none)");
    if ((!nmzp_is_nil(cl) && nmz_net_set_context_layout(net, *nmzp_str(cl) ? nmzp_str(cl) : NULL) != NMZ_OK) ||
        (!nmzp_is_nil(ci) && nmz_net_set_context_item(net, *nmzp_str(ci) ? nmzp_str(ci) : NULL) != NMZ_OK))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
    if (!nmzp_is_nil(nmzp_get(a, "context_k"))) {
        long long k = -1;
        if (!nmzp_get_int(a, "context_k", &k) || k < 0)
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"context_k\" is an int, 0 or more (0: none)");
        if (nmz_net_set_context_k(net, (int64_t)k) != NMZ_OK) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
    }
    if ((!nmzp_is_nil(cu) && !nmzp_str(cu)) || (!nmzp_is_nil(ca) && !nmzp_str(ca)))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"chat_user\" and \"chat_agent\" are str (\"\": none)");
    if ((!nmzp_is_nil(cu) && nmz_net_set_chat_user(net, *nmzp_str(cu) ? nmzp_str(cu) : NULL) != NMZ_OK) ||
        (!nmzp_is_nil(ca) && nmz_net_set_chat_agent(net, *nmzp_str(ca) ? nmzp_str(ca) : NULL) != NMZ_OK))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
    if (!nmzp_is_nil(nmzp_get(a, "length"))) {
        /* (2.3.0) any whole length (a double's exact integers): it was at most 100 000 000 */
        if (!nmzp_get_num(a, "length", &d) || !(d >= 0) || d > 9007199254740992.0 || d != (double)(int64_t)d)
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"length\" is an integer 0 or more (0: none)");
        nmz_net_set_gen_length(net, (int64_t)d);
    }
    if (!nmzp_is_nil(nmzp_get(a, "temperature"))) {
        if (!nmzp_get_num(a, "temperature", &d) || !(d >= 0) || d > FLT_MAX) /* (a float's: it was at most 1000) */
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"temperature\" is a number > 0 (0: none)");
        nmz_net_set_gen_temperature(net, (float)d);
    }
    if (!nmzp_is_nil(ev)) {
        if (!nmzp_str(ev)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"end\" is a str (\"\": none)");
        if (nmz_net_set_gen_end(net, nmzp_str(ev)) != NMZ_OK)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
    }
    return 0;
}

/* models.set's "settings": {"lr": "0.005", ...}, the training settings by name as `set` takes them (the library's
 * nmz_net_set_train_setting); all or nothing (the caller frees the net on an error) */
static int set_training(nmz_net *net, const nmzp_val *m, api_error *e) {
    size_t k;
    if (!m || m->type != NMZP_MAP || !m->n)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"settings\" is a map of training settings, e.g. {\"lr\": \"0.005\"}");
    for (k = 0; k < m->n; k++) {
        const char *v = nmzp_str(m->items[k]);
        if (!v) return api_fail(e, NMZP_E_BAD_REQUEST, "\"settings\": the value of \"%s\" is a str", m->items[k]->key);
        if (nmz_net_set_train_setting(net, m->items[k]->key, v) != NMZ_OK)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
    }
    return 0;
}

/* the reply's "training": every training setting, as `set` writes it */
static void training_json(nmzp_mw *w, const nmz_net *net) {
    int i;
    nmzp_mw_key(w, "training");
    nmzp_mw_map(w);
    for (i = 0; i < nmz_train_setting_count(); i++) {
        char *v = work_train_setting(net, i);
        nmzp_mw_kstr(w, nmz_train_setting_name(i), v ? v : "");
        free(v);
    }
    nmzp_mw_end_map(w);
}

/* models.set: the training settings stored with the model ("settings" by name, or "options"/"args" as
 * models.create), "normalize" and a text model's generation settings; the current version, in place */
static int op_set(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], storage[8], claim[48], *cfg = NULL;
    nmz_net *net = NULL;
    const char *name, *norm = nmzp_get_str(rq->args, "normalize");
    int r = -1;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        store_model_file(proj, name, path, sizeof path, NULL, storage, e))
        return -1;
    if (writable_model(name, e)) return -1;
    int chat = !nmzp_is_nil(nmzp_get(rq->args, "chat_user")) || !nmzp_is_nil(nmzp_get(rq->args, "chat_agent"));
    int ctx = !nmzp_is_nil(nmzp_get(rq->args, "context_layout")) || !nmzp_is_nil(nmzp_get(rq->args, "context_item")) ||
              !nmzp_is_nil(nmzp_get(rq->args, "context_k")); /* (round 6d) */
    int gen = chat || ctx || !nmzp_is_nil(nmzp_get(rq->args, "length")) || !nmzp_is_nil(nmzp_get(rq->args, "temperature")) ||
              !nmzp_is_nil(nmzp_get(rq->args, "end"));
    const nmzp_val *settings = nmzp_get(rq->args, "settings");
    if (!nmzp_get(rq->args, "options") && !nmzp_get(rq->args, "args") && !settings && !norm && !gen)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"settings\" (or \"options\", \"args\"), \"normalize\", or "
                                               "\"length\", \"temperature\", \"end\", \"chat_user\", \"chat_agent\", "
                                               "\"context_layout\", \"context_item\", \"context_k\": what to set");
    if (change_begin(proj, name, "set", claim, e)) return -1;
    if (!work_load(path, &net, e)) {
        nmz_train_opts o = *nmz_net_train_config(net);
        nmz_norm n = NMZ_NORM_NONE;
        int bad = (nmzp_get(rq->args, "options") || nmzp_get(rq->args, "args")) && work_options(rq->args, &o, e);
        /* then the settings by name. (2.3.0's round 5d) stored as the library says, its steps copied into the net's
         * lists; o's own steps (lr_steps given here) are freed, the net's are not o's */
        if (!bad && nmz_net_set_train_config(net, &o) != NMZ_OK) bad = api_fail(e, NMZP_E_INTERNAL, "%s", nmz_last_error());
        nmz_train_opts_free(&o);
        if (bad || (settings && set_training(net, settings, e))) {
            /* the library's message */
        } else if (norm && (nmz_norm_parse(norm, &n) != NMZ_OK || nmz_net_set_normalization(net, n) != NMZ_OK)) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        } else if (gen && set_generation(net, rq->args, e)) {
            /* the message */
        } else {
            o = *nmz_net_train_config(net);
            if (gen) api_size_seen("length", nmz_net_gen_length(net)); /* (the answer's, checked as it is put) */
            if (!store_put_model(proj, name, &rq->u, storage, net, 3, claim, NULL, NULL, e)) {
                cfg = work_train_describe(&o);
                nmzp_mw_map(w);
                nmzp_mw_key(w, "model");
                if (!store_model_json(proj, name, 1, w, e)) {
                    nmzp_mw_kstr(w, "config", cfg ? cfg : "");
                    training_json(w, net);
                    if (norm) nmzp_mw_kstr(w, "normalize", nmz_norm_name(n));
                    if (gen) {
                        nmzp_mw_key(w, "generate");
                        nmzp_mw_map(w);
                        api_size(w, "length", nmz_net_gen_length(net));
                        nmzp_mw_kfloat(w, "temperature", nmz_net_gen_temperature(net) > 0 ? nmz_net_gen_temperature(net)
                                                                                          : NMZ_GEN_TEMPERATURE);
                        nmzp_mw_kstr(w, "end", nmz_net_gen_end(net) ? nmz_net_gen_end(net) : "");
                        nmzp_mw_end_map(w);
                    }
                    if (ctx) { /* (round 6d) the layout of answers from a collection, as stored */
                        nmzp_mw_key(w, "context");
                        nmzp_mw_map(w);
                        nmzp_mw_kstr(w, "layout", nmz_net_context_layout(net) ? nmz_net_context_layout(net) : "");
                        nmzp_mw_kstr(w, "item", nmz_net_context_item(net) ? nmz_net_context_item(net) : "");
                        nmzp_mw_kint(w, "k", nmz_net_context_k(net));
                        nmzp_mw_end_map(w);
                    }
                    if (chat) { /* the turn format as stored */
                        nmzp_mw_key(w, "chat");
                        nmzp_mw_map(w);
                        nmzp_mw_kstr(w, "user", nmz_net_chat_user(net) ? nmz_net_chat_user(net) : "");
                        nmzp_mw_kstr(w, "agent", nmz_net_chat_agent(net) ? nmz_net_chat_agent(net) : "");
                        nmzp_mw_end_map(w);
                    }
                    nmzp_mw_end_map(w);
                    r = 0;
                }
            }
        }
    }
    store_model_unclaim(proj, name, claim);
    nmz_net_free(net);
    free(cfg);
    return r;
}

/* ---------------------------------------------------------- datasets */

static int op_upload_dataset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *format = nmzp_get_str(rq->args, "format"), *labels = nmzp_get_str(rq->args, "labels");
    int created = 0, overwrite = 0;
    char proj[NAME_N];
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "dataset", &name, e) ||
        flag_arg(rq, "overwrite", &overwrite, e))
        return -1;
    if (!format) return api_fail(e, NMZP_E_BAD_REQUEST, "\"format\" is required: csv, nmzd, text, idx-images or idx-labels");
    if (!strcmp(format, "nmzd")) { /* binary (PROTOCOL §13.8): checked whole, CRC included, before it is stored */
        nmz_table *t = NULL;
        size_t n = 0;
        char *data = plat_read_file(rq->file, (size_t)-1 / 2, &n);
        nmz_status s;
        if (!data) return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE, "the dataset does not fit in this server's memory to be checked");
        s = nmz_table_load_nmzd_mem(&t, data, n);
        free(data);
        if (s != NMZ_OK) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "not a .nmzd dataset NeuroMZ can read: %s", nmz_last_error());
        nmz_table_free(t);
    }
    nmzp_mw_map(w);
    nmzp_mw_key(w, "dataset");
    if (store_put_dataset(proj, name, &rq->u, format, labels, rq->file, overwrite, &created, w, e)) return -1;
    nmzp_mw_kbool(w, "created", created);
    nmzp_mw_end_map(w);
    return 0;
}

/* datasets.derive: a new CSV dataset from an existing one and a column file (the stream), joined by column name */
static int op_derive_dataset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *from;
    char proj[NAME_N], path[CFG_PATH], format[16], labels[CFG_PATH];
    int created = 0, overwrite = 0, r = -1;
    long long rows = 0;
    size_t bn = 0, cn = 0;
    char *base = NULL, *cols = NULL, tmp[CFG_PATH] = "";
    nmzp_buf out;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "dataset", &name, e) ||
        name_arg(rq, "from", "dataset", &from, e) || flag_arg(rq, "overwrite", &overwrite, e))
        return -1;
    if (!strcmp(name, from)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the new dataset needs a name of its own (%s is the old one: it is not changed)", from);
    if (plat_file_size(rq->file) <= 0)
        return api_fail(e, NMZP_E_BAD_REQUEST, "the stream is the column file (CSV with a header line): it is empty");
    if (store_dataset_files(proj, from, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) return -1;
    if (strcmp(format, "csv")) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' is a %s dataset; columns are added to CSV datasets", from, format);
    nmzp_buf_init(&out);
    if (!(base = plat_read_file(path, (size_t)-1 / 2, &bn)) || !(cols = plat_read_file(rq->file, (size_t)-1 / 2, &cn))) {
        api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE, "the dataset '%s' and the column file do not fit in this server's memory", from);
        goto done;
    }
    nmzp_mw_map(w);
    if (derive_csv(base, bn, cols, cn, &out, w, &rows, e)) goto done;
    if (out.oom) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto done;
    }
    api_size(w, "rows", rows);
    if (api_commit_check(NULL, e)) goto done; /* (2.3.0) before it is stored */
    nmzp_mw_kstr(w, "from", from);
    nmzp_mw_key(w, "dataset");
    if (upload_temp_path(proj, rq->u.name, tmp, sizeof tmp) || plat_write_file(tmp, out.data, out.len)) {
        api_fail(e, NMZP_E_INTERNAL, "cannot write the new dataset");
        goto done;
    }
    if (store_put_dataset(proj, name, &rq->u, "csv", NULL, tmp, overwrite, &created, w, e)) goto done;
    nmzp_mw_kbool(w, "created", created);
    nmzp_mw_end_map(w);
    r = 0;
done:
    if (tmp[0]) plat_remove(tmp); /* stored: moved away */
    free(base);
    free(cols);
    nmzp_buf_free(&out);
    return r;
}

/* ------------------------------------------------------------- images */

/* "hashes": a list of SHA-256 (64 lowercase hex digits), of any number (2.3.0: it was at most 10 000 a call) */
static int image_hashes(const request *rq, const nmzp_val **out, api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, "hashes");
    char p[CFG_PATH];
    size_t k;
    if (!v || v->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "\"hashes\" is a list of SHA-256 (hex)");
    for (k = 0; k < v->n; k++)
        if (!nmzp_str(v->items[k]) || store_image_path("default", nmzp_str(v->items[k]), p, sizeof p))
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"hashes\": item %zu is not a SHA-256 (64 lowercase hex digits)", k + 1);
    *out = v;
    return 0;
}

/* images.missing: which of these images (an image,text CSV's) the project lacks */
static int op_images_missing(request *rq, nmzp_mw *w, api_error *e) {
    const nmzp_val *v;
    char proj[NAME_N], p[CFG_PATH];
    size_t k;
    if (api_project(rq, ROLE_TRAINER, proj, e) || image_hashes(rq, &v, e)) return -1;
    nmzp_mw_map(w);
    nmzp_mw_key(w, "missing");
    nmzp_mw_arr(w);
    for (k = 0; k < v->n; k++)
        if (store_image_path(proj, nmzp_str(v->items[k]), p, sizeof p) || !plat_exists(p)) nmzp_mw_str(w, nmzp_str(v->items[k]));
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    return 0;
}

/* images.upload: the stream is the images' files one after another ("sizes"), each checked against its "hashes" and
 * read one at a time (2.3.0: of any number and size; they were at most 10 000 files and 256 MiB a call, read whole) */
static int op_images_upload(request *rq, nmzp_mw *w, api_error *e) {
    const nmzp_val *v, *sz = nmzp_get(rq->args, "sizes");
    char proj[NAME_N], hex[65];
    size_t k;
    long long total = 0;
    FILE *f;
    if (api_project(rq, ROLE_TRAINER, proj, e) || image_hashes(rq, &v, e)) return -1;
    if (!sz || sz->type != NMZP_ARRAY || sz->n != v->n)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"sizes\" is a list of the images' sizes in bytes, one per hash");
    for (k = 0; k < sz->n; k++) {
        long long b;
        if (sz->items[k]->type != NMZP_INT || (b = sz->items[k]->i) <= 0 || b > LLONG_MAX - total)
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"sizes\": item %zu is not a size of 1 byte or more", k + 1);
        total += b;
    }
    if (total != plat_file_size(rq->file))
        return api_fail(e, NMZP_E_BAD_REQUEST, "the stream is the images' files, %lld bytes", total);
    if (!(f = plat_fopen(rq->file, "rb"))) return api_fail(e, NMZP_E_INTERNAL, "cannot read the uploaded images");
    for (k = 0; k < v->n; k++) {
        long long b = sz->items[k]->i;
        double avail = (double)nmz_memory_available();
        unsigned char *data = (double)b <= avail && (uint64_t)b <= SIZE_MAX ? malloc((size_t)b) : NULL;
        if (!data) { /* the memory check, the only bound on an image */
            fclose(f);
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "image %zu (%.1f MiB) needs more memory than the %.1f MiB available",
                            k + 1, (double)b / 1048576.0, avail / 1048576.0);
        }
        if (fread(data, 1, (size_t)b, f) != (size_t)b) {
            free(data);
            fclose(f);
            return api_fail(e, NMZP_E_INTERNAL, "cannot read the uploaded images");
        }
        nmzp_sha256_hex(data, (size_t)b, hex);
        if (strcmp(hex, nmzp_str(v->items[k])) || b < 8 || memcmp(data, "\x89PNG\r\n\x1a\n", 8)) {
            free(data);
            fclose(f);
            return api_fail(e, NMZP_E_INTEGRITY, "image %zu is not the PNG file of its hash", k + 1);
        }
        if (store_put_image(proj, hex, data, (size_t)b)) {
            free(data);
            fclose(f);
            return api_fail(e, NMZP_E_INTERNAL, "cannot store the images");
        }
        free(data);
    }
    fclose(f);
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "stored", (long long)v->n);
    nmzp_mw_end_map(w);
    return 0;
}

/* how many bytes of an interrupted upload the server holds */
static int op_upload_offset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *sha = nmzp_get_str(rq->args, "sha256");
    long long size = -1;
    char proj[NAME_N], p[CFG_PATH];
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "dataset", &name, e)) return -1;
    if (!nmzp_get_int(rq->args, "size", &size) || size < 0 || !sha || partial_path(proj, rq->u.name, name, sha, size, 0, p, sizeof p))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\", \"size\" (int) and \"sha256\" (the file's, 64 lowercase hex digits) are required");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "offset", partial_held(proj, rq->u.name, name, sha, size, 0));
    nmzp_mw_kint(w, "size", size);
    nmzp_mw_end_map(w);
    return 0;
}

/* --------------------------------------------------------- imports
 * A model made elsewhere (capability model-import): the program uploads the files the library's import reads
 * (models.import_upload, resumable as a dataset; models.import_offset says how much the server holds), then
 * models.import places them in one folder at the paths the program gives and imports them as the program would
 * (nmz_import_ex), storing the result as a model. The files are kept by content (SHA-256 and size) until then. */

static int import_args(request *rq, const char **name, const char **sha, long long *size, char *proj, api_error *e) {
    char p[CFG_PATH];
    *sha = nmzp_get_str(rq->args, "sha256");
    *size = -1;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", name, e)) return -1;
    if (!nmzp_get_int(rq->args, "size", size) || *size < 0 || !*sha ||
        partial_path(proj, rq->u.name, *name, *sha, *size, 1, p, sizeof p))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (the model's), \"size\" (int) and \"sha256\" (the file's, 64 "
                                               "lowercase hex digits) are required");
    return 0;
}

static int op_import_offset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *sha;
    long long size;
    char proj[NAME_N];
    if (import_args(rq, &name, &sha, &size, proj, e)) return -1;
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "offset", partial_held(proj, rq->u.name, name, sha, size, 1));
    nmzp_mw_kint(w, "size", size);
    nmzp_mw_end_map(w);
    return 0;
}

/* the file arrived whole (conn.c checked its SHA-256 where it was written) */
static int op_import_upload(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *sha;
    long long size;
    char proj[NAME_N];
    if (import_args(rq, &name, &sha, &size, proj, e)) return -1;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "sha256", sha);
    nmzp_mw_kint(w, "size", size);
    nmzp_mw_end_map(w);
    return 0;
}

/* a relative path of an import's file: names of letters, digits, '.', '_' and '-' separated by '/', none "." or
 * "..", as deep as the system's path takes (2.3.0: it was at most 4 deep); "." alone too when dot_ok */
static int rel_ok(const char *s, int dot_ok) {
    size_t i, n = s ? strlen(s) : 0, start = 0;
    if (!n || n >= CFG_PATH) return 0; /* (a path of the system's length at most: it was 300 bytes) */
    if (dot_ok && !strcmp(s, ".")) return 1;
    for (i = 0; i <= n; i++) {
        if (i == n || s[i] == '/') {
            size_t m = i - start;
            if (!m || (m == 1 && s[start] == '.') || (m == 2 && s[start] == '.' && s[start + 1] == '.')) return 0;
            start = i + 1;
            continue;
        }
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= '0' && s[i] <= '9') ||
              s[i] == '.' || s[i] == '_' || s[i] == '-'))
            return 0;
    }
    return 1;
}

/* path joined with rel ('/' kept: every system here takes it) */
static int join_rel(char *out, size_t n, const char *dir, const char *rel) {
    int k = snprintf(out, n, "%s/%s", dir, rel);
    return k < 0 || (size_t)k >= n;
}

/* the folders of rel below dir */
static int mkdirs_rel(const char *dir, const char *rel) {
    char p[CFG_PATH * 2];
    char *slash;
    if (join_rel(p, sizeof p, dir, rel)) return -1;
    if ((slash = strrchr(p, '/')) == NULL) return 0;
    *slash = '\0';
    return plat_mkdirs(p);
}

/* a message of the library about the staging folder, said with the program's paths */
static void unstage(char *msg, const char *stage) {
    size_t sl = strlen(stage);
    char *at;
    while ((at = strstr(msg, stage)) != NULL) {
        char *rest = at + sl;
        if (*rest == '/' || *rest == '\\') rest++;
        memmove(at, rest, strlen(rest) + 1);
    }
}

typedef struct import_file {
    const char *rel, *sha;
    long long size;
    char staged[CFG_PATH * 2], partial[CFG_PATH];
    int moved;
} import_file;

static int op_import(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *rel = nmzp_get_str(rq->args, "import");
    const nmzp_val *fv = nmzp_get(rq->args, "files");
    char proj[NAME_N], save[8], stage[CFG_PATH] = "", target[CFG_PATH * 2];
    import_file *files = NULL; /* (2.3.0) as many as the request lists: there were at most 16 */
    int overwrite = 0, created = 0, r = -1, nf = 0, i, k;
    nmz_net *net = NULL;
    nmz_import_report rep;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        flag_arg(rq, "overwrite", &overwrite, e) || save_arg(rq, save, e))
        return -1;
    if (writable_model(name, e)) return -1;
    if (!rel_ok(rel, 1))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"import\" is what to import below the files' folder: \".\" or a path "
                                               "like \"model.gguf\" or \"onnx\"");
    if (!fv || fv->type != NMZP_ARRAY || fv->n < 1 || fv->n > INT_MAX)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"files\" lists the model's files (one or more): {\"path\", \"sha256\", "
                        "\"size\"}");
    if (!(files = calloc(fv->n, sizeof *files))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    for (k = 0; k < (int)fv->n; k++) {
        import_file *f = &files[nf++];
        const nmzp_val *it = fv->items[k];
        f->rel = nmzp_get_str(it, "path");
        f->sha = nmzp_get_str(it, "sha256");
        if (!rel_ok(f->rel, 0) || !nmzp_get_int(it, "size", &f->size) || f->size < 0 || !f->sha ||
            partial_path(proj, rq->u.name, name, f->sha, f->size, 1, f->partial, sizeof f->partial)) {
            api_fail(e, NMZP_E_BAD_REQUEST, "\"files\"[%d]: {\"path\" (relative, '/' between names), \"sha256\", \"size\"}",
                     k);
            goto out;
        }
        for (i = 0; i < nf - 1; i++)
            if (!strcmp(files[i].rel, f->rel)) {
                api_fail(e, NMZP_E_BAD_REQUEST, "\"files\": %s twice", f->rel);
                goto out;
            }
        if (partial_held(proj, rq->u.name, name, f->sha, f->size, 1) != f->size) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s is not on the server yet: send it first", f->rel);
            goto out;
        }
    }
    if (import_stage_dir(proj, rq->u.name, name, stage, sizeof stage) || plat_mkdirs(stage)) {
        stage[0] = '\0';
        api_fail(e, NMZP_E_INTERNAL, "cannot make the folder for the import");
        goto out;
    }
    for (i = 0; i < nf; i++) { /* each file at its path (one file with the bytes of an earlier one: a copy of it) */
        import_file *f = &files[i];
        if (join_rel(f->staged, sizeof f->staged, stage, f->rel) || mkdirs_rel(stage, f->rel)) {
            api_fail(e, NMZP_E_BAD_REQUEST, "%s: a path too long", f->rel);
            goto out;
        }
        for (k = 0; k < i && !(files[k].moved && !strcmp(files[k].sha, f->sha) && files[k].size == f->size); k++) {
        }
        if (k < i) {
            size_t bn;
            char *b = plat_read_file(files[k].staged, (size_t)f->size + 1, &bn);
            int bad = !b || plat_write_file(f->staged, b, bn);
            free(b);
            if (bad) {
                api_fail(e, NMZP_E_INTERNAL, "cannot place %s for the import", f->rel);
                goto out;
            }
            continue;
        }
        if (plat_rename_replace(f->partial, f->staged)) {
            api_fail(e, NMZP_E_INTERNAL, "cannot place %s for the import", f->rel);
            goto out;
        }
        f->moved = 1;
    }
    if (join_rel(target, sizeof target, stage, rel)) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"import\": a path too long");
        goto out;
    }
    if (nmz_import_ex(&net, target, NULL, NULL, &rep) != NMZ_OK) {
        char *msg = str_printf("%s", nmz_last_error()); /* (2.3.0) whole: it was cut at 1199 bytes */
        if (msg) unstage(msg, stage);
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "import: %s", msg ? msg : nmz_last_error());
        free(msg);
        goto out;
    }
    api_size_seen("context", nmz_net_context_length(net)); /* (the answer's, checked as it is put) */
    if (store_put_model(proj, name, &rq->u, save, net, overwrite ? 1 : 0, NULL, NULL, &created, e)) goto out;
    nmzp_mw_map(w);
    nmzp_mw_key(w, "model");
    if (store_model_json(proj, name, 1, w, e)) goto out;
    nmzp_mw_kstr(w, "format", rep.format);
    nmzp_mw_kstr(w, "architecture", rep.architecture);
    if (rep.dequantised[0]) nmzp_mw_kstr(w, "dequantised", rep.dequantised);
    api_size(w, "params", nmz_net_param_count(net));
    api_size(w, "context", nmz_net_context_length(net));
    nmzp_mw_kbool(w, "created", created);
    nmzp_mw_end_map(w);
    r = 0;
    log_line(LOG_INFO, "import", "project=%s user=%s model=%s format=%s files=%d", proj, log_quote(rq->u.name), name,
             rep.format, nf);
out:
    for (i = nf - 1; i >= 0; i--) { /* imported: gone; else back where they were, for another try */
        if (files[i].moved && r != 0) plat_rename_replace(files[i].staged, files[i].partial);
        else if (files[i].staged[0]) plat_remove(files[i].staged);
    }
    for (i = nf - 1; i >= 0; i--) { /* the folders below the stage, deepest first, then the stage */
        char d[CFG_PATH * 2], *slash;
        if (!files[i].staged[0]) continue;
        snprintf(d, sizeof d, "%s", files[i].staged);
        while ((slash = strrchr(d, '/')) != NULL && strlen(d) > strlen(stage)) {
            *slash = '\0';
            plat_rmdir(d);
        }
    }
    if (stage[0]) plat_rmdir(stage);
    nmz_net_free(net);
    free(files);
    return r;
}

static int op_register_dataset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name, *path = nmzp_get_str(rq->args, "path"), *format = nmzp_get_str(rq->args, "format");
    int created = 0, overwrite = 0;
    char proj[NAME_N];
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "dataset", &name, e) ||
        flag_arg(rq, "overwrite", &overwrite, e))
        return -1;
    if (!path || !format) return api_fail(e, NMZP_E_BAD_REQUEST, "\"path\" and \"format\" (str) are required");
    nmzp_mw_map(w);
    nmzp_mw_key(w, "dataset");
    if (store_register_dataset(proj, name, &rq->u, path, format, nmzp_get_str(rq->args, "labels"), overwrite, &created, w, e))
        return -1;
    nmzp_mw_kbool(w, "created", created);
    nmzp_mw_end_map(w);
    return 0;
}

/* storage.usage: a user's storage (one's own; an admin's, anyone's) against the quota */
static int op_storage_usage(request *rq, nmzp_mw *w, api_error *e) {
    const char *who = nmzp_get_str(rq->args, "user");
    int detail = 0;
    store_use u;
    setting_value q;
    nmzp_buf b;
    nmzp_mw items;
    if (flag_arg(rq, "detail", &detail, e)) return -1;
    if (!who) who = rq->u.name;
    else if (strcmp(who, rq->u.name) && !(rq->u.perms & PERM_ADMIN))
        return api_fail(e, NMZP_E_FORBIDDEN, "another user's storage is for admins");
    else if (!nmzp_name_valid(who)) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid user name", who);
    else if (store_name_check("user", who, e)) return -1; /* (2.3.0: any length; one past the file system's is none) */
    nmzp_buf_init(&b);
    nmzp_mw_init(&items, &b);
    nmzp_mw_arr(&items);
    store_use_of(NULL, who, &u, detail ? &items : NULL);
    nmzp_mw_end_arr(&items);
    settings_of_user(who, SET_QUOTA_MB, &q);
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "user", who);
    nmzp_mw_kint(w, "quota_mb", atoll(q.value)); /* 0 = no quota: the disk */
    nmzp_mw_kint(w, "used", store_use_total(&u));
    nmzp_mw_kint(w, "models", u.models + u.client_models); /* every version; client models among them */
    nmzp_mw_kint(w, "client_models", u.client_models);
    /* (round 6d) collections among the datasets, as client models among the models: used stays the sum of the keys a
     * client before them knows (round 4a's checks it) */
    nmzp_mw_kint(w, "datasets", u.datasets + u.collections);
    nmzp_mw_kint(w, "jobs", u.jobs);
    nmzp_mw_kint(w, "uploads", u.uploads); /* not finished: deleted [storage] partial_upload_hours after their last bytes */
    nmzp_mw_kint(w, "imports", u.imports); /* files kept for an import that has not succeeded */
    nmzp_mw_kint(w, "collections", u.collections); /* (round 6d) of the datasets' bytes, the collections' */
    {
        long long free_disk = plat_disk_free(g_srv.cfg.models_dir);
        if (free_disk >= 0) nmzp_mw_kint(w, "disk_free", free_disk);
    }
    if (detail && !nmzp_mw_done(&items)) {
        nmzp_mw_key(w, "items");
        nmzp_mw_raw(w, b.data, b.len);
    }
    nmzp_mw_end_map(w);
    nmzp_buf_free(&b);
    return 0;
}

static int op_list_datasets(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    int64_t limit;
    const char *cursor;
    const char *sha = nmzp_get_str(rq->args, "sha256"); /* the datasets holding that file */
    if (api_project(rq, ROLE_READER, proj, e) || page_args(rq, 1000, &limit, &cursor, e)) return -1;
    if (sha && strlen(sha) != 64) return api_fail(e, NMZP_E_BAD_REQUEST, "\"sha256\" is 64 hex digits");
    store_datasets_json(proj, sha, cursor, limit, w);
    return 0;
}

static int op_describe_dataset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name;
    char proj[NAME_N];
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "dataset", &name, e)) return -1;
    return store_dataset_json(proj, name, w, e);
}

/* (round 5e) a list of names as an array */
static void names_array(nmzp_mw *w, const char *key, const char *list) {
    const char *p = list;
    nmzp_mw_key(w, key);
    nmzp_mw_arr(w);
    while (p && *p) {
        const char *c = strchr(p, ',');
        nmzp_mw_strn(w, p, c ? (size_t)(c - p) : strlen(p));
        p = c ? c + 1 : NULL;
    }
    nmzp_mw_end_arr(w);
}

/* (round 5e) a request's array of names (key), each a name, or (pattern) the start of one and * */
static int names_arg(const request *rq, const char *key, const char *what, int pattern, const char ***out, int *n,
                     api_error *e) {
    const nmzp_val *a = nmzp_get(rq->args, key);
    size_t i;
    *out = NULL;
    *n = 0;
    if (nmzp_is_nil(a)) return 0;
    if (a->type != NMZP_ARRAY || !a->n)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is an array of %s names (one or more)", key, what);
    if (!(*out = calloc(a->n, sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    for (i = 0; i < a->n; i++) {
        const char *s = nmzp_str(a->items[i]);
        size_t l = s ? strlen(s) : 0;
        int ok = s && l;
        if (ok && pattern && s[l - 1] == '*') { /* NAME*: the start of a name (* alone: refused by the store) */
            char *t = malloc(l + 1);
            if (t) {
                memcpy(t, s, l - 1);
                memcpy(t + l - 1, "x", 2);
                ok = l == 1 || nmzp_name_valid(t);
            }
            free(t);
        } else if (ok) {
            ok = !strcmp(what, "model") ? store_model_name_valid(s) : nmzp_name_valid(s);
        }
        if (!ok) {
            free(*out);
            *out = NULL;
            return api_fail(e, NMZP_E_INVALID_NAME, "%s[%zu] is not a valid %s name%s", key, i, what,
                            pattern ? " (or the start of one and *)" : "");
        }
        (*out)[(*n)++] = s;
    }
    return 0;
}

/* (round 5e: datasets-delete-many, delete-preview) the answer of datasets.delete and datasets.truncate */
/* the answer's map, left open for the caller to end */
static void dsel_answer(const char *proj, const store_dsel *sel, int dry, const store_tally *t, nmzp_mw *w) {
    int i;
    nmzp_mw_map(w);
    nmzp_mw_kbool(w, "dry_run", dry);
    nmzp_mw_key(w, "deleted");
    nmzp_mw_arr(w);
    for (i = 0; i < sel->n; i++) {
        const store_dsel_item *it = &sel->it[i];
        if (it->unlink) continue;
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "name", it->name);
        nmzp_mw_kint(w, "size", it->size);
        nmzp_mw_kint(w, "freed", it->freed);
        names_array(w, "parts", it->parts);
        names_array(w, "models", it->models);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "unlinked");
    nmzp_mw_arr(w);
    for (i = 0; i < sel->n; i++) {
        const store_dsel_item *it = &sel->it[i];
        if (!it->unlink) continue;
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "name", it->name);
        names_array(w, "models", it->drop);
        names_array(w, "kept_for", it->kept_for);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    if (sel->nm) {
        nmzp_mw_key(w, "models");
        nmzp_mw_arr(w);
        for (i = 0; i < sel->nm; i++) {
            nmzp_mw_map(w);
            nmzp_mw_kstr(w, "name", sel->m[i].name);
            names_array(w, "datasets", sel->m[i].datasets);
            nmzp_mw_kbool(w, "known", sel->m[i].known);
            if (sel->m[i].note) nmzp_mw_kstr(w, "note", sel->m[i].note);
            nmzp_mw_end_map(w);
        }
        nmzp_mw_end_arr(w);
    }
    if (dry) { /* what a delete now would be refused for: the waiting and running jobs that read them */
        nmzp_mw_key(w, "blocked");
        nmzp_mw_arr(w);
        for (i = 0; i < sel->n; i++) {
            const store_dsel_item *it = &sel->it[i];
            const char *p = it->parts;
            if (it->unlink) continue;
            if (jobs_dataset_users(proj, it->name, NULL)) {
                nmzp_mw_map(w);
                nmzp_mw_kstr(w, "name", it->name);
                jobs_dataset_users(proj, it->name, w);
                nmzp_mw_end_map(w);
            }
            while (p && *p) { /* its parts */
                const char *c = strchr(p, ',');
                char one[NAME_N];
                size_t l = c ? (size_t)(c - p) : strlen(p);
                if (l < sizeof one) {
                    memcpy(one, p, l);
                    one[l] = '\0';
                    if (jobs_dataset_users(proj, one, NULL)) {
                        nmzp_mw_map(w);
                        nmzp_mw_kstr(w, "name", one);
                        jobs_dataset_users(proj, one, w);
                        nmzp_mw_end_map(w);
                    }
                }
                p = c ? c + 1 : NULL;
            }
        }
        nmzp_mw_end_arr(w);
    }
    store_tally_json(t, w);
}

/* datasets.delete: "name", or "names" (NAME* a pattern: every dataset whose name starts with NAME), or "models" (the
 * datasets that trained or validated them; one another model uses too is kept, unlinked); "dry_run": what it would
 * delete and free, deleting nothing (round 5e) */
static int op_delete_dataset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = NULL, **names = NULL, **models = NULL;
    char proj[NAME_N];
    int n_names = 0, n_models = 0, dry = 0, r, i;
    store_dsel sel;
    store_tally t;
    memset(&t, 0, sizeof t);
    if (api_project(rq, ROLE_TRAINER, proj, e) || flag_arg(rq, "dry_run", &dry, e)) return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "name")) && name_arg(rq, "name", "dataset", &name, e)) return -1;
    if (names_arg(rq, "names", "dataset", 1, &names, &n_names, e)) return -1;
    if (names_arg(rq, "models", "model", 0, &models, &n_models, e)) return free(names), -1;
    if ((name || n_names) && n_models)
        r = api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"names\" and \"models\" are two ways to choose: one at a time");
    else if (name && n_names)
        r = api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" is one dataset, \"names\" several: one of them");
    else if (!name && !n_names && !n_models)
        r = api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (a str), \"names\" or \"models\" is required");
    else
        r = store_datasets_select(proj, &rq->u, name ? &name : names, name ? 1 : n_names, models, n_models, 0, &sel, e);
    free(names);
    free(models);
    if (r) return -1;
    if (store_datasets_apply(proj, &rq->u, &sel, dry, &t, e)) {
        store_dsel_free(&sel);
        store_tally_free(&t);
        return -1;
    }
    if (!dry && (rq->u.perms & PERM_ADMIN))
        for (i = 0; i < sel.n; i++)
            if (!sel.it[i].unlink)
                audit_line("dataset_deleted", "by=%s project=%s dataset=%s", log_quote(rq->u.name), proj, sel.it[i].name);
    dsel_answer(proj, &sel, dry, &t, w);
    nmzp_mw_end_map(w);
    store_dsel_free(&sel);
    store_tally_free(&t);
    return 0;
}

/* datasets.truncate: every dataset of the project, when no job of it waits or runs; "dry_run" (round 5e) */
static int op_truncate_datasets(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N], one[24] = "";
    int dry = 0, n, i;
    store_dsel sel;
    store_tally t;
    memset(&t, 0, sizeof t);
    if (api_project(rq, ROLE_TRAINER, proj, e) || flag_arg(rq, "dry_run", &dry, e)) return -1;
    if ((n = jobs_project_active(proj, one)) > 0 && !dry) /* (a dry run lists them: "waiting_or_running") */
        return api_fail(e, NMZP_E_CONFLICT, "project %s has %d waiting or running job(s) (%s%s): every dataset is deleted "
                        "only when none is (cancel them, or wait for them to end)", proj, n, one,
                        n > 1 ? " ..." : "");
    if (store_datasets_select(proj, &rq->u, NULL, 0, NULL, 0, 1, &sel, e)) return -1;
    if (store_datasets_apply(proj, &rq->u, &sel, dry, &t, e)) {
        store_dsel_free(&sel);
        store_tally_free(&t);
        return -1;
    }
    if (!dry) {
        for (i = 0; i < sel.n && (rq->u.perms & PERM_ADMIN); i++)
            audit_line("dataset_deleted", "by=%s project=%s dataset=%s", log_quote(rq->u.name), proj, sel.it[i].name);
        log_line(LOG_INFO, "store", "project=%s user=%s datasets=%d message=%s", proj, log_quote(rq->u.name), sel.n,
                 log_quote("datasets.truncate: every dataset deleted"));
    }
    dsel_answer(proj, &sel, dry, &t, w);
    if (dry) { /* (dsel_answer's map, open still) every job of the project that stops it: datasets of theirs or not */
        nmzp_mw_key(w, "waiting_or_running");
        nmzp_mw_map(w);
        jobs_dataset_users(proj, NULL, w);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_map(w);
    store_dsel_free(&sel);
    store_tally_free(&t);
    return 0;
}

/* -------------------------------------------------------------- jobs */

static int job_id(const request *rq, const char **out, api_error *e) {
    const char *id = nmzp_get_str(rq->args, "id");
    *out = NULL; /* as in name_arg */
    if (!id || strlen(id) > 20) return api_fail(e, NMZP_E_BAD_REQUEST, "\"id\" (a job id, a str) is required");
    *out = id;
    return 0;
}

static int op_train(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    if (api_project(rq, ROLE_TRAINER, proj, e)) return -1;
    return jobs_submit(proj, rq->args, &rq->u, w, e);
}

/* inference over a whole dataset as a job: reading a model is enough */
static int op_predict_job(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    if (api_project(rq, ROLE_READER, proj, e)) return -1;
    return jobs_submit_type(proj, "predict", rq->args, &rq->u, w, e);
}

static int op_importance_job(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    if (api_project(rq, ROLE_READER, proj, e)) return -1;
    return jobs_submit_type(proj, "importance", rq->args, &rq->u, w, e);
}

static int str_or_nil(const request *rq, const char *k, const char **out, api_error *e) {
    const nmzp_val *v = nmzp_get(rq->args, k);
    *out = nmzp_str(v);
    if (!nmzp_is_nil(v) && !*out) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is a str", k);
    return 0;
}

static int op_list_jobs(request *rq, nmzp_mw *w, api_error *e) {
    const char *state, *batch, *owner, *cursor;
    char proj[NAME_N];
    int64_t limit;
    int all = 0;
    if (str_or_nil(rq, "state", &state, e) || str_or_nil(rq, "batch", &batch, e) || str_or_nil(rq, "owner", &owner, e) ||
        flag_arg(rq, "all_projects", &all, e) || page_args(rq, 100, &limit, &cursor, e))
        return -1;
    if (all) /* the projects one sees */
        return jobs_list_json(NULL, state, batch, owner, nmzp_get_str(rq->args, "tag"), cursor, limit,
                              !conn_wide_sizes(rq->conn), &rq->u, w, e);
    if (api_project(rq, ROLE_READER, proj, e)) return -1;
    return jobs_list_json(proj, state, batch, owner, nmzp_get_str(rq->args, "tag"), cursor, limit,
                          !conn_wide_sizes(rq->conn), &rq->u, w, e);
}

static int op_status(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    int history = 0;
    return job_id(rq, &id, e) || flag_arg(rq, "history", &history, e) || jobs_json(id, history, &rq->u, w, e) ? -1 : 0;
}

/* (2.3.0) a job that the answer to a change of it carries, for a client without wide_sizes: its sizes as they are
 * now, checked before it changes (a retry checks the job as the retry makes it: jobs_retry) */
static int job_fits(const request *rq, const char *id, api_error *e) {
    nmzp_buf b;
    nmzp_mw w;
    api_error ignored;
    if (!t_narrow) return 0;
    memset(&ignored, 0, sizeof ignored);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    (void)jobs_json(id, 0, &rq->u, &w, &ignored); /* (no such job: the change says so itself) */
    nmzp_buf_free(&b);
    api_error_clear(&ignored);
    return api_commit_check(NULL, e);
}

static int op_pause(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || job_fits(rq, id, e) || jobs_pause(id, 1, &rq->u, w, e) ? -1 : 0;
}

static int op_resume(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || job_fits(rq, id, e) || jobs_pause(id, 0, &rq->u, w, e) ? -1 : 0;
}

static int op_move(request *rq, nmzp_mw *w, api_error *e) {
    const char *id, *before = nmzp_get_str(rq->args, "before");
    int first = 0;
    if (job_id(rq, &id, e) || flag_arg(rq, "first", &first, e)) return -1;
    if (!before == !first)
        return api_fail(e, NMZP_E_BAD_REQUEST, "a move takes \"before\" (a job id) or \"first\": true, one of them");
    return job_fits(rq, id, e) || jobs_move(id, before, &rq->u, w, e) ? -1 : 0;
}

static int op_retry(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_retry(id, &rq->u, w, e) ? -1 : 0;
}

/* ----------------------------------------------------------- batches */

static int op_batch_create(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    const char *label;
    long long jobs = 0;
    if (api_project(rq, ROLE_TRAINER, proj, e) || str_or_nil(rq, "label", &label, e)) return -1;
    /* (2.3.0: any number; it was at most 100000: what the queue and the held jobs take is the bound) */
    if (!nmzp_is_nil(nmzp_get(rq->args, "jobs")) && (!nmzp_get_int(rq->args, "jobs", &jobs) || jobs < 1))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"jobs\" is the number of jobs the batch will have: an int, 1 or more");
    nmzp_mw_map(w);
    nmzp_mw_key(w, "batch");
    if (jobs_batch_create(proj, label, (int64_t)jobs, &rq->u, w, e)) return -1;
    nmzp_mw_end_map(w);
    return 0;
}

static int op_batch_status(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_batch_json(id, &rq->u, w, e) ? -1 : 0;
}

static int op_batch_cancel(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_batch_cancel(id, &rq->u, w, e) ? -1 : 0;
}

static int op_batch_pause(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_batch_pause(id, 1, &rq->u, w, e) ? -1 : 0;
}

static int op_batch_resume(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_batch_pause(id, 0, &rq->u, w, e) ? -1 : 0;
}

static int op_batch_delete(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_batch_delete(id, &rq->u, w, e) ? -1 : 0;
}

/* jobs.prune: the finished jobs that the filters let through, now (and batches left empty) */
static int op_prune_jobs(request *rq, nmzp_mw *w, api_error *e) {
    const char *model, *tag, *state;
    char proj[NAME_N];
    long long older = 0;
    int all = 0, dry = 0;
    if (str_or_nil(rq, "model", &model, e) || str_or_nil(rq, "tag", &tag, e) || str_or_nil(rq, "state", &state, e) ||
        flag_arg(rq, "all_projects", &all, e) || flag_arg(rq, "dry_run", &dry, e))
        return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "older_than")) && !nmzp_get_int(rq->args, "older_than", &older))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"older_than\" is an int (seconds)");
    if (all) return jobs_prune(NULL, model, tag, state, older, dry, &rq->u, w, e) ? -1 : 0; /* the projects one sees */
    if (api_project(rq, ROLE_READER, proj, e)) return -1;
    return jobs_prune(proj, model, tag, state, older, dry, &rq->u, w, e) ? -1 : 0;
}

static int op_delete_job(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || jobs_delete(id, &rq->u, w, e) ? -1 : 0;
}

static int op_batches_list(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    int64_t limit;
    const char *cursor;
    if (api_project(rq, ROLE_READER, proj, e) || page_args(rq, 100, &limit, &cursor, e)) return -1;
    return jobs_batches_json(proj, cursor, limit, w, e);
}

static int op_cancel(request *rq, nmzp_mw *w, api_error *e) {
    const char *id;
    return job_id(rq, &id, e) || job_fits(rq, id, e) || jobs_cancel(id, &rq->u, w, e) ? -1 : 0;
}

/* a subscription's head and events (round 6a: split past the client's limits, §8.3): 0 sent, -1 gone, 1 refused or
 * stopped part way (the sink's err says why) */
static int sub_send(void *ud, int type, int flags, const void *p, size_t n) {
    request *rq = (request *)ud;
    int r = api_send_message(rq->conn, type, flags, rq->id, NULL, p, n, &rq->abort, rq->sink_err);
    return r < 0 ? -1 : r ? 1 : 0;
}

static int sub_ping(void *ud) {
    request *rq = (request *)ud;
    return conn_send(rq->conn, NMZP_PING, 0, 0, "", 0);
}

static int op_subscribe(request *rq, api_error *e) {
    const char *id;
    long long after = 0;
    sub_sink s;
    if (job_id(rq, &id, e)) return 1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "after")) && (!nmzp_get_int(rq->args, "after", &after) || after < 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"after\" is a non-negative int"), 1;
    s.send = sub_send;
    s.ping = sub_ping;
    s.abort = &rq->abort;
    s.user = rq;
    s.wide = conn_wide_sizes(rq->conn);
    rq->sink_err = e;
    return jobs_subscribe(id, after, &rq->u, &s, e);
}

static int op_job_model(request *rq, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], name[NAME_N];
    const char *id;
    int64_t version = 0;
    int r, optimizer;
    if (job_id(rq, &id, e) || optimizer_arg(rq, &optimizer, e) ||
        jobs_model_file(id, &rq->u, proj, sizeof proj, name, sizeof name, path, sizeof path, &version, e))
        return 1;
    r = stream_file(rq, path, id, 0, "client", id, optimizer, 0, e);
    if (r == 0 && optimizer) store_model_downloaded(proj, name, version);
    return r;
}

/* server.release (admin): the GPU's memory given back now */
static int op_release(request *rq, nmzp_mw *w, api_error *e) {
    size_t freed = 0, held = 0;
    if (work_gpu_release(&freed, &held, e)) return -1;
    audit_line("gpu_released", "by=%s freed_mb=%.1f", log_quote(rq->u.name), freed / 1048576.0);
    nmzp_mw_map(w);
    nmzp_mw_kfloat(w, "freed_mb", freed / 1048576.0);
    nmzp_mw_kfloat(w, "held_mb", held / 1048576.0);
    nmzp_mw_kbool(w, "context_released", held == 0);
    nmzp_mw_end_map(w);
    return 0;
}

/* a predict job's rows: CSV, downloaded like a model (§8.2) */
static int op_job_output(request *rq, api_error *e) {
    char path[CFG_PATH];
    const char *id;
    if (job_id(rq, &id, e) || jobs_output_file(id, &rq->u, path, sizeof path, e)) return 1;
    return stream_file(rq, path, id, 0, "job", id, 1, 0, e);
}

/* ----------------------------------------------------- the operations */

typedef int (*op_fn)(request *rq, nmzp_mw *w, api_error *e);
typedef int (*stream_fn)(request *rq, api_error *e); /* 0 = its last frame went out, 1 = answer e, -1 = gone */

enum {
    OP_UPLOAD = 1,   /* takes a stream (§8.1) */
    OP_REFERENCE = 2, /* a teaching view: the reference CPU loops, as the program's, whatever cpu_kernels says */
    OP_CHANGES = 4    /* (2.3.0) it changes what the server keeps: checked for sizes before it does (§4.5) */
};

/* ------------------------------------------- the vocabulary: tokenize, list, review (round 6a)
 * models.tokenize (capability tokenize): how the model's tokenizer cuts a text. models.vocab and models.vocab_remove
 * (capability vocab-review): the vocabulary listed, and tokens removed from a tokenizer `new --bpe` learned here,
 * before the model trains, the places filled again from the same data (the library's nmz_net_vocab_remove). */

/* {"id", "bytes", "text" (when whole UTF-8), "label"} and, full, the listing's "merge", "required", "special", "count";
 * asked: "asked" true (a token a removal named, not one that goes with it) */
static void unit_item(nmzp_mw *w, const nmz_net *net, int id, int full, int asked) {
    const nmz_bpe *b = nmz_net_tokenizer(net);
    const nmz_vocab *v = nmz_net_vocab(net);
    char *label = work_unit_label(net, id);
    size_t len = 0;
    unsigned char *bytes = id >= 0 && id < nmz_net_unit_count(net) ? work_unit_bytes(net, id, &len) : NULL;
    int left = -1, right = -1;
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "id", id);
    nmzp_mw_key(w, "bytes");
    if (bytes) nmzp_mw_bin(w, bytes, len);
    else nmzp_mw_nil(w);
    if (bytes && nmzp_utf8_valid((const char *)bytes, len)) {
        nmzp_mw_key(w, "text");
        nmzp_mw_strn(w, (const char *)bytes, len);
    }
    nmzp_mw_kstr(w, "label", label ? label : "");
    if (asked) nmzp_mw_kbool(w, "asked", 1);
    if (full && b) {
        if (nmz_bpe_token_parts(b, id, &left, &right)) {
            nmzp_mw_key(w, "merge");
            nmzp_mw_arr(w);
            nmzp_mw_int(w, left);
            nmzp_mw_int(w, right);
            nmzp_mw_end_arr(w);
        }
        if (nmz_bpe_is_required(b, id)) nmzp_mw_kbool(w, "required", 1);
        if (nmz_bpe_is_special(b, id)) nmzp_mw_kbool(w, "special", 1);
    }
    if (full && !b && v && v->counts && id >= 0 && id < v->size) nmzp_mw_kint(w, "count", (long long)v->counts[id]);
    nmzp_mw_end_map(w);
    free(label);
    free(bytes);
}

/* models.tokenize: "name", "text", "special" (bool, default true: a special token's text is that token, as training
 * data and a prime are read; false: read as plain text) */
static int op_tokenize(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N];
    const char *name;
    const nmzp_val *tv = nmzp_get(rq->args, "text");
    int64_t version = 0, count = 0, i, unknown = 0;
    int special = 1, r = -1;
    nmz_net *net = NULL;
    nmz_unit_span *sp = NULL;
    nmz_status s;
    const nmz_bpe *b;
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e)) return -1;
    if (!tv || tv->type != NMZP_STR) return api_fail(e, NMZP_E_BAD_REQUEST, "\"text\" (a str) is required");
    if (!nmzp_is_nil(nmzp_get(rq->args, "special")) && !nmzp_get_bool(rq->args, "special", &special))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"special\" is a bool");
    if (store_model_file(proj, name, path, sizeof path, &version, NULL, e) || work_load_structure(path, &net, e)) return -1;
    if (!nmz_net_unit_count(net)) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model '%s' reads no text: it has no vocabulary or tokenizer", name);
        goto out;
    }
    s = nmz_net_tokenize(net, (const char *)tv->s, tv->len, NMZ_TOKENIZE_UNKNOWN | (special ? NMZ_TOKENIZE_SPECIAL : 0u),
                         &sp, &count);
    if (s != NMZ_OK) {
        api_fail(e, s == NMZ_ERR_NOMEM ? NMZP_E_OUT_OF_MEMORY : NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        goto out;
    }
    b = nmz_net_tokenizer(net);
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "model", name);
    nmzp_mw_kint(w, "version", version);
    nmzp_mw_kstr(w, "tokenizer", b ? "bpe" : "characters");
    api_size(w, "count", count);
    { /* the ids in order, a bin (i32) */
        int32_t *ids = malloc((size_t)(count ? count : 1) * sizeof *ids);
        if (!ids) {
            nmzp_mw_end_map(w);
            api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " ids", count);
            goto out;
        }
        for (i = 0; i < count; i++) ids[i] = sp[i].id, unknown += sp[i].id < 0;
        nmzp_mw_key(w, "ids");
        nmzp_mw_i32(w, ids, (size_t)count);
        free(ids);
    }
    nmzp_mw_key(w, "tokens"); /* each unit's bytes in the text given */
    nmzp_mw_arr(w);
    for (i = 0; i < count; i++) nmzp_mw_bin(w, tv->s + sp[i].at, (size_t)sp[i].len);
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "labels"); /* and as the views show the unit (a character outside the vocabulary: itself) */
    nmzp_mw_arr(w);
    for (i = 0; i < count; i++) {
        char *l = sp[i].id >= 0 ? work_unit_label(net, sp[i].id) : NULL;
        if (l) nmzp_mw_str(w, l);
        else nmzp_mw_strn(w, (const char *)tv->s + sp[i].at, (size_t)sp[i].len);
        free(l);
    }
    nmzp_mw_end_arr(w);
    api_size(w, "unknown", unknown);
    nmzp_mw_key(w, "special_ids");
    nmzp_mw_arr(w);
    for (i = 0; b && i < nmz_bpe_special_count(b); i++) nmzp_mw_int(w, nmz_bpe_special_id(b, (int)i));
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    r = 0;
out:
    free(sp);
    nmz_net_free(net);
    return r;
}

/* ------------------------------------------- the network explorer (round 6c, capability explore)
 * models.stages: the model as stages (read from its structure); models.stage_weights: one slice of a stage's weights
 * and biases, read from the model's file at its place (a model of any size: never read whole for it; a model is
 * stored as .nmz, whose values are raw and in place); models.stage_values (work.c): one pass, the asked units'
 * values. */
static const char *links_name(nmz_links l) {
    switch (l) {
    case NMZ_LINKS_DENSE: return "dense";
    case NMZ_LINKS_ONE_TO_ONE: return "one_to_one";
    case NMZ_LINKS_KERNEL: return "kernel";
    case NMZ_LINKS_TABLE: return "table";
    default: return "none";
    }
}

/* the model's file, its version and its revision (as models.predict's) */
static int explore_model(request *rq, char proj[NAME_N], const char **name, char *path, size_t np, int64_t *version,
                         char *rev, size_t nr, api_error *e) {
    unsigned long long stamp = 0;
    char p2[CFG_PATH];
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", name, e)) return -1;
    if (store_model_file(proj, *name, p2, sizeof p2, version, NULL, e)) return -1;
    return store_model_file_revision(proj, *name, path, np, &stamp, rev, nr, e);
}

/* the file read a slice at a time (its structure, each slice's bytes at their offsets); NULL with e set */
static nmz_model_file *explore_open(const char *path, api_error *e) {
    nmz_model_file *f = NULL;
    nmz_status s = nmz_model_file_open(path, &f);
    if (s == NMZ_OK) return f;
    if (s == NMZ_ERR_NOMEM) api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
    else api_fail(e, NMZP_E_INVALID_ARGUMENT, "not a model file NeuroMZ can read: %s", nmz_last_error());
    return NULL;
}

static int op_stages(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], rev[80] = "";
    const char *name;
    int64_t version = 0;
    nmz_model_file *f;
    const nmz_net *net;
    int i, n;
    if (explore_model(rq, proj, &name, path, sizeof path, &version, rev, sizeof rev, e) || !(f = explore_open(path, e)))
        return -1;
    net = nmz_model_file_net(f);
    n = nmz_net_stage_count(net);
    if (n < 1) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model '%s' has no stages to show: %s", name, nmz_last_error());
        nmz_model_file_close(f);
        return -1;
    }
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "model", name);
    nmzp_mw_kint(w, "version", version);
    nmzp_mw_kstr(w, "revision", rev);
    nmzp_mw_key(w, "stages");
    nmzp_mw_arr(w);
    for (i = 0; i < n; i++) {
        nmz_stage st;
        if (nmz_net_stage(net, i, &st) != NMZ_OK) continue; /* (none: i is below the count) */
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "name", st.name);
        nmzp_mw_kint(w, "layer", st.layer);
        nmzp_mw_kint(w, "source", st.source);
        api_size(w, "units", st.units);
        api_size(w, "inputs", st.inputs);
        nmzp_mw_kstr(w, "links", links_name(st.links));
        api_size(w, "kernel", st.kernel);
        nmzp_mw_kbool(w, "bias", st.has_bias);
        nmzp_mw_kbool(w, "values", st.has_values);
        if (st.act_name) nmzp_mw_kstr(w, "activation", st.act_name);
        else nmzp_mw_knil(w, "activation");
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    nmz_model_file_close(f);
    return 0;
}

/* an int argument (absent: dflt), 0; -1 bad_request */
static int explore_int(const nmzp_val *args, const char *key, int64_t dflt, int64_t *out, api_error *e) {
    const nmzp_val *v = nmzp_get(args, key);
    long long x;
    *out = dflt;
    if (nmzp_is_nil(v)) return 0;
    if (!nmzp_int(v, &x)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is an int", key);
    *out = x;
    return 0;
}

static int op_stage_weights(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], rev[80] = "";
    const char *name;
    int64_t version = 0, stage = 0, from = 0, count = 0, in_from = 0, in_count = 0, nw;
    int want_bias = 1, r = -1, one;
    nmz_model_file *f;
    const nmz_net *net;
    nmz_stage st;
    float *wt = NULL, *bias = NULL;
    size_t avail;
    nmz_status s;
    if (!nmzp_is_nil(nmzp_get(rq->args, "bias")) && !nmzp_get_bool(rq->args, "bias", &want_bias))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"bias\" is a bool");
    if (nmzp_is_nil(nmzp_get(rq->args, "stage")) || nmzp_is_nil(nmzp_get(rq->args, "count")))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"stage\" and \"count\" (ints) are required, and \"from\"");
    if (explore_int(rq->args, "stage", 0, &stage, e) || explore_int(rq->args, "from", 0, &from, e) ||
        explore_int(rq->args, "count", 0, &count, e))
        return -1;
    if (explore_model(rq, proj, &name, path, sizeof path, &version, rev, sizeof rev, e) || !(f = explore_open(path, e)))
        return -1;
    net = nmz_model_file_net(f);
    if (stage < 0 || stage > INT32_MAX || nmz_net_stage(net, (int)stage, &st) != NMZ_OK) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "there is no stage %" PRId64 ": the model '%s' has stages 0 to %d", stage, name,
                 nmz_net_stage_count(net) - 1);
        goto out;
    }
    one = st.links == NMZ_LINKS_ONE_TO_ONE;
    /* the source range: every source unit by default; a one to one stage's is its units' */
    if (explore_int(rq->args, "in_from", one ? from : 0, &in_from, e) ||
        explore_int(rq->args, "in_count", one ? count : st.inputs - in_from, &in_count, e))
        goto out;
    if (st.links == NMZ_LINKS_NONE) nw = 0;
    else if (one) nw = count;
    else if (count < 0 || in_count < 0 || (count && in_count > INT64_MAX / count / (st.kernel ? st.kernel : 1))) nw = -1;
    else nw = count * in_count * st.kernel;
    avail = nmz_memory_available(); /* the slice here, then in the message */
    if (nw < 0 || (avail && count > 0 && ((uint64_t)nw + (uint64_t)count) * sizeof(float) * 2 > avail)) {
        if (nw >= 0 || (count >= 0 && in_count >= 0))
            api_fail(e, NMZP_E_OUT_OF_MEMORY, "the slice of %" PRId64 " units by %" PRId64 " source units does not fit in this "
                                              "server's memory (%.1f MiB available): ask for a smaller slice",
                     count, in_count, (double)avail / 1048576.0);
        else
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%" PRId64 " units by %" PRId64 " source units is no slice: counts are 0 or more",
                     count, in_count);
        goto out;
    }
    wt = malloc((size_t)(nw > 0 ? nw : 1) * sizeof *wt);
    bias = malloc((size_t)(count > 0 ? count : 1) * sizeof *bias);
    if (!wt || !bias) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for a slice of %" PRId64 " weights", nw);
        goto out;
    }
    s = nmz_model_file_stage_weights(f, (int)stage, from, count, in_from, in_count, wt, want_bias ? bias : NULL);
    if (s != NMZ_OK) {
        if (s == NMZ_ERR_ARG) api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        else if (s == NMZ_ERR_NOMEM) api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
        else api_lib_fail(e, s, "reading the weights");
        goto out;
    }
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "stage", stage);
    api_size(w, "from", from);
    api_size(w, "count", count);
    api_size(w, "in_from", in_from);
    api_size(w, "in_count", in_count);
    api_size(w, "kernel", st.kernel);
    nmzp_mw_key(w, "weights");
    nmzp_mw_f32(w, wt, (size_t)nw);
    if (want_bias) {
        nmzp_mw_key(w, "bias");
        nmzp_mw_f32(w, bias, (size_t)count);
    }
    nmzp_mw_kstr(w, "revision", rev);
    nmzp_mw_end_map(w);
    r = 0;
out:
    free(wt);
    free(bias);
    nmz_model_file_close(f);
    return r;
}

/* whether the model's tokens may be removed now: 0 yes, else the error (its code and a sentence); net: its file's */
static int vocab_editable(const char *proj, const char *name, const nmz_net *net, api_error *e) {
    const nmz_bpe *b = nmz_net_tokenizer(net);
    nmz_bpe_recipe rc;
    char one[NAME_N * 2 + 2], job[48];
    int n;
    if (strchr(name, '@'))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s is a saved version: it is read-only, and its tokens stay as they are",
                        name);
    if (!b)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model '%s' reads characters: only a tokenizer learned when the "
                        "model was made can have tokens removed", name);
    if (!nmz_bpe_get_recipe(b, &rc))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model '%s' has a tokenizer that was not learned when it was made "
                        "(imported, or made by an older version), so nothing says how to learn tokens in place of the "
                        "ones removed", name);
    if (nmz_net_trained(net))
        return api_fail(e, NMZP_E_CONFLICT, "the model '%s' has been trained (%" PRId64 " steps): its tokens can only be "
                        "removed before it trains", name, (int64_t)nmz_net_step(net));
    if ((n = store_model_versions(proj, name, one, sizeof one)) > 0)
        return api_fail(e, NMZP_E_CONFLICT, "the model '%s' has %d saved version%s (%s): its tokens can only be removed "
                        "before it trains or is saved", name, n, n == 1 ? "" : "s", one);
    if (jobs_training(proj, name, job, sizeof job))
        return api_fail(e, NMZP_E_CONFLICT, "the model '%s' has a training job waiting or running (%s): its tokens can "
                        "only be removed before it trains", name, job);
    if (jobs_trained_model(proj, name, job, sizeof job))
        return api_fail(e, NMZP_E_CONFLICT, "the model '%s' has been trained (job %s): its tokens can only be removed "
                        "before it trains", name, job);
    return 0;
}

/* models.vocab: the vocabulary, a page at a time ("limit", "cursor": the next id); with whether it may be reviewed */
static int op_vocab(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N];
    const char *name, *cursor;
    int64_t version = 0, limit, from = 0, id, total;
    nmz_net *net = NULL;
    const nmz_bpe *b;
    nmz_bpe_recipe rc;
    int have_rc = 0, r = -1;
    api_error why = {0};
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        page_args(rq, 1000, &limit, &cursor, e))
        return -1;
    if (cursor) {
        char *end;
        long long c = strtoll(cursor, &end, 10);
        if (!*cursor || *end || c < 0) return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is a str (an answer's \"next\")");
        from = c;
    }
    if (store_model_file(proj, name, path, sizeof path, &version, NULL, e) || work_load_structure(path, &net, e)) return -1;
    total = nmz_net_unit_count(net);
    if (!total) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model '%s' reads no text: it has no vocabulary or tokenizer", name);
        goto out;
    }
    b = nmz_net_tokenizer(net);
    have_rc = b && nmz_bpe_get_recipe(b, &rc);
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "model", name);
    nmzp_mw_kint(w, "version", version);
    nmzp_mw_kstr(w, "tokenizer", b ? "bpe" : "characters");
    api_size(w, "size", total);
    if (have_rc) {
        nmzp_mw_kint(w, "target", rc.size);
        nmzp_mw_key(w, "rules");
        nmzp_mw_map(w);
        if (rc.rules.digits == NMZ_BPE_DIGITS_GROUPED) nmzp_mw_kstr(w, "digits", "grouped");
        else if (rc.rules.digits == NMZ_BPE_DIGITS_RUNS) nmzp_mw_kstr(w, "digits", "runs");
        else nmzp_mw_kint(w, "digits", rc.rules.digits);
        nmzp_mw_kint(w, "max_repeat", rc.rules.max_repeat);
        nmzp_mw_kbool(w, "symbols_apart", rc.rules.symbols_apart);
        nmzp_mw_end_map(w);
        nmzp_mw_key(w, "source");
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "dataset", rc.data);
        nmzp_mw_kstr(w, "sha256", rc.sha256);
        nmzp_mw_kint(w, "bytes", (long long)rc.data_bytes);
        nmzp_mw_end_map(w);
        nmzp_mw_kint(w, "required", rc.n_required);
        nmzp_mw_kint(w, "removed", rc.n_removed);
        { /* the tokens themselves, as given (bin: a token's bytes need not be UTF-8) */
            int q;
            size_t tl;
            const unsigned char *t;
            nmzp_mw_key(w, "required_tokens");
            nmzp_mw_arr(w);
            for (q = 0; (t = nmz_bpe_required_token(b, q, &tl)) != NULL; q++) nmzp_mw_bin(w, t, tl);
            nmzp_mw_end_arr(w);
            nmzp_mw_key(w, "removed_tokens");
            nmzp_mw_arr(w);
            for (q = 0; (t = nmz_bpe_removed_token(b, q, &tl)) != NULL; q++) nmzp_mw_bin(w, t, tl);
            nmzp_mw_end_arr(w);
        }
    } else {
        nmzp_mw_knil(w, "target");
        nmzp_mw_knil(w, "source");
    }
    if (vocab_editable(proj, name, net, &why)) {
        nmzp_mw_kbool(w, "editable", 0);
        nmzp_mw_kstr(w, "why_not", api_error_text(&why));
    } else {
        nmzp_mw_kbool(w, "editable", 1);
    }
    api_error_clear(&why);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (id = from; id < total && id - from < limit; id++) unit_item(w, net, (int)id, 1, 0);
    nmzp_mw_end_arr(w);
    if (id < total) {
        char next[24];
        snprintf(next, sizeof next, "%" PRId64, id);
        nmzp_mw_kstr(w, "next", next);
    } else {
        nmzp_mw_knil(w, "next");
    }
    api_size(w, "total", total);
    nmzp_mw_end_map(w);
    r = 0;
out:
    nmz_net_free(net);
    return r;
}

/* the ids of "tokens" (each a str or bin: its bytes, or as the views label it) and "ids" (ints), in that order */
static int vocab_ids(const request *rq, const nmz_net *net, int **ids, int *n, api_error *e) {
    const nmzp_val *t = nmzp_get(rq->args, "tokens"), *iv = nmzp_get(rq->args, "ids");
    size_t k, cap;
    int total = nmz_net_unit_count(net);
    *ids = NULL;
    *n = 0;
    if ((!nmzp_is_nil(t) && t->type != NMZP_ARRAY) || (!nmzp_is_nil(iv) && iv->type != NMZP_ARRAY))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"tokens\" is an array of str or bin and \"ids\" an array of ints");
    cap = (nmzp_is_nil(t) ? 0 : t->n) + (nmzp_is_nil(iv) ? 0 : iv->n);
    if (!cap) return api_fail(e, NMZP_E_BAD_REQUEST, "\"tokens\" or \"ids\": the tokens to remove");
    if (cap > (size_t)INT_MAX || !(*ids = malloc(cap * sizeof **ids))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    for (k = 0; !nmzp_is_nil(t) && k < t->n; k++) {
        const nmzp_val *x = t->items[k];
        char *z;
        int id;
        if (x->type != NMZP_STR && x->type != NMZP_BIN) {
            free(*ids), *ids = NULL;
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"tokens\" is an array of str or bin");
        }
        if (!(z = malloc(x->len + 1))) {
            free(*ids), *ids = NULL;
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        }
        memcpy(z, x->s, x->len);
        z[x->len] = '\0';
        id = strlen(z) == x->len ? nmz_net_unit_find(net, z) : -1;
        if (id < 0) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "the vocabulary has no token '%s'", z);
            free(z);
            free(*ids), *ids = NULL;
            return -1;
        }
        free(z);
        (*ids)[(*n)++] = id;
    }
    for (k = 0; !nmzp_is_nil(iv) && k < iv->n; k++) {
        long long v;
        if (!nmzp_int(iv->items[k], &v)) {
            free(*ids), *ids = NULL;
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\" is an array of ints");
        }
        if (v < 0 || v >= total) {
            free(*ids), *ids = NULL;
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the vocabulary has no token of id %lld (its ids are 0 to %d)", v,
                            total - 1);
        }
        (*ids)[(*n)++] = (int)v;
    }
    return 0;
}

static int vocab_lib_fail(api_error *e, nmz_status s) { /* the library's sentence, as it wrote it */
    int code = s == NMZ_ERR_NOMEM ? NMZP_E_OUT_OF_MEMORY
               : s == NMZ_ERR_STATE ? NMZP_E_CONFLICT
               : s == NMZ_ERR_IO    ? NMZP_E_NOT_FOUND
                                    : NMZP_E_INVALID_ARGUMENT;
    return api_fail(e, code, "%s", nmz_last_error());
}

static int asked_of(const int *ids, int n, int id) {
    int k;
    for (k = 0; k < n; k++)
        if (ids[k] == id) return 1;
    return 0;
}

/* models.vocab_remove: "name", "tokens" and/or "ids", "dry_run" (bool: what would go, nothing changed), "version"
 * (int: refused when the model is no longer that version, so a yes to a dry run's list removes what it listed) */
static int op_vocab_remove(request *rq, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH], proj[NAME_N], storage[8], claim[48] = "";
    const char *name;
    int64_t version = 0;
    long long want = -1;
    int dry = 0, *ids = NULL, n = 0, *going = NULL, n_going = 0, *added = NULL, n_added = 0, r = -1, k, target = 0;
    nmz_net *net = NULL;
    nmz_model_env env;
    nmz_bpe_recipe rc;
    nmz_status s;
    if (api_project(rq, ROLE_TRAINER, proj, e) || name_arg(rq, "name", "model", &name, e) ||
        flag_arg(rq, "dry_run", &dry, e))
        return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "version")) && (!nmzp_get_int(rq->args, "version", &want) || want < 1))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"version\" is an int of at least 1");
    if (store_model_file(proj, name, path, sizeof path, &version, storage, e)) return -1;
    if (want > 0 && want != version)
        return api_fail(e, NMZP_E_CONFLICT, "the model '%s' is at version %" PRId64 " now, not %lld: look at what would be "
                        "removed again", name, version, want);
    if (!dry && change_begin(proj, name, "vocab", claim, e)) return -1;
    if (dry ? work_load_structure(path, &net, e) : work_load(path, &net, e)) goto out;
    if (vocab_editable(proj, name, net, e) || vocab_ids(rq, net, &ids, &n, e)) goto out;
    if (nmz_bpe_get_recipe(nmz_net_tokenizer(net), &rc)) target = rc.size;
    work_data_env(&env);
    if ((s = nmz_net_vocab_remove_check(net, ids, n, &env, &going, &n_going)) != NMZ_OK) {
        vocab_lib_fail(e, s);
        goto out;
    }
    nmzp_mw_map(w);
    nmzp_mw_kbool(w, "dry_run", dry);
    nmzp_mw_key(w, dry ? "remove" : "removed"); /* (their ids before the removal) */
    nmzp_mw_arr(w);
    for (k = 0; k < n_going; k++) unit_item(w, net, going[k], 0, asked_of(ids, n, going[k]));
    nmzp_mw_end_arr(w);
    nmzp_mw_kint(w, "count", n_going);
    nmzp_mw_kint(w, "target", target);
    if (dry) {
        nmzp_mw_kint(w, "size", nmz_net_unit_count(net));
        nmzp_mw_kint(w, "version", version);
        nmzp_mw_end_map(w);
        r = 0;
        goto out;
    }
    if ((s = nmz_net_vocab_remove(net, ids, n, &env, &added, &n_added)) != NMZ_OK) {
        nmzp_mw_end_map(w);
        vocab_lib_fail(e, s);
        goto out;
    }
    nmzp_mw_key(w, "added"); /* (ids of the new tokenizer) */
    nmzp_mw_arr(w);
    for (k = 0; k < n_added; k++) unit_item(w, net, added[k], 0, 0);
    nmzp_mw_end_arr(w);
    nmzp_mw_kint(w, "size", nmz_net_unit_count(net));
    if (store_put_model(proj, name, &rq->u, storage, net, 1, claim, NULL, NULL, e)) {
        nmzp_mw_end_map(w);
        goto out;
    }
    nmzp_mw_key(w, "model");
    if (store_model_json(proj, name, 1, w, e)) {
        nmzp_mw_end_map(w);
        goto out;
    }
    nmzp_mw_end_map(w);
    log_line(LOG_INFO, "model", "project=%s model=%s message=%s removed=%d added=%d user=%s", proj, log_quote(name),
             log_quote("tokens removed"), n_going, n_added, log_quote(rq->u.name));
    r = 0;
out:
    if (claim[0]) store_model_unclaim(proj, name, claim);
    nmz_net_free(net);
    free(ids);
    free(going);
    free(added);
    return r;
}

/* ---------------------------------------------------------- collections (round 6d, capability collections)
 * Texts and their vectors in a project, searched by meaning (PROTOCOL §12.11): colls.c keeps them, the model that
 * made a collection's vectors embeds what is added and what is searched (loaded as for inference: the model cache,
 * the request's device). */

/* a text as a str: valid UTF-8 as it is (a 0x00 too), else each bad sequence as U+FFFD */
static void text_member(nmzp_mw *w, const char *key, const char *s, size_t n) {
    nmzp_mw_key(w, key);
    if (nmzp_utf8_valid(s, n)) {
        nmzp_mw_strn(w, s, n);
    } else {
        nmzp_buf b;
        nmzp_buf_init(&b);
        nmzp_utf8_fix(&b, s, n);
        nmzp_mw_strn(w, b.data ? (const char *)b.data : "", b.len);
        nmzp_buf_free(&b);
    }
}

/* a request's text: a str or a bin (its bytes) */
static int text_arg(const nmzp_val *v, const char **s, size_t *n) {
    if (v && v->type == NMZP_STR) {
        *s = v->s;
        *n = v->len;
        return 0;
    }
    if (v && v->type == NMZP_BIN) {
        *s = (const char *)v->s;
        *n = v->len;
        return 0;
    }
    return -1;
}

typedef int (*model_fn)(nmz_net *net, void *ud, api_error *e);

/* fn on the model `name` of proj, loaded as for inference (the request's device and keep_alive); used: the device */
static int with_model(request *rq, const char *proj, const char *name, model_fn fn, void *ud, char used[8], api_error *e) {
    char path[CFG_PATH], rev[80] = "";
    const char *device = nmzp_get_str(rq->args, "device");
    nmz_net *net = NULL;
    int64_t keep = -1;
    unsigned long long stamp = 0;
    mcache_ref ref;
    int r = -1;
    if (work_keep_alive(rq->args, proj, rq->u.name, &keep, e)) return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "device")) && !device) return api_fail(e, NMZP_E_BAD_REQUEST, "\"device\" is a str");
    if (store_model_file_revision(proj, name, path, sizeof path, &stamp, rev, sizeof rev, e)) {
        if (e->code == NMZP_E_NOT_FOUND) { /* the collection's model, gone since */
            char *m = str_printf("%s", api_error_text(e));
            api_fail(e, NMZP_E_NOT_FOUND, "%s (the model that makes this collection's vectors)", m ? m : "");
            free(m);
        }
        return -1;
    }
    if (work_gpu_driver(rq->args, e) || work_device(device, used, 8, e)) return -1;
    work_device_keep(keep);
    if (!mcache_load(proj, name, path, stamp, used, &net, &ref, e)) {
        r = fn(net, ud, e);
        mcache_done(&ref, net, keep, r == 0 || request_error(e));
    }
    work_device_done();
    return r;
}

/* a model's D and fingerprint, refused in a sentence when it makes no embedding */
static int embed_model(nmz_net *net, const char *name, nmz_coll_model *m, char fp[17], api_error *e) {
    int64_t D = nmz_net_embed_dim(net);
    memset(m, 0, sizeof *m);
    if (D <= 0)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s makes no embedding: it is not a text model with a layer before its "
                        "output", name);
    if (nmz_net_embed_fingerprint(net, fp, 17) != NMZ_OK) return api_lib_fail(e, NMZ_ERR_ARG, "the model");
    m->name = name;
    m->dim = D;
    m->fingerprint = fp;
    return 0;
}

/* the library's refusal to embed a text as the protocol's */
static int embed_fail(nmz_status s, const char *what, api_error *e) {
    if (s == NMZ_ERR_ARG || s == NMZ_ERR_STATE) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s%s", what, nmz_last_error());
    if (s == NMZ_ERR_NOMEM) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s%s", what, nmz_last_error());
    return api_lib_fail(e, s, "embedding");
}

/* models.embed: a text's embedding */
typedef struct embed_job {
    const char *name, *text;
    size_t n;
    nmz_embed_pool pool;
    nmzp_mw *w;
} embed_job;

static int embed_one(nmz_net *net, void *ud, api_error *e) {
    embed_job *ej = ud;
    nmz_coll_model m;
    char fp[17];
    float *v;
    int64_t tokens = 0;
    nmz_status s;
    if (embed_model(net, ej->name, &m, fp, e)) return -1;
    if (!(v = malloc((size_t)m.dim * sizeof *v))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    if ((s = nmz_net_embed_text(net, ej->text, ej->n, ej->pool, v, &tokens)) != NMZ_OK) {
        free(v);
        return embed_fail(s, "", e);
    }
    api_size(ej->w, "dim", m.dim);
    nmzp_mw_kstr(ej->w, "pool", nmz_embed_pool_name(ej->pool));
    api_size(ej->w, "tokens", tokens);
    nmzp_mw_kstr(ej->w, "fingerprint", fp);
    nmzp_mw_key(ej->w, "vector");
    nmzp_mw_f32(ej->w, v, (size_t)m.dim);
    free(v);
    return 0;
}

static int op_embed(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N], used[8];
    const char *pool = nmzp_get_str(rq->args, "pool");
    embed_job ej;
    int64_t version = 0;
    memset(&ej, 0, sizeof ej);
    if (api_project(rq, ROLE_READER, proj, e) || name_arg(rq, "name", "model", &ej.name, e)) return -1;
    if (text_arg(nmzp_get(rq->args, "text"), &ej.text, &ej.n))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"text\" (a str, or a bin of its bytes) is required");
    if (!nmzp_is_nil(nmzp_get(rq->args, "pool")) && (!pool || nmz_embed_pool_parse(pool, &ej.pool) != NMZ_OK))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"pool\" is mean or last");
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "model", ej.name);
    store_model_version(proj, ej.name, &version);
    nmzp_mw_kint(w, "version", version);
    ej.w = w;
    if (with_model(rq, proj, ej.name, embed_one, &ej, used, e)) return -1;
    nmzp_mw_kstr(w, "device", used);
    nmzp_mw_end_map(w);
    return 0;
}

/* a collection named by "name", and its metadata (its model) */
static int coll_arg(request *rq, int role, char proj[NAME_N], const char **name, colls_meta *m, api_error *e) {
    memset(m, 0, sizeof *m);
    *name = nmzp_get_str(rq->args, "name");
    if (api_project(rq, role, proj, e)) return -1;
    if (!*name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (the collection's, a str) is required");
    if (colls_name_check(*name, e)) return -1;
    if (colls_meta_read(proj, *name, m))
        return api_fail(e, NMZP_E_NOT_FOUND, "no collection named '%s' in project %s", *name, proj);
    return 0;
}

/* collections.create: an empty collection of a model's vectors */
typedef struct create_job {
    const char *proj, *name, *model;
    const user *u;
} create_job;

static int create_one(nmz_net *net, void *ud, api_error *e) {
    create_job *cj = ud;
    nmz_coll_model m;
    char fp[17];
    int64_t version = 0;
    if (embed_model(net, cj->model, &m, fp, e)) return -1;
    store_model_version(cj->proj, cj->model, &version);
    return colls_create(cj->proj, cj->name, cj->u, cj->model, version, fp, m.dim, e);
}

static int op_coll_create(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N], used[8];
    create_job cj;
    colls_meta m;
    memset(&cj, 0, sizeof cj);
    if (api_project(rq, ROLE_TRAINER, proj, e)) return -1;
    cj.name = nmzp_get_str(rq->args, "name");
    if (!cj.name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (the collection's, a str) is required");
    if (colls_name_check(cj.name, e) || name_arg(rq, "model", "model", &cj.model, e)) return -1;
    if (!colls_meta_read(proj, cj.name, &m)) {
        colls_meta_free(&m);
        return api_fail(e, NMZP_E_CONFLICT, "project %s has a collection named '%s'", proj, cj.name);
    }
    cj.proj = proj;
    cj.u = &rq->u;
    if (with_model(rq, proj, cj.model, create_one, &cj, used, e)) return -1;
    nmzp_mw_map(w);
    nmzp_mw_key(w, "collection");
    if (colls_json(proj, cj.name, w, e)) return -1;
    nmzp_mw_end_map(w);
    return 0;
}

static int op_coll_list(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    int64_t limit;
    const char *cursor, *model = nmzp_get_str(rq->args, "model");
    if (api_project(rq, ROLE_READER, proj, e) || page_args(rq, 1000, &limit, &cursor, e)) return -1;
    if (!nmzp_is_nil(nmzp_get(rq->args, "model")) && !model) return api_fail(e, NMZP_E_BAD_REQUEST, "\"model\" is a str");
    colls_list_json(proj, model, cursor, limit, w);
    return 0;
}

static int op_coll_describe(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    const char *name;
    colls_meta m;
    nmz_coll_info in;
    coll_ref *ref;
    nmz_coll *c;
    if (coll_arg(rq, ROLE_READER, proj, &name, &m, e)) return -1;
    colls_meta_free(&m);
    /* opened: its numbers as they are (an interrupted write dropped, an index built), then as a listing says them */
    if (!(c = colls_take(proj, name, 0, &ref, e))) return -1;
    nmz_coll_info_get(c, &in);
    colls_give(ref, 0);
    if (colls_meta_read(proj, name, &m)) return api_fail(e, NMZP_E_NOT_FOUND, "no collection named '%s' in project %s", name, proj);
    m.items = in.items;
    m.removed = in.removed;
    m.next_id = in.next_id;
    m.sources = in.sources;
    m.indexed = in.indexed;
    m.version_oldest = in.version_oldest;
    m.version_newest = in.version_newest;
    colls_object(proj, name, &m, w);
    colls_meta_free(&m);
    return 0;
}

/* collections.sources: a page of the files it holds items of */
typedef struct src_list {
    char **name;
    int64_t *items;
    size_t n, cap;
    int oom;
} src_list;

static int src_add(void *ud, const char *source, int64_t items) {
    src_list *l = ud;
    if (l->n == l->cap) {
        size_t nc = l->cap ? l->cap * 2 : 64;
        char **nn = realloc(l->name, nc * sizeof *nn);
        int64_t *ni;
        if (!nn) return l->oom = 1;
        l->name = nn;
        if (!(ni = realloc(l->items, nc * sizeof *ni))) return l->oom = 1;
        l->items = ni;
        l->cap = nc;
    }
    if (!(l->name[l->n] = str_printf("%s", source))) return l->oom = 1;
    l->items[l->n++] = items;
    return 0;
}

static int op_coll_sources(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    const char *name, *cursor;
    colls_meta m;
    coll_ref *ref;
    nmz_coll *c;
    src_list l;
    size_t i, *ord = NULL;
    int64_t limit, shown = 0;
    int r = 0;
    if (coll_arg(rq, ROLE_READER, proj, &name, &m, e) || page_args(rq, 1000, &limit, &cursor, e)) return colls_meta_free(&m), -1;
    colls_meta_free(&m);
    memset(&l, 0, sizeof l);
    if (!(c = colls_take(proj, name, 0, &ref, e))) return -1;
    nmz_coll_sources(c, src_add, &l);
    colls_give(ref, 0);
    if (l.oom || !(ord = malloc((l.n ? l.n : 1) * sizeof *ord))) r = api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    if (!r) {
        for (i = 0; i < l.n; i++) ord[i] = i; /* (the library gives them by name) */
        nmzp_mw_map(w);
        nmzp_mw_key(w, "items");
        nmzp_mw_arr(w);
        for (i = 0; i < l.n; i++) {
            if (cursor && strcmp(l.name[ord[i]], cursor) <= 0) continue;
            if (shown == limit) break;
            nmzp_mw_map(w);
            nmzp_mw_kstr(w, "source", l.name[ord[i]]);
            api_size(w, "items", l.items[ord[i]]);
            nmzp_mw_end_map(w);
            shown++;
        }
        nmzp_mw_end_arr(w);
        nmzp_mw_kstr(w, "next", i < l.n && shown == limit ? l.name[ord[i - 1]] : NULL);
        nmzp_mw_kint(w, "total", (long long)l.n);
        nmzp_mw_end_map(w);
    }
    for (i = 0; i < l.n; i++) free(l.name[i]);
    free(l.name);
    free(l.items);
    free(ord);
    return r;
}

static void item_object(nmzp_mw *w, const nmz_coll_item *it, const float *score) {
    nmzp_mw_map(w);
    api_size(w, "id", it->id);
    if (score) nmzp_mw_kfloat(w, "score", *score);
    text_member(w, "text", it->text, it->len);
    nmzp_mw_kstr(w, "source", it->source);
    nmzp_mw_kint(w, "start", it->start);
    nmzp_mw_kint(w, "end", it->end);
    nmzp_mw_kint(w, "line", it->line);
    nmzp_mw_kint(w, "version", it->version);
    nmzp_mw_end_map(w);
}

/* collections.items: a page of items by id (after "after"), of one "source"; or the items of "ids" */
static int op_coll_items(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    const char *name, *cursor, *source = nmzp_get_str(rq->args, "source");
    const nmzp_val *ids = nmzp_get(rq->args, "ids");
    colls_meta m;
    coll_ref *ref;
    nmz_coll *c;
    int64_t limit, shown = 0, id = -1, total = 0;
    long long after = -1;
    nmz_coll_info in;
    size_t k;
    if (coll_arg(rq, ROLE_READER, proj, &name, &m, e) || page_args(rq, 100, &limit, &cursor, e)) return colls_meta_free(&m), -1;
    colls_meta_free(&m);
    if (!nmzp_is_nil(nmzp_get(rq->args, "source")) && !source) return api_fail(e, NMZP_E_BAD_REQUEST, "\"source\" is a str");
    if (!nmzp_is_nil(nmzp_get(rq->args, "after")) && !nmzp_get_int(rq->args, "after", &after))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"after\" is an item's id (an int)");
    if (cursor) after = atoll(cursor); /* (the page's "next": the last id shown) */
    if (!nmzp_is_nil(ids) && ids->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\" is a list of ids");
    if (!nmzp_is_nil(ids))
        for (k = 0; k < ids->n; k++)
            if (ids->items[k]->type != NMZP_INT) return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\": item %zu is not an id", k + 1);
    if (!(c = colls_take(proj, name, 0, &ref, e))) return -1;
    nmz_coll_info_get(c, &in);
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    if (!nmzp_is_nil(ids)) { /* these ids: each one there, the rest missing */
        for (k = 0; k < ids->n; k++) {
            nmz_coll_item it;
            if (nmz_coll_get(c, ids->items[k]->i, &it, NULL) == NMZ_OK) {
                item_object(w, &it, NULL);
                free(it.text);
            }
        }
        nmzp_mw_end_arr(w);
        nmzp_mw_key(w, "missing");
        nmzp_mw_arr(w);
        for (k = 0; k < ids->n; k++) {
            int64_t x;
            if (nmz_coll_next(c, ids->items[k]->i - 1, &x) != NMZ_OK || x != ids->items[k]->i)
                api_size_item(w, "missing", ids->items[k]->i);
        }
        nmzp_mw_end_arr(w);
        nmzp_mw_knil(w, "next");
        nmzp_mw_kint(w, "total", (long long)ids->n);
    } else {
        int more = 0;
        char nx[32];
        for (id = after; nmz_coll_next(c, id, &id) == NMZ_OK;) {
            nmz_coll_item it;
            if (nmz_coll_get(c, id, &it, NULL) != NMZ_OK) continue;
            if (source && strcmp(it.source, source)) {
                free(it.text);
                continue;
            }
            if (shown == limit) {
                free(it.text);
                more = 1;
                break;
            }
            item_object(w, &it, NULL);
            free(it.text);
            shown++;
            after = id;
        }
        nmzp_mw_end_arr(w);
        snprintf(nx, sizeof nx, "%lld", after);
        nmzp_mw_kstr(w, "next", more ? nx : NULL);
        total = in.items;
        nmzp_mw_kint(w, "total", (long long)total);
    }
    nmzp_mw_end_map(w);
    colls_give(ref, 0);
    return 0;
}

/* collections.add: texts embedded now and added, one record */
typedef struct add_job {
    const char *proj, *name;
    const nmzp_val *texts, *sources;
    const colls_meta *meta;
    nmzp_mw *w;
} add_job;

static int add_texts(nmz_net *net, void *ud, api_error *e) {
    add_job *aj = ud;
    nmz_coll_model m;
    char fp[17];
    size_t n = aj->texts->n, k;
    float *vecs;
    nmz_coll_new *items;
    int64_t first = -1, version = 0, tokens = 0;
    coll_ref *ref;
    nmz_coll *c;
    nmz_status s;
    int r = -1;
    if (embed_model(net, aj->meta->model, &m, fp, e)) return -1;
    store_model_version(aj->proj, aj->meta->model, &version);
    m.version = version;
    if (!(c = colls_take(aj->proj, aj->name, 0, &ref, e))) return -1; /* refused before anything is embedded */
    s = nmz_coll_check_model(c, &m);
    colls_give(ref, 0);
    if (s != NMZ_OK) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "collection '%s': %s", aj->name, nmz_last_error());
    if ((uint64_t)n > SIZE_MAX / sizeof *items / (size_t)m.dim) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    vecs = malloc(n * (size_t)m.dim * sizeof *vecs);
    items = calloc(n, sizeof *items);
    if (!vecs || !items) {
        free(vecs);
        free(items);
        return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %zu vectors of %" PRId64 " values", n, m.dim);
    }
    for (k = 0; k < n; k++) {
        const char *t = "";
        size_t tl = 0;
        int64_t tok = 0;
        char what[64];
        text_arg(aj->texts->items[k], &t, &tl);
        snprintf(what, sizeof what, "text %zu: ", k + 1);
        if ((s = nmz_net_embed_text(net, t, tl, NMZ_EMBED_MEAN, vecs + k * (size_t)m.dim, &tok)) != NMZ_OK) {
            embed_fail(s, what, e);
            goto out;
        }
        tokens += tok;
        items[k].text = t;
        items[k].len = tl;
        items[k].source = aj->sources ? nmzp_str(aj->sources->items[k]) : "";
        items[k].vec = vecs + k * (size_t)m.dim;
    }
    if (store_room(aj->proj, aj->meta->owner, colls_add_bytes(items, (int64_t)n, m.dim), "these texts", e)) goto out;
    if (!(c = colls_take(aj->proj, aj->name, 1, &ref, e))) goto out;
    s = nmz_coll_add(c, &m, items, (int64_t)n, &first);
    colls_give(ref, s == NMZ_OK);
    if (s != NMZ_OK) {
        if (s == NMZ_ERR_STATE) api_fail(e, NMZP_E_INVALID_ARGUMENT, "collection '%s': %s", aj->name, nmz_last_error());
        else api_lib_fail(e, s, "adding to the collection");
        goto out;
    }
    nmzp_mw_key(aj->w, "ids");
    nmzp_mw_arr(aj->w);
    for (k = 0; k < n; k++) api_size_item(aj->w, "ids", first + (int64_t)k);
    nmzp_mw_end_arr(aj->w);
    nmzp_mw_kint(aj->w, "model_version", version);
    api_size(aj->w, "tokens", tokens);
    r = 0;
out:
    free(vecs);
    free(items);
    return r;
}

static int op_coll_add(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N], used[8];
    const char *name;
    colls_meta m;
    add_job aj;
    size_t k;
    int r = -1;
    if (coll_arg(rq, ROLE_TRAINER, proj, &name, &m, e)) return colls_meta_free(&m), -1;
    memset(&aj, 0, sizeof aj);
    aj.texts = nmzp_get(rq->args, "texts");
    aj.sources = nmzp_get(rq->args, "sources");
    if (nmzp_is_nil(aj.sources)) aj.sources = NULL;
    if (!aj.texts || aj.texts->type != NMZP_ARRAY || !aj.texts->n) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"texts\" is a list of one or more texts (str)");
        goto out;
    }
    for (k = 0; k < aj.texts->n; k++) {
        const char *t;
        size_t tl;
        if (text_arg(aj.texts->items[k], &t, &tl)) {
            api_fail(e, NMZP_E_BAD_REQUEST, "\"texts\": item %zu is not a text (a str)", k + 1);
            goto out;
        }
    }
    if (aj.sources && (aj.sources->type != NMZP_ARRAY || aj.sources->n != aj.texts->n)) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"sources\" is a list of str, one per text");
        goto out;
    }
    for (k = 0; aj.sources && k < aj.sources->n; k++)
        if (!nmzp_str(aj.sources->items[k])) {
            api_fail(e, NMZP_E_BAD_REQUEST, "\"sources\": item %zu is not a str", k + 1);
            goto out;
        }
    aj.proj = proj;
    aj.name = name;
    aj.meta = &m;
    aj.w = w;
    nmzp_mw_map(w);
    if (with_model(rq, proj, m.model, add_texts, &aj, used, e)) goto out;
    nmzp_mw_kstr(w, "device", used);
    nmzp_mw_key(w, "collection");
    if (colls_json(proj, name, w, e)) goto out;
    nmzp_mw_end_map(w);
    log_line(LOG_INFO, "collection", "project=%s collection=%s message=added items=%zu user=%s", proj, log_quote(name),
             aj.texts->n, log_quote(rq->u.name));
    r = 0;
out:
    colls_meta_free(&m);
    return r;
}

/* collections.upload: the stream is a file; a collect job cuts it into chunks and adds them */
static int op_coll_upload(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N], path[CFG_PATH];
    const char *name, *file = nmzp_get_str(rq->args, "file");
    colls_meta m;
    long long ck = g_srv.cfg.coll_chunk_tokens, ov = g_srv.cfg.coll_chunk_overlap;
    nmz_net *st = NULL;
    int r = -1;
    if (coll_arg(rq, ROLE_TRAINER, proj, &name, &m, e)) return colls_meta_free(&m), -1;
    if (!file) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"file\" (the file's name as the user gave it: each item's source) is required");
        goto out;
    }
    if ((!nmzp_is_nil(nmzp_get(rq->args, "chunk")) && !nmzp_get_int(rq->args, "chunk", &ck)) ||
        (!nmzp_is_nil(nmzp_get(rq->args, "overlap")) && !nmzp_get_int(rq->args, "overlap", &ov))) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"chunk\" and \"overlap\" are ints (tokens)");
        goto out;
    }
    if (ck < 1 || ov < 0 || ov >= ck) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "a chunk is 1 or more tokens and its overlap less than that (chunk %lld, "
                 "overlap %lld)", ck, ov);
        goto out;
    }
    /* the model, checked now (the job checks again): it exists and makes this collection's vectors */
    if (store_model_file(proj, m.model, path, sizeof path, NULL, NULL, e) || work_load_structure(path, &st, e)) goto out;
    {
        char fp[17];
        int64_t D = nmz_net_embed_dim(st);
        if (D <= 0 || nmz_net_embed_fingerprint(st, fp, sizeof fp) != NMZ_OK) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s makes no embedding: it is not a text model with a layer before its "
                     "output", m.model);
            goto out;
        }
        if (D != m.dim || (m.fingerprint && m.fingerprint[0] && strcmp(fp, m.fingerprint))) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "collection '%s': its vectors were made by %s with %" PRId64 " values; %s "
                     "now makes %s%" PRId64 " values: make a new collection for the model as it is", name, m.model, m.dim,
                     m.model, D == m.dim ? "other vectors of " : "", D);
            goto out;
        }
    }
    nmzp_mw_map(w);
    nmzp_mw_key(w, "job");
    if (jobs_submit_collect(proj, rq->args, &rq->u, m.model, rq->file, w, e)) goto out;
    nmzp_mw_kstr(w, "file", file);
    nmzp_mw_kint(w, "size", plat_file_size(rq->file) >= 0 ? plat_file_size(rq->file) : 0);
    nmzp_mw_end_map(w);
    r = 0;
out:
    nmz_net_free(st);
    colls_meta_free(&m);
    return r;
}

static int op_coll_upload_offset(request *rq, nmzp_mw *w, api_error *e) {
    const char *name = nmzp_get_str(rq->args, "name"), *sha = nmzp_get_str(rq->args, "sha256");
    long long size = -1;
    char proj[NAME_N], p[CFG_PATH];
    if (api_project(rq, ROLE_TRAINER, proj, e)) return -1;
    if (!name) return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\" (the collection's, a str) is required");
    if (colls_name_check(name, e)) return -1;
    if (!nmzp_get_int(rq->args, "size", &size) || size < 0 || !sha || partial_path(proj, rq->u.name, name, sha, size, 0, p, sizeof p))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"name\", \"size\" (int) and \"sha256\" (the file's, 64 lowercase hex digits) are required");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "offset", partial_held(proj, rq->u.name, name, sha, size, 0));
    nmzp_mw_kint(w, "size", size);
    nmzp_mw_end_map(w);
    return 0;
}

/* collections.remove: items by id, or every item of a source */
static int op_coll_remove(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    const char *name, *source = nmzp_get_str(rq->args, "source");
    const nmzp_val *ids = nmzp_get(rq->args, "ids");
    colls_meta m;
    coll_ref *ref;
    nmz_coll *c;
    int64_t removed = 0, *list = NULL;
    size_t k, n = 0;
    nmz_status s;
    unsigned char *there = NULL;
    if (coll_arg(rq, ROLE_TRAINER, proj, &name, &m, e)) return colls_meta_free(&m), -1;
    colls_meta_free(&m);
    if (nmzp_is_nil(ids)) ids = NULL;
    if (!nmzp_is_nil(nmzp_get(rq->args, "source")) && !source) return api_fail(e, NMZP_E_BAD_REQUEST, "\"source\" is a str");
    if ((ids != NULL) == (source != NULL)) return api_fail(e, NMZP_E_BAD_REQUEST, "send \"ids\" (a list of ids) or \"source\" (a file's name)");
    if (ids) {
        if (ids->type != NMZP_ARRAY || !ids->n) return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\" is a list of one or more ids");
        n = ids->n;
        if (!(list = malloc(n * sizeof *list)) || !(there = calloc(n, 1))) {
            free(list);
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        }
        for (k = 0; k < n; k++) {
            if (ids->items[k]->type != NMZP_INT) {
                free(list);
                free(there);
                return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\": item %zu is not an id", k + 1);
            }
            list[k] = ids->items[k]->i;
        }
    }
    if (!(c = colls_take(proj, name, 1, &ref, e))) {
        free(list);
        free(there);
        return -1;
    }
    for (k = 0; k < n; k++) {
        int64_t x;
        there[k] = nmz_coll_next(c, list[k] - 1, &x) == NMZ_OK && x == list[k];
    }
    s = ids ? nmz_coll_remove(c, list, (int64_t)n, &removed) : nmz_coll_remove_source(c, source, &removed);
    colls_give(ref, s == NMZ_OK && removed > 0);
    if (s != NMZ_OK) {
        free(list);
        free(there);
        return api_lib_fail(e, s, "removing from the collection");
    }
    if (!removed) {
        free(list);
        free(there);
        return ids ? api_fail(e, NMZP_E_NOT_FOUND, "collection '%s' has no item of %s id%s", name, n == 1 ? "that" : "these",
                              n == 1 ? "" : "s")
                   : api_fail(e, NMZP_E_NOT_FOUND, "collection '%s' has no item of the source '%s'", name, source);
    }
    nmzp_mw_map(w);
    api_size(w, "removed", removed);
    nmzp_mw_key(w, "missing");
    nmzp_mw_arr(w);
    for (k = 0; k < n; k++)
        if (!there[k]) api_size_item(w, "missing", list[k]);
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    log_line(LOG_INFO, "collection", "project=%s collection=%s message=removed items=%" PRId64 " user=%s", proj,
             log_quote(name), removed, log_quote(rq->u.name));
    free(list);
    free(there);
    return 0;
}

/* collections.search: the k nearest items to a text's vector */
typedef struct search_job {
    const char *proj, *name, *text;
    size_t n;
    const colls_meta *meta;
    int64_t k;
    int exact;
    nmzp_mw *w;
} search_job;

static int search_one(nmz_net *net, void *ud, api_error *e) {
    search_job *sj = ud;
    nmz_coll_model m;
    char fp[17];
    float *v;
    int64_t tokens = 0, nh = 0, i, version = 0;
    nmz_coll_hit *hits;
    const char *method = "exact";
    coll_ref *ref;
    nmz_coll *c;
    nmz_status s;
    double t0;
    if (embed_model(net, sj->meta->model, &m, fp, e)) return -1;
    store_model_version(sj->proj, sj->meta->model, &version);
    m.version = version;
    if ((uint64_t)sj->k > SIZE_MAX / sizeof *hits) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " hits", sj->k);
    if (!(v = malloc((size_t)m.dim * sizeof *v))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    if ((s = nmz_net_embed_text(net, sj->text, sj->n, NMZ_EMBED_MEAN, v, &tokens)) != NMZ_OK) {
        free(v);
        return embed_fail(s, "", e);
    }
    if (!(c = colls_take(sj->proj, sj->name, 0, &ref, e))) {
        free(v);
        return -1;
    }
    if ((s = nmz_coll_check_model(c, &m)) != NMZ_OK) {
        colls_give(ref, 0);
        free(v);
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "collection '%s': %s", sj->name, nmz_last_error());
    }
    {
        nmz_coll_info in;
        int64_t most = nmz_coll_info_get(c, &in) == NMZ_OK ? in.items : sj->k;
        int64_t want = sj->k < most ? sj->k : most;
        if (!(hits = malloc((size_t)(want > 0 ? want : 1) * sizeof *hits))) {
            colls_give(ref, 0);
            free(v);
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " hits", want);
        }
        t0 = nmzp_clock();
        s = want > 0 ? nmz_coll_search(c, v, want, sj->exact, hits, &nh, &method) : NMZ_OK;
    }
    free(v);
    if (s != NMZ_OK) {
        colls_give(ref, 0);
        free(hits);
        if (s == NMZ_ERR_NOMEM) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "collection '%s': %s", sj->name, nmz_last_error());
        return api_lib_fail(e, s, "searching the collection");
    }
    nmzp_mw_kstr(sj->w, "method", method);
    nmzp_mw_kint(sj->w, "model_version", version);
    api_size(sj->w, "k", sj->k);
    api_size(sj->w, "tokens", tokens);
    nmzp_mw_kfloat(sj->w, "search_ms", (nmzp_clock() - t0) * 1000.0);
    nmzp_mw_key(sj->w, "hits");
    nmzp_mw_arr(sj->w);
    for (i = 0; i < nh; i++) {
        nmz_coll_item it;
        if (nmz_coll_get(c, hits[i].id, &it, NULL) != NMZ_OK) continue;
        item_object(sj->w, &it, &hits[i].score);
        free(it.text);
    }
    nmzp_mw_end_arr(sj->w);
    colls_give(ref, 0);
    free(hits);
    return 0;
}

static int op_coll_search(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N], used[8];
    const char *name;
    colls_meta m;
    search_job sj;
    long long k = g_srv.cfg.coll_search_k;
    int r = -1;
    memset(&sj, 0, sizeof sj);
    if (coll_arg(rq, ROLE_READER, proj, &name, &m, e)) return colls_meta_free(&m), -1;
    if (text_arg(nmzp_get(rq->args, "text"), &sj.text, &sj.n)) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"text\" (a str, or a bin of its bytes) is required");
        goto out;
    }
    if (!nmzp_is_nil(nmzp_get(rq->args, "k")) && (!nmzp_get_int(rq->args, "k", &k) || k < 1)) {
        api_fail(e, NMZP_E_BAD_REQUEST, "\"k\" is an int, 1 or more (the nearest items to give)");
        goto out;
    }
    if (flag_arg(rq, "exact", &sj.exact, e)) goto out;
    sj.proj = proj;
    sj.name = name;
    sj.meta = &m;
    sj.k = k;
    sj.w = w;
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "collection", name);
    nmzp_mw_kstr(w, "model", m.model);
    if (with_model(rq, proj, m.model, search_one, &sj, used, e)) goto out;
    nmzp_mw_kstr(w, "device", used);
    nmzp_mw_end_map(w);
    r = 0;
out:
    colls_meta_free(&m);
    return r;
}

/* collections.delete: one ("name") or several ("names", NAME* patterns); "dry_run" lists only */
static int op_coll_delete(request *rq, nmzp_mw *w, api_error *e) {
    char proj[NAME_N];
    const char *name = nmzp_get_str(rq->args, "name");
    const nmzp_val *names = nmzp_get(rq->args, "names");
    const char **pats = NULL;
    int dry = 0, n = 0, r;
    size_t k;
    if (api_project(rq, ROLE_TRAINER, proj, e) || flag_arg(rq, "dry_run", &dry, e)) return -1;
    if (nmzp_is_nil(names)) names = NULL;
    if ((name != NULL) == (names != NULL)) return api_fail(e, NMZP_E_BAD_REQUEST, "send \"name\" (a collection) or \"names\" (a list of names or NAME* patterns)");
    if (names && (names->type != NMZP_ARRAY || !names->n)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"names\" is a list of one or more names");
    if (!(pats = calloc(names ? names->n : 1, sizeof *pats))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    if (name) pats[n++] = name;
    for (k = 0; names && k < names->n; k++) {
        if (!nmzp_str(names->items[k])) {
            free(pats);
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"names\": item %zu is not a str", k + 1);
        }
        pats[n++] = nmzp_str(names->items[k]);
    }
    r = colls_delete(proj, &rq->u, pats, n, dry, w, e);
    free(pats);
    return r;
}

static const struct op {
    const char *name;
    unsigned perm;
    unsigned flags; /* OP_UPLOAD, OP_REFERENCE, OP_CHANGES */
    op_fn fn;
    stream_fn stream;
} k_ops[] = {{"health", PERM_READ, 0, op_health, NULL},
             {"server.info", PERM_READ, 0, op_info, NULL},
             {"server.capabilities", PERM_READ, 0, op_capabilities, NULL},
             {"server.release", PERM_ADMIN, OP_CHANGES, op_release, NULL},
             {"models.create", PERM_TRAIN, OP_CHANGES, op_create, NULL},
             {"models.list", PERM_READ, 0, op_list_models, NULL},
             {"models.describe", PERM_READ, 0, op_describe, NULL},
             {"models.delete", PERM_TRAIN, OP_CHANGES, op_delete_model, NULL},
             {"models.rename", PERM_TRAIN, OP_CHANGES, op_rename_model, NULL},
             {"models.copy", PERM_TRAIN, OP_CHANGES, op_copy_model, NULL},
             {"models.upload", PERM_TRAIN, OP_UPLOAD | OP_CHANGES, op_upload_model, NULL},
             {"models.download", PERM_READ, 0, NULL, op_download},
             {"models.parameters", PERM_READ, 0, NULL, op_parameters},
             {"models.predict", PERM_READ, 0, op_predict, NULL},
             {"models.test", PERM_READ, 0, op_test, NULL},
             {"models.generate", PERM_READ, 0, op_generate, NULL},
             {"models.generate_stream", PERM_READ, 0, NULL, op_generate_stream},
             {"chat.open", PERM_READ, 0, op_chat_open, NULL},
             {"chat.turn", PERM_READ, 0, NULL, op_chat_turn},
             {"chat.close", PERM_READ, 0, op_chat_close, NULL},
             {"models.trace", PERM_READ, OP_REFERENCE, NULL, op_trace},
             {"models.step", PERM_TRAIN, OP_REFERENCE | OP_CHANGES, NULL, op_step},
             {"models.gradcheck", PERM_READ, OP_REFERENCE, op_gradcheck, NULL},
             {"models.gates", PERM_READ, 0, op_gates, NULL},
             {"models.survival", PERM_READ, OP_REFERENCE, op_survival, NULL},
             {"models.attention", PERM_READ, 0, op_attention, NULL},
             {"models.reinit", PERM_TRAIN, OP_CHANGES, op_reinit, NULL},
             {"models.grow", PERM_TRAIN, OP_CHANGES, op_grow_model, NULL},
             {"models.set", PERM_TRAIN, OP_CHANGES, op_set, NULL},
             {"models.tokenize", PERM_READ, 0, op_tokenize, NULL},
             {"models.stages", PERM_READ, 0, op_stages, NULL},
             {"models.stage_weights", PERM_READ, 0, op_stage_weights, NULL},
             {"models.stage_values", PERM_READ, 0, op_stage_values, NULL},
             {"models.vocab", PERM_READ, 0, op_vocab, NULL},
             {"models.vocab_remove", PERM_TRAIN, OP_CHANGES, op_vocab_remove, NULL},
             {"datasets.upload", PERM_TRAIN, OP_UPLOAD | OP_CHANGES, op_upload_dataset, NULL},
             {"datasets.upload_offset", PERM_TRAIN, 0, op_upload_offset, NULL},
             {"models.import_offset", PERM_TRAIN, 0, op_import_offset, NULL},
             {"models.import_upload", PERM_TRAIN, OP_UPLOAD | OP_CHANGES, op_import_upload, NULL},
             {"models.import", PERM_TRAIN, OP_CHANGES, op_import, NULL},
             {"datasets.derive", PERM_TRAIN, OP_UPLOAD | OP_CHANGES, op_derive_dataset, NULL},
             {"datasets.register", PERM_TRAIN, OP_CHANGES, op_register_dataset, NULL},
             {"datasets.list", PERM_READ, 0, op_list_datasets, NULL},
             {"images.missing", PERM_TRAIN, 0, op_images_missing, NULL},
             {"images.upload", PERM_TRAIN, OP_UPLOAD, op_images_upload, NULL},
             {"storage.usage", PERM_READ, 0, op_storage_usage, NULL},
             {"datasets.describe", PERM_READ, 0, op_describe_dataset, NULL},
             {"datasets.delete", PERM_TRAIN, OP_CHANGES, op_delete_dataset, NULL},
             {"datasets.truncate", PERM_TRAIN, OP_CHANGES, op_truncate_datasets, NULL},
             {"jobs.train", PERM_TRAIN, OP_CHANGES, op_train, NULL},
             {"jobs.list", PERM_READ, 0, op_list_jobs, NULL},
             {"jobs.status", PERM_READ, 0, op_status, NULL},
             {"jobs.cancel", PERM_TRAIN, OP_CHANGES, op_cancel, NULL},
             {"jobs.delete", PERM_TRAIN, OP_CHANGES, op_delete_job, NULL},
             {"jobs.prune", PERM_TRAIN, OP_CHANGES, op_prune_jobs, NULL},
             {"jobs.subscribe", PERM_READ, 0, NULL, op_subscribe},
             {"jobs.model", PERM_READ, 0, NULL, op_job_model},
             {"jobs.retry", PERM_TRAIN, OP_CHANGES, op_retry, NULL},
             {"jobs.pause", PERM_TRAIN, OP_CHANGES, op_pause, NULL},
             {"jobs.resume", PERM_TRAIN, OP_CHANGES, op_resume, NULL},
             {"jobs.move", PERM_TRAIN, OP_CHANGES, op_move, NULL},
             {"jobs.predict", PERM_READ, OP_CHANGES, op_predict_job, NULL},
             {"jobs.importance", PERM_READ, OP_CHANGES, op_importance_job, NULL},
             {"jobs.output", PERM_READ, 0, NULL, op_job_output},
             {"batches.create", PERM_TRAIN, OP_CHANGES, op_batch_create, NULL},
             {"batches.list", PERM_READ, 0, op_batches_list, NULL},
             {"batches.status", PERM_READ, 0, op_batch_status, NULL},
             {"batches.cancel", PERM_TRAIN, OP_CHANGES, op_batch_cancel, NULL},
             {"batches.delete", PERM_TRAIN, OP_CHANGES, op_batch_delete, NULL},
             {"batches.pause", PERM_TRAIN, OP_CHANGES, op_batch_pause, NULL},
             {"batches.resume", PERM_TRAIN, OP_CHANGES, op_batch_resume, NULL},
             {"users.list", PERM_READ, 0, op_users_list, NULL},
             {"users.describe", PERM_READ, 0, op_users_describe, NULL},
             {"users.create", PERM_READ, OP_CHANGES, op_users_create, NULL},
             {"users.passwd", PERM_READ, OP_CHANGES, op_users_passwd, NULL},
             {"users.delete", PERM_READ, OP_CHANGES, op_users_delete, NULL},
             {"tokens.create", PERM_READ, OP_CHANGES, op_tokens_create, NULL},
             {"tokens.list", PERM_READ, 0, op_tokens_list, NULL},
             {"tokens.delete", PERM_READ, OP_CHANGES, op_tokens_delete, NULL},
             {"projects.list", PERM_READ, 0, op_projects_list, NULL},
             {"projects.describe", PERM_READ, 0, op_projects_describe, NULL},
             {"projects.create", PERM_TRAIN, OP_CHANGES, op_projects_create, NULL},
             {"projects.delete", PERM_TRAIN, OP_CHANGES, op_projects_delete, NULL},
             {"projects.set", PERM_TRAIN, OP_CHANGES, op_projects_set, NULL},
             {"projects.grant", PERM_TRAIN, OP_CHANGES, op_projects_grant, NULL},
             {"projects.revoke", PERM_TRAIN, OP_CHANGES, op_projects_revoke, NULL},
             {"settings.show", PERM_READ, 0, op_settings_show, NULL},
             {"settings.set", PERM_TRAIN, OP_CHANGES, op_settings_set, NULL},
             /* (round 6d) */
             {"models.embed", PERM_READ, 0, op_embed, NULL},
             {"collections.create", PERM_TRAIN, OP_CHANGES, op_coll_create, NULL},
             {"collections.list", PERM_READ, 0, op_coll_list, NULL},
             {"collections.describe", PERM_READ, 0, op_coll_describe, NULL},
             {"collections.sources", PERM_READ, 0, op_coll_sources, NULL},
             {"collections.items", PERM_READ, 0, op_coll_items, NULL},
             {"collections.add", PERM_TRAIN, OP_CHANGES, op_coll_add, NULL},
             {"collections.upload", PERM_TRAIN, OP_UPLOAD | OP_CHANGES, op_coll_upload, NULL},
             {"collections.upload_offset", PERM_TRAIN, 0, op_coll_upload_offset, NULL},
             {"collections.remove", PERM_TRAIN, OP_CHANGES, op_coll_remove, NULL},
             {"collections.search", PERM_READ, 0, op_coll_search, NULL},
             {"collections.delete", PERM_TRAIN, OP_CHANGES, op_coll_delete, NULL},
             {NULL, 0, 0, NULL, NULL}};

static const struct op *find_op(const char *name) {
    int i;
    for (i = 0; k_ops[i].name; i++)
        if (!strcmp(k_ops[i].name, name)) return &k_ops[i];
    return NULL;
}

int api_takes_stream(const char *op) {
    const struct op *o = find_op(op);
    return o ? (o->flags & OP_UPLOAD) != 0 : -1;
}

unsigned api_permission(const char *op) {
    const struct op *o = find_op(op);
    return o ? o->perm : PERM_ADMIN;
}

static int send_cb(void *cn, int type, int flags, uint32_t id, const void *p, size_t n) {
    return conn_send(cn, type, flags, id, p, n);
}

/* (round 5e: payload-limits; round 6a: split-messages) a structured frame within what the client reads in one payload
 * (its HELLO's max_values and max_depth, else 262144 and 32) and one frame; past them, split for a client that joins
 * split messages (§8.3: bounded by memory only), an answer larger than a frame as a stream for an older client with
 * max_message, else refused */
int api_send_message(void *cn, int type, int flags, uint32_t id, const char *op, const void *p, size_t n,
                     const volatile int *abort, api_error *e) {
    uint64_t mv;
    int64_t md;
    int ns, r;
    conn_payload_limits(cn, &mv, &md);
    ns = nmzp_needs_split(p, n, conn_max_out(cn), mv, md);
    if (ns == 0) return conn_send(cn, type, flags, id, p, n) ? -1 : 0;
    if (ns == 2)
        return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE, "the answer nests deeper than the %lld levels this program reads",
                        (long long)md), 1;
    if (ns < 0) return api_fail(e, NMZP_E_INTERNAL, "the answer could not be written whole"), 1;
    if (!conn_split(cn)) {
        if (nmzp_needs_split(p, n, 0, mv, md) == 1)
            return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE,
                            "the answer holds more than the %llu values this program reads at once: ask for fewer "
                            "items at a time, or use a newer program, which takes it in parts",
                            (unsigned long long)mv), 1;
        if (type != NMZP_RESPONSE || (flags & NMZP_MORE) || n > conn_max_message_out(cn))
            return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE,
                            "the answer (%llu bytes) is larger than this program takes (%llu bytes): ask for less",
                            (unsigned long long)n,
                            (unsigned long long)(type == NMZP_RESPONSE && !(flags & NMZP_MORE) &&
                                                         conn_max_message_out(cn)
                                                     ? conn_max_message_out(cn)
                                                     : conn_max_out(cn))), 1;
    }
    r = nmzp_send_split(send_cb, cn, type, id, (flags & NMZP_MORE) != 0, op, p, n, conn_max_out(cn), abort);
    if (r == 1) return api_fail(e, NMZP_E_CANCELLED, "the request was aborted"), 2;
    return r < 0 ? -1 : 0;
}

void api_run(request *rq) {
    const struct op *o = find_op(rq->op);
    api_error e;
    nmzp_buf out;
    nmzp_mw w;
    double t0 = nmzp_clock();
    int r, done = 0, gone = 0, ref = o && (o->flags & OP_REFERENCE);
    memset(&e, 0, sizeof e);
    nmzp_buf_init(&out);
    nmzp_mw_init(&w, &out);
    if (ref) nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE); /* this request only: other threads keep theirs */
    work_abort(&rq->abort);
    api_size_take(NULL); /* (what an earlier request of this thread noted is not this one's) */
    t_narrow = o && (o->flags & OP_CHANGES) && !conn_wide_sizes(rq->conn);
    if (t_narrow) scan_val(rq->args, NULL, k_request_not_sizes); /* (2.3.0) a size it carries itself */
    if (!o) {
        api_fail(&e, NMZP_E_UNKNOWN_OPERATION, "no operation '%s'", rq->op);
    } else if (t_wide.key) {
        refuse_change("request", &e);
    } else if (o->stream) {
        r = o->stream(rq, &e);
        if (r == 0) done = 1;
        else if (r < 0) gone = 1;
        else if (!e.code) api_fail(&e, NMZP_E_INTERNAL, "the stream ended without an answer");
    } else if (o->fn(rq, &w, &e) == 0) {
        if (rq->abort) api_fail(&e, NMZP_E_CANCELLED, "the request was aborted");
        else if (nmzp_mw_done(&w)) api_fail(&e, NMZP_E_INTERNAL, "the answer could not be written (out of memory?)");
        else if (size_check(rq, &e)) ; /* a size past 2^31-1 for a client that cuts it (§4.5): e says so */
        else {
            /* one frame, or (round 6a) split past the client's limits; an older client's refusal (round 5e) */
            r = api_send_message(rq->conn, NMZP_RESPONSE, 0, rq->id, NULL, out.data, out.len, &rq->abort, &e);
            if (r < 0) gone = 1;
            else if (r == 0) done = 1;
        }
    } else if (!e.code) {
        api_fail(&e, NMZP_E_INTERNAL, "the operation failed without saying why");
    }
    if (ref) nmz_cpu_kernels_set_thread(-1);
    work_abort(NULL);
    t_narrow = 0;
    if (!done && !gone) conn_send_error(rq->conn, rq->id, &e);
    log_line(e.code && e.code >= 500 && e.code < 600 && e.code != NMZP_E_UNAVAILABLE ? LOG_ERROR : LOG_INFO, "request",
             "session=%s id=%" PRIu32 " user=%s op=%s result=%s bytes=%llu ms=%.1f%s%s", rq->session, rq->id,
             log_quote(rq->u.name), rq->op, gone ? "gone" : done ? "ok" : api_error_name(&e),
             (unsigned long long)(rq->streamed ? rq->streamed : out.len), /* a stream's bytes, or the answer's */
             (nmzp_clock() - t0) * 1000, e.code && !done ? " message=" : "", e.code && !done ? log_quote(api_error_text(&e)) : "");
    nmzp_buf_free(&out);
    api_error_clear(&e);
}
