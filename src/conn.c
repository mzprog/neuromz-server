/* conn.c — the protocol's listener (PROTOCOL.md §2–§10; our own, on
 * nmzp's frames, no third-party code). One thread per
 * connection reads its frames: the greeting, the hello and its proof, the
 * welcome, then requests. Each request runs in a thread of its own, so
 * answers go out as they are ready and a long one does not hold up a short
 * one (§7.3); an upload's DATA frames are collected by the reader and the
 * request runs once its END has checked out (§8.1). Frames go out whole,
 * one at a time, under the connection's send lock, so frames of different
 * requests interleave but never mix. Every limit is checked before memory
 * is committed: a frame's size from its header, an upload's from its
 * REQUEST and every DATA against it, the requests in flight, the
 * connections. */
#include <stdlib.h>
#include <string.h>

#include "server.h"

static int g_port;
static int g_active;
static int64_t g_seq;
static plat_mutex g_mu = PLAT_MUTEX_INIT; /* g_active, g_seq */

int conn_port(void) { return g_port; }

typedef struct inflight {
    request rq;
    int uploading, linked, has_thread;
    uint64_t size;
    nmzp_sha256 sha;
    /* a resumable upload: the whole file's SHA-256 and size, where this stream starts */
    int resume;
    char file_sha[65], project[NAME_N], name[NAME_N], u_name[NAME_N], ppath[CFG_PATH];
    long long total, offset;
    uint64_t got; /* this stream's bytes so far (compressed: the bytes on the wire) */
    FILE *pf;     /* the upload's bytes go to its file as they come (ppath) */
    int temp;     /* the file is this upload's own (not resumable): deleted when the upload ends without an answer */
    /* a compressed upload: size counts the decoded bytes; got and sha the wire's, at most wire_max */
    nmzp_zdec *zd;
    uint64_t wire_max;
    int zd_fail; /* why the decoded bytes could not be kept: 1 another connection resumed it, 2 a write failed */
    int keep_on_disk; /* models.import_upload: the file stays where it was written for models.import */
    int body;         /* a request larger than a frame (§8.3): its map arrives in DATA frames, into body_buf */
    nmzp_buf body_buf;
    struct inflight *next;
} inflight;

typedef struct conn {
    nmzp_socket s;
    /* client: the HELLO's "client/version", malloc'd (2.3.0: of any length, PROTOCOL.md §5.2; they were at most 64
     * and 32 bytes), NULL before the HELLO */
    char peer[64], session[24], *client;
    char protocol[16]; /* the version both sides speak ("1.1"): the smaller minor of the two (§5.4) */
    user u;
    plat_mutex send_mu, mu;
    plat_cond cv; /* a request thread ended */
    inflight *reqs;
    int n_inflight, n_threads;
    volatile int dead; /* sending failed: the client is gone */
    uint32_t max_in, max_out;
    uint64_t msg_in, msg_out; /* the largest request and answer as a stream of its map (§8.3); 0 = none */
    double last_rx;
    double held_since; /* the reader handling a frame (an upload's bytes to the disk) since then; 0 = reading */
    int watched, ending; /* a thread tells the client the server lives while the reader is held; the end */
    int welcomed;        /* WELCOME went out: the handshake's 65 536 bytes a frame no longer hold (§3) */
    int wide_sizes;      /* (2.3.0) the HELLO said "wide_sizes": true: sizes of data past 2^31-1 may go to it (§4.5) */
    uint64_t max_values; /* (round 5e) what one payload to it may hold: its HELLO's max_values and max_depth, */
    int64_t max_depth;   /* or NMZP_MAX_VALUES and NMZP_MAX_DEPTH (payload-limits) */
    int split;           /* (round 6a: split-messages) its HELLO said "split": true: what is past its limits goes split,
                            and its requests may come split (§8.3), bounded by memory only */
} conn;

/* --------------------------------------------------------------- sending */

static inflight *find_req(conn *c, uint32_t id) { /* c->mu held */
    inflight *f;
    for (f = c->reqs; f; f = f->next)
        if (f->rq.id == id) return f;
    return NULL;
}

static void unlink_req(conn *c, inflight *f) { /* c->mu held */
    inflight **pp;
    for (pp = &c->reqs; *pp; pp = &(*pp)->next)
        if (*pp == f) {
            *pp = f->next;
            f->linked = 0;
            c->n_inflight--;
            return;
        }
}

int conn_send(void *cv, int type, int flags, uint32_t id, const void *p, size_t n) {
    conn *c = (conn *)cv;
    int r = 0;
    if (n > c->max_out && type != NMZP_GREETING) return -1;
    /* a request's last frame frees its id before it goes out: the client may use the id again once it sees it */
    if (id && !(flags & NMZP_MORE) &&
        (type == NMZP_RESPONSE || type == NMZP_ERROR || type == NMZP_END || type == NMZP_EVENT)) {
        inflight *f;
        plat_lock(&c->mu);
        f = find_req(c, id);
        if (f && !f->uploading) unlink_req(c, f);
        plat_unlock(&c->mu);
    }
    plat_lock(&c->send_mu);
    if (c->dead) r = -1;
    else if (nmzp_frame_send(c->s, type, flags, id, p, n)) { /* small frames in one write */
        c->dead = 1;
        r = -1;
    }
    plat_unlock(&c->send_mu);
    return r;
}

/* an ERROR. Its message goes whole when the frame holds it; only one larger than the frame the client takes (§3:
 * 65 536 bytes in the handshake, its max_frame after) is shortened to fit, ending in "...", at a UTF-8 character's
 * start (2.3.0: such an ERROR was not sent at all) */
static int send_code(conn *c, uint32_t id, int code, const char *msg, const void *details, size_t dn) {
    size_t limit = c->welcomed ? c->max_out : (c->max_out < 65536 ? c->max_out : 65536), ml = strlen(msg);
    char *short_msg = NULL;
    nmzp_buf b;
    int r;
    nmzp_buf_init(&b);
    nmzp_error_payload(&b, code, msg, details, dn);
    if (b.len > limit && dn) { /* the details first: they are for programs, the message for people */
        details = NULL;
        dn = 0;
        nmzp_buf_free(&b);
        nmzp_buf_init(&b);
        nmzp_error_payload(&b, code, msg, NULL, 0);
    }
    while (b.len > limit && ml) {
        size_t over = b.len - limit + 16; /* (16: "..." and a str header's bytes) */
        char *nm;
        ml = over < ml ? ml - over : 0;
        while (ml && ((unsigned char)msg[ml] & 0xC0) == 0x80) ml--;
        if (!(nm = malloc(ml + 4))) break;
        memcpy(nm, msg, ml);
        memcpy(nm + ml, "...", 4);
        free(short_msg);
        short_msg = nm;
        nmzp_buf_free(&b);
        nmzp_buf_init(&b);
        nmzp_error_payload(&b, code, short_msg, NULL, 0);
    }
    r = conn_send(c, NMZP_ERROR, 0, id, b.data, b.len);
    nmzp_buf_free(&b);
    free(short_msg);
    return r;
}

int conn_send_error(void *cv, uint32_t id, const api_error *e) {
    nmzp_buf d;
    nmzp_mw w;
    int r;
    if (!e->job[0] && e->retry_after_s <= 0)
        return send_code((conn *)cv, id, e->code ? e->code : NMZP_E_INTERNAL, api_error_text(e), NULL, 0);
    nmzp_buf_init(&d); /* details: the job it is about, when to try again */
    nmzp_mw_init(&w, &d);
    nmzp_mw_map(&w);
    if (e->job[0]) nmzp_mw_kstr(&w, "job", e->job);
    if (e->retry_after_s > 0) nmzp_mw_kint(&w, "retry_after_s", e->retry_after_s);
    nmzp_mw_end_map(&w);
    r = send_code((conn *)cv, id, e->code ? e->code : NMZP_E_INTERNAL, api_error_text(e), d.data, d.len);
    nmzp_buf_free(&d);
    return r;
}

uint32_t conn_max_out(void *cv) { return ((conn *)cv)->max_out; }

const char *conn_protocol(void *cv) { return ((conn *)cv)->protocol; }

uint64_t conn_max_message_out(void *cv) { return ((conn *)cv)->msg_out; }

int conn_wide_sizes(void *cv) { return ((conn *)cv)->wide_sizes; }

int conn_split(void *cv) { return ((conn *)cv)->split; }

void conn_payload_limits(void *cv, uint64_t *values, int64_t *depth) {
    const conn *c = (const conn *)cv;
    *values = c->max_values ? c->max_values : NMZP_MAX_VALUES;
    *depth = c->max_depth ? c->max_depth : NMZP_MAX_DEPTH;
}

/* an error about the connection: it closes (§11, codes 100-199) */
static int fatal(conn *c, int code, const char *msg) {
    send_code(c, 0, code, msg, NULL, 0);
    log_line(LOG_WARN, "connection", "session=%s ip=%s error=%s message=%s", c->session, c->peer, nmzp_error_name(code),
             log_quote(msg));
    return -1;
}

/* --------------------------------------------------------------- reading */

static int looks_like_http(const nmzp_buf *rx) {
    static const char *const verbs[] = {"GET ", "POST", "PUT ", "HEAD", "DELE", "OPTI", NULL};
    int i;
    if (rx->len < 4) return 0;
    for (i = 0; verbs[i]; i++)
        if (!memcmp(rx->data, verbs[i], 4)) return 1;
    return 0;
}

/* the next frame into *h and pl: 1 = a frame, 0 = the connection ended
 * (closed, timed out, the server stops: what needed saying was said),
 * -1 = a bad frame (its error was sent). handshake: the HELLO's limits. */
static int read_frame(conn *c, nmzp_buf *rx, int handshake, nmzp_frame_head *h, nmzp_buf *pl) {
    double hs_deadline = nmzp_clock() + g_srv.cfg.handshake_timeout_s;
    for (;;) {
        const unsigned char *payload;
        size_t used;
        int code = 0, r;
        if (handshake && looks_like_http(rx))
            return fatal(c, NMZP_E_PROTOCOL,
                         "this is a NeuroMZ server: it speaks the NeuroMZ protocol (PROTOCOL.md), not HTTP; "
                         "use a NeuroMZ client");
        r = nmzp_frame_next(rx->data ? rx->data : "", rx->len, handshake ? NMZP_HANDSHAKE_MAX : c->max_in, h, &payload,
                            &used, &code);
        if (r < 0) {
            char msg[200];
            if (code == NMZP_E_FRAME_TOO_LARGE)
                snprintf(msg, sizeof msg, "a frame of %" PRIu32 " bytes; the limit is %" PRIu32, h->length,
                         (uint32_t)(handshake ? NMZP_HANDSHAKE_MAX : c->max_in));
            else if (code == NMZP_E_UNKNOWN_FRAME)
                snprintf(msg, sizeof msg, "frame type 0x%02x is not one of the protocol's", (unsigned)h->type);
            else
                snprintf(msg, sizeof msg, "a frame header with flags 0x%02x or reserved bits set", (unsigned)h->flags);
            return fatal(c, code, msg);
        }
        if (r == 1) {
            nmzp_buf_clear(pl);
            if (nmzp_buf_add(pl, payload, h->length)) return fatal(c, NMZP_E_INTERNAL, "out of memory");
            nmzp_buf_consume(rx, used);
            c->last_rx = nmzp_clock();
            return 1;
        }
        { /* more bytes: a second at a time, to see the stop flag and the clocks */
            char tmp[65536];
            int64_t k;
            double now = nmzp_clock();
            int idle;
            if (g_srv.stop) {
                fatal(c, NMZP_E_SHUTTING_DOWN, "the server is stopping");
                return 0;
            }
            if (handshake && now > hs_deadline) {
                fatal(c, NMZP_E_TIMEOUT, "the program did not greet the server in time");
                return 0;
            }
            plat_lock(&c->mu);
            idle = c->n_inflight == 0;
            plat_unlock(&c->mu);
            if (!handshake && idle && now - c->last_rx > g_srv.cfg.idle_timeout_s) {
                fatal(c, NMZP_E_TIMEOUT, "the connection was idle (send PING to keep it)");
                return 0;
            }
            if (c->dead) return 0;
            k = nmzp_recv(c->s, tmp, sizeof tmp, 1000);
            if (k == -2) continue;
            if (k <= 0) return 0; /* closed by the client (in the middle of a frame or not) */
            if (nmzp_buf_add(rx, tmp, (size_t)k)) return fatal(c, NMZP_E_INTERNAL, "out of memory");
        }
    }
}

/* ------------------------------------------------------------- handshake */

static int handshake(conn *c, nmzp_buf *rx, nmzp_buf *pl) {
    unsigned char ns[32], pre[NMZP_PREFIX], key[32], ps[32], nc_saved[32];
    nmzp_buf out;
    nmzp_mw w;
    nmzp_frame_head h;
    nmzp_val *v = NULL;
    int major = 0, minor = 0, r, use_hmac = g_srv.cfg.auth_enabled;
    char err[200];
    long long mf;
    nmzp_buf_init(&out);
    if (nmzp_random(ns, sizeof ns)) return fatal(c, NMZP_E_INTERNAL, "the system's random generator failed");
    /* GREETING (§5.1) */
    nmzp_prefix_put(pre, NMZP_PROTOCOL_MAJOR, NMZP_PROTOCOL_MINOR);
    nmzp_buf_add(&out, pre, sizeof pre);
    nmzp_mw_init(&w, &out);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "server", SERVER_NAME);
    nmzp_mw_kstr(&w, "version", SERVER_VERSION);
    nmzp_mw_kint(&w, "min_major", NMZP_PROTOCOL_MAJOR);
    nmzp_mw_kstr(&w, "auth", use_hmac ? "hmac-sha256" : "none");
    nmzp_mw_key(&w, "auth_methods"); /* §5.1: every method this server takes */
    nmzp_mw_arr(&w);
    if (use_hmac) nmzp_mw_str(&w, "hmac-sha256");
    if (use_hmac && accounts_users_mode()) nmzp_mw_str(&w, "password");
    nmzp_mw_end_arr(&w);
    nmzp_mw_kbin(&w, "nonce", ns, sizeof ns);
    nmzp_mw_kint(&w, "max_frame", (long long)c->max_in);
    nmzp_mw_key(&w, "capabilities");
    api_capability_list(&w);
    nmzp_mw_kstr(&w, "status", g_srv.stop ? "stopping" : "ok");
    nmzp_mw_end_map(&w);
    r = nmzp_mw_done(&w) || conn_send(c, NMZP_GREETING, 0, 0, out.data, out.len);
    nmzp_buf_free(&out);
    if (r) return -1;
    /* HELLO (§5.2) */
    if ((r = read_frame(c, rx, 1, &h, pl)) <= 0) return -1;
    if (h.type != NMZP_HELLO || h.id != 0)
        return fatal(c, NMZP_E_PROTOCOL, "the program did not start with a greeting (it may not be a NeuroMZ program)");
    if (nmzp_prefix_get(pl->data, pl->len, &major, &minor))
        return fatal(c, NMZP_E_BAD_MAGIC, "the program's greeting is not NeuroMZ's (it may not be a NeuroMZ program)");
    if (major != NMZP_PROTOCOL_MAJOR) {
        nmzp_buf d;
        nmzp_mw dw;
        char msg[200];
        nmzp_buf_init(&d);
        nmzp_mw_init(&dw, &d);
        nmzp_mw_map(&dw);
        nmzp_mw_kint(&dw, "min_major", NMZP_PROTOCOL_MAJOR);
        nmzp_mw_kint(&dw, "major", NMZP_PROTOCOL_MAJOR);
        nmzp_mw_kint(&dw, "minor", NMZP_PROTOCOL_MINOR);
        nmzp_mw_end_map(&dw);
        snprintf(msg, sizeof msg, "this server speaks protocol %s; the client asked for %d.%d", NMZP_PROTOCOL, major, minor);
        send_code(c, 0, NMZP_E_VERSION, msg, d.data, d.len);
        nmzp_buf_free(&d);
        log_line(LOG_WARN, "connection", "session=%s ip=%s error=unsupported_version message=%s", c->session, c->peer,
                 log_quote(msg));
        return -1;
    }
    snprintf(c->protocol, sizeof c->protocol, "%d.%d", NMZP_PROTOCOL_MAJOR,
             minor < NMZP_PROTOCOL_MINOR ? minor : NMZP_PROTOCOL_MINOR);
    if (!(v = nmzp_decode(pl->data + NMZP_PREFIX, pl->len - NMZP_PREFIX, err, sizeof err))) {
        char msg[300];
        snprintf(msg, sizeof msg, "the HELLO's map cannot be read: %s", err);
        return fatal(c, NMZP_E_PROTOCOL, msg);
    }
    { /* (2.3.0) whole, of any length (the handshake's frame bounds it) */
        const char *cn = nmzp_get_str(v, "client") ? nmzp_get_str(v, "client") : "?";
        const char *cv = nmzp_get_str(v, "version") ? nmzp_get_str(v, "version") : "?";
        free(c->client);
        if ((c->client = malloc(strlen(cn) + strlen(cv) + 2)) != NULL) sprintf(c->client, "%s/%s", cn, cv);
    }
    if (use_hmac) { /* §6: a proof, never a token or a password */
        size_t nn = 0;
        const unsigned char *nc = nmzp_bin(nmzp_get(v, "nonce"), &nn);
        const char *auth = nmzp_get_str(v, "auth"), *login = nmzp_get_str(v, "user");
        int64_t retry = 0;
        int password = auth && !strcmp(auth, "password");
        char ip[64];
        { /* the address without its port: failures count per address */
            char *colon;
            snprintf(ip, sizeof ip, "%s", c->peer);
            if ((colon = strrchr(ip, ':')) != NULL) *colon = '\0';
        }
        if (!auth || (strcmp(auth, "hmac-sha256") && !password) || !nc || nn != 32 || (password && !accounts_users_mode())) {
            nmzp_val_free(v);
            return fatal(c, NMZP_E_UNAUTHORIZED,
                         accounts_users_mode() ? "this server needs a token (auth hmac-sha256) or a password (auth password)"
                                               : "this server needs a token (auth hmac-sha256 with key_id, nonce and proof)");
        }
        memcpy(nc_saved, nc, 32);
        if (password && (!login || !nmzp_name_valid(login))) {
            nmzp_val_free(v);
            return fatal(c, NMZP_E_UNAUTHORIZED, "a password hello names its \"user\" (a valid name)");
        }
        if (accounts_locked(password ? login : "", ip, &retry)) { /* locked: before anything is checked */
            api_error le = {0};
            audit_line("login_refused", "user=%s ip=%s reason=locked retry_after_s=%" PRId64, log_quote(password ? login : "-"), c->peer, retry);
            api_fail(&le, NMZP_E_TOO_MANY_FAILURES, "too many failed logins%s: try again in %" PRId64 " s",
                     password ? " for this user name" : " from this address", retry);
            le.retry_after_s = retry;
            conn_send_error(c, 0, &le);
            api_error_clear(&le);
            nmzp_val_free(v);
            return -1;
        }
        if (!password) {
            size_t kn = 0, pn = 0;
            const unsigned char *kid = nmzp_bin(nmzp_get(v, "key_id"), &kn), *proof = nmzp_bin(nmzp_get(v, "proof"), &pn);
            int ok = kid && kn == 8 && proof && pn == 32;
            ok = ok && ((accounts_tokens_mode() && auth_verify(kid, ns, nc, proof, &c->u, key)) ||
                        (accounts_users_mode() && accounts_check_token(kid, ns, nc, proof, &c->u, key)));
            if (!ok) {
                accounts_failed("", ip);
                audit_line("login_failed", "method=token ip=%s session=%s", c->peer, c->session);
                nmzp_val_free(v);
                return fatal(c, NMZP_E_UNAUTHORIZED, "the token is not valid");
            }
            nmzp_auth_proof(key, 1, ns, nc, ps); /* proof_s: the server holds the key too */
        } else { /* §5.5: CHALLENGE, PROOF */
            unsigned char salt[16], proof[32], server_key[32];
            uint32_t it;
            const char *name = login; /* (2.3.0: whole; a name was copied into 65 bytes) */
            nmzp_val *pv;
            size_t pn = 0;
            const unsigned char *pp;
            accounts_challenge(name, salt, &it);
            nmzp_buf_init(&out);
            nmzp_mw_init(&w, &out);
            nmzp_mw_map(&w);
            nmzp_mw_kbin(&w, "salt", salt, 16);
            nmzp_mw_kint(&w, "iterations", (long long)it);
            nmzp_mw_end_map(&w);
            r = nmzp_mw_done(&w) || conn_send(c, NMZP_CHALLENGE, 0, 0, out.data, out.len);
            nmzp_buf_free(&out);
            if (r || (r = read_frame(c, rx, 1, &h, pl)) <= 0) {
                nmzp_val_free(v);
                return -1;
            }
            if (h.type != NMZP_PROOF || h.id != 0) {
                nmzp_val_free(v);
                return fatal(c, NMZP_E_PROTOCOL, "after a CHALLENGE the client sends a PROOF with request id 0");
            }
            pv = nmzp_decode(pl->data, pl->len, NULL, 0);
            pp = nmzp_bin(nmzp_get(pv, "proof"), &pn);
            if (pp && pn == 32) memcpy(proof, pp, 32);
            else memset(proof, 0, sizeof proof);
            nmzp_val_free(pv);
            if (!accounts_check_password(name, ns, nc_saved, proof, &c->u, server_key)) {
                accounts_failed(name, ip);
                audit_line("login_failed", "method=password user=%s ip=%s session=%s", log_quote(name), c->peer, c->session);
                nmzp_val_free(v);
                return fatal(c, NMZP_E_UNAUTHORIZED, "the user name or the password is not valid");
            }
            nmzp_pw_server_proof(server_key, ns, nc_saved, salt, 16, it, name, ps);
            memset(server_key, 0, sizeof server_key);
        }
        memset(key, 0, sizeof key);
        accounts_succeeded(c->u.name, ip);
        audit_line("login", "method=%s user=%s token=%s ip=%s session=%s", c->u.via, log_quote(c->u.name),
                   c->u.token ? log_quote(c->u.token) : "-", c->peer, c->session);
    } else {
        memset(&c->u, 0, sizeof c->u);
        snprintf(c->u.name, sizeof c->u.name, "anonymous");
        c->u.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN;
        snprintf(c->u.via, sizeof c->u.via, "none");
        snprintf(c->u.project, sizeof c->u.project, "%s", DEFAULT_PROJECT);
    }
    if (nmzp_get_int(v, "max_frame", &mf) && mf >= (long long)NMZP_MIN_FRAME && mf < (long long)c->max_out)
        c->max_out = (uint32_t)mf;
    if (c->msg_in && nmzp_get_int(v, "max_message", &mf) && mf > (long long)c->max_out) /* the smaller of both */
        c->msg_out = (uint64_t)mf < c->msg_in ? (uint64_t)mf : c->msg_in;
    { /* (2.3.0, §4.5) the client reads sizes of data past 2^31-1 whole; an older one says nothing */
        int ws = 0;
        c->wide_sizes = nmzp_get_bool(v, "wide_sizes", &ws) && ws;
    }
    /* (round 5e: payload-limits) what the client reads in one payload: more than the defaults only when it says so */
    c->max_values = nmzp_get_int(v, "max_values", &mf) && mf > NMZP_MAX_VALUES ? (uint64_t)mf : NMZP_MAX_VALUES;
    c->max_depth = nmzp_get_int(v, "max_depth", &mf) && mf > NMZP_MAX_DEPTH ? (int64_t)mf : NMZP_MAX_DEPTH;
    { /* (round 6a: split-messages) it joins split messages: so does the server, both ways (§8.3) */
        int sp = 0;
        c->split = nmzp_get_bool(v, "split", &sp) && sp;
    }
    nmzp_val_free(v);
    /* WELCOME (§5.3) */
    {
        char perms[64];
        nmzp_buf_init(&out);
        nmzp_mw_init(&w, &out);
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "protocol", c->protocol);
        nmzp_mw_kstr(&w, "user", c->u.name);
        nmzp_mw_key(&w, "permissions");
        nmzp_mw_arr(&w);
        if (c->u.perms & PERM_READ) nmzp_mw_str(&w, "read");
        if (c->u.perms & PERM_TRAIN) nmzp_mw_str(&w, "train");
        if (c->u.perms & PERM_ADMIN) nmzp_mw_str(&w, "admin");
        nmzp_mw_end_arr(&w);
        if (use_hmac) nmzp_mw_kbin(&w, "proof", ps, 32);
        nmzp_mw_kstr(&w, "session", c->session);
        nmzp_mw_kstr(&w, "auth", c->u.via);
        nmzp_mw_kstr(&w, "project", c->u.project[0] ? c->u.project : DEFAULT_PROJECT);
        nmzp_mw_kint(&w, "max_frame", (long long)c->max_in);
        nmzp_mw_kint(&w, "max_frame_out", (long long)c->max_out);
        if (c->msg_in) nmzp_mw_kint(&w, "max_message", (long long)c->msg_in);
        if (c->msg_out) nmzp_mw_kint(&w, "max_message_out", (long long)c->msg_out);
        nmzp_mw_kint(&w, "max_inflight", g_srv.cfg.max_inflight);
        nmzp_mw_kint(&w, "idle_timeout", g_srv.cfg.idle_timeout_s);
        nmzp_mw_kint(&w, "heartbeat_s", g_srv.cfg.heartbeat_s);
        nmzp_mw_kint(&w, "max_values", g_srv.cfg.max_payload_values); /* (round 5e: payload-limits) what it reads */
        nmzp_mw_kint(&w, "max_depth", g_srv.cfg.max_payload_depth);
        if (c->split) nmzp_mw_kbool(&w, "split", 1);
        nmzp_mw_end_map(&w);
        r = nmzp_mw_done(&w) || conn_send(c, NMZP_WELCOME, 0, 0, out.data, out.len);
        nmzp_buf_free(&out);
        if (r) return -1;
        c->welcomed = 1;
        auth_perms_text(c->u.perms, perms, sizeof perms);
        log_line(LOG_INFO, "connection", "session=%s ip=%s user=%s permissions=%s auth=%s project=%s client=%s", c->session,
                 c->peer, log_quote(c->u.name), perms, c->u.via, c->u.project, log_quote(c->client ? c->client : "?"));
    }
    return 0;
}

/* ------------------------------------------------------------ a held reader */

/* While the reader handles a frame it reads nothing more: an upload's bytes written to a disk that holds back writes
 * (seconds, on a busy disk), its file checked at END. The client's sends wait meanwhile, and it waits for frames: a
 * PING every HELD_PING_S tells it the server lives (PROTOCOL.md §10). A thread per connection that uploads, from its
 * first upload to the connection's end. */
#define HELD_PING_S 1.0

static void watch_thread(void *arg) {
    conn *c = (conn *)arg;
    double pinged = 0;
    plat_lock(&c->mu);
    while (!c->ending) {
        double now = nmzp_clock();
        if (c->held_since > 0 && now - c->held_since >= HELD_PING_S && now - pinged >= HELD_PING_S) {
            pinged = now;
            plat_unlock(&c->mu);
            conn_send(c, NMZP_PING, 0, 0, "", 0);
            plat_lock(&c->mu);
        } else {
            plat_cond_wait(&c->cv, &c->mu, 250);
        }
    }
    c->n_threads--;
    plat_cond_broadcast(&c->cv);
    plat_unlock(&c->mu);
}

static void watch(conn *c) {
    int start;
    plat_lock(&c->mu);
    start = !c->watched;
    if (start) {
        c->watched = 1;
        c->n_threads++;
    }
    plat_unlock(&c->mu);
    if (start && plat_thread_detached(watch_thread, c)) { /* none: as before, the reader alone */
        plat_lock(&c->mu);
        c->watched = 0;
        c->n_threads--;
        plat_unlock(&c->mu);
    }
}

static void hold(conn *c, int held) {
    plat_lock(&c->mu);
    c->held_since = held ? nmzp_clock() : 0;
    plat_unlock(&c->mu);
}

/* -------------------------------------------------------------- requests */

static void request_thread(void *arg) {
    inflight *f = (inflight *)arg;
    conn *c = (conn *)f->rq.conn;
    api_run(&f->rq);
    plat_lock(&c->mu);
    if (f->linked) unlink_req(c, f); /* no last frame went out (the client is gone) */
    c->n_threads--;
    plat_cond_broadcast(&c->cv);
    plat_unlock(&c->mu);
    nmzp_val_free(f->rq.args);
    if (f->rq.file[0]) plat_remove(f->rq.file); /* the operation did not take the upload's file */
    free(f);
}

static int start(conn *c, inflight *f) {
    plat_lock(&c->mu);
    f->has_thread = 1;
    c->n_threads++;
    plat_unlock(&c->mu);
    if (plat_thread_detached(request_thread, f)) {
        api_error e = {0};
        plat_lock(&c->mu);
        c->n_threads--;
        f->has_thread = 0;
        plat_unlock(&c->mu);
        api_fail(&e, NMZP_E_UNAVAILABLE, "the server cannot start a thread for this request now");
        conn_send_error(c, f->rq.id, &e);
        api_error_clear(&e);
        plat_lock(&c->mu);
        if (f->linked) unlink_req(c, f);
        plat_unlock(&c->mu);
        nmzp_val_free(f->rq.args);
        if (f->rq.file[0]) plat_remove(f->rq.file);
        free(f);
        return -1;
    }
    return 0;
}

/* an upload's bytes to its file: 0 ok, -1 another connection resumed it, -2 a write failed */
static int put_bytes(inflight *f, const void *p, size_t n) {
    if (f->temp) return fwrite(p, 1, n, f->pf) == n ? 0 : -2;
    return partial_write(f->ppath, f, f->pf, p, n);
}

/* the upload's file closed; with drop, an upload's own file goes (a resumable one stays for a resume) */
static void close_file(inflight *f, int drop) {
    if (!f->pf) return;
    if (fclose(f->pf) && f->temp && !drop) drop = 1; /* not all written: nothing to keep */
    f->pf = NULL;
    if (!f->temp) partial_release(f->ppath, f);
    else if (drop) plat_remove(f->ppath);
}

/* a REQUEST frame: -1 = the connection must close */
static int on_request(conn *c, const nmzp_frame_head *h, const nmzp_buf *pl) {
    char err[200], msg[300];
    nmzp_val *v;
    const char *op;
    inflight *f;
    int stream, more = h->flags & NMZP_MORE, busy, body;
    long long size = 0;
    unsigned perm;
    if (h->id == 0) return fatal(c, NMZP_E_PROTOCOL, "a request without an id");
    plat_lock(&c->mu);
    if (find_req(c, h->id)) {
        plat_unlock(&c->mu);
        snprintf(msg, sizeof msg, "request id %" PRIu32 " is already in flight", h->id);
        return fatal(c, NMZP_E_PROTOCOL, msg);
    }
    busy = c->n_inflight >= g_srv.cfg.max_inflight;
    plat_unlock(&c->mu);
    if (busy) {
        snprintf(msg, sizeof msg, "more than %d requests at once on one connection", g_srv.cfg.max_inflight);
        send_code(c, h->id, NMZP_E_TOO_MANY_REQUESTS, msg, NULL, 0);
        return 0;
    }
    if (!(v = nmzp_decode_ex(pl->data, pl->len, (uint64_t)g_srv.cfg.max_payload_values, g_srv.cfg.max_payload_depth,
                             err, sizeof err))) { /* (round 5e: the limits are [limits]'s) */
        snprintf(msg, sizeof msg, "the request cannot be read: %s", err);
        send_code(c, h->id, NMZP_E_BAD_REQUEST, msg, NULL, 0);
        return 0;
    }
    op = nmzp_get_str(v, "op");
    if (!op) {
        nmzp_val_free(v);
        send_code(c, h->id, NMZP_E_BAD_REQUEST, "a request needs \"op\" (a str): the operation", NULL, 0);
        return 0;
    }
    /* (an operation's name fits rq.op: every name longer is unknown, and said whole: 2.3.0, it was cut at 47 bytes,
     * and one of 48 bytes or more was called a missing "op") */
    if (strlen(op) >= sizeof f->rq.op || (stream = api_takes_stream(op)) < 0) {
        char *m = str_printf("this server does not know '%s' (it may be older than the program)", op);
        nmzp_val_free(v);
        send_code(c, h->id, NMZP_E_UNKNOWN_OPERATION, m ? m : "this server does not know what was asked (it may be older than the program)", NULL, 0);
        free(m);
        return 0;
    }
    body = more && !nmzp_is_nil(nmzp_get(v, "request_size")); /* a request larger than a frame (§8.3) */
    if (body ? stream || (!c->msg_in && !c->split) : stream != !!more) {
        if (body && stream) snprintf(msg, sizeof msg, "%s takes a file: its request itself must be sent whole, not in parts", op);
        else if (body) snprintf(msg, sizeof msg, "this server takes no request larger than %u bytes (its max_message_mb is 0)", (unsigned)c->max_in);
        else
            snprintf(msg, sizeof msg,
                     stream ? "%s takes a file: send the request with its \"size\", then the file"
                            : "%s takes no file: send the request alone",
                     op);
        nmzp_val_free(v);
        send_code(c, h->id, NMZP_E_BAD_REQUEST, msg, NULL, 0);
        return 0;
    }
    perm = api_permission(op);
    if ((c->u.perms & perm) != perm) { /* (2.3.0: whole; a long user name cut it at 299 bytes) */
        char *m = str_printf("%s may not do %s (needs %s)", c->u.name, op,
                             perm & PERM_ADMIN ? "admin" : perm & PERM_TRAIN ? "train" : "read");
        nmzp_val_free(v);
        send_code(c, h->id, NMZP_E_FORBIDDEN, m ? m : "not allowed (out of memory)", NULL, 0);
        free(m);
        return 0;
    }
    if (stream) {
        if (!nmzp_get_int(v, "size", &size) || size < 0) {
            nmzp_val_free(v);
            send_code(c, h->id, NMZP_E_BAD_REQUEST, "an upload needs \"size\": the file's bytes", NULL, 0);
            return 0;
        }
    }
    if (body) { /* the map's size: within max_message and the memory it takes (the bytes, then the decoded map) */
        double avail = (double)nmz_memory_available();
        int code = 0;
        if (!nmzp_get_int(v, "request_size", &size) || size < 1) {
            code = NMZP_E_BAD_REQUEST;
            snprintf(msg, sizeof msg, "\"request_size\" is the size of the request's encoded map (an int above 0)");
        } else if (!c->split && (uint64_t)size > c->msg_in) { /* (round 6a: a split one is bounded by memory only) */
            code = NMZP_E_PAYLOAD_TOO_LARGE;
            snprintf(msg, sizeof msg, "the request (%lld bytes) is over the server's max_message (%llu bytes)", size,
                     (unsigned long long)c->msg_in);
        } else if (2.0 * (double)size > avail) {
            code = NMZP_E_OUT_OF_MEMORY;
            snprintf(msg, sizeof msg, "the request (%.1f MiB) needs %.1f MiB of memory to be read; %.1f MiB are available",
                     (double)size / 1048576.0, 2.0 * (double)size / 1048576.0, avail / 1048576.0);
        }
        if (code) {
            nmzp_val_free(v);
            send_code(c, h->id, code, msg, NULL, 0);
            return 0;
        }
    }
    if (!(f = calloc(1, sizeof *f))) {
        nmzp_val_free(v);
        send_code(c, h->id, NMZP_E_INTERNAL, "out of memory", NULL, 0);
        return 0;
    }
    f->rq.id = h->id;
    snprintf(f->rq.op, sizeof f->rq.op, "%s", op);
    f->rq.args = v;
    f->rq.u = c->u;
    snprintf(f->rq.session, sizeof f->rq.session, "%s", c->session);
    snprintf(f->rq.peer, sizeof f->rq.peer, "%s", c->peer);
    f->rq.conn = c;
    f->uploading = stream || body;
    f->body = body;
    nmzp_buf_init(&f->body_buf);
    f->size = (uint64_t)size;
    if (stream && (!strcmp(op, "datasets.upload") || !strcmp(op, "models.import_upload") ||
                   !strcmp(op, "collections.upload"))) { /* resume, offset, sha256 (round 6d: a collection's file too) */
        int res = 0, imp = op[0] == 'm';
        nmzp_get_bool(v, "resume", &res);
        if (res || imp) { /* a model's file is always resumable, kept on disk */
            const char *sha = nmzp_get_str(v, "sha256"), *nm = nmzp_get_str(v, "name"), *proj = nmzp_get_str(v, "project");
            long long off = 0, held;
            char pp[CFG_PATH];
            nmzp_get_int(v, "offset", &off);
            if (nm && nmzp_name_valid(nm)) { /* (2.3.0) a name of any length its files take: invalid_name past it */
                api_error ne = {0};
                if (op[0] == 'c' ? colls_name_check(nm, &ne) : store_name_check(imp ? "model" : "dataset", nm, &ne)) {
                    nmzp_val_free(v);
                    free(f);
                    send_code(c, h->id, ne.code, api_error_text(&ne), NULL, 0);
                    api_error_clear(&ne);
                    return 0;
                }
            }
            if (!proj || !name_valid(proj)) proj = c->u.project[0] ? c->u.project : DEFAULT_PROJECT;
            if (!sha || strlen(sha) != 64 || !nm || !name_valid(nm) || off < 0 || off > size ||
                partial_path(proj, c->u.name, nm, sha, size, imp, pp, sizeof pp)) {
                nmzp_val_free(v);
                free(f);
                send_code(c, h->id, NMZP_E_BAD_REQUEST,
                          "a resumed upload needs \"name\", \"sha256\" (the file's, 64 hex digits) and 0 <= \"offset\" <= "
                          "\"size\"", NULL, 0);
                return 0;
            }
            held = partial_held(proj, c->u.name, nm, sha, size, imp);
            if (off > held) {
                nmzp_val_free(v);
                free(f);
                snprintf(msg, sizeof msg, "the server holds %lld bytes of this upload, not %lld: resume from %lld",
                         held, off, held);
                send_code(c, h->id, NMZP_E_CONFLICT, msg, NULL, 0);
                return 0;
            }
            { /* the bytes still to come must fit the quotas and the disk */
                api_error e = {0};
                if (store_room(proj, c->u.name, size - off, "this upload", &e)) {
                    nmzp_val_free(v);
                    free(f);
                    send_code(c, h->id, e.code, api_error_text(&e), NULL, 0);
                    api_error_clear(&e);
                    return 0;
                }
            }
            f->resume = 1;
            f->keep_on_disk = imp;
            snprintf(f->file_sha, sizeof f->file_sha, "%s", sha);
            snprintf(f->project, sizeof f->project, "%s", proj);
            snprintf(f->name, sizeof f->name, "%s", nm);
            snprintf(f->u_name, sizeof f->u_name, "%s", c->u.name);
            f->total = size;
            f->offset = off;
            f->size = (uint64_t)(size - off); /* this stream: the bytes from offset */
            if (!(f->pf = partial_open(proj, c->u.name, nm, sha, size, imp, off, f, f->ppath, sizeof f->ppath))) {
                nmzp_val_free(v);
                free(f);
                send_code(c, h->id, NMZP_E_INTERNAL, "cannot write the upload's bytes", NULL, 0);
                return 0;
            }
        }
    }
    if (stream && !f->pf) { /* not resumable: the bytes go to a file of their own, once they fit */
        const char *proj = nmzp_get_str(v, "project");
        api_error e = {0};
        if (!proj || !name_valid(proj)) proj = c->u.project[0] ? c->u.project : DEFAULT_PROJECT;
        if (store_room(proj, c->u.name, size, "this upload", &e)) {
            nmzp_val_free(v);
            free(f);
            send_code(c, h->id, e.code, api_error_text(&e), NULL, 0);
            api_error_clear(&e);
            return 0;
        }
        if (upload_temp_path(proj, c->u.name, f->ppath, sizeof f->ppath) || !(f->pf = plat_fopen(f->ppath, "wb"))) {
            nmzp_val_free(v);
            free(f);
            send_code(c, h->id, NMZP_E_INTERNAL, "cannot write the upload's bytes", NULL, 0);
            return 0;
        }
        f->temp = 1;
    }
    if (stream && !strcmp(op, "datasets.upload")) { /* "encoding": "zstd" */
        const char *enc = nmzp_get_str(v, "encoding");
        if (enc && strcmp(enc, "zstd")) { /* (2.3.0: the value whole; it was cut at 40 bytes) */
            char *m = str_printf("\"encoding\" is \"zstd\" or absent, not '%s'", enc);
            close_file(f, 1);
            nmzp_val_free(v);
            free(f);
            send_code(c, h->id, NMZP_E_BAD_REQUEST, m ? m : "\"encoding\" is \"zstd\" or absent", NULL, 0);
            free(m);
            return 0;
        } else if (enc && g_srv.cfg.upload_zstd_window_mb <= 0) {
            snprintf(msg, sizeof msg, "this server takes uncompressed uploads only (upload_zstd_window_mb 0)");
        } else if (enc) {
            int wl = 20;
            while (wl < 31 && (1L << (wl - 19)) <= g_srv.cfg.upload_zstd_window_mb) wl++; /* 2^wl <= the MiB */
            f->wire_max = f->size + (f->size >> 7) + (1u << 17); /* zstd's worst case is below this */
            if (!(f->zd = nmzp_zdec_new(wl, f->size))) snprintf(msg, sizeof msg, "out of memory");
            else msg[0] = '\0';
        } else {
            msg[0] = '\0';
        }
        if (enc && msg[0]) {
            close_file(f, 1);
            nmzp_val_free(v);
            free(f);
            send_code(c, h->id, NMZP_E_BAD_REQUEST, msg, NULL, 0);
            return 0;
        }
    }
    nmzp_sha256_init(&f->sha);
    plat_lock(&c->mu);
    f->next = c->reqs;
    c->reqs = f;
    f->linked = 1;
    c->n_inflight++;
    plat_unlock(&c->mu);
    if (f->uploading) watch(c);
    else start(c, f);
    return 0;
}

/* the reader's own end of an upload (an error before it ran) */
static void drop_upload(conn *c, inflight *f, int code, const char *msg) {
    plat_lock(&c->mu);
    if (f->linked) unlink_req(c, f);
    plat_unlock(&c->mu);
    close_file(f, 1); /* a resumable upload's bytes stay for a resume (the caller removes them when they are wrong) */
    send_code(c, f->rq.id, code, msg, NULL, 0);
    nmzp_zdec_free(f->zd);
    nmzp_buf_free(&f->body_buf);
    nmzp_val_free(f->rq.args);
    free(f);
}

/* a compressed upload's decoded bytes: to its file */
static int keep_decoded(void *arg, const void *p, size_t n) {
    inflight *f = (inflight *)arg;
    int w = put_bytes(f, p, n);
    if (w) f->zd_fail = w == -1 ? 1 : 2;
    return w;
}

static inflight *lookup(conn *c, uint32_t id) {
    inflight *f;
    plat_lock(&c->mu);
    f = find_req(c, id);
    plat_unlock(&c->mu);
    return f;
}

static int on_data(conn *c, const nmzp_frame_head *h, const nmzp_buf *pl) {
    inflight *f = lookup(c, h->id);
    if (!f) return 0; /* crossed its request's last frame (§7.4) */
    if (!f->uploading) return fatal(c, NMZP_E_PROTOCOL, "DATA for a request that takes no file");
    if (!(h->flags & NMZP_MORE) || pl->len == 0)
        return fatal(c, NMZP_E_PROTOCOL, "a part of a transfer that is empty or says it is the last: the transfer is broken");
    if (f->zd) { /* compressed: decoded as it comes, within the announced size and the window limit */
        char err[200];
        if (f->got + pl->len > f->wire_max) {
            drop_upload(c, f, NMZP_E_INTEGRITY, "more compressed bytes than a zstd stream of the announced size can take");
            return 0;
        }
        if (nmzp_zdec_feed(f->zd, pl->data, pl->len, keep_decoded, f, err, sizeof err)) {
            if (f->zd_fail == 1) drop_upload(c, f, NMZP_E_CONFLICT, "another connection resumed this upload");
            else if (f->zd_fail == 2) drop_upload(c, f, NMZP_E_INTERNAL, "cannot keep the upload's bytes");
            else drop_upload(c, f, strstr(err, "window") ? NMZP_E_PAYLOAD_TOO_LARGE : NMZP_E_INTEGRITY, err);
            return 0;
        }
        f->got += pl->len;
        nmzp_sha256_update(&f->sha, pl->data, pl->len);
        return 0;
    }
    if (f->got + pl->len > f->size) {
        drop_upload(c, f, NMZP_E_INTEGRITY,
                    f->body ? "more bytes than the request's request_size" : "more bytes than the upload's size announced");
        return 0;
    }
    if (f->body) { /* a request's map: in memory until its END */
        if (nmzp_buf_add(&f->body_buf, pl->data, pl->len)) {
            drop_upload(c, f, NMZP_E_OUT_OF_MEMORY, "out of memory for the request's bytes");
            return 0;
        }
    } else { /* to the file, as they come: a link lost now loses nothing that arrived */
        int w = put_bytes(f, pl->data, pl->len);
        if (w) {
            drop_upload(c, f, w == -1 ? NMZP_E_CONFLICT : NMZP_E_INTERNAL,
                        w == -1 ? "another connection resumed this upload" : "cannot write the upload's bytes");
            return 0;
        }
    }
    f->got += pl->len;
    nmzp_sha256_update(&f->sha, pl->data, pl->len);
    return 0;
}

static int on_end(conn *c, const nmzp_frame_head *h, const nmzp_buf *pl) {
    inflight *f = lookup(c, h->id);
    nmzp_val *v;
    long long size = -1;
    size_t hn = 0;
    const unsigned char *hash;
    unsigned char digest[32];
    int zstd;
    if (!f) return 0;
    if (!f->uploading) return fatal(c, NMZP_E_PROTOCOL, "the end of a transfer for a request that takes none");
    if (h->flags & NMZP_MORE) return fatal(c, NMZP_E_PROTOCOL, "the end of a transfer says more follows: the transfer is broken");
    v = nmzp_decode(pl->data, pl->len, NULL, 0);
    hash = nmzp_bin(nmzp_get(v, "sha256"), &hn);
    nmzp_get_int(v, "size", &size);
    nmzp_sha256_final(&f->sha, digest);
    if (!v || size < 0 || !hash || hn != 32) {
        nmzp_val_free(v);
        drop_upload(c, f, NMZP_E_BAD_REQUEST, "END needs {\"size\": int, \"sha256\": bin (32)}");
        return 0;
    }
    if ((uint64_t)size != f->got || (!f->zd && (uint64_t)size != f->size) || !nmzp_ct_equal(hash, digest, 32)) {
        char msg[200];
        snprintf(msg, sizeof msg, "the upload does not match its END (%llu bytes received, %lld in END, %llu announced, or "
                                  "another SHA-256)",
                 (unsigned long long)f->got, size, (unsigned long long)f->size);
        nmzp_val_free(v);
        drop_upload(c, f, NMZP_E_INTEGRITY, msg);
        return 0;
    }
    nmzp_val_free(v);
    if (f->body) { /* a request larger than a frame: its map is the REQUEST, of the head's operation */
        char err[300], msg[400];
        int nomem = 0;
        /* (round 6a: split-messages) a client that splits sends its requests past [limits]' values this way: bounded
         * by memory only, its depth by max_payload_depth (a stack guard) */
        nmzp_val *m = c->split ? nmzp_decode_joined(f->body_buf.data, f->body_buf.len, g_srv.cfg.max_payload_depth,
                                                    &nomem, err, sizeof err)
                               : nmzp_decode_ex(f->body_buf.data, f->body_buf.len, (uint64_t)g_srv.cfg.max_payload_values,
                                                g_srv.cfg.max_payload_depth, err, sizeof err);
        const char *op = nmzp_get_str(m, "op");
        nmzp_buf_free(&f->body_buf);
        if (!m && nomem) {
            drop_upload(c, f, NMZP_E_OUT_OF_MEMORY, err);
            return 0;
        }
        if (!m || !op || strcmp(op, f->rq.op)) {
            if (!m) snprintf(msg, sizeof msg, "the request cannot be read: %s", err);
            else snprintf(msg, sizeof msg, "the request's \"op\" is not its head's (%s)", f->rq.op);
            nmzp_val_free(m);
            drop_upload(c, f, NMZP_E_BAD_REQUEST, msg);
            return 0;
        }
        nmzp_val_free(f->rq.args);
        f->rq.args = m;
        f->body = 0;
        f->uploading = 0;
        start(c, f);
        return 0;
    }
    zstd = f->zd != NULL;
    if (f->zd) { /* the stream was whole: its frame ended, decoded to the announced size */
        int whole = nmzp_zdec_done(f->zd) && nmzp_zdec_out(f->zd) == f->size;
        nmzp_zdec_free(f->zd);
        f->zd = NULL;
        if (!whole) {
            char msg[200];
            snprintf(msg, sizeof msg, "the zstd stream ended early or decoded to another size (the upload announced %llu bytes)",
                     (unsigned long long)f->size);
            drop_upload(c, f, NMZP_E_INTEGRITY, msg);
            return 0;
        }
    }
    close_file(f, 0); /* all its bytes are in the file */
    if (!f->resume && nmzp_get_str(f->rq.args, "sha256")) { /* a whole file: its SHA-256, when the request names it, is
                                                              * the stored bytes' (compressed: the decoded file's) */
        char hex[65];
        if (zstd) {
            if (file_sha256(f->ppath, hex)) hex[0] = '\0';
        } else {
            nmzp_hex(digest, 32, hex); /* the bytes received are the file */
        }
        if (strcmp(hex, nmzp_get_str(f->rq.args, "sha256"))) {
            plat_remove(f->ppath);
            drop_upload(c, f, NMZP_E_INTEGRITY, "the file is not the one the upload named (its SHA-256 differs)");
            return 0;
        }
    }
    if (f->resume) { /* the whole file, checked where it is */
        char hex[65];
        if (plat_file_size(f->ppath) != f->total || file_sha256(f->ppath, hex) || strcmp(hex, f->file_sha)) {
            partial_remove(f->project, f->u_name, f->name, f->file_sha, f->total, f->keep_on_disk);
            drop_upload(c, f, NMZP_E_INTEGRITY, "the file is not the one the upload named (its size or SHA-256 differs): "
                                                "upload it again from 0");
            return 0;
        }
        f->resume = 0;
    }
    if (!f->keep_on_disk) snprintf(f->rq.file, sizeof f->rq.file, "%s", f->ppath); /* the operation's; else for models.import */
    f->uploading = 0;
    start(c, f);
    return 0;
}

static int on_abort(conn *c, const nmzp_frame_head *h) {
    inflight *f = lookup(c, h->id);
    if (!f) return 0;
    if (f->uploading && f->resume) { /* given up */
        close_file(f, 1);
        partial_remove(f->project, f->u_name, f->name, f->file_sha, f->total, f->keep_on_disk);
    }
    if (f->uploading) drop_upload(c, f, NMZP_E_CANCELLED, "the upload was aborted");
    else f->rq.abort = 1; /* a stream or a subscription stops; a computation answers cancelled when it ends */
    return 0;
}

/* ------------------------------------------------------------ a connection */

static void serve(void *arg) {
    conn *c = (conn *)arg;
    nmzp_buf rx, pl;
    nmzp_frame_head h;
    int i;
    nmzp_buf_init(&rx);
    nmzp_buf_init(&pl);
    c->last_rx = nmzp_clock();
    if (handshake(c, &rx, &pl) == 0) {
        for (;;) {
            int r = read_frame(c, &rx, 0, &h, &pl), bad = 0;
            if (r <= 0) break;
            hold(c, 1);
            switch (h.type) {
            case NMZP_REQUEST: bad = on_request(c, &h, &pl); break;
            case NMZP_DATA: bad = on_data(c, &h, &pl); break;
            case NMZP_END: bad = on_end(c, &h, &pl); break;
            case NMZP_ABORT: bad = on_abort(c, &h); break;
            case NMZP_PING:
                if (pl.len > 64) bad = fatal(c, NMZP_E_PROTOCOL, "a PING of more than 64 bytes");
                else conn_send(c, NMZP_PONG, 0, h.id, pl.data, pl.len);
                break;
            case NMZP_PONG: break;
            default: {
                char msg[120];
                snprintf(msg, sizeof msg, "a %s frame from a client, or after the handshake",
                         nmzp_frame_name(h.type) ? nmzp_frame_name(h.type) : "?");
                bad = fatal(c, NMZP_E_PROTOCOL, msg);
            }
            }
            hold(c, 0);
            if (bad || c->dead) break;
        }
    }
    /* the end: requests stop, their threads finish, then the socket goes */
    plat_lock(&c->mu);
    c->ending = 1;
    plat_cond_broadcast(&c->cv);
    {
        inflight *f = c->reqs, *next;
        c->reqs = NULL;
        for (; f; f = next) {
            next = f->next;
            f->rq.abort = 1;
            f->linked = 0;
            c->n_inflight--;
            if (f->pf && !f->temp) { /* the link went during a resumable upload: its bytes stay on disk */
                close_file(f, 0);
                log_line(LOG_INFO, "upload", "session=%s dataset=%s held=%lld size=%lld message=%s", c->session, f->name,
                         f->offset + (long long)(f->zd ? nmzp_zdec_out(f->zd) : f->got), f->total,
                         log_quote("the connection went during the upload: its bytes are kept for a resume"));
            }
            if (!f->has_thread) { /* an upload that never ran */
                close_file(f, 1);
                nmzp_zdec_free(f->zd);
                nmzp_buf_free(&f->body_buf);
                nmzp_val_free(f->rq.args);
                if (f->rq.file[0]) plat_remove(f->rq.file);
                free(f);
            }
        }
    }
    for (i = 0; c->n_threads > 0; i++) {
        if (i == 20) nmzp_shutdown(c->s); /* after 2 s: a thread blocked in sending to a client that reads nothing */
        plat_cond_wait(&c->cv, &c->mu, 100);
    }
    plat_unlock(&c->mu);
    chat_conn_closed(c->session); /* its chat sessions end with it */
    log_line(LOG_INFO, "connection", "session=%s ip=%s user=%s message=%s", c->session, c->peer, log_quote(c->u.name),
             log_quote("closed"));
    nmzp_close_graceful(c->s, 500); /* the client reads the last frame before the connection goes */
    nmzp_buf_free(&rx);
    nmzp_buf_free(&pl);
    plat_cond_destroy(&c->cv);
    plat_mutex_destroy(&c->mu);
    plat_mutex_destroy(&c->send_mu);
    free(c->client);
    free(c);
    plat_lock(&g_mu);
    g_active--;
    plat_unlock(&g_mu);
}

static conn *new_conn(nmzp_socket s, const char *peer) {
    conn *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->s = s;
    snprintf(c->peer, sizeof c->peer, "%s", peer);
    snprintf(c->u.name, sizeof c->u.name, "-");
    plat_mutex_init(&c->send_mu);
    plat_mutex_init(&c->mu);
    plat_cond_init(&c->cv);
    c->max_in = (uint32_t)g_srv.cfg.max_frame_mb << 20;
    /* (any size: a stream's is 64-bit; past an int64, as much as the WELCOME's int carries) */
    c->msg_in = (uint64_t)config_mib(g_srv.cfg.max_message_mb);
    if (c->msg_in > (uint64_t)INT64_MAX) c->msg_in = (uint64_t)INT64_MAX;
    c->max_out = c->max_in;
    plat_lock(&g_mu);
    snprintf(c->session, sizeof c->session, "c%" PRId64, ++g_seq);
    plat_unlock(&g_mu);
    return c;
}

int conn_run(char *err, size_t errn) {
    nmzp_socket ls = nmzp_listen(CFG_TEXT(g_srv.cfg.bind), g_srv.cfg.port, g_srv.cfg.listen_backlog, &g_port, err, errn);
    double last_sweep = nmzp_clock(), last_gpu_check = nmzp_clock();
    long long i;
    if (ls == NMZP_NO_SOCKET) return -1;
    log_line(LOG_INFO, "listen", "address=%s port=%d protocol=%s", log_quote(CFG_TEXT(g_srv.cfg.bind)), g_port, NMZP_PROTOCOL);
    while (!g_srv.stop) {
        char peer[64];
        int timed_out = 0, busy;
        nmzp_socket s = nmzp_accept(ls, 500, &timed_out, peer, sizeof peer);
        conn *c;
        if (nmzp_clock() - last_gpu_check > g_srv.cfg.idle_check_s) { /* the GPU's idle release ([compute] idle_check_s) */
            work_gpu_idle_check();
            mcache_idle_check(); /* the model cache's idle release */
            chat_sweep(nmzp_clock()); /* chat sessions unused for [chat] idle_minutes */
            last_gpu_check = nmzp_clock();
        }
        if (nmzp_clock() - last_sweep > g_srv.cfg.sweep_s) { /* ([storage] sweep_s) */
            store_sweep(nmzp_now());
            partial_sweep(nmzp_now());
            colls_sweep(nmzp_clock()); /* (round 6d) collections unused for [collections] idle_minutes closed */
            jobs_sweep(nmzp_now());
            last_sweep = nmzp_clock();
        }
        if (s == NMZP_NO_SOCKET) continue;
        plat_lock(&g_mu);
        busy = g_active >= g_srv.cfg.max_connections;
        if (!busy) g_active++;
        plat_unlock(&g_mu);
        if (busy) { /* §2: an ERROR instead of the greeting */
            nmzp_buf b;
            nmzp_buf_init(&b);
            nmzp_error_payload(&b, NMZP_E_TOO_MANY_CONNECTIONS, "the server is at its connection limit; try again later",
                               NULL, 0);
            {
                nmzp_buf f;
                nmzp_buf_init(&f);
                nmzp_frame_put(&f, NMZP_ERROR, 0, 0, b.data, b.len);
                nmzp_send_all(s, f.data, f.len);
                nmzp_buf_free(&f);
            }
            nmzp_buf_free(&b);
            nmzp_close_graceful(s, 200);
            log_line(LOG_WARN, "connection", "ip=%s error=too_many_connections", peer);
            continue;
        }
        if (!(c = new_conn(s, peer)) || plat_thread_detached(serve, c)) {
            if (c) {
                plat_cond_destroy(&c->cv);
                plat_mutex_destroy(&c->mu);
                plat_mutex_destroy(&c->send_mu);
                free(c);
            }
            nmzp_close(s);
            plat_lock(&g_mu);
            g_active--;
            plat_unlock(&g_mu);
        }
    }
    nmzp_close(ls);
    for (i = 0; i < 10LL * g_srv.cfg.shutdown_wait_s; i++) { /* let the connections say goodbye and finish
                                                                  * ([network] shutdown_wait_s) */
        int n;
        plat_lock(&g_mu);
        n = g_active;
        plat_unlock(&g_mu);
        if (!n) break;
        nmzp_sleep_ms(100);
    }
    return 0;
}
