/* chat.c — chat sessions (capability chat, PROTOCOL §12.5): a text model loaded for one connection with its
 * generation session (the KV cache), kept between turns so a turn encodes only its new text. A session ends with
 * chat.close, when its connection closes, or after [chat] idle_minutes unused; a user has at most
 * [chat] sessions_per_user at once. A session computes on the device chat.open chose, where its model and cache
 * stay between turns; one on the GPU holds the GPU until it ends (work_gpu_hold: no idle release meanwhile). The
 * table holds the sessions; a turn takes its session out of it (busy) while it generates, so closing one waits for
 * nothing and frees nothing in use. */
#include "server.h"

#include <stdlib.h>
#include <string.h>

typedef struct chat_session {
    char id[33], conn[24], user[NAME_N]; /* a user name (2.3.0: of any length the file system takes, PROTOCOL §1; it was cut at 63) */
    char device[8]; /* "cpu" or "cuda": every turn computes there */
    int driver;     /* the GPU driver chat.open asked for (nmz_gpu_driver), -1: the server's */
    int holds_gpu;  /* counted in work_gpu_hold until it is freed */
    nmz_net *net;
    nmz_gen_session *gen;
    double last;  /* when it was last used (nmzp_clock) */
    int busy;     /* a turn is generating */
    int closed;   /* closed while busy: freed when the turn ends */
    struct chat_session *gone_next; /* close_where's list of those to free */
} chat_session;

static chat_session **g_chats;
static size_t g_nchats, g_capchats; /* (2.3.0: size_t; they were int) */
static plat_mutex g_cmu = PLAT_MUTEX_INIT;

static void session_free(chat_session *s) {
    if (!s) return;
    nmz_gen_session_free(s->gen);
    nmz_net_free(s->net); /* its device memory too: tensors free through their own backend, on any thread */
    if (s->holds_gpu) work_gpu_hold(-1);
    free(s);
}

/* remove entry i (lock held); the session is returned for the caller to free outside the lock */
static chat_session *take_at(size_t i) {
    chat_session *s = g_chats[i];
    g_chats[i] = g_chats[--g_nchats];
    return s;
}

int chat_open(const char *conn, const char *owner, nmz_net *net, const char *device, int driver, char *id, size_t idn,
              api_error *e) {
    chat_session *s;
    unsigned char r[16];
    size_t i;
    int64_t mine = 0, limit = g_srv.cfg.chat_sessions_per_user;
    if (!(s = calloc(1, sizeof *s))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    if (nmz_gen_session_new(net, &s->gen) != NMZ_OK) {
        free(s);
        return api_fail(e, NMZP_E_INTERNAL, "chat: %s", nmz_last_error());
    }
    s->net = net;
    snprintf(s->device, sizeof s->device, "%s", device);
    s->driver = driver;
    nmzp_random(r, sizeof r);
    nmzp_hex(r, sizeof r, s->id);
    snprintf(s->conn, sizeof s->conn, "%s", conn);
    snprintf(s->user, sizeof s->user, "%s", owner);
    s->last = nmzp_clock();
    plat_lock(&g_cmu);
    for (i = 0; i < g_nchats; i++) mine += !strcmp(g_chats[i]->user, owner);
    if (mine >= limit) {
        plat_unlock(&g_cmu);
        s->net = NULL; /* the caller's */
        session_free(s);
        return api_fail(e, NMZP_E_QUOTA_EXCEEDED,
                        "you have %" PRId64 " chat sessions open, the most this server allows ([chat] sessions_per_user = %" PRId64 "): "
                        "end one (chat.close) first",
                        mine, limit);
    }
    if (g_nchats == g_capchats) {
        size_t cap = g_capchats ? 2 * g_capchats : 16;
        chat_session **p = cap <= SIZE_MAX / sizeof *p ? realloc(g_chats, cap * sizeof *p) : NULL;
        if (!p) {
            plat_unlock(&g_cmu);
            s->net = NULL;
            session_free(s);
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        }
        g_chats = p;
        g_capchats = cap;
    }
    g_chats[g_nchats++] = s;
    if (!strcmp(device, "cuda")) { /* counted before anything can close it */
        s->holds_gpu = 1;
        work_gpu_hold(1);
    }
    plat_unlock(&g_cmu);
    snprintf(id, idn, "%s", s->id);
    log_line(LOG_INFO, "chat", "session=%s user=%s chat=%s device=%s message=%s", conn, log_quote(owner), s->id, device,
             log_quote("opened"));
    return 0;
}

/* the session `id` of this connection, marked busy: NULL with the error set */
static chat_session *find(const char *id, const char *conn, api_error *e) {
    size_t i;
    for (i = 0; i < g_nchats; i++)
        if (!strcmp(g_chats[i]->id, id) && !strcmp(g_chats[i]->conn, conn)) return g_chats[i];
    api_fail(e, NMZP_E_NOT_FOUND, "no chat session '%s' on this connection (it ended: chat.close, idle for [chat] "
                                  "idle_minutes, or another connection opened it)",
             id);
    return NULL;
}

chat_session *chat_take(const char *id, const char *conn, nmz_net **net, nmz_gen_session **gen, api_error *e) {
    chat_session *s;
    plat_lock(&g_cmu);
    s = find(id, conn, e);
    if (s && s->busy) {
        api_fail(e, NMZP_E_CONFLICT, "chat session '%s' is answering a turn: one turn at a time", id);
        s = NULL;
    }
    if (s) {
        s->busy = 1;
        *net = s->net;
        *gen = s->gen;
    }
    plat_unlock(&g_cmu);
    return s;
}

const char *chat_device(const chat_session *s) { return s->device; } /* set once, at chat.open */
int chat_driver(const chat_session *s) { return s->driver; }

void chat_give_back(chat_session *s) {
    int closed;
    plat_lock(&g_cmu);
    s->busy = 0;
    s->last = nmzp_clock();
    closed = s->closed;
    plat_unlock(&g_cmu);
    if (closed) session_free(s); /* closed while it answered: already out of the table */
}

/* out of the table, and freed now or (busy) when its turn ends; lock held */
static chat_session *unlink_session(size_t i) {
    chat_session *s = take_at(i);
    if (s->busy) {
        s->closed = 1;
        return NULL;
    }
    return s;
}

int chat_close(const char *id, const char *conn, api_error *e) {
    chat_session *s, *gone = NULL;
    size_t i;
    plat_lock(&g_cmu);
    if (!(s = find(id, conn, e))) {
        plat_unlock(&g_cmu);
        return -1;
    }
    for (i = 0; i < g_nchats && g_chats[i] != s; i++) {
    }
    gone = unlink_session(i);
    plat_unlock(&g_cmu);
    log_line(LOG_INFO, "chat", "session=%s chat=%s message=%s", conn, id, log_quote("closed"));
    session_free(gone);
    return 0;
}

/* every session of `conn` (closed), or (conn NULL) every one unused since before `idle_before` */
static void close_where(const char *conn, double idle_before, const char *why) {
    chat_session *gone = NULL, *g; /* (2.3.0: a list; it was 64 at a time) */
    size_t i;
    plat_lock(&g_cmu);
    for (i = 0; i < g_nchats;) {
        chat_session *s = g_chats[i];
        if ((conn && !strcmp(s->conn, conn)) || (!conn && !s->busy && s->last < idle_before)) {
            log_line(LOG_INFO, "chat", "session=%s chat=%s message=%s", s->conn, s->id, log_quote(why));
            if ((g = unlink_session(i))) {
                g->gone_next = gone;
                gone = g;
            }
            continue; /* the last entry moved to i */
        }
        i++;
    }
    plat_unlock(&g_cmu);
    while ((g = gone)) { /* freed outside the lock */
        gone = g->gone_next;
        session_free(g);
    }
}

void chat_conn_closed(const char *conn) { close_where(conn, 0, "its connection closed"); }

void chat_sweep(double now) {
    if (g_srv.cfg.chat_idle_minutes > 0) close_where(NULL, now - 60.0 * g_srv.cfg.chat_idle_minutes, "idle");
}
