/* integration.c — the server as a separate process, on a random port:
 *
 *   server_it --server PATH [--conformance PATH] --dir DIR [--gpu]
 *
 *   1. start it with known tokens (a train and a read-only one)
 *   2. the protocol's conformance suite against it (when given)
 *   3. malformed input (bytes that are not frames, HTTP, a huge frame, a
 *      slow handshake, random bytes, an oversized model): an ERROR frame or
 *      a closed connection, never a crash
 *   4. many clients at once; many requests in flight on one connection;
 *      jobs at once (never more than max_concurrent running); cancelling
 *      a queued job
 *   5. a restart: server models and datasets survive, client models do
 *      not; an older store (descriptions in JSON) is described afresh
 *   6. the structured log: a line per connection, request and job event
 *   7. fuzz: mutated frames (requests of every operation, uploads, pings,
 *      aborts, hellos) against the live server — NMZS_FUZZ=N (default
 *      300; CI's sanitizer builds send more) — then it must still answer
 *   --gpu: jobs on the GPU (exit 77 = skipped when the server has none) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz.h"
#include "nmzp.h"
#include "nmzp_json.h"
#include "plat.h"
#include "proc.h"

#if !defined(_WIN32)
#include <dirent.h>
#include <sys/stat.h>
#else
#include <windows.h>
#include <aclapi.h>
#undef small /* rpcndr.h's macro (char): a name the tests use */
#endif

static int g_fails, g_checks;
static char g_dir[1024], g_server[1024], g_conf[1024], g_port_file[1100], g_log[1100];
static int g_port;
static const char *g_admin = "it-admin-token-0123456789abcdef";
static const char *g_reader = "it-reader-token-0123456789abcdef";
static const char *g_long_reader = "it-long-reader-token-0123456789ab"; /* (a reader of a 250-character name) */
static proc g_proc;

#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        g_checks++;                                                                                                    \
        if (!(cond)) {                                                                                                 \
            g_fails++;                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                       \
            fprintf(stderr, __VA_ARGS__);                                                                              \
            fputc('\n', stderr);                                                                                       \
        }                                                                                                              \
    } while (0)

static void path_in(char *out, size_t n, const char *name) { plat_join(out, n, g_dir, name); }

static const char *g_extra2; /* a second --set KEY=VALUE for the next starts (NULL: none) */

static int start_server(const char *extra_key, const char *extra_value) {
    char models[1100], sets[1100], tokens[1100];
    const char *argv[40];
    int a = 0, i;
    path_in(models, sizeof models, "models");
    path_in(sets, sizeof sets, "datasets");
    path_in(tokens, sizeof tokens, "tokens.conf");
    plat_remove(g_port_file);
    argv[a++] = g_server;
    argv[a++] = "--port";
    argv[a++] = "0";
    argv[a++] = "--port-file";
    argv[a++] = g_port_file;
    argv[a++] = "--models-dir";
    argv[a++] = models;
    argv[a++] = "--datasets-dir";
    argv[a++] = sets;
    argv[a++] = "--tokens-file";
    argv[a++] = tokens;
    argv[a++] = "--log-file";
    argv[a++] = g_log;
    { /* every file of the server's in the test's directory, none in the state directory */
        static char acc[1200], jobs[1200], audit[1200], p1[1100], p2[1100], p3[1100];
        path_in(p1, sizeof p1, "accounts.json");
        path_in(p2, sizeof p2, "jobs");
        path_in(p3, sizeof p3, "audit.log");
        snprintf(acc, sizeof acc, "auth.accounts_file=%s", p1);
        snprintf(jobs, sizeof jobs, "jobs.dir=%s", p2);
        snprintf(audit, sizeof audit, "logging.audit_file=%s", p3);
        argv[a++] = "--set";
        argv[a++] = acc;
        argv[a++] = "--set";
        argv[a++] = jobs;
        argv[a++] = "--set";
        argv[a++] = audit;
    }
    argv[a++] = "--set";
    argv[a++] = "jobs.max_concurrent=2";
    argv[a++] = "--set";
    argv[a++] = "jobs.split_rows=50"; /* a plan's parts: 50 rows (t_plans) */
    argv[a++] = "--set";
    argv[a++] = "network.handshake_timeout_s=2";
    argv[a++] = "--set";
    argv[a++] = "network.idle_timeout_s=10";
    argv[a++] = "--set";
    argv[a++] = "limits.max_frame_mb=1";
    argv[a++] = "--set";
    argv[a++] = "limits.max_message_mb=4";
    if (!extra_key || strcmp(extra_key, "compute.max_ram_mb")) { /* the room it computes in, whatever the machine
                                                                  * has free: the same refusals everywhere */
        argv[a++] = "--set";
        argv[a++] = "compute.max_ram_mb=2048";
    }
    if (extra_key) {
        static char kv[200];
        snprintf(kv, sizeof kv, "%s=%s", extra_key, extra_value);
        argv[a++] = "--set";
        argv[a++] = kv;
    }
    if (g_extra2) {
        argv[a++] = "--set";
        argv[a++] = g_extra2;
    }
    argv[a] = NULL;
    {
        char out[1100];
        path_in(out, sizeof out, "server.out");
        if (proc_start(&g_proc, argv, out)) return -1;
    }
    for (i = 0; i < 1200; i++) { /* 60 s for the port file (a first start after a reboot reads its folder cold) */
        size_t n;
        char *t = plat_read_file(g_port_file, 64, &n);
        if (t) {
            g_port = atoi(t);
            free(t);
            if (g_port > 0) return 0;
        }
        if (proc_wait(&g_proc, 50, NULL) == 0) return -1; /* it exited */
    }
    proc_kill(&g_proc); /* not left running past the test (it would hold ctest's output until its timeout) */
    return -1;
}

/* --------------------------------------------------------- requests */

typedef struct req {
    nmzp_buf b;
    nmzp_mw w;
} req;

static nmzp_mw *begin(req *r, const char *op) {
    nmzp_buf_init(&r->b);
    nmzp_mw_init(&r->w, &r->b);
    nmzp_mw_map(&r->w);
    nmzp_mw_kstr(&r->w, "op", op);
    return &r->w;
}

/* models.create's fields of a text model: input "text" and its layers (NULL-terminated); with "dataset" the
 * vocabulary is that dataset's characters, so the output's number is their count */
static void text_layers(req *r, const char *const *layers) {
    int i;
    nmzp_mw_kstr(&r->w, "input", "text");
    nmzp_mw_key(&r->w, "layers");
    nmzp_mw_arr(&r->w);
    for (i = 0; layers[i]; i++) nmzp_mw_str(&r->w, layers[i]);
    nmzp_mw_end_arr(&r->w);
}

/* a character Transformer for the prose dataset it-prose (18 characters) */
static const char *const k_prose_gpt[] = {"128", "32:embed", "32:heads=4", "32:heads=4", "18:out", NULL};

/* (round 6a) 1: call() is a client of round 5e or older, whose HELLO has no "split": nothing goes split to it */
static int g_old_client;

/* one request on a connection of its own: 0 = answered (*v), 1 = an ERROR (e), -1 = no connection */
static int call(const char *token, req *r, nmzp_val **v, nmzp_error *e) {
    nmzp_client c;
    int rc;
    nmzp_error tmp = {0};
    if (!e) e = &tmp;
    nmzp_mw_end_map(&r->w);
    nmzp_client_init(&c, "127.0.0.1", g_port, token);
    nmzp_client_program(&c, "server_it", NULL);
    if (g_old_client) c.split_in = 0;
    c.timeout_ms = 120000;
    rc = nmzp_call(&c, &r->b, v, e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r->b);
    nmzp_error_clear(&tmp);
    return rc;
}

/* the error's name, "ok", or "connection" */
static const char *result(const char *token, req *r) {
    static char out[8][40];
    static int k;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    int rc = call(token, r, &v, &e);
    nmzp_val_free(v);
    k = (k + 1) % 8;
    snprintf(out[k], sizeof out[k], "%s", rc == 0 ? "ok" : e.name);
    nmzp_error_clear(&e);
    return out[k];
}

static nmzp_val *get(const char *op, const char *key, const char *value) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, op);
    if (key) nmzp_mw_kstr(&r.w, key, value);
    if (call(g_admin, &r, &v, NULL) != 0) {
        nmzp_val_free(v);
        return NULL;
    }
    return v;
}

static const char *upload(const char *token, const char *op, const char *name, const char *format, const void *data,
                          size_t n, const char *save) {
    req r;
    nmzp_client c;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    static char out[40];
    int rc;
    begin(&r, op);
    nmzp_mw_kstr(&r.w, "name", name);
    if (format) nmzp_mw_kstr(&r.w, "format", format);
    if (save) nmzp_mw_kstr(&r.w, "save", save);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)n);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, token);
    rc = nmzp_call_upload_mem(&c, &r.b, data, n, &v, &e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_val_free(v);
    snprintf(out, sizeof out, "%s", rc == 0 ? "ok" : e.name);
    nmzp_error_clear(&e);
    return out;
}

static int server_alive(void) {
    nmzp_val *v = get("health", NULL, NULL);
    int ok = v && nmzp_get_str(v, "status");
    nmzp_val_free(v);
    return ok;
}

static void remove_in(const char *name, void *dir) {
    char full[1200];
    if (!plat_join(full, sizeof full, (const char *)dir, name)) plat_remove(full);
}

/* -------------------------------------------------------- raw frames */

/* a connection, its greeting read (handshake = 1: and the handshake done, as the admin) */
static nmzp_socket open_raw(int handshake, nmzp_client *c) {
    char err[200];
    if (handshake) {
        nmzp_client_init(c, "127.0.0.1", g_port, g_admin);
        if (nmzp_client_connect(c, NULL)) return NMZP_NO_SOCKET;
        return c->sock;
    }
    {
        nmzp_socket s = nmzp_connect("127.0.0.1", g_port, 3000, err, sizeof err);
        unsigned char buf[4096];
        size_t got = 0, want = NMZP_FRAME_HEADER;
        double end = nmzp_clock() + 3;
        /* the whole greeting, however the segments arrive: its header, then its length */
        while (s != NMZP_NO_SOCKET && got < want && got < sizeof buf && nmzp_clock() < end) {
            long k = nmzp_recv(s, buf + got, want - got, 500);
            if (k == -2) continue;
            if (k <= 0) break;
            got += (size_t)k;
            if (got == NMZP_FRAME_HEADER && want == NMZP_FRAME_HEADER) {
                nmzp_frame_head h;
                nmzp_head_decode(buf, &h);
                want = NMZP_FRAME_HEADER + (h.length < sizeof buf - NMZP_FRAME_HEADER ? h.length : 0);
            }
        }
        return s;
    }
}

/* the name of the first ERROR the server sends within ms ("" = none, "closed") */
static const char *first_error(nmzp_socket s, int ms) {
    static char name[40];
    nmzp_buf rx;
    double end = nmzp_clock() + ms / 1000.0;
    nmzp_buf_init(&rx);
    name[0] = '\0';
    while (nmzp_clock() < end) {
        char tmp[8192];
        nmzp_frame_head h;
        const unsigned char *p;
        size_t used;
        int code, r = nmzp_frame_next(rx.data ? rx.data : "", rx.len, 0x7fffffffu, &h, &p, &used, &code);
        long k;
        if (r == 1) {
            if (h.type == NMZP_ERROR) {
                nmzp_val *v = nmzp_decode(p, h.length, NULL, 0);
                snprintf(name, sizeof name, "%s", nmzp_get_str(v, "name") ? nmzp_get_str(v, "name") : "?");
                nmzp_val_free(v);
                break;
            }
            nmzp_buf_consume(&rx, used);
            continue;
        }
        k = nmzp_recv(s, tmp, sizeof tmp, 200);
        if (k == -2) continue;
        if (k <= 0) {
            snprintf(name, sizeof name, "closed");
            break;
        }
        nmzp_buf_add(&rx, tmp, (size_t)k);
    }
    nmzp_buf_free(&rx);
    return name;
}

/* the next whole frame on s within ms: 1 = its head in *h and its payload in *pl, 0 = none */
static int raw_frame(nmzp_socket s, nmzp_buf *rx, int ms, nmzp_frame_head *h, nmzp_buf *pl) {
    double end = nmzp_clock() + ms / 1000.0;
    while (nmzp_clock() < end) {
        char tmp[8192];
        const unsigned char *p;
        size_t used;
        int code, r = nmzp_frame_next(rx->data ? rx->data : "", rx->len, 0x7fffffffu, h, &p, &used, &code);
        long k;
        if (r == 1) {
            nmzp_buf_clear(pl);
            nmzp_buf_add(pl, p, h->length);
            nmzp_buf_consume(rx, used);
            return 1;
        }
        if (r < 0) return 0;
        k = nmzp_recv(s, tmp, sizeof tmp, 200);
        if (k == -2) continue;
        if (k <= 0) return 0;
        nmzp_buf_add(rx, tmp, (size_t)k);
    }
    return 0;
}

/* --------------------------------------------------------------- tests */

/* a handshake as the admin whose HELLO carries the given minor; out: WELCOME's and health's "protocol" */
static void hello_as(int minor, const char *client, const char *version, char welcome[16], char health[16]) {
    char err[200];
    nmzp_socket s = nmzp_connect("127.0.0.1", g_port, 3000, err, sizeof err);
    nmzp_buf rx, pl, hello;
    nmzp_frame_head h;
    nmzp_val *g = NULL, *v = NULL;
    welcome[0] = health[0] = '\0';
    nmzp_buf_init(&rx);
    nmzp_buf_init(&pl);
    nmzp_buf_init(&hello);
    if (s != NMZP_NO_SOCKET && raw_frame(s, &rx, 3000, &h, &pl) && h.type == NMZP_GREETING && pl.len > NMZP_PREFIX &&
        (g = nmzp_decode(pl.data + NMZP_PREFIX, pl.len - NMZP_PREFIX, NULL, 0)) != NULL) {
        size_t nn = 0;
        const unsigned char *ns = nmzp_bin(nmzp_get(g, "nonce"), &nn);
        unsigned char pre[NMZP_PREFIX], key[32], kid[8], nc[32], proof[32];
        nmzp_mw w;
        memset(nc, 7, sizeof nc);
        nmzp_auth_key(g_admin, strlen(g_admin), key);
        nmzp_auth_key_id(key, kid);
        if (ns && nn == 32) nmzp_auth_proof(key, 0, ns, nc, proof);
        nmzp_prefix_put(pre, NMZP_PROTOCOL_MAJOR, minor);
        nmzp_buf_add(&hello, pre, sizeof pre);
        nmzp_mw_init(&w, &hello);
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "client", client);
        nmzp_mw_kstr(&w, "version", version);
        nmzp_mw_kstr(&w, "auth", "hmac-sha256");
        nmzp_mw_kbin(&w, "nonce", nc, 32);
        nmzp_mw_kbin(&w, "key_id", kid, 8);
        nmzp_mw_kbin(&w, "proof", proof, 32);
        nmzp_mw_end_map(&w);
        if (ns && nn == 32 && !nmzp_mw_done(&w) && !nmzp_frame_send(s, NMZP_HELLO, 0, 0, hello.data, hello.len) &&
            raw_frame(s, &rx, 3000, &h, &pl) && h.type == NMZP_WELCOME && (v = nmzp_decode(pl.data, pl.len, NULL, 0))) {
            snprintf(welcome, 16, "%s", nmzp_get_str(v, "protocol") ? nmzp_get_str(v, "protocol") : "?");
            nmzp_val_free(v);
            nmzp_buf_clear(&hello);
            nmzp_mw_init(&w, &hello);
            nmzp_mw_map(&w);
            nmzp_mw_kstr(&w, "op", "health");
            nmzp_mw_end_map(&w);
            if (!nmzp_mw_done(&w) && !nmzp_frame_send(s, NMZP_REQUEST, 0, 1, hello.data, hello.len) &&
                raw_frame(s, &rx, 3000, &h, &pl) && h.type == NMZP_RESPONSE &&
                (v = nmzp_decode(pl.data, pl.len, NULL, 0)) != NULL) {
                snprintf(health, 16, "%s", nmzp_get_str(v, "protocol") ? nmzp_get_str(v, "protocol") : "?");
                nmzp_val_free(v);
            }
        }
    }
    nmzp_val_free(g);
    nmzp_buf_free(&rx);
    nmzp_buf_free(&pl);
    nmzp_buf_free(&hello);
    if (s != NMZP_NO_SOCKET) nmzp_close(s);
}

static void hello_minor(int minor, char welcome[16], char health[16]) {
    hello_as(minor, "integration", "0", welcome, health);
}

/* the version both sides speak: the smaller minor (§5.4), said by WELCOME, health and server.info */
static void t_protocol_version(void) {
    char welcome[16], health[16], agreed[16];
    nmzp_client c;
    nmzp_val *v;
    hello_minor(0, welcome, health); /* a 1.0 client, as NeuroMZ 2.0's */
    CHECK(!strcmp(welcome, "1.0") && !strcmp(health, "1.0"), "a 1.0 hello: WELCOME says '%s', health '%s'", welcome,
          health);
    hello_minor(NMZP_PROTOCOL_MINOR + 1, welcome, health); /* a later minor is spoken at the server's */
    CHECK(!strcmp(welcome, NMZP_PROTOCOL) && !strcmp(health, NMZP_PROTOCOL), "a 1.%d hello: '%s', '%s'",
          NMZP_PROTOCOL_MINOR + 1, welcome, health);
    if (open_raw(1, &c) != NMZP_NO_SOCKET) {
        snprintf(agreed, sizeof agreed, "%d.%d", c.major, c.minor);
        CHECK(!strcmp(agreed, NMZP_PROTOCOL), "this client and server agree on %s", agreed);
        nmzp_client_free(&c);
    } else
        CHECK(0, "the handshake failed");
    v = get("server.info", NULL, NULL);
    CHECK(v && nmzp_get_str(v, "protocol") && !strcmp(nmzp_get_str(v, "protocol"), NMZP_PROTOCOL),
          "server.info says protocol %s", v && nmzp_get_str(v, "protocol") ? nmzp_get_str(v, "protocol") : "?");
    nmzp_val_free(v);
    printf("protocol: a 1.0 hello speaks 1.0, this client %s\n", NMZP_PROTOCOL);
}

static void t_malformed(void) {
    nmzp_client c;
    nmzp_socket s;
    unsigned char h[NMZP_FRAME_HEADER];
    char *big;
    size_t i;
    /* bytes that are not a frame where the HELLO belongs */
    s = open_raw(0, &c);
    nmzp_send_all(s, "GARBAGE GARBAGE\r\n", 17); /* a header that announces 1.1 GB */
    CHECK(!strcmp(first_error(s, 5000), "frame_too_large"), "garbage instead of a hello");
    nmzp_close(s);
    s = open_raw(0, &c);
    nmzp_send_all(s, "GET / HTTP/1.1\r\nHost: x\r\n\r\n", 27);
    CHECK(!strcmp(first_error(s, 5000), "protocol_error"), "an HTTP request");
    nmzp_close(s);
    /* a slow client: half a hello, then silence past the handshake timeout (2 s) */
    s = open_raw(0, &c);
    nmzp_head_encode(h, NMZP_HELLO, 0, 0, 100);
    nmzp_send_all(s, h, 6);
    CHECK(!strcmp(first_error(s, 6000), "timeout"), "a slow handshake gets timeout");
    nmzp_close(s);
    /* a frame of 4 GiB announced after the handshake */
    if ((s = open_raw(1, &c)) != NMZP_NO_SOCKET) {
        nmzp_head_encode(h, NMZP_REQUEST, 0, 1, 0xffffffffu);
        nmzp_send_all(s, h, sizeof h);
        CHECK(!strcmp(first_error(s, 5000), "frame_too_large"), "a 4 GiB frame");
        nmzp_client_free(&c);
    }
    /* random bytes, before and after the handshake */
    big = malloc(40000);
    for (i = 0; i < 40000; i++) big[i] = (char)(i * 7919 % 251);
    s = open_raw(0, &c);
    nmzp_send_all(s, big, 40000);
    nmzp_close(s);
    if ((s = open_raw(1, &c)) != NMZP_NO_SOCKET) {
        nmzp_send_all(s, big, 40000);
        first_error(s, 2000);
        nmzp_client_free(&c);
    }
    free(big);
    { /* a model is measured before the library allocates anything: one beyond the memory available is refused
       * with what it needs and what is available (twelve layers of 46000 x 46000: about 380 GiB with their gradients
       * and moments, past the 2 GiB the server computes in here), an absurd one
       * as too large, never wrapped */
        req r;
        nmzp_error e = {0};
        nmzp_val *v = NULL;
        int k;
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-huge");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "2");
        for (k = 0; k < 13; k++) nmzp_mw_str(&r.w, "46000:relu");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_end_arr(&r.w);
        CHECK(call(g_admin, &r, &v, &e) == 1 && !strcmp(e.name, "out_of_memory") && strstr(nmzp_error_message(&e), "GiB of memory;") &&
                  strstr(nmzp_error_message(&e), "is available"),
              "a model beyond the memory available: %s %s", e.name, nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-huge");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "2");
        nmzp_mw_str(&r.w, "100000000:relu");
        nmzp_mw_str(&r.w, "100000000:relu");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_end_arr(&r.w);
        /* (2.3.0) measured as any model, never wrapped: sizes are 64-bit, the memory check is the only guard (it was
         * invalid_argument, past the library's 2^31 elements) */
        CHECK(call(g_admin, &r, &v, &e) == 1 && !strcmp(e.name, "out_of_memory") &&
                  strstr(nmzp_error_message(&e), "GiB of memory;") && strstr(nmzp_error_message(&e), "is available"),
              "an absurd model: %s %s", e.name, nmzp_error_message(&e));
        nmzp_val_free(v);
        begin(&r, "models.describe");
        nmzp_mw_kstr(&r.w, "name", "it-huge");
        CHECK(!strcmp(result(g_admin, &r), "not_found"), "a refused model is not stored");
        nmzp_error_clear(&e);
    }
    { /* a request over the frame limit (1 MiB here) travels as a stream of its map, up to max_message (4 MiB
       * here); a larger one is refused before it is sent */
        req r;
        nmzp_val *v = NULL;
        nmzp_error e = {0};
        size_t k, n = 0;
        float *x = malloc(1200000 * sizeof *x);
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", "it-xor");
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < 80000; k++) { /* 80000 samples of two float64: 1.5 MB in 240000 values (at most 262144) */
            nmzp_mw_arr(&r.w);
            nmzp_mw_float(&r.w, 0.5);
            nmzp_mw_float(&r.w, 0.5);
            nmzp_mw_end_arr(&r.w);
        }
        nmzp_mw_end_arr(&r.w);
        CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_bin(nmzp_get(v, "outputs"), &n) && n == 320000,
              "a request over max_frame is answered: %s, %zu bytes of outputs", v ? "answered" : nmzp_error_message(&e), n);
        nmzp_val_free(v);
        CHECK(x != NULL, "memory for the next request");
        if (x) {
            for (k = 0; k < 1200000; k++) x[k] = 0.5f;
            begin(&r, "models.predict");
            nmzp_mw_kstr(&r.w, "name", "it-xor");
            nmzp_mw_key(&r.w, "inputs");
            nmzp_mw_f32(&r.w, x, 1200000); /* 4.8 MB */
            g_old_client = 1; /* (round 6a) a client that does not split: max_message holds for it */
            CHECK(!strcmp(result(g_admin, &r), "payload_too_large"), "a request over max_message");
            g_old_client = 0;
            begin(&r, "models.predict"); /* (round 6a) one that does: split, taken whatever max_message says */
            nmzp_mw_kstr(&r.w, "name", "it-xor");
            nmzp_mw_key(&r.w, "inputs");
            nmzp_mw_f32(&r.w, x, 1200000);
            n = 0;
            CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_bin(nmzp_get(v, "outputs"), &n) && n == 2400000,
                  "a request over max_message, split: answered (%s, %zu bytes of outputs)",
                  v ? "answered" : nmzp_error_message(&e), n);
            nmzp_val_free(v);
            v = NULL;
        }
        free(x);
        nmzp_error_clear(&e);
    }
    CHECK(server_alive(), "the server survived the malformed input");
}

typedef struct load_arg {
    int ok, n;
    char why[80]; /* the first failure */
} load_arg;

/* one request of a worker thread: 1 = answered; else its error into why (once). Threads
 * do not use result(), whose strings live in a buffer they would share. */
static int hammer_one(const char *token, req *r, const char *what, load_arg *a) {
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    int rc = call(token, r, &v, &e);
    nmzp_val_free(v);
    if (rc != 0 && !a->why[0]) snprintf(a->why, sizeof a->why, "%s: %.40s %.20s", what, e.name, nmzp_error_message(&e));
    nmzp_error_clear(&e);
    return rc == 0;
}

static void hammer(void *arg) {
    load_arg *a = (load_arg *)arg;
    int i;
    for (i = 0; i < a->n; i++) {
        req r;
        begin(&r, "server.capabilities");
        a->ok += hammer_one(g_admin, &r, "capabilities", a);
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", "it-xor");
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_arr(&r.w);
        nmzp_mw_arr(&r.w);
        nmzp_mw_int(&r.w, 0);
        nmzp_mw_int(&r.w, 1);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_arr(&r.w);
        nmzp_mw_int(&r.w, 1);
        nmzp_mw_int(&r.w, 1);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_end_arr(&r.w);
        a->ok += hammer_one(g_reader, &r, "predict", a);
    }
}

static void t_concurrent_clients(void) {
    plat_thread t[8];
    load_arg a[8];
    int i, ok = 0;
    const char *why = "";
    for (i = 0; i < 8; i++) {
        a[i].ok = 0;
        a[i].n = 15;
        a[i].why[0] = '\0';
        plat_thread_start(&t[i], hammer, &a[i]);
    }
    for (i = 0; i < 8; i++) {
        plat_thread_join(&t[i]);
        ok += a[i].ok;
        if (a[i].why[0] && !why[0]) why = a[i].why;
    }
    CHECK(ok == 8 * 15 * 2, "%d of %d concurrent requests succeeded (%s)", ok, 8 * 15 * 2, why);
}

/* eight requests in flight on one connection, all answered, each once */
static void t_inflight(void) {
    nmzp_client c;
    nmzp_frame f;
    int got[9] = {0}, n = 0, i;
    if (open_raw(1, &c) == NMZP_NO_SOCKET) {
        CHECK(0, "connect: %s", c.err);
        return;
    }
    for (i = 1; i <= 8; i++) {
        req r;
        begin(&r, i % 2 ? "models.test" : "models.predict");
        nmzp_mw_kstr(&r.w, "name", "it-xor");
        if (i % 2) {
            nmzp_mw_kstr(&r.w, "dataset", "it-xor");
        } else {
            static const float in[2] = {1, 0};
            nmzp_mw_key(&r.w, "inputs");
            nmzp_mw_f32(&r.w, in, 2);
        }
        nmzp_mw_end_map(&r.w);
        nmzp_client_send(&c, NMZP_REQUEST, 0, (uint32_t)i, r.b.data, r.b.len);
        nmzp_buf_free(&r.b);
    }
    nmzp_frame_init(&f);
    while (n < 8 && nmzp_client_recv(&c, &f, 30000) == 1) {
        if (f.h.id >= 1 && f.h.id <= 8 && f.h.type == NMZP_RESPONSE) got[f.h.id]++;
        n++;
    }
    nmzp_frame_free(&f);
    nmzp_client_free(&c);
    for (i = 1; i <= 8; i++) CHECK(got[i] == 1, "request %d in flight on one connection: %d answers", i, got[i]);
}

static const char k_xor[] = "0,0,0\n0,1,1\n1,0,1\n1,1,0\n";

/* ------------------------------------------------------------------ fuzz */

static unsigned long long g_rng = 88172645463325252ULL;
static unsigned rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (unsigned)(g_rng >> 16);
}

/* valid frames of every kind, after a handshake, as the seeds of the mutations */
static void fuzz_seed(int k, nmzp_buf *out) {
    req r;
    nmzp_mw *w;
    uint32_t id = 1 + (uint32_t)(k % 5);
    switch (k % 20) {
    case 0:
        w = begin(&r, "models.create");
        nmzp_mw_kstr(w, "name", "fz-a");
        nmzp_mw_key(w, "args");
        nmzp_mw_arr(w);
        nmzp_mw_str(w, "2");
        nmzp_mw_str(w, "4");
        nmzp_mw_str(w, "1");
        nmzp_mw_end_arr(w);
        nmzp_mw_kbool(w, "overwrite", 1);
        break;
    case 1:
        w = begin(&r, "models.create");
        nmzp_mw_kstr(w, "name", "fz-b");
        nmzp_mw_kstr(w, "input", "2");
        nmzp_mw_key(w, "layers");
        nmzp_mw_arr(w);
        nmzp_mw_str(w, "4:tanh");
        nmzp_mw_str(w, "1:sigmoid");
        nmzp_mw_end_arr(w);
        nmzp_mw_key(w, "options");
        nmzp_mw_map(w);
        nmzp_mw_kfloat(w, "lr", 0.5);
        nmzp_mw_kint(w, "batch", 4);
        nmzp_mw_end_map(w);
        nmzp_mw_kstr(w, "save", "client");
        nmzp_mw_kbool(w, "overwrite", 1);
        break;
    case 2:
        w = begin(&r, "jobs.train");
        nmzp_mw_kstr(w, "model", "it-xor");
        nmzp_mw_kstr(w, "dataset", "it-xor");
        nmzp_mw_kstr(w, "save", "client");
        nmzp_mw_key(w, "options");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "epochs", 3);
        nmzp_mw_end_map(w);
        break;
    case 3:
        w = begin(&r, "models.predict");
        nmzp_mw_kstr(w, "name", "it-xor");
        nmzp_mw_key(w, "inputs");
        nmzp_mw_arr(w);
        nmzp_mw_arr(w);
        nmzp_mw_int(w, 1);
        nmzp_mw_int(w, 0);
        nmzp_mw_end_arr(w);
        nmzp_mw_end_arr(w);
        break;
    case 4:
        w = begin(&r, "models.test");
        nmzp_mw_kstr(w, "name", "it-xor");
        nmzp_mw_kstr(w, "dataset", "it-xor");
        break;
    case 5:
        w = begin(&r, "models.trace");
        nmzp_mw_kstr(w, "name", "it-xor");
        nmzp_mw_key(w, "inputs");
        nmzp_mw_arr(w);
        nmzp_mw_int(w, 1);
        nmzp_mw_int(w, 0);
        nmzp_mw_end_arr(w);
        nmzp_mw_key(w, "target");
        nmzp_mw_arr(w);
        nmzp_mw_int(w, 1);
        nmzp_mw_end_arr(w);
        break;
    case 6:
        w = begin(&r, "datasets.register");
        nmzp_mw_kstr(w, "name", "fz-p");
        nmzp_mw_kstr(w, "path", "../../etc/passwd");
        nmzp_mw_kstr(w, "format", "text");
        break;
    case 7:
        w = begin(&r, "jobs.subscribe");
        nmzp_mw_kstr(w, "id", "j1");
        nmzp_mw_kint(w, "after", 1);
        break;
    case 8:
        w = begin(&r, "models.download");
        nmzp_mw_kstr(w, "name", "it-xor");
        break;
    case 9:
        w = begin(&r, "jobs.list");
        nmzp_mw_kstr(w, "state", "running");
        break;
    case 10: { /* an upload: REQUEST MORE, DATA, END */
        unsigned char d[32];
        nmzp_buf e;
        nmzp_mw ew;
        w = begin(&r, "datasets.upload");
        nmzp_mw_kstr(w, "name", "fz-d");
        nmzp_mw_kstr(w, "format", "csv");
        nmzp_mw_kbool(w, "overwrite", 1);
        nmzp_mw_kint(w, "size", (long long)strlen(k_xor));
        nmzp_mw_end_map(w);
        nmzp_frame_put(out, NMZP_REQUEST, NMZP_MORE, id, r.b.data, r.b.len);
        nmzp_buf_free(&r.b);
        nmzp_frame_put(out, NMZP_DATA, NMZP_MORE, id, k_xor, strlen(k_xor));
        nmzp_sha256_of(k_xor, strlen(k_xor), d);
        nmzp_buf_init(&e);
        nmzp_mw_init(&ew, &e);
        nmzp_mw_map(&ew);
        nmzp_mw_kint(&ew, "size", (long long)strlen(k_xor));
        nmzp_mw_kbin(&ew, "sha256", d, 32);
        nmzp_mw_end_map(&ew);
        nmzp_frame_put(out, NMZP_END, 0, id, e.data, e.len);
        nmzp_buf_free(&e);
        return;
    }
    case 11:
        nmzp_frame_put(out, NMZP_PING, 0, id, "fuzz", 4);
        nmzp_frame_put(out, NMZP_ABORT, 0, id, "", 0);
        return;
    case 12:
        w = begin(&r, "models.generate");
        nmzp_mw_kstr(w, "name", "fz-t");
        nmzp_mw_kint(w, "count", 2);
        nmzp_mw_kint(w, "seed", 3);
        break;
    case 13: /* several datasets, columns, windows */
        w = begin(&r, "jobs.train");
        nmzp_mw_kstr(w, "model", "it-xor");
        nmzp_mw_key(w, "datasets");
        nmzp_mw_arr(w);
        nmzp_mw_str(w, "it-xor");
        nmzp_mw_str(w, "it-xor");
        nmzp_mw_end_arr(w);
        nmzp_mw_kbool(w, "shuffle_files", 1);
        nmzp_mw_kint(w, "seed", 5);
        nmzp_mw_kstr(w, "inputs", "0-1");
        nmzp_mw_kstr(w, "targets", "2");
        nmzp_mw_kstr(w, "save", "client");
        break;
    case 14:
        w = begin(&r, "jobs.train");
        nmzp_mw_kstr(w, "model", "it-xor");
        nmzp_mw_kstr(w, "dataset", "it-xor");
        nmzp_mw_kstr(w, "inputs", "0");
        nmzp_mw_kstr(w, "targets", "2");
        nmzp_mw_key(w, "window");
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "size", 2);
        nmzp_mw_kint(w, "stride", 1);
        nmzp_mw_kstr(w, "scale", "zscore");
        nmzp_mw_kstr(w, "scale_targets", "diff");
        nmzp_mw_end_map(w);
        nmzp_mw_kstr(w, "keep_alive", "30s");
        nmzp_mw_kstr(w, "save", "client");
        break;
    case 15:
        w = begin(&r, "jobs.predict");
        nmzp_mw_kstr(w, "model", "it-xor");
        nmzp_mw_kstr(w, "dataset", "it-xor");
        nmzp_mw_kbool(w, "with_targets", 1);
        nmzp_mw_kint(w, "limit", 2);
        break;
    case 16:
        w = begin(&r, "jobs.importance");
        nmzp_mw_kstr(w, "model", "it-xor");
        nmzp_mw_kstr(w, "dataset", "it-xor");
        nmzp_mw_kstr(w, "groups", "a=0;b=1");
        nmzp_mw_kint(w, "repeats", 2);
        break;
    case 17:
        w = begin(&r, "jobs.output");
        nmzp_mw_kstr(w, "id", "j2");
        break;
    case 18: { /* a binary dataset (bytes the fuzzer mutates) */
        static const unsigned char head[12] = {0x89, 'N', 'M', 'Z', 'D', '\r', '\n', 0x1a, 1, 0, 0, 0};
        unsigned char d[32];
        nmzp_buf e;
        nmzp_mw ew;
        w = begin(&r, "datasets.upload");
        nmzp_mw_kstr(w, "name", "fz-n");
        nmzp_mw_kstr(w, "format", "nmzd");
        nmzp_mw_kbool(w, "overwrite", 1);
        nmzp_mw_kint(w, "size", (long long)sizeof head);
        nmzp_mw_end_map(w);
        nmzp_frame_put(out, NMZP_REQUEST, NMZP_MORE, id, r.b.data, r.b.len);
        nmzp_buf_free(&r.b);
        nmzp_frame_put(out, NMZP_DATA, NMZP_MORE, id, head, sizeof head);
        nmzp_sha256_of(head, sizeof head, d);
        nmzp_buf_init(&e);
        nmzp_mw_init(&ew, &e);
        nmzp_mw_map(&ew);
        nmzp_mw_kint(&ew, "size", (long long)sizeof head);
        nmzp_mw_kbin(&ew, "sha256", d, 32);
        nmzp_mw_end_map(&ew);
        nmzp_frame_put(out, NMZP_END, 0, id, e.data, e.len);
        nmzp_buf_free(&e);
        return;
    }
    case 19:
        w = begin(&r, "server.release");
        break;
    default:
        w = begin(&r, "datasets.delete");
        nmzp_mw_kstr(w, "name", "fz-d");
        break;
    }
    nmzp_mw_end_map(w);
    nmzp_frame_put(out, NMZP_REQUEST, 0, id, r.b.data, r.b.len);
    nmzp_buf_free(&r.b);
}

static void t_fuzz(void) {
    static const unsigned char k_ins[] = {0x00, 0x01, 0x10, 0x13, 0x14, 0x7f, 0x80, 0x90, 0xa0, 0xc0, 0xc1, 0xc4,
                                          0xcb, 0xcf, 0xd9, 0xdd, 0xdf, 0xe0, 0xff};
    const char *env = getenv("NMZS_FUZZ");
    int iters = env && atoi(env) > 0 ? atoi(env) : 300, i;
    for (i = 0; i < iters; i++) {
        nmzp_buf b;
        nmzp_client c;
        nmzp_socket s;
        int m, muts = (int)(rnd() % 6), before_hello = rnd() % 8 == 0;
        nmzp_buf_init(&b);
        if (before_hello) { /* a HELLO, mutated */
            unsigned char pre[NMZP_PREFIX];
            nmzp_mw w;
            nmzp_buf p;
            nmzp_buf_init(&p);
            nmzp_prefix_put(pre, 2, 0);
            nmzp_buf_add(&p, pre, sizeof pre);
            nmzp_mw_init(&w, &p);
            nmzp_mw_map(&w);
            nmzp_mw_kstr(&w, "client", "fuzz");
            nmzp_mw_kstr(&w, "auth", "hmac-sha256");
            nmzp_mw_kbin(&w, "key_id", "12345678", 8);
            nmzp_mw_kbin(&w, "nonce", "0123456789abcdef0123456789abcdef", 32);
            nmzp_mw_kbin(&w, "proof", "0123456789abcdef0123456789abcdef", 32);
            nmzp_mw_end_map(&w);
            nmzp_frame_put(&b, NMZP_HELLO, 0, 0, p.data, p.len);
            nmzp_buf_free(&p);
        } else {
            fuzz_seed((int)(rnd() % 1000), &b);
            if (rnd() % 2) fuzz_seed((int)(rnd() % 1000), &b); /* two in a row */
        }
        for (m = 0; m < muts && b.len; m++) {
            unsigned op = rnd() % 5;
            size_t at = rnd() % b.len;
            if (op == 0) b.data[at] = (char)rnd(); /* any byte */
            else if (op == 1) memmove(b.data + at, b.data + at + 1, b.len - at - 1), b.len--; /* delete */
            else if (op == 2) { /* insert a type byte */
                char ins = (char)k_ins[rnd() % sizeof k_ins];
                nmzp_buf_add(&b, "", 1);
                memmove(b.data + at + 1, b.data + at, b.len - at - 1);
                b.data[at] = ins;
            } else if (op == 3) {
                b.data[at] ^= (char)(1u << (rnd() % 8)); /* flip a bit */
            } else {
                b.len = at; /* truncate */
            }
        }
        s = open_raw(!before_hello, &c);
        if (s != NMZP_NO_SOCKET) {
            nmzp_send_all(s, b.data, b.len);
            if (rnd() % 3) first_error(s, 300); /* read a moment, or hang up at once */
            if (before_hello) nmzp_close(s);
            else nmzp_client_free(&c);
        }
        nmzp_buf_free(&b);
    }
    CHECK(server_alive(), "the server survived %d mutated frames", iters);
    printf("fuzz: %d mutated frames, the server still answers\n", iters);
}

static void make_xor(const char *name, const char *save) {
    req r;
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_str(&r.w, "4");
    nmzp_mw_str(&r.w, "1");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    if (save) nmzp_mw_kstr(&r.w, "save", save);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "create %s", name);
}

static int count_state(const char *state) {
    req r;
    nmzp_val *v = NULL;
    int n = -1;
    begin(&r, "jobs.list");
    nmzp_mw_kstr(&r.w, "state", state);
    if (call(g_admin, &r, &v, NULL) == 0 && nmzp_get(v, "items")) n = (int)nmzp_get(v, "items")->n;
    nmzp_val_free(v);
    return n;
}

static const char *job_state(const char *id, char *out, size_t n) {
    nmzp_val *v = get("jobs.status", "id", id);
    snprintf(out, n, "%s", nmzp_get_str(v, "state") ? nmzp_get_str(v, "state") : "?");
    nmzp_val_free(v);
    return out;
}

/* a state of a job that has not ended: waiting (queued, held) or started (preparing, running) */
static int not_ended(const char *st) {
    return !strcmp(st, "queued") || !strcmp(st, "held") || !strcmp(st, "preparing") || !strcmp(st, "running") ||
           !strcmp(st, "cancelling"); /* asked to stop, not stopped yet */
}

static void submit(const char *model, const char *dataset, long long epochs, int batch1, const char *device, char *id,
                   size_t n) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", dataset);
    if (device) nmzp_mw_kstr(&r.w, "device", device);
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    if (epochs) nmzp_mw_kint(&r.w, "epochs", epochs);
    if (batch1) {
        nmzp_mw_kint(&r.w, "batch", 1);
        nmzp_mw_kint(&r.w, "target_loss", 0);
    }
    if (device) nmzp_mw_kint(&r.w, "patience", 0);
    nmzp_mw_end_map(&r.w);
    id[0] = '\0';
    CHECK(call(g_admin, &r, &v, &e) == 0, "submit a job for %s: %s", model, nmzp_error_message(&e));
    if (nmzp_get_str(v, "id")) snprintf(id, n, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
    nmzp_error_clear(&e);
}

/* the number after KEY= in the line with a (NAN: none yet, after 5 s) */
static double log_number(const char *a, const char *key) {
    char want[64];
    int k;
    snprintf(want, sizeof want, " %s=", key);
    for (k = 0; k < 100; k++) {
        size_t n;
        char *text = plat_read_file(g_log, (size_t)64 << 20, &n), *p = text;
        double v = NAN;
        while (p && (p = strstr(p, a)) != NULL) {
            char *eol = strchr(p, '\n'), *at;
            if (eol) *eol = '\0';
            if ((at = strstr(p, want)) != NULL) v = atof(at + strlen(want));
            p = eol ? eol + 1 : NULL;
        }
        free(text);
        if (!isnan(v)) return v;
        nmzp_sleep_ms(50);
    }
    return NAN;
}

/* Two trainings at once: each job's train_host_mb is its own training's memory, not the other's (round 4b, item 6) */
static void t_job_host_peaks(void) {
    char small[24], big[24], st[24], a[64];
    char *csv;
    size_t w = 0;
    int i, k;
    double small_mb, big_mb;
    csv = malloc(400 * 202 * 8);
    for (i = 0; i < 400; i++) {
        for (k = 0; k < 200; k++) w += (size_t)snprintf(csv + w, 400 * 202 * 8 - w, "%.3f,", (double)((i * 13 + k) % 89) / 89.0);
        w += (size_t)snprintf(csv + w, 400 * 202 * 8 - w, "%d\n", i & 1);
    }
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-hp", "csv", csv, w, NULL), "ok"), "upload it-hp");
    free(csv);
    make_xor("it-hp-small", NULL);
    {
        req r;
        nmzp_error ce = {0};
        nmzp_mw *mw = begin(&r, "models.create");
        nmzp_mw_kstr(mw, "name", "it-hp-big");
        nmzp_mw_key(mw, "args");
        nmzp_mw_arr(mw);
        nmzp_mw_str(mw, "200");
        nmzp_mw_str(mw, "2048");
        nmzp_mw_str(mw, "2048");
        nmzp_mw_str(mw, "1");
        nmzp_mw_end_arr(mw);
        nmzp_mw_kbool(mw, "overwrite", 1);
        CHECK(call(g_admin, &r, NULL, &ce) == 0, "models.create it-hp-big: %s", nmzp_error_message(&ce));
        nmzp_error_clear(&ce);
    }
    submit("it-hp-small", "it-mid", 300, 1, "cpu", small, sizeof small); /* (seconds, at batch 1) */
    for (k = 0; k < 600 && strcmp(job_state(small, st, sizeof st), "running") && not_ended(st); k++) nmzp_sleep_ms(20);
    submit("it-hp-big", "it-hp", 2, 0, "cpu", big, sizeof big); /* (its memory comes while the small one trains) */
    for (k = 0; k < 1200 && not_ended(job_state(big, st, sizeof st)); k++) nmzp_sleep_ms(50);
    CHECK(!strcmp(st, "succeeded"), "the big job: %s", st);
    for (k = 0; k < 1200 && not_ended(job_state(small, st, sizeof st)); k++) nmzp_sleep_ms(50);
    CHECK(!strcmp(st, "succeeded"), "the small job: %s", st);
    snprintf(a, sizeof a, "id=%s message=timing", small);
    small_mb = log_number(a, "train_host_mb");
    snprintf(a, sizeof a, "id=%s message=timing", big);
    big_mb = log_number(a, "train_host_mb");
    printf("  train_host_mb: the small job %.1f, the big one %.1f\n", small_mb, big_mb);
    CHECK(big_mb > 30, "the big job's training memory: %.1f MiB", big_mb);
    CHECK(small_mb < 5, "the small job's own, not the big one's: %.1f MiB", small_mb);
}

static void t_concurrent_jobs(void) {
    char ids[4][24], st[24], *mid;
    int i, max_running = 0, done = 0, k;
    size_t w = 0;
    /* jobs long enough to be seen running (XOR's 4 rows finish between two polls):
     * 400 rows at batch 1, 300 epochs — a fraction of a second each, seconds under ASan.
     * On the CPU: on a GPU every batch-1 step is a few kernel launches, about 100 s a
     * job on a GTX 1660 Ti, longer than this test waits; the gpu test covers GPU jobs. */
    mid = malloc(4000);
    for (i = 0; i < 400; i++) w += (size_t)snprintf(mid + w, 4000 - w, "%d,%d,%d\n", i & 1, (i >> 1) & 1, (i ^ (i >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-mid", "csv", mid, w, NULL), "ok"), "upload it-mid");
    free(mid);
    for (i = 0; i < 4; i++) {
        char name[32];
        snprintf(name, sizeof name, "it-par%d", i);
        make_xor(name, NULL);
        submit(name, "it-mid", 300, 1, "cpu", ids[i], sizeof ids[i]);
    }
    for (k = 0; k < 600 && done < 4; k++) { /* 60 s */
        int running = count_state("running");
        if (running > max_running) max_running = running;
        done = 0;
        for (i = 0; i < 4; i++) done += !strcmp(job_state(ids[i], st, sizeof st), "succeeded");
        nmzp_sleep_ms(100);
    }
    CHECK(done == 4, "%d of 4 jobs succeeded", done);
    CHECK(max_running >= 1 && max_running <= 2, "%d jobs ran at once (max_concurrent = 2)", max_running);
}


/* ------------------------------------------- the remaining gaps */

static int log_has(const char *a, const char *b);

static const char *str_err(const nmzp_val *job) {
    const char *m = nmzp_get_str(nmzp_get(job, "error"), "message");
    return m ? m : "";
}

/* a job to its end: its final object (caller frees), NULL after 60 s */
static nmzp_val *job_end(const char *id) {
    int k;
    for (k = 0; k < 600; k++) {
        nmzp_val *v = get("jobs.status", "id", id);
        const char *st = nmzp_get_str(v, "state");
        if (st && !not_ended(st)) return v;
        nmzp_val_free(v);
        nmzp_sleep_ms(100);
    }
    return NULL;
}

static void submit_req(req *r, char *id, size_t n, const char *what) {
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    id[0] = '\0';
    CHECK(call(g_admin, r, &v, &e) == 0, "submit %s: %s", what, nmzp_error_message(&e));
    if (nmzp_get_str(v, "id")) snprintf(id, n, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
    nmzp_error_clear(&e);
}

/* the start of a resumable upload on its own connection: REQUEST and `bytes` of DATA, then the connection is
 * left open (*c) or closed */
static int partial_upload(nmzp_client *c, const char *name, const char *data, size_t total, size_t offset, size_t bytes,
                          const char *sha, int close_it) {
    nmzp_error e = {0};
    req r;
    int rc;
    nmzp_client_init(c, "127.0.0.1", g_port, g_admin);
    if (nmzp_client_connect(c, &e)) { nmzp_error_clear(&e); return -1; }
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", "csv");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)total);
    nmzp_mw_kbool(&r.w, "resume", 1);
    nmzp_mw_kint(&r.w, "offset", (long long)offset);
    nmzp_mw_kstr(&r.w, "sha256", sha);
    nmzp_mw_end_map(&r.w);
    rc = nmzp_client_send(c, NMZP_REQUEST, NMZP_MORE, 7, r.b.data, r.b.len);
    nmzp_buf_free(&r.b);
    if (!rc && bytes) rc = nmzp_client_send(c, NMZP_DATA, NMZP_MORE, 7, data + offset, bytes);
    if (close_it) nmzp_client_free(c);
    nmzp_error_clear(&e);
    return rc;
}

static long long held_bytes(const char *name, size_t size, const char *sha) {
    req r;
    nmzp_val *v = NULL;
    long long off = -1;
    begin(&r, "datasets.upload_offset");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kint(&r.w, "size", (long long)size);
    nmzp_mw_kstr(&r.w, "sha256", sha);
    if (call(g_admin, &r, &v, NULL) == 0) nmzp_get_int(v, "offset", &off);
    nmzp_val_free(v);
    return off;
}

/* the rest of a resumable upload from offset, through nmzp: the error name or "ok" */
static const char *resume_rest(const char *name, const char *data, size_t total, size_t offset, const char *sha) {
    req r;
    nmzp_client c;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    static char out[40];
    int rc;
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", "csv");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)total);
    nmzp_mw_kbool(&r.w, "resume", 1);
    nmzp_mw_kint(&r.w, "offset", (long long)offset);
    nmzp_mw_kstr(&r.w, "sha256", sha);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    rc = nmzp_call_upload_mem(&c, &r.b, data + offset, total - offset, &v, &e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_val_free(v);
    snprintf(out, sizeof out, "%s", rc == 0 ? "ok" : e.name);
    nmzp_error_clear(&e);
    return out;
}

static void t_resume(void) {
    size_t n = 0, cut, i;
    char *csv = malloc(200000), sha[65], bad[65];
    nmzp_client a;
    long long held = 0;
    int k;
    nmzp_val *v;
    for (i = 0; n < 150000; i++) n += (size_t)snprintf(csv + n, 200000 - n, "%d,%d,%d\n", (int)(i & 1), (int)((i >> 1) & 1), (int)(i % 3));
    nmzp_sha256_hex(csv, n, sha);
    cut = n / 3;
    /* the link goes after a third: the server keeps what arrived */
    CHECK(partial_upload(&a, "it-resume", csv, n, 0, cut, sha, 1) == 0, "start a resumable upload");
    for (k = 0; k < 100 && (held = held_bytes("it-resume", n, sha)) < (long long)cut; k++) nmzp_sleep_ms(50);
    CHECK(held == (long long)cut, "the server holds %lld of %lu bytes after the link went", held, (unsigned long)cut);
    CHECK(held_bytes("it-resume", n + 1, sha) == 0, "another size: nothing held");
    /* a resume from more than it holds is refused; from what it holds, it completes */
    CHECK(!strcmp(resume_rest("it-resume", csv, n, (size_t)held + 10, sha), "conflict"), "resume past the held bytes");
    /* a resume from below what is held cuts the file there (plat_ftruncate), then appends to it */
    CHECK(partial_upload(&a, "it-resume", csv, n, cut / 2, 100, sha, 1) == 0, "resume from below the held bytes");
    for (k = 0; k < 100 && (held = held_bytes("it-resume", n, sha)) != (long long)(cut / 2 + 100); k++) nmzp_sleep_ms(50);
    CHECK(held == (long long)(cut / 2 + 100), "a resume from %lu cut the file there and appended 100: %lld held",
          (unsigned long)(cut / 2), held);
    cut = cut / 2 + 100;
    /* a second connection takes the upload over while the first is still open (not known to be gone) */
    CHECK(partial_upload(&a, "it-resume", csv, n, (size_t)held, 1000, sha, 0) == 0, "continue on a connection");
    for (k = 0; k < 100 && held_bytes("it-resume", n, sha) < (long long)cut + 1000; k++) nmzp_sleep_ms(50);
    CHECK(held_bytes("it-resume", n, sha) == (long long)cut + 1000, "the bytes arrive as they come");
    CHECK(!strcmp(resume_rest("it-resume", csv, n, cut + 1000, sha), "ok"), "the rest, from where the server is");
    CHECK(held_bytes("it-resume", n, sha) == 0, "done: nothing held any more");
    {
        nmzp_frame f;
        nmzp_frame_init(&f);
        /* the old connection's next bytes: another connection finished it, its request ends */
        nmzp_client_send(&a, NMZP_DATA, NMZP_MORE, 7, csv, 100);
        k = nmzp_client_recv(&a, &f, 5000);
        CHECK(k == 1 && f.h.type == NMZP_ERROR, "the taken-over upload ends with an ERROR");
        nmzp_frame_free(&f);
        nmzp_client_free(&a);
    }
    v = get("datasets.describe", "name", "it-resume");
    CHECK(v && nmzp_get_str(v, "sha256") && !strcmp(nmzp_get_str(v, "sha256"), sha), "the resumed dataset is the file");
    nmzp_val_free(v);
    /* bytes that are not the named file: integrity_error at the end */
    snprintf(bad, sizeof bad, "%s", sha);
    bad[0] = bad[0] == 'a' ? 'b' : 'a';
    CHECK(!strcmp(resume_rest("it-resume2", csv, n, 0, bad), "integrity_error"), "a resumed file with another SHA-256");
    free(csv);
}


/* jobs on one model run in order; others' jobs run around them; a failed or cancelled job takes its
 * model's later jobs with it */
static void t_fifo(void) {
    char a[24], b[24], c[24], o[24], st[24];
    nmzp_val *v;
    int k, saw_wait = 0, other_ran = 0;
    long long f1 = 0, s2 = 0;
    req r;
    make_xor("it-fifo", NULL);
    make_xor("it-fifo-other", NULL);
    submit("it-fifo", "it-mid", 3000, 1, "cpu", a, sizeof a);  /* long: cancelled below */
    submit("it-fifo", "it-mid", 2, 0, "cpu", b, sizeof b);     /* accepted, waits for a */
    submit("it-fifo", "it-xor", 2, 0, "cpu", c, sizeof c);     /* waits for b */
    submit("it-fifo-other", "it-xor", 2, 0, "cpu", o, sizeof o); /* another model: not held up */
    CHECK(a[0] && b[0] && c[0] && o[0], "four jobs accepted, three on one model");
    for (k = 0; k < 300 && !(saw_wait && other_ran); k++) {
        v = get("jobs.status", "id", b);
        if (nmzp_get_str(v, "waiting") && strstr(nmzp_get_str(v, "waiting"), a)) saw_wait = 1;
        nmzp_val_free(v);
        other_ran = !strcmp(job_state(o, st, sizeof st), "succeeded");
        nmzp_sleep_ms(20);
    }
    CHECK(saw_wait, "the second job on the model says it waits for %s", a);
    CHECK(other_ran, "another model's job ran meanwhile");
    CHECK(!strcmp(job_state(b, st, sizeof st), "queued"), "the second job is still queued: %s", st);
    /* "after": the earlier job on the model it waits for (a, which runs until cancelled below; the third job's
     * is a too while a runs, or b before a has started) */
    v = get("jobs.status", "id", b);
    CHECK(v && nmzp_get_str(v, "after") && !strcmp(nmzp_get_str(v, "after"), a), "the second job runs after %s: %s", a,
          v && nmzp_get_str(v, "after") ? nmzp_get_str(v, "after") : "none");
    nmzp_val_free(v);
    v = get("jobs.status", "id", c);
    CHECK(v && nmzp_get_str(v, "after") && (!strcmp(nmzp_get_str(v, "after"), a) || !strcmp(nmzp_get_str(v, "after"), b)),
          "the third job runs after an earlier one: %s", v && nmzp_get_str(v, "after") ? nmzp_get_str(v, "after") : "none");
    nmzp_val_free(v);
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", a);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel the first");
    nmzp_val_free(job_end(a));
    v = job_end(b);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "cancelled") && strstr(str_err(v), a) && strstr(str_err(v), "was cancelled"),
          "the waiting job is cancelled, naming %s: %s", a, v ? str_err(v) : "?");
    nmzp_val_free(v);
    v = job_end(c);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "cancelled"), "and the one after it");
    nmzp_val_free(v);
    /* in order: the second starts after the first ended, and the claim passes from one to the next */
    submit("it-fifo", "it-mid", 20, 0, "cpu", a, sizeof a);
    submit("it-fifo", "it-xor", 2, 0, "cpu", b, sizeof b);
    v = job_end(b);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "the next job on the model ran after the first");
    nmzp_get_int(v, "started", &s2);
    nmzp_val_free(v);
    v = get("jobs.status", "id", a);
    nmzp_get_int(v, "finished", &f1);
    CHECK(!strcmp(nmzp_get_str(v, "state"), "succeeded") && s2 >= f1, "the second started (%lld) after the first ended (%lld)",
          s2, f1);
    nmzp_val_free(v);
    begin(&r, "models.delete"); /* the claim was given back at the end */
    nmzp_mw_kstr(&r.w, "name", "it-fifo-other");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "a model is free once its queue is done");
}

static void t_gaps(void) {
    char id[24], id2[24], bid[24] = "", jid[24];
    req r;
    nmzp_val *v;
    const nmzp_val *res;
    double d;
    long long x, y;
    char *ser = malloc(64 * 60);
    size_t w = 0;
    int i;
    /* a series: high, low, close, atr, d1, dir, end */
    w += (size_t)snprintf(ser + w, 64 * 60 - w, "high,low,close,atr,d1,dir,end\n");
    for (i = 0; i < 60; i++)
        w += (size_t)snprintf(ser + w, 64 * 60 - w, "%d,%d,%d,%.1f,%.1f,%d,%d\n", 10 + i % 7, 8 + i % 5, 9 + i % 6,
                              1.0 + (i % 4) * 0.5, (i % 5) - 2.0, i % 2 ? 1 : -1, i % 3 == 0);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-series", "csv", ser, w, NULL), "ok"), "upload a series");
    free(ser);
    /* a train job: preparing, then running; setup_s; early_stopped and target_loss in its result */
    submit("it-xor", "it-xor", 50, 0, NULL, id, sizeof id);
    v = job_end(id);
    res = nmzp_get(v, "result");
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "train it-xor");
    CHECK(nmzp_get_num(v, "setup_s", &d) && d >= 0, "the setup's time in the job");
    CHECK(nmzp_get(res, "early_stopped") && nmzp_get_num(res, "target_loss", &d), "early_stopped and target_loss");
    nmzp_val_free(v);
    CHECK(log_has("state=preparing", id), "the job was preparing before it ran");
    /* a predict job: rows done of total */
    begin(&r, "jobs.predict");
    nmzp_mw_kstr(&r.w, "model", "it-xor");
    nmzp_mw_kstr(&r.w, "dataset", "it-mid");
    submit_req(&r, id, sizeof id, "a predict job");
    v = job_end(id);
    CHECK(v && nmzp_get_int(v, "done", &x) && nmzp_get_int(v, "total", &y) && x == 400 && y == 400 &&
              !strcmp(nmzp_get_str(v, "unit"), "rows"),
          "a predict job's progress is its rows");
    nmzp_val_free(v);
    /* importance: overlapping groups, passes, seeds, a term per target */
    begin(&r, "jobs.importance");
    nmzp_mw_kstr(&r.w, "model", "it-xor");
    nmzp_mw_kstr(&r.w, "dataset", "it-mid");
    nmzp_mw_kstr(&r.w, "groups", "a=0;ab=0-1");
    nmzp_mw_kint(&r.w, "repeats", 3);
    nmzp_mw_kint(&r.w, "seed", 42);
    submit_req(&r, id, sizeof id, "an importance job");
    v = job_end(id);
    res = nmzp_get(v, "result");
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "importance over overlapping groups");
    CHECK(nmzp_get_int(v, "total", &y) && y == 1 + 2 * 3 && !strcmp(nmzp_get_str(v, "unit"), "passes"),
          "an importance job's progress is its passes");
    CHECK(nmzp_get(res, "seeds") && nmzp_get(res, "seeds")->n == 3 && nmzp_int(nmzp_get(res, "seeds")->items[2], &x) && x == 44,
          "a seed per repeat");
    CHECK(nmzp_get(res, "groups") && nmzp_get(res, "groups")->n == 2 &&
              nmzp_get_int(nmzp_get(res, "groups")->items[0], "inputs", &x) && x == 1 &&
              nmzp_get(nmzp_get(res, "groups")->items[1], "targets") && nmzp_get(res, "target_base"),
          "both groups, with their terms per target");
    nmzp_val_free(v);
    begin(&r, "jobs.importance");
    nmzp_mw_kstr(&r.w, "model", "it-xor");
    nmzp_mw_kstr(&r.w, "dataset", "it-mid");
    nmzp_mw_kstr(&r.w, "groups", "a=0;none=");
    submit_req(&r, id2, sizeof id2, "an importance job with an empty group");
    v = job_end(id2);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "failed"), "an empty group fails the job");
    nmzp_val_free(v);
    /* deleting: a reader may not; a finished job goes; a batch goes with its jobs */
    begin(&r, "jobs.delete");
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(!strcmp(result(g_reader, &r), "forbidden"), "a reader deletes no job");
    begin(&r, "jobs.delete");
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete a finished job");
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(!strcmp(result(g_admin, &r), "not_found"), "the deleted job is gone");
    v = get("batches.create", "label", "it-gaps");
    if (v && nmzp_get_str(nmzp_get(v, "batch"), "id")) snprintf(bid, sizeof bid, "%s", nmzp_get_str(nmzp_get(v, "batch"), "id"));
    nmzp_val_free(v);
    begin(&r, "jobs.train"); /* a long one in the batch: deleting it while it runs is refused */
    nmzp_mw_kstr(&r.w, "model", "it-par0");
    nmzp_mw_kstr(&r.w, "dataset", "it-mid");
    nmzp_mw_kstr(&r.w, "batch", bid);
    nmzp_mw_kstr(&r.w, "device", "cpu");
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 300);
    nmzp_mw_kint(&r.w, "batch", 1);
    nmzp_mw_kint(&r.w, "target_loss", 0);
    nmzp_mw_end_map(&r.w);
    submit_req(&r, jid, sizeof jid, "a job in a batch");
    begin(&r, "batches.delete");
    nmzp_mw_kstr(&r.w, "id", bid);
    CHECK(!strcmp(result(g_admin, &r), "conflict"), "a batch with a job not finished is not deleted");
    begin(&r, "jobs.delete");
    nmzp_mw_kstr(&r.w, "id", jid);
    CHECK(!strcmp(result(g_admin, &r), "conflict"), "a queued or running job is not deleted");
    nmzp_val_free(job_end(jid));
    begin(&r, "batches.delete");
    nmzp_mw_kstr(&r.w, "id", bid);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete a finished batch");
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", jid);
    CHECK(!strcmp(result(g_admin, &r), "not_found"), "its job went with it");
    begin(&r, "batches.status");
    nmzp_mw_kstr(&r.w, "id", bid);
    CHECK(!strcmp(result(g_admin, &r), "not_found"), "the batch is gone");
    { /* class labels by name: a file numbers its labels as they first appear; a model keeps its own order */
        static const char *const files[3][2] = {{"it-cls-a", "cat,dog,eel"}, {"it-cls-b", "eel,dog,cat"}, {"it-cls-c", "fox,dog,cat"}};
        static const char *const xy[3] = {"1,0", "0,1", "0,0"}; /* cat, dog, eel (fox: eel's inputs) */
        char csv[4000], tid[24] = "";
        req m;
        nmzp_val *tv = NULL;
        nmzp_error te = {0};
        double acc = 0;
        int f, n;
        for (f = 0; f < 3; f++) {
            size_t len = (size_t)snprintf(csv, sizeof csv, "x,y,label\n");
            for (n = 0; n < 90; n++) { /* the file's order: its first three rows */
                const char *names = files[f][1], *p = names;
                int c = n % 3, q;
                char lab[8];
                for (q = 0; q < c; q++) p = strchr(p, ',') + 1;
                snprintf(lab, sizeof lab, "%.*s", (int)(strchr(p, ',') ? strchr(p, ',') - p : (long)strlen(p)), p);
                q = !strcmp(lab, "cat") ? 0 : !strcmp(lab, "dog") ? 1 : 2;
                len += (size_t)snprintf(csv + len, sizeof csv - len, "%s,%s\n", xy[q], lab);
            }
            CHECK(!strcmp(upload(g_admin, "datasets.upload", files[f][0], "csv", csv, len, NULL), "ok"), "upload %s", files[f][0]);
        }
        begin(&m, "models.create");
        nmzp_mw_kstr(&m.w, "name", "it-cls");
        nmzp_mw_key(&m.w, "args");
        nmzp_mw_arr(&m.w);
        nmzp_mw_str(&m.w, "2");
        nmzp_mw_str(&m.w, "8:relu");
        nmzp_mw_str(&m.w, "3:softmax");
        nmzp_mw_end_arr(&m.w);
        nmzp_mw_kbool(&m.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &m), "ok"), "create it-cls");
        submit("it-cls", "it-cls-a", 200, 0, "cpu", tid, sizeof tid);
        nmzp_val_free(job_end(tid));
        begin(&r, "models.test");
        nmzp_mw_kstr(&r.w, "name", "it-cls");
        nmzp_mw_kstr(&r.w, "dataset", "it-cls-b");
        CHECK(call(g_admin, &r, &tv, &te) == 0 && nmzp_get_num(tv, "accuracy", &acc) && acc > 0.95,
              "another file's order of the same classes tests by name (accuracy %g)", acc);
        nmzp_val_free(tv);
        begin(&r, "models.test");
        nmzp_mw_kstr(&r.w, "name", "it-cls");
        nmzp_mw_kstr(&r.w, "dataset", "it-cls-c");
        CHECK(!strcmp(result(g_admin, &r), "invalid_argument"), "a label the model does not know is an error");
        begin(&r, "jobs.predict"); /* predict reads the inputs: the label column is ignored, fox too */
        nmzp_mw_kstr(&r.w, "model", "it-cls");
        nmzp_mw_kstr(&r.w, "dataset", "it-cls-c");
        nmzp_mw_kstr(&r.w, "inputs", "x,y");
        submit_req(&r, id, sizeof id, "a predict job with another column");
        v = job_end(id);
        CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "predict --inputs ignores the other columns");
        nmzp_val_free(v);
        /* jobs.prune: a reader may not; a dry run lists, then the model's finished jobs go */
        begin(&r, "jobs.prune");
        CHECK(!strcmp(result(g_reader, &r), "forbidden"), "a reader prunes no job");
        begin(&r, "jobs.prune");
        nmzp_mw_kstr(&r.w, "model", "it-cls");
        nmzp_mw_kbool(&r.w, "dry_run", 1);
        CHECK(call(g_admin, &r, &tv, &te) == 0 && nmzp_get(tv, "deleted") && nmzp_get(tv, "deleted")->n == 2,
              "a dry run lists the model's two finished jobs");
        nmzp_val_free(tv);
        begin(&r, "jobs.status");
        nmzp_mw_kstr(&r.w, "id", tid);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "a dry run deletes nothing");
        begin(&r, "jobs.prune");
        nmzp_mw_kstr(&r.w, "model", "it-cls");
        nmzp_mw_kstr(&r.w, "state", "succeeded");
        CHECK(!strcmp(result(g_admin, &r), "ok"), "prune the model's succeeded jobs");
        begin(&r, "jobs.status");
        nmzp_mw_kstr(&r.w, "id", tid);
        CHECK(!strcmp(result(g_admin, &r), "not_found"), "the pruned job is gone");
        begin(&r, "jobs.prune");
        nmzp_mw_kstr(&r.w, "state", "running");
        CHECK(!strcmp(result(g_admin, &r), "bad_request"), "only finished jobs are pruned");
        nmzp_error_clear(&te);
    }
    /* study windows: a minmax range, scale-only inputs, a mode per target, window ends */
    {
        req m;
        begin(&m, "models.create");
        nmzp_mw_kstr(&m.w, "name", "it-win");
        nmzp_mw_key(&m.w, "args");
        nmzp_mw_arr(&m.w);
        nmzp_mw_str(&m.w, "4x4");
        nmzp_mw_str(&m.w, "8");
        nmzp_mw_str(&m.w, "2:linear");
        nmzp_mw_end_arr(&m.w);
        nmzp_mw_kbool(&m.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &m), "ok"), "create it-win");
    }
    for (i = 0; i < 2; i++) {
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-win");
        nmzp_mw_kstr(&r.w, "dataset", "it-series");
        nmzp_mw_kstr(&r.w, "inputs", "high,low,close,atr");
        nmzp_mw_kstr(&r.w, "targets", "d1,dir");
        nmzp_mw_kbool(&r.w, "header", 1);
        nmzp_mw_key(&r.w, "window");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "size", 4);
        nmzp_mw_kstr(&r.w, "scale", "minmax");
        nmzp_mw_kstr(&r.w, "scale_columns", "high..close");
        nmzp_mw_kstr(&r.w, "scale_only", "atr");
        nmzp_mw_kstr(&r.w, "scale_targets", "diff,none");
        nmzp_mw_kstr(&r.w, "rows", "end");
        nmzp_mw_key(&r.w, "scale_range");
        nmzp_mw_arr(&r.w);
        nmzp_mw_float(&r.w, i ? 1.0 : -1.0); /* the second: LO >= HI */
        nmzp_mw_float(&r.w, 1.0);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_end_map(&r.w);
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 2);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id, sizeof id, "study windows");
        v = job_end(id);
        CHECK(v && !strcmp(nmzp_get_str(v, "state"), i ? "failed" : "succeeded"), "study windows %d: %s (%s)", i,
              v ? nmzp_get_str(v, "state") : "?", v ? str_err(v) : "");
        nmzp_val_free(v);
    }
    /* a curriculum: the listed order for epoch 1, then shuffled */
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-xor");
    nmzp_mw_key(&r.w, "datasets");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "it-xor");
    nmzp_mw_str(&r.w, "it-mid");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kint(&r.w, "shuffle_files_from", 2);
    nmzp_mw_kint(&r.w, "seed", 3);
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 3);
    nmzp_mw_end_map(&r.w);
    submit_req(&r, id, sizeof id, "a curriculum");
    v = job_end(id);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "shuffle_files_from 2");
    nmzp_val_free(v);
    v = get("server.capabilities", NULL, NULL);
    {
        const nmzp_val *caps = nmzp_get(v, "capabilities");
        static const char *const want[] = {"jobs-delete", "job-preparing", "upload-resume", "importance-outputs",
                                           "data-windows-2", "train-curriculum", NULL};
        int k;
        for (k = 0; want[k]; k++) {
            size_t q;
            int found = 0;
            for (q = 0; caps && q < caps->n; q++) found |= nmzp_str(caps->items[q]) && !strcmp(nmzp_str(caps->items[q]), want[k]);
            CHECK(found, "capability %s", want[k]);
        }
    }
    nmzp_val_free(v);
    t_resume();
}

/* datasets parsed once: the first job writes the parsed copy, the
 * next ones read it; it goes with the dataset. The times are reported. */
static void count_file(const char *name, void *ud) {
    (void)name;
    (*(int *)ud)++;
}

/* the log has a line with every needle (written after a job's end event: waits up to 5 s) */
static int log_has(const char *a, const char *b) {
    int k;
    for (k = 0; k < 100; k++) {
        size_t n;
        char *text = plat_read_file(g_log, (size_t)64 << 20, &n), *p = text;
        int found = 0;
        while (p && !found && (p = strstr(p, a)) != NULL) {
            char *bol = p, *eol = strchr(p, '\n');
            while (bol > text && bol[-1] != '\n' && bol[-1] != '\0') bol--; /* not into a line already cut */
            if (eol) *eol = '\0';
            found = strstr(bol, b) != NULL;
            p = eol ? eol + 1 : NULL;
        }
        free(text);
        if (found) return 1;
        nmzp_sleep_ms(50);
    }
    return 0;
}

static void t_dataset_cache(void) {
    char sets[1100], cache[1200], id1[24], id2[24], st[24];
    char *csv;
    size_t w = 0;
    int i, k, n0 = 0, n1 = 0, n2 = 0;
    double t0, t1, t2;
    plat_join(sets, sizeof sets, g_dir, "datasets");
    plat_join(cache, sizeof cache, sets, ".cache");
    plat_list_dir(cache, ".nmzd", count_file, &n0);
    /* 2,000 rows of 200 numbers: the parse is what the cache saves */
    csv = malloc(2000 * 202 * 8);
    for (i = 0; i < 2000; i++) {
        for (k = 0; k < 200; k++) w += (size_t)snprintf(csv + w, 2000 * 202 * 8 - w, "%.4f,", (double)((i * 31 + k * 7) % 97) / 97.0);
        w += (size_t)snprintf(csv + w, 2000 * 202 * 8 - w, "%d\n", i & 1);
    }
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-cache", "csv", csv, w, NULL), "ok"), "upload it-cache");
    free(csv);
    {
        req r;
        nmzp_mw *mw = begin(&r, "models.create");
        nmzp_mw_kstr(mw, "name", "it-cache");
        nmzp_mw_key(mw, "args");
        nmzp_mw_arr(mw);
        nmzp_mw_str(mw, "200");
        nmzp_mw_str(mw, "2");
        nmzp_mw_str(mw, "1");
        nmzp_mw_end_arr(mw);
        nmzp_mw_kbool(mw, "overwrite", 1);
        nmzp_error ce = {0};
        CHECK(call(g_admin, &r, NULL, &ce) == 0, "models.create it-cache: %s", nmzp_error_message(&ce));
        nmzp_error_clear(&ce);
    }
    t0 = nmzp_clock();
    submit("it-cache", "it-cache", 1, 0, "cpu", id1, sizeof id1);
    for (k = 0; k < 600 && strcmp(job_state(id1, st, sizeof st), "succeeded") && strcmp(st, "failed"); k++) nmzp_sleep_ms(50);
    t1 = nmzp_clock();
    CHECK(!strcmp(st, "succeeded"), "the first job on it-cache: %s", st);
    plat_list_dir(cache, ".nmzd", count_file, &n1);
    CHECK(n1 == n0 + 1, "the parsed copy is written (%d .nmzd files, %d before)", n1, n0);
    submit("it-cache", "it-cache", 1, 0, "cpu", id2, sizeof id2);
    for (k = 0; k < 600 && strcmp(job_state(id2, st, sizeof st), "succeeded") && strcmp(st, "failed"); k++) nmzp_sleep_ms(50);
    t2 = nmzp_clock();
    CHECK(!strcmp(st, "succeeded"), "the second job on it-cache: %s", st);
    printf("  dataset cache: the first job %.3f s (parse + copy), the second %.3f s (from memory)\n", t1 - t0, t2 - t1);
    { /* where each job's time went: the first parsed the text, the second took the table from memory */
        char a[64], b[64];
        snprintf(a, sizeof a, "id=%s message=timing", id1);
        snprintf(b, sizeof b, "id=%s message=timing", id2);
        CHECK(log_has(a, "data=parsed") && log_has(a, "train_s="), "the first job's timing line says data=parsed");
        CHECK(log_has(b, "data=memory") && log_has(b, "model_s="), "the second job's timing line says data=memory");
    }
    {
        req r;
        nmzp_mw *mw = begin(&r, "datasets.delete");
        nmzp_mw_kstr(mw, "name", "it-cache");
        nmzp_error ce = {0};
        CHECK(call(g_admin, &r, NULL, &ce) == 0, "datasets.delete it-cache: %s", nmzp_error_message(&ce));
        nmzp_error_clear(&ce);
    }
    plat_list_dir(cache, ".nmzd", count_file, &n2);
    CHECK(n2 == n0, "the parsed copy goes with the dataset (%d .nmzd files, %d before)", n2, n0);
}

static void t_cancel_queued(void) {
    char a[24], b[24], c[24], st[24], *big;
    size_t w = 0;
    int i;
    big = malloc(20000); /* 2000 rows: a job of 10000 epochs at batch 1 runs for minutes */
    for (i = 0; i < 2000; i++) w += (size_t)snprintf(big + w, 20000 - w, "%d,%d,%d\n", i & 1, (i >> 1) & 1, (i ^ (i >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-big", "csv", big, w, NULL), "ok"), "upload it-big");
    free(big);
    make_xor("it-long1", NULL);
    make_xor("it-long2", NULL);
    make_xor("it-long3", NULL);
    submit("it-long1", "it-big", 10000, 1, NULL, a, sizeof a);
    submit("it-long2", "it-big", 10000, 1, NULL, b, sizeof b);
    submit("it-long3", "it-big", 10000, 1, NULL, c, sizeof c); /* the third waits: two workers */
    nmzp_sleep_ms(300);
    {
        req r;
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", c);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel the queued job");
    }
    CHECK(!strcmp(job_state(c, st, sizeof st), "cancelled"), "a queued job is cancelled at once (%s)", st);
    {
        req r;
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", a);
        result(g_admin, &r);
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", b);
        result(g_admin, &r);
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", c);
        CHECK(!strcmp(result(g_reader, &r), "forbidden"), "a read-only token cannot cancel");
    }
}

static int model_storage(const char *name, char *storage, size_t n) {
    nmzp_val *v = get("models.describe", "name", name);
    if (!v) return -1;
    snprintf(storage, n, "%s", nmzp_get_str(v, "storage") ? nmzp_get_str(v, "storage") : "?");
    nmzp_val_free(v);
    return 0;
}

/* make it-xor's metadata look like an older store's (the description as JSON text, no desc_mp) */
static void make_old_meta(void) {
    char path[1200], models[1100];
    size_t n;
    char *text;
    nmzp_json *j;
    path_in(models, sizeof models, "models");
    plat_join(path, sizeof path, models, "it-xor.meta.json");
    text = plat_read_file(path, 1 << 20, &n);
    j = text ? nmzp_json_parse(text, n, 16, NULL, 0) : NULL;
    if (j) {
        nmzp_buf b;
        nmzp_jw w;
        double d = 0;
        nmzp_buf_init(&b);
        nmzp_jw_init(&w, &b);
        nmzp_jw_obj(&w);
        nmzp_jw_kstr(&w, "owner", nmzp_json_get_str(j, "owner"));
        nmzp_json_get_num(j, "created", &d);
        nmzp_jw_kint(&w, "created", (long long)d);
        nmzp_json_get_num(j, "updated", &d);
        nmzp_jw_kint(&w, "updated", (long long)d);
        nmzp_json_get_num(j, "version", &d);
        nmzp_jw_kint(&w, "version", (long long)d);
        nmzp_jw_kstr(&w, "desc", "\"params\":17,\"sequence\":false");
        nmzp_jw_kstr(&w, "desc_short", "\"params\":17");
        nmzp_jw_end_obj(&w);
        plat_write_file(path, b.data, b.len);
        nmzp_buf_free(&b);
    }
    CHECK(j != NULL, "it-xor's metadata to rewrite");
    nmzp_json_free(j);
    free(text);
}

/* ------------------------------------------- sizes past 2^31-1 (§4.5) */

/* one request as a client that reads sizes past 2^31-1 whole (wide: its HELLO says wide_sizes) or not (an older
 * program): 0 = answered (*v), 1 = an ERROR (e) */
static int call_sized(int wide, req *r, nmzp_val **v, nmzp_error *e) {
    nmzp_client c;
    int rc;
    nmzp_mw_end_map(&r->w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    nmzp_client_program(&c, "server_it", NULL);
    c.timeout_ms = 120000;
    c.wide_sizes_in = wide;
    rc = nmzp_call(&c, &r->b, v, e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r->b);
    return rc;
}

/* a refusal of §4.5: payload_too_large naming the size and wide_sizes */
static int wide_refusal(const nmzp_error *e, const char *key, const char *value) {
    const char *m = nmzp_error_message(e);
    char want[80];
    snprintf(want, sizeof want, "\"%s\" is %s", key, value);
    /* (round 5d) it names what the client lacks, not a version: a 2.3.0-dev client may lack it too */
    return e->code == NMZP_E_PAYLOAD_TOO_LARGE && m && strstr(m, want) &&
           strstr(m, "the largest number this program reads") && !strstr(m, "2.3");
}

/* the subscription's head (as nmzp_call_events gives it), then it is left */
static int leave_at_once(void *user, const char *event, long long seq, const nmzp_val *data) {
    (void)user, (void)event, (void)seq, (void)data;
    return 1;
}

/* the number after "KEY": in a job's file set to value (the file as the server wrote it) */
static int set_json_number(char **text, const char *key, const char *value) {
    char want[80], *at, *end, *out;
    size_t n;
    snprintf(want, sizeof want, "\"%s\":", key);
    if (!(at = strstr(*text, want))) return -1;
    at += strlen(want);
    while (*at == ' ') at++;
    for (end = at; *end == '-' || (*end >= '0' && *end <= '9'); end++) {
    }
    n = strlen(*text) - (size_t)(end - at) + strlen(value) + 1;
    if (!(out = malloc(n))) return -1;
    snprintf(out, n, "%.*s%s%s", (int)(at - *text), *text, value, end);
    free(*text);
    *text = out;
    return 0;
}

static const char *str_or(const nmzp_val *v, const char *key, const char *dflt);

/* the str of "KEY":"..." in a job's file set to value */
static int set_json_str(char **text, const char *key, const char *value) {
    char want[80], *at, *end, *out;
    size_t n;
    snprintf(want, sizeof want, "\"%s\":\"", key);
    if (!(at = strstr(*text, want))) return -1;
    at += strlen(want);
    if (!(end = strchr(at, '"'))) return -1;
    n = strlen(*text) - (size_t)(end - at) + strlen(value) + 1;
    if (!(out = malloc(n))) return -1;
    snprintf(out, n, "%.*s%s%s", (int)(at - *text), *text, value, end);
    free(*text);
    *text = out;
    return 0;
}

/* the job id's file as the server wrote it, its numbers (keys k, values v: n of them) and its state (NULL: as it is)
 * set; the server is stopped */
static void edit_job_file(const char *id, const char *const *k, const char *const *val, int n, const char *state) {
    char jobs[1100], path[1200], name[40], *text;
    size_t len;
    int i, bad = 0;
    path_in(jobs, sizeof jobs, "jobs");
    snprintf(name, sizeof name, "%s.json", id);
    plat_join(path, sizeof path, jobs, name);
    text = plat_read_file(path, 1 << 20, &len);
    bad = !text;
    for (i = 0; i < n && !bad; i++) bad = set_json_number(&text, k[i], val[i]) != 0;
    if (!bad && state) bad = set_json_str(&text, "state", state) != 0;
    CHECK(!bad, "the job's file %s to change", path);
    if (!bad) plat_write_file(path, text, strlen(text));
    free(text);
}

static void t_wide_sizes(void) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    long long x = 0;
    char id[24], id2[24], st[24];
    int k;
    long long before = 0, version0 = 0, version1 = -1, jobs0 = -1;
    make_xor("it-wide", NULL);
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get_int(nmzp_get(v, "config"), "batch", &before) &&
              nmzp_get_int(v, "version", &version0),
          "the model before (batch %lld, version %lld): %s", before, version0, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* a change whose answer would carry a size past 2^31-1, from a client without wide_sizes: refused before
     * anything is changed (payload_too_large), the model as it was */
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    nmzp_mw_key(&r.w, "settings");
    nmzp_mw_map(&r.w);
    nmzp_mw_kstr(&r.w, "batch", "4294967301");
    nmzp_mw_end_map(&r.w);
    CHECK(call_sized(0, &r, &v, &e) == 1 && wide_refusal(&e, "batch", "4294967301") &&
              strstr(nmzp_error_message(&e), "nothing was changed"),
          "a change with a size past 2^31-1 in its answer, from a client without wide_sizes: payload_too_large (%s)",
          nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    x = 0;
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get_int(nmzp_get(v, "config"), "batch", &x) && x == before &&
              nmzp_get_int(v, "version", &version1) && version1 == version0,
          "the refused models.set left the model as it was (batch %lld, version %lld): %s", x, version1,
          nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* a request that carries a size past 2^31-1 itself, from such a client: refused, nothing made */
    begin(&r, "jobs.list");
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get_int(v, "total", &jobs0), "the jobs before (%lld): %s", jobs0,
          nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-wide");
    nmzp_mw_kstr(&r.w, "dataset", "it-xor");
    nmzp_mw_kint(&r.w, "limit", 4294967297LL);
    CHECK(call_sized(0, &r, &v, &e) == 1 && e.code == NMZP_E_PAYLOAD_TOO_LARGE &&
              strstr(nmzp_error_message(&e), "\"limit\" is 4294967297") &&
              strstr(nmzp_error_message(&e), "nothing was changed"),
          "a change whose request has a size past 2^31-1, from a client without wide_sizes: refused (%s)",
          nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.list");
    x = -1;
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get_int(v, "total", &x) && x == jobs0,
          "and no job was made (%lld jobs, %lld before): %s", x, jobs0, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* a size past 2^32 in a request is read whole: a mini-batch of 2^32+5 rows is what the model keeps */
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    nmzp_mw_key(&r.w, "settings");
    nmzp_mw_map(&r.w);
    nmzp_mw_kstr(&r.w, "batch", "4294967301");
    nmzp_mw_end_map(&r.w);
    CHECK(call_sized(1, &r, &v, &e) == 0, "the same change from a client with wide_sizes: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get_int(nmzp_get(v, "config"), "batch", &x) && x == 4294967301LL,
          "the size read whole and kept (%lld), answered to a client with wide_sizes: %s", x, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    CHECK(call_sized(0, &r, &v, &e) == 1 && wide_refusal(&e, "batch", "4294967301"),
          "and refused to one without (a stored description): %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "models.list"); /* its short descriptions have no training settings: nothing past 2^31-1 */
    CHECK(call_sized(0, &r, &v, &e) == 0, "models.list is answered: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", "it-xor");
    CHECK(call_sized(0, &r, &v, &e) == 0, "the connection stays, and what fits in 32 bits is answered: %s",
          nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "models.set"); /* 2^31-1: the most an older program reads */
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    nmzp_mw_key(&r.w, "settings");
    nmzp_mw_map(&r.w);
    nmzp_mw_kstr(&r.w, "batch", "2147483647");
    nmzp_mw_end_map(&r.w);
    CHECK(call_sized(0, &r, &v, &e) == 0 && nmzp_get_int(nmzp_get(nmzp_get(v, "model"), "config"), "batch", &x) &&
              x == 2147483647LL,
          "2^31-1 is answered to a client without wide_sizes (%lld): %s", x, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* the sample's index past 2^32 is read whole, never cut to the row 1 it would be in 32 bits */
    for (k = 0; k < 2; k++) {
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", "it-xor");
        nmzp_mw_kstr(&r.w, "dataset", "it-xor");
        nmzp_mw_kint(&r.w, "sample", k ? 4294967297LL : 2147483649LL);
        CHECK(call_sized(1, &r, &v, &e) == 1 && e.code == NMZP_E_INVALID_ARGUMENT &&
                  strstr(nmzp_error_message(&e), k ? "sample 4294967297 is out of range" : "sample 2147483649 is out"),
              "a sample past 2^%d: %s", k ? 32 : 31, nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
    }
    /* a job's sizes in its file are read whole after a restart (a run of 3 x 10^9 mini-batches an epoch), and its
     * status and subscription go to a client with wide_sizes, refused to one without */
    submit("it-xor", "it-xor", 2, 0, NULL, id, sizeof id);
    v = job_end(id);
    CHECK(v && !strcmp(job_state(id, st, sizeof st), "succeeded"), "the job %s ends (%s)", id, st);
    nmzp_val_free(v);
    v = NULL;
    submit("it-xor", "it-xor", 2, 0, NULL, id2, sizeof id2); /* (2.3.0) and one that failed, to retry */
    v = job_end(id2);
    CHECK(v && !strcmp(job_state(id2, st, sizeof st), "succeeded"), "the job %s ends (%s)", id2, st);
    nmzp_val_free(v);
    v = NULL;
    proc_stop(&g_proc);
    {
        static const char *const k1[] = {"batches", "batches_done"}, *const v1[] = {"3000000000", "6000000000"};
        static const char *const k2[] = {"batches_done"}, *const v2[] = {"6000000000"};
        edit_job_file(id, k1, v1, 2, "failed");
        edit_job_file(id2, k2, v2, 1, "failed"); /* (its run's mini-batches past 2^31-1; a retry's start from 0) */
    }
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    x = 0;
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get_int(v, "done", &x) && x == 6000000000LL,
          "the job's mini-batches done, whole after a restart (%lld): %s", x, nmzp_error_message(&e));
    CHECK(nmzp_get_int(nmzp_get(v, "progress"), "batches", &x) && x == 3000000000LL, "and an epoch's (%lld)", x);
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(call_sized(0, &r, &v, &e) == 1 && e.code == NMZP_E_PAYLOAD_TOO_LARGE && strstr(nmzp_error_message(&e), "this program reads"),
          "refused to a client without wide_sizes: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    for (k = 0; k < 2; k++) { /* jobs.subscribe: its head is the job */
        nmzp_client c;
        nmzp_val *head = NULL;
        int rc;
        begin(&r, "jobs.subscribe");
        nmzp_mw_kstr(&r.w, "id", id);
        nmzp_mw_end_map(&r.w);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        c.timeout_ms = 120000;
        c.wide_sizes_in = k;
        rc = nmzp_call_events(&c, &r.b, &head, leave_at_once, NULL, &e);
        if (k) CHECK(rc == 0 || (rc == 1 && e.code == NMZP_E_CANCELLED), "a subscription with wide_sizes: %s", nmzp_error_message(&e));
        else CHECK(rc == 1 && e.code == NMZP_E_PAYLOAD_TOO_LARGE, "a subscription without: payload_too_large (%s)",
                   nmzp_error_message(&e));
        nmzp_val_free(head);
        nmzp_client_free(&c);
        nmzp_buf_free(&r.b);
        nmzp_error_clear(&e);
    }
    /* (2.3.0) jobs.list to a client without wide_sizes: the list, the job with a size past 2^31-1 in it without that
     * size (it refused the whole list), every other job whole */
    begin(&r, "jobs.list");
    CHECK(call_sized(0, &r, &v, &e) == 0, "jobs.list to a client without wide_sizes: answered (%s)", nmzp_error_message(&e));
    {
        const nmzp_val *items = nmzp_get(v, "items"), *it = NULL, *it2 = NULL;
        size_t i;
        long long b = -1, d = -1, t = -1;
        for (i = 0; items && i < items->n; i++) {
            const char *jid = nmzp_get_str(items->items[i], "id");
            if (jid && !strcmp(jid, id)) it = items->items[i];
            if (jid && !strcmp(jid, id2)) it2 = items->items[i];
        }
        CHECK(it && !nmzp_get(it, "done") && !nmzp_get(nmzp_get(it, "progress"), "batches") &&
                  nmzp_get_int(nmzp_get(it, "progress"), "epoch", &x) && !strcmp(str_or(it, "state", ""), "failed"),
              "the job %s is listed without its sizes past 2^31-1 (done, progress.batches), the rest there", id);
        CHECK(it2 && !nmzp_get(it2, "done") && nmzp_get_int(it2, "total", &t) && t > 0 &&
                  nmzp_get_int(nmzp_get(it2, "progress"), "batches", &b) && b > 0,
              "the job %s without done (past 2^31-1), with total (%lld) and progress.batches (%lld)", id2, t, b);
        for (i = 0; items && i < items->n; i++) {
            const char *jid = nmzp_get_str(items->items[i], "id");
            if (jid && strcmp(jid, id) && strcmp(jid, id2) && !nmzp_get(items->items[i], "done")) d = (long long)i;
        }
        CHECK(d < 0, "every other job has its sizes (item %lld has no \"done\")", d);
    }
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.list");
    x = 0;
    CHECK(call_sized(1, &r, &v, &e) == 0 && nmzp_get(v, "items") && nmzp_get(v, "items")->n &&
              nmzp_get_int(nmzp_get(v, "items")->items[0], "done", &x) && x == 6000000000LL,
          "jobs.list to a client with wide_sizes: whole (the newest's done %lld): %s", x, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* jobs.retry of a job whose run went past 2^31-1 mini-batches: the retried job starts from 0, and fits */
    begin(&r, "jobs.retry");
    nmzp_mw_kstr(&r.w, "id", id2);
    x = -1;
    CHECK(call_sized(0, &r, &v, &e) == 0 && nmzp_get_int(v, "done", &x) && x == 0,
          "jobs.retry of %s to a client without wide_sizes: retried (done %lld): %s", id2, x, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    v = job_end(id2);
    CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "the retried job %s ends: %s", id2, str_or(v, "state", "?"));
    nmzp_val_free(v);
    v = NULL;
    begin(&r, "jobs.retry"); /* one that would not fit after the retry either: 2 epochs of 3 x 10^9 */
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(call_sized(0, &r, &v, &e) == 1 && wide_refusal(&e, "total", "6000000000") &&
              strstr(nmzp_error_message(&e), "nothing was changed"),
          "jobs.retry of a job whose retry is past 2^31-1 to a client without wide_sizes: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.delete");
    nmzp_mw_kstr(&r.w, "id", id2);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete the job %s", id2);
    begin(&r, "jobs.delete");
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete the job %s", id);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "it-wide");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete it-wide");
}

static void t_restart(void) {
    char st[16];
    long long v1 = 0, v2 = 0;
    nmzp_val *v;
    make_xor("it-client", "client");
    v = get("models.describe", "name", "it-xor");
    nmzp_get_int(v, "version", &v1);
    nmzp_val_free(v);
    proc_stop(&g_proc);
    make_old_meta();
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    CHECK(model_storage("it-xor", st, sizeof st) == 0 && !strcmp(st, "server"), "a server model survives a restart");
    v = get("models.describe", "name", "it-xor");
    nmzp_get_int(v, "version", &v2);
    {
        long long params = 0;
        CHECK(nmzp_get_int(v, "params", &params) && params == 17 && nmzp_get(v, "layers") && nmzp_get(v, "config"),
              "an older store's model is described afresh (params %lld)", params);
    }
    nmzp_val_free(v);
    CHECK(v1 >= 1 && v1 == v2, "with its version (%lld, then %lld)", v1, v2);
    CHECK(model_storage("it-client", st, sizeof st) == 0 && !strcmp(st, "client"), "a client model survives a restart (its retention decides)");
    v = get("datasets.describe", "name", "it-xor");
    CHECK(v != NULL, "datasets survive a restart");
    nmzp_val_free(v);
    {
        req r;
        begin(&r, "models.list");
        CHECK(!strcmp(result(g_reader, &r), "ok"), "the tokens still work");
    }
}

/* a long CPU job on its own model (it-big: minutes at batch 1), in batch bid or none */
static void held_job(const char *model, const char *bid, char *id, size_t n, nmzp_error *e) {
    req r;
    nmzp_val *v = NULL;
    make_xor(model, NULL);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", "it-big");
    nmzp_mw_kstr(&r.w, "device", "cpu");
    if (bid) nmzp_mw_kstr(&r.w, "batch", bid);
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 10000);
    nmzp_mw_kint(&r.w, "batch", 1);
    nmzp_mw_kint(&r.w, "target_loss", 0);
    nmzp_mw_end_map(&r.w);
    id[0] = '\0';
    if (call(g_admin, &r, &v, e) == 0 && nmzp_get_str(v, "id")) snprintf(id, n, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
}

static void set_user_queue(const char *value) { /* the admin's own max_queued_jobs (nil: inherit) */
    req r;
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "user", "admin");
    nmzp_mw_kstr(&r.w, "key", "max_queued_jobs");
    if (value) nmzp_mw_kint(&r.w, "value", atol(value));
    else nmzp_mw_knil(&r.w, "value");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "max_queued_jobs of admin: %s", value ? value : "inherit");
}

static void running_wait(const char *a, const char *b) { /* both have started */
    char sa[24], sb[24];
    int k;
    for (k = 0; k < 200; k++) {
        job_state(a, sa, sizeof sa);
        job_state(b, sb, sizeof sb);
        if (!strcmp(sa, "running") && !strcmp(sb, "running")) break;
        nmzp_sleep_ms(50);
    }
}

static char *batch_of(const char *label, char *bid, size_t n) {
    nmzp_val *v = get("batches.create", "label", label);
    bid[0] = '\0';
    if (v && nmzp_get_str(nmzp_get(v, "batch"), "id")) snprintf(bid, n, "%s", nmzp_get_str(nmzp_get(v, "batch"), "id"));
    nmzp_val_free(v);
    return bid;
}

/* a batch larger than the queue: accepted whole, the jobs past the limit held and queued in
 * order as room frees; a held job cancels at once, the batch's cancel takes them all; held jobs stay
 * held over a restart; a job outside a batch still gets queue_full, and so does every job with
 * max_held 0 */
/* float64 columns. Windows trained from a CSV of prices, from its .nmzd with float64 columns and from a
 * float32 .nmzd: the first two give the same loss to the bit (the same windows, scaled in double), the
 * float32 file another; the server's parsed copy of the CSV is a version-2 file (SHA.f64.nmzd) */
static int f64_cache_v2 = 0;
static void f64_cache_file(const char *name, void *ud) {
    char path[1300];
    FILE *f;
    unsigned char h[12];
    if (!strstr(name, ".f64.nmzd")) return;
    snprintf(path, sizeof path, "%s/%s", (const char *)ud, name);
    if ((f = fopen(path, "rb")) != NULL) {
        if (fread(h, 1, 12, f) == 12 && h[8] == 2) f64_cache_v2++;
        fclose(f);
    }
}

static double f64_train(const char *dataset, char *st, size_t stn) {
    static int runs;
    req r;
    char id[24], copy[32];
    nmzp_val *v;
    double loss = -1;
    snprintf(copy, sizeof copy, "it-f64-%d", ++runs);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-f64");
    nmzp_mw_kstr(&r.w, "dataset", dataset);
    nmzp_mw_kstr(&r.w, "inputs", "open..close");
    nmzp_mw_kstr(&r.w, "targets", "next");
    nmzp_mw_kbool(&r.w, "header", 1);
    nmzp_mw_kstr(&r.w, "output_model", copy); /* a copy trains: the model stays as it was, every job starts from it */
    nmzp_mw_key(&r.w, "window");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "size", 8);
    nmzp_mw_kstr(&r.w, "scale", "minmax");
    nmzp_mw_kstr(&r.w, "scale_targets", "same");
    nmzp_mw_end_map(&r.w);
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 3); /* the model's own seed decides the shuffle: the same order every time */
    nmzp_mw_end_map(&r.w);
    submit_req(&r, id, sizeof id, dataset);
    v = job_end(id);
    snprintf(st, stn, "%s", v && nmzp_get_str(v, "state") ? nmzp_get_str(v, "state") : "?");
    if (v) nmzp_get_num(nmzp_get(v, "result"), "loss", &loss);
    if (v && strcmp(st, "succeeded")) printf("  %s: %s\n", dataset, str_err(v));
    nmzp_val_free(v);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", copy);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete the copy %s", copy);
    return loss;
}

static void t_nmzd_f64(void) {
    char *csv, path[1100], sets[1100], cache[1200], st[24];
    size_t w = 0, n = 0;
    int i;
    double l_csv, l_64, l_32;
    nmz_table *t = NULL;
    void *b;
    nmzp_val *caps = get("server.capabilities", NULL, NULL);
    const nmzp_val *cl = nmzp_get(caps, "capabilities");
    int has = 0;
    for (i = 0; cl && i < (int)cl->n; i++) has |= nmzp_str(cl->items[i]) && !strcmp(nmzp_str(cl->items[i]), "nmzd-f64");
    CHECK(has, "server.capabilities has nmzd-f64");
    nmzp_val_free(caps);
    csv = malloc(400 * 64);
    w += (size_t)snprintf(csv + w, 400 * 64 - w, "open,high,low,close,next\n");
    for (i = 0; i < 400; i++) { /* gold-like prices with three decimals: not exact in float32 */
        double o = 2650.0 + (double)((i * 37) % 101) * 0.013 + i * 0.001, c = o + (double)((i * 53) % 17 - 8) * 0.011;
        w += (size_t)snprintf(csv + w, 400 * 64 - w, "%.3f,%.3f,%.3f,%.3f,%.3f\n", o, (o > c ? o : c) + 0.123,
                              (o < c ? o : c) - 0.087, c, c + (double)((i * 29) % 13 - 6) * 0.007);
    }
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-gold", "csv", csv, w, NULL), "ok"), "upload it-gold.csv");
    plat_join(path, sizeof path, g_dir, "it-gold.csv");
    {
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(csv, 1, w, f);
            fclose(f);
        }
    }
    free(csv);
    CHECK(nmz_table_load(&t, path, NULL) == NMZ_OK, "the CSV loads locally");
    plat_join(path, sizeof path, g_dir, "it-gold64.nmzd");
    CHECK(t && nmz_table_save_nmzd_f64(t, 1, "auto", path) == NMZ_OK, "pack with float64 columns");
    b = plat_read_file(path, 1u << 26, &n);
    CHECK(b && n > 12 && ((unsigned char *)b)[8] == 2, "the packed file is version 2");
    CHECK(b && !strcmp(upload(g_admin, "datasets.upload", "it-gold64", "nmzd", b, n, NULL), "ok"), "upload it-gold64.nmzd");
    free(b);
    plat_join(path, sizeof path, g_dir, "it-gold32.nmzd");
    CHECK(t && nmz_table_save_nmzd(t, 1, path) == NMZ_OK, "pack as float32");
    b = plat_read_file(path, 1u << 26, &n);
    CHECK(b && !strcmp(upload(g_admin, "datasets.upload", "it-gold32", "nmzd", b, n, NULL), "ok"), "upload it-gold32.nmzd");
    free(b);
    nmz_table_free(t);
    {
        req m;
        begin(&m, "models.create");
        nmzp_mw_kstr(&m.w, "name", "it-f64");
        nmzp_mw_key(&m.w, "args");
        nmzp_mw_arr(&m.w);
        nmzp_mw_str(&m.w, "8x4");
        nmzp_mw_str(&m.w, "16:tanh");
        nmzp_mw_str(&m.w, "1:linear");
        nmzp_mw_str(&m.w, "--seed");
        nmzp_mw_str(&m.w, "5");
        nmzp_mw_str(&m.w, "--optimizer");
        nmzp_mw_str(&m.w, "adam");
        nmzp_mw_str(&m.w, "--lr");
        nmzp_mw_str(&m.w, "0.01");
        nmzp_mw_end_arr(&m.w);
        nmzp_mw_kbool(&m.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &m), "ok"), "create it-f64");
    }
    l_csv = f64_train("it-gold", st, sizeof st);
    CHECK(!strcmp(st, "succeeded"), "windows from the CSV: %s", st);
    l_64 = f64_train("it-gold64", st, sizeof st);
    CHECK(!strcmp(st, "succeeded"), "windows from the float64 .nmzd: %s", st);
    l_32 = f64_train("it-gold32", st, sizeof st);
    CHECK(!strcmp(st, "succeeded"), "windows from the float32 .nmzd: %s", st);
    printf("  windowed training loss: CSV %.17g, float64 .nmzd %.17g, float32 .nmzd %.17g\n", l_csv, l_64, l_32);
    CHECK(l_csv >= 0 && l_csv == l_64, "the CSV and the float64 file train to the same loss, bit for bit");
    CHECK(l_32 != l_csv, "the float32 file's windows differ (its prices were rounded before the scaling)");
    l_64 = f64_train("it-gold", st, sizeof st); /* again: from the parsed copy in memory */
    CHECK(l_64 == l_csv, "the CSV again (its parsed copy) gives the same loss");
    plat_join(sets, sizeof sets, g_dir, "datasets");
    plat_join(cache, sizeof cache, sets, ".cache");
    f64_cache_v2 = 0;
    plat_list_dir(cache, ".nmzd", f64_cache_file, cache);
    CHECK(f64_cache_v2 >= 1, "the CSV's parsed copy is SHA.f64.nmzd, version 2 (%d)", f64_cache_v2);
}

/* compressed uploads. The same dataset sent compressed and plain is one content (the SHA-256 of
 * the original bytes); a compressed resumable upload cut midway holds decoded bytes and resumes with a new
 * frame from that offset; a stream that decodes past its size, garbage, a window past the server's limit,
 * an unknown encoding: refused, with nothing stored */
typedef struct memsrc {
    const char *p;
    size_t left;
} memsrc;
static long mem_read(void *user, void *buf, size_t max) {
    memsrc *m = (memsrc *)user;
    size_t k = m->left < max ? m->left : max;
    memcpy(buf, m->p, k);
    m->p += k;
    m->left -= k;
    return (long)k;
}

static const char *zupload(const char *name, const char *data, size_t total, size_t offset, int resume, const char *sha,
                           int level, uint64_t *wire, char *sha_out) {
    req r;
    nmzp_client c;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    memsrc m;
    static char out[40];
    int rc;
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", "csv");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)total);
    nmzp_mw_kstr(&r.w, "encoding", "zstd");
    if (sha) nmzp_mw_kstr(&r.w, "sha256", sha);
    if (resume) {
        nmzp_mw_kbool(&r.w, "resume", 1);
        nmzp_mw_kint(&r.w, "offset", (long long)offset);
    }
    nmzp_mw_end_map(&r.w);
    m.p = data + offset;
    m.left = total - offset;
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    rc = nmzp_call_upload_zstd(&c, &r.b, total - offset, level, mem_read, &m, &v, &e, wire);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    if (sha_out) {
        const char *h = nmzp_get_str(nmzp_get(v, "dataset"), "sha256");
        snprintf(sha_out, 65, "%s", h ? h : "");
    }
    nmzp_val_free(v);
    snprintf(out, sizeof out, "%s", rc == 0 ? "ok" : e.name);
    if (rc) printf("  %s: %s\n", name, nmzp_error_message(&e));
    nmzp_error_clear(&e);
    return out;
}

/* a plain upload (no resume, no encoding) that names its file's SHA-256: the error name or "ok" */
static const char *upload_named(const char *name, const char *data, size_t n, const char *sha) {
    req r;
    nmzp_client c;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    static char out[40];
    int rc;
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", "csv");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)n);
    nmzp_mw_kstr(&r.w, "sha256", sha);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    rc = nmzp_call_upload_mem(&c, &r.b, data, n, &v, &e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_val_free(v);
    snprintf(out, sizeof out, "%s", rc == 0 ? "ok" : e.name);
    if (rc) printf("  %s: %s\n", name, nmzp_error_message(&e));
    nmzp_error_clear(&e);
    return out;
}

/* a raw upload with "encoding": "zstd" and the given stream bytes: the error name or "ok" */
static const char *zraw(const char *name, size_t size, const void *stream, size_t n) {
    req r;
    nmzp_client c;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    static char out[40];
    int rc;
    begin(&r, "datasets.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", "csv");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)size);
    nmzp_mw_kstr(&r.w, "encoding", "zstd");
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    rc = nmzp_call_upload_mem(&c, &r.b, stream, n, &v, &e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_val_free(v);
    snprintf(out, sizeof out, "%s", rc == 0 ? "ok" : e.name);
    nmzp_error_clear(&e);
    return out;
}

static int dataset_exists(const char *name) {
    nmzp_val *v = get("datasets.describe", "name", name);
    int ok = v && nmzp_get_str(v, "sha256");
    nmzp_val_free(v);
    return ok;
}

static void t_zstd_upload(void) {
    size_t n = 0, i, cut;
    char *csv = malloc(4u << 20), sha[65], got[65], st_sha[65];
    uint64_t wire = 0;
    long long held = 0;
    int k, has = 0;
    nmzp_val *caps = get("server.capabilities", NULL, NULL);
    const nmzp_val *cl = nmzp_get(caps, "capabilities");
    nmzp_client a;
    for (i = 0; cl && i < cl->n; i++) has |= nmzp_str(cl->items[i]) && !strcmp(nmzp_str(cl->items[i]), "upload-zstd");
    nmzp_val_free(caps);
    CHECK(has, "server.capabilities has upload-zstd");
    for (i = 0; n < (3u << 20); i++) /* 3 MiB of price rows: compressible */
        n += (size_t)snprintf(csv + n, (4u << 20) - n, "%.3f,%.3f,%.3f,%d\n", 2650.0 + (double)(i % 997) * 0.013,
                              2649.0 + (double)(i * 7 % 389) * 0.011, 1.0 + (double)(i % 13) * 0.25, (int)(i % 3));
    nmzp_sha256_hex(csv, n, sha);
    /* compressed, whole: the dataset is the original bytes */
    CHECK(!strcmp(zupload("it-z1", csv, n, 0, 0, sha, 3, &wire, got), "ok"), "a compressed upload");
    CHECK(!strcmp(got, sha), "its SHA-256 is the original bytes' (%s)", got);
    CHECK(wire > 0 && wire < n / 2, "%lu bytes went as %llu", (unsigned long)n, (unsigned long long)wire);
    printf("  zstd upload: %lu bytes as %llu (%.1f%%)\n", (unsigned long)n, (unsigned long long)wire, 100.0 * (double)wire / (double)n);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-z1p", "csv", csv, n, NULL), "ok"), "the same file plain");
    {
        nmzp_val *v = get("datasets.describe", "name", "it-z1p");
        snprintf(st_sha, sizeof st_sha, "%s", v && nmzp_get_str(v, "sha256") ? nmzp_get_str(v, "sha256") : "");
        nmzp_val_free(v);
    }
    CHECK(!strcmp(st_sha, sha), "plain and compressed: the same content");
    /* a named SHA-256 that is not the file's */
    {
        char bad[65];
        snprintf(bad, sizeof bad, "%s", sha);
        bad[0] = bad[0] == 'a' ? 'b' : 'a';
        CHECK(!strcmp(zupload("it-z-badsha", csv, n, 0, 0, bad, 3, NULL, NULL), "integrity_error"), "a wrong sha256: refused");
        CHECK(!dataset_exists("it-z-badsha"), "and not stored");
        /* the same plain (1.1): the bytes received are checked against the name too */
        CHECK(!strcmp(upload_named("it-p-badsha", csv, n, bad), "integrity_error"), "plain, a wrong sha256: refused");
        CHECK(!dataset_exists("it-p-badsha"), "and not stored");
        CHECK(!strcmp(upload_named("it-p-sha", csv, n, sha), "ok") && dataset_exists("it-p-sha"), "plain, its sha256: taken");
    }
    /* resumable and compressed: cut after part of the stream; the server holds decoded bytes */
    {
        nmzp_buf z;
        nmzp_zenc *enc = nmzp_zenc_new(3, NMZP_ZSTD_WINDOW_LOG, n, NULL, 0);
        req r;
        nmzp_buf_init(&z);
        CHECK(enc && nmzp_zenc_feed(enc, csv, n, 1, &z, NULL, 0) == 0, "compress the file");
        nmzp_zenc_free(enc);
        cut = z.len / 2;
        nmzp_client_init(&a, "127.0.0.1", g_port, g_admin);
        if (nmzp_client_connect(&a, NULL) == 0) {
            begin(&r, "datasets.upload");
            nmzp_mw_kstr(&r.w, "name", "it-z2");
            nmzp_mw_kstr(&r.w, "format", "csv");
            nmzp_mw_kbool(&r.w, "overwrite", 1);
            nmzp_mw_kint(&r.w, "size", (long long)n);
            nmzp_mw_kbool(&r.w, "resume", 1);
            nmzp_mw_kint(&r.w, "offset", 0);
            nmzp_mw_kstr(&r.w, "sha256", sha);
            nmzp_mw_kstr(&r.w, "encoding", "zstd");
            nmzp_mw_end_map(&r.w);
            nmzp_client_send(&a, NMZP_REQUEST, NMZP_MORE, 7, r.b.data, r.b.len);
            nmzp_buf_free(&r.b);
            for (i = 0; i < cut; i += 65536) nmzp_client_send(&a, NMZP_DATA, NMZP_MORE, 7, z.data + i, cut - i < 65536 ? cut - i : 65536);
            nmzp_sleep_ms(200);
            nmzp_client_free(&a);
        }
        nmzp_buf_free(&z);
        for (k = 0; k < 100 && (held = held_bytes("it-z2", n, sha)) <= 0; k++) nmzp_sleep_ms(50);
        nmzp_sleep_ms(300);
        held = held_bytes("it-z2", n, sha);
        CHECK(held > 0 && held < (long long)n, "a cut compressed upload holds %lld decoded bytes of %lu", held, (unsigned long)n);
        CHECK(!strcmp(zupload("it-z2", csv, n, (size_t)held, 1, sha, 3, NULL, got), "ok"),
              "resumed compressed from the decoded offset %lld", held);
        CHECK(!strcmp(got, sha), "the resumed file is the original");
        CHECK(held_bytes("it-z2", n, sha) == 0, "nothing held any more");
    }
    { /* a stream that decodes past its announced size (a bomb), garbage, an unknown encoding */
        nmzp_buf z;
        nmzp_zenc *enc = nmzp_zenc_new(3, NMZP_ZSTD_WINDOW_LOG, n, NULL, 0);
        req r;
        nmzp_val *v = NULL;
        nmzp_error e = {0};
        nmzp_buf_init(&z);
        if (enc) nmzp_zenc_feed(enc, csv, n, 1, &z, NULL, 0);
        nmzp_zenc_free(enc);
        CHECK(!strcmp(zraw("it-z-bomb", 1000, z.data, z.len), "integrity_error"), "a stream past its size: integrity_error");
        CHECK(!dataset_exists("it-z-bomb"), "and nothing stored");
        CHECK(!strcmp(zraw("it-z-short", n + 10, z.data, z.len), "integrity_error"), "a stream short of its size");
        CHECK(!strcmp(zraw("it-z-junk", 100, "not zstd at all, not zstd at all", 32), "integrity_error"), "garbage");
        nmzp_buf_free(&z);
        begin(&r, "datasets.upload");
        nmzp_mw_kstr(&r.w, "name", "it-z-enc");
        nmzp_mw_kstr(&r.w, "format", "csv");
        nmzp_mw_kint(&r.w, "size", 6);
        nmzp_mw_kstr(&r.w, "encoding", "gzip");
        nmzp_mw_end_map(&r.w);
        nmzp_client_init(&a, "127.0.0.1", g_port, g_admin);
        CHECK(nmzp_call_upload_mem(&a, &r.b, "1,2,3\n", 6, &v, &e) == 1 && !strcmp(e.name, "bad_request"),
              "encoding gzip: bad_request (%s)", e.name);
        nmzp_client_free(&a);
        nmzp_buf_free(&r.b);
        nmzp_val_free(v);
        nmzp_error_clear(&e);
    }
    /* a window past the server's limit (1 MiB here): refused before anything is decoded */
    proc_stop(&g_proc);
    CHECK(start_server("limits.upload_zstd_window_mb", "1") == 0, "the server starts with upload_zstd_window_mb 1");
    CHECK(!strcmp(zupload("it-z3", csv, n, 0, 0, sha, 3, NULL, NULL), "payload_too_large"), "a 3 MiB window: payload_too_large");
    CHECK(!dataset_exists("it-z3"), "and nothing stored");
    proc_stop(&g_proc);
    CHECK(start_server("limits.upload_zstd_window_mb", "0") == 0, "the server starts with compressed uploads off");
    caps = get("server.capabilities", NULL, NULL);
    cl = nmzp_get(caps, "capabilities");
    for (i = 0, has = 0; cl && i < cl->n; i++) has |= nmzp_str(cl->items[i]) && !strcmp(nmzp_str(cl->items[i]), "upload-zstd");
    nmzp_val_free(caps);
    CHECK(!has, "upload-zstd is not announced with 0");
    CHECK(!strcmp(zupload("it-z4", csv, n, 0, 0, sha, 3, NULL, NULL), "bad_request"), "a compressed upload: bad_request");
    proc_stop(&g_proc);
    /* the storage quota is the only limit: a transfer that does not fit is refused before it starts, a model
     * made on the server when it is stored; each says the size, the use and what is free */
    CHECK(start_server("storage.quota_per_user_mb", "1") == 0, "the server starts with a quota of 1 MiB per user");
    {
        req r;
        nmzp_val *v = NULL, *x = NULL;
        nmzp_error e = {0};
        nmzp_client q;
        char *big = calloc(1, 2 << 20);
        begin(&r, "datasets.upload");
        nmzp_mw_kstr(&r.w, "name", "it-quota");
        nmzp_mw_kstr(&r.w, "format", "csv");
        nmzp_mw_kint(&r.w, "size", 2 << 20);
        nmzp_mw_end_map(&r.w);
        nmzp_client_init(&q, "127.0.0.1", g_port, g_admin);
        CHECK(big && nmzp_call_upload_mem(&q, &r.b, big, 2 << 20, &v, &e) == 1 && !strcmp(e.name, "quota_exceeded") &&
                  strstr(nmzp_error_message(&e), "(2.0 MiB) does not fit") && strstr(nmzp_error_message(&e), "quota: 1 MiB, of which") &&
                  strstr(nmzp_error_message(&e), "MiB used") && strstr(nmzp_error_message(&e), "MiB free"),
              "a 2 MiB upload over a 1 MiB quota: %s (%s)", e.name, nmzp_error_message(&e));
        nmzp_client_free(&q);
        nmzp_buf_free(&r.b);
        nmzp_val_free(v);
        free(big);
        CHECK(!dataset_exists("it-quota"), "and nothing stored");
        begin(&r, "models.create"); /* 361 k parameters: 1.4 MiB of weights */
        nmzp_mw_kstr(&r.w, "name", "it-big");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "600");
        nmzp_mw_str(&r.w, "600");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_end_arr(&r.w);
        CHECK(call(g_admin, &r, &x, &e) == 1 && !strcmp(e.name, "quota_exceeded") && strstr(nmzp_error_message(&e), "storing this model"),
              "a model over the quota: %s (%s)", e.name, nmzp_error_message(&e));
        nmzp_val_free(x);
        begin(&r, "models.describe");
        nmzp_mw_kstr(&r.w, "name", "it-big");
        CHECK(!strcmp(result(g_admin, &r), "not_found"), "and it is not stored");
        v = get("storage.usage", NULL, NULL);
        CHECK(v && nmzp_get(v, "uploads") && nmzp_get(v, "imports") && nmzp_get(v, "client_models") &&
                  nmzp_get(v, "disk_free"),
              "storage.usage says every kind (uploads, imports, client models) and the disk's free space");
        nmzp_val_free(v);
        nmzp_error_clear(&e);
    }
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    free(csv);
}

/* generation streamed as it is produced, with top-p, stop texts and the penalty; the same text as
 * models.generate's for the same seed; streaming refused for several texts and for a model of items */
static void t_generate_stream(void) {
    char *text = malloc(20000), *nm = malloc(4000);
    size_t w = 0;
    int i, has_s = 0, has_2 = 0;
    req r;
    nmzp_val *v = NULL, *head = NULL, *caps = get("server.capabilities", NULL, NULL);
    const nmzp_val *cl = nmzp_get(caps, "capabilities");
    nmzp_client c;
    nmzp_error e = {0};
    nmzp_buf got;
    for (i = 0; cl && i < (int)cl->n; i++) {
        has_s |= nmzp_str(cl->items[i]) && !strcmp(nmzp_str(cl->items[i]), "generate-stream");
        has_2 |= nmzp_str(cl->items[i]) && !strcmp(nmzp_str(cl->items[i]), "generate-2");
    }
    nmzp_val_free(caps);
    CHECK(has_s && has_2, "server.capabilities has generate-stream and generate-2");
    for (i = 0; w < 18000; i++) /* running text: long lines */
        w += (size_t)snprintf(text + w, 20000 - w, "the cat sat on the mat and the dog ate the bone while the bird sang. ");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-prose", "text", text, w, NULL), "ok"), "upload prose");
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-prose");
    text_layers(&r, k_prose_gpt);
    nmzp_mw_kstr(&r.w, "dataset", "it-prose");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "a character Transformer on prose");
    /* streamed */
    begin(&r, "models.generate_stream");
    nmzp_mw_kstr(&r.w, "name", "it-prose");
    nmzp_mw_kstr(&r.w, "prime", "the ");
    nmzp_mw_kint(&r.w, "length", 60);
    nmzp_mw_kint(&r.w, "seed", 7);
    nmzp_mw_kfloat(&r.w, "top_p", 0.9);
    nmzp_mw_kfloat(&r.w, "repetition_penalty", 1.2);
    nmzp_mw_key(&r.w, "stop");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "zz");
    nmzp_mw_str(&r.w, "dog");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_map(&r.w);
    nmzp_buf_init(&got);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &got, &e) == 0, "models.generate_stream: %s", nmzp_error_message(&e));
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    CHECK(head && nmzp_get_str(head, "kind") && !strcmp(nmzp_get_str(head, "kind"), "text"), "its head says text");
    nmzp_val_free(head);
    {
        size_t q;
        int found = 0;
        for (q = 0; q + 3 <= got.len; q++) found |= !memcmp(got.data + q, "dog", 3);
        CHECK(got.len > 0 && !found, "a streamed text without its stop text (%lu bytes)", (unsigned long)got.len);
    }
    /* the same request whole: the same text after the prime */
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", "it-prose");
    nmzp_mw_kstr(&r.w, "prime", "the ");
    nmzp_mw_kint(&r.w, "length", 60);
    nmzp_mw_kint(&r.w, "seed", 7);
    nmzp_mw_kfloat(&r.w, "top_p", 0.9);
    nmzp_mw_kfloat(&r.w, "repetition_penalty", 1.2);
    nmzp_mw_key(&r.w, "stop");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "zz");
    nmzp_mw_str(&r.w, "dog");
    nmzp_mw_end_arr(&r.w);
    CHECK(call(g_admin, &r, &v, NULL) == 0, "models.generate");
    {
        const nmzp_val *tx = nmzp_get(v, "texts");
        const char *t = tx && tx->n == 1 ? nmzp_str(tx->items[0]) : NULL;
        CHECK(t && strlen(t) == 4 + got.len && !memcmp(t + 4, got.data, got.len), "the streamed text is the whole one's");
    }
    nmzp_val_free(v);
    { /* (2.3.0's round 5d) any number of stop texts, as the library takes (they were at most 16): 40, the last "dog",
       * end the text as the two did */
        int q;
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-prose");
        nmzp_mw_kstr(&r.w, "prime", "the ");
        nmzp_mw_kint(&r.w, "length", 60);
        nmzp_mw_kint(&r.w, "seed", 7);
        nmzp_mw_kfloat(&r.w, "top_p", 0.9);
        nmzp_mw_kfloat(&r.w, "repetition_penalty", 1.2);
        nmzp_mw_key(&r.w, "stop");
        nmzp_mw_arr(&r.w);
        for (q = 0; q < 39; q++) nmzp_mw_str(&r.w, "zz");
        nmzp_mw_str(&r.w, "dog");
        nmzp_mw_end_arr(&r.w);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) == 0, "models.generate with 40 stop texts: %s", nmzp_error_message(&e));
        {
            const nmzp_val *tx = nmzp_get(v, "texts");
            const char *t = tx && tx->n == 1 ? nmzp_str(tx->items[0]) : NULL;
            CHECK(t && strlen(t) == 4 + got.len && !memcmp(t + 4, got.data, got.len), "40 stop texts end it as the two did");
        }
        nmzp_val_free(v);
    }
    { /* (2.3.0's round 5d) repetition_penalty: any finite value of 1 or more, as the library takes (at most 100
       * before): 1000 generates; below 1 is still refused */
        double pen[2] = {1000, 0.5};
        int q;
        for (q = 0; q < 2; q++) {
            begin(&r, "models.generate");
            nmzp_mw_kstr(&r.w, "name", "it-prose");
            nmzp_mw_kstr(&r.w, "prime", "the ");
            nmzp_mw_kint(&r.w, "length", 20);
            nmzp_mw_kint(&r.w, "seed", 7);
            nmzp_mw_kfloat(&r.w, "repetition_penalty", pen[q]);
            v = NULL;
            if (!q) {
                const nmzp_val *tx;
                CHECK(call(g_admin, &r, &v, &e) == 0 && (tx = nmzp_get(v, "texts")) && tx->n == 1,
                      "models.generate with repetition_penalty 1000: %s", nmzp_error_message(&e));
            } else
                CHECK(call(g_admin, &r, &v, &e) != 0 && e.code == NMZP_E_BAD_REQUEST &&
                          strstr(nmzp_error_message(&e), "repetition_penalty must be a finite number of 1 or more"),
                      "repetition_penalty 0.5: %s", nmzp_error_message(&e));
            nmzp_val_free(v);
        }
    }
    { /* more texts than max_generate_count (64): refused at once, saying the limit */
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-prose");
        nmzp_mw_kint(&r.w, "count", 65);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) != 0 && e.code == NMZP_E_INVALID_ARGUMENT && strstr(nmzp_error_message(&e), "max_generate_count 64"),
              "generate of 65 texts: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
    }
    v = NULL;
    nmzp_buf_free(&got);
    /* refused: several texts; a model of items */
    {
        static const char *const names[] = {"Anna", "Ben", "Clara", "David", "Emma", "Felix", "Greta", "Hugo", NULL};
        const char *errs[2];
        size_t wn = 0;
        int q, rep;
        for (rep = 0; rep < 10; rep++)
            for (q = 0; names[q]; q++) wn += (size_t)snprintf(nm + wn, 4000 - wn, "%s\n", names[q]);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-nm", "text", nm, wn, NULL), "ok"), "upload names");
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-names-gpt");
        {
            static const char *const gpt[] = {"32", "32:embed", "32:heads=4:ff=96:dropout=0.1", "32:heads=4:ff=96:dropout=0.1",
                                              "23:out", NULL};
            text_layers(&r, gpt);
        }
        nmzp_mw_kstr(&r.w, "dataset", "it-nm");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "a model of names");
        int k;
        for (k = 0; k < 2; k++) {
            nmzp_buf_init(&got);
            begin(&r, "models.generate_stream");
            nmzp_mw_kstr(&r.w, "name", k ? "it-names-gpt" : "it-prose");
            nmzp_mw_kint(&r.w, "length", 20);
            if (!k) nmzp_mw_kint(&r.w, "count", 2);
            nmzp_mw_end_map(&r.w);
            nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
            CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &got, &e) == 1, "refused (%d)", k);
            errs[k] = e.name;
            CHECK(!strcmp(errs[k], k ? "invalid_argument" : "bad_request"), "%s: %s", errs[k], nmzp_error_message(&e));
            nmzp_client_free(&c);
            nmzp_buf_free(&r.b);
            nmzp_val_free(head);
            head = NULL;
            nmzp_buf_free(&got);
        }
    }
    free(text);
    free(nm);
    nmzp_error_clear(&e);
}

/* ------------------------------------------------------ the model cache */

/* a generate's answer (caller frees): its text and where its net came from */
static nmzp_val *mc_generate(const char *model, int seed, const char **text, const char **source, double *load_s) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    const nmzp_val *tx;
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", model);
    nmzp_mw_kstr(&r.w, "prime", "the ");
    nmzp_mw_kint(&r.w, "length", 40);
    nmzp_mw_kint(&r.w, "seed", seed);
    *text = *source = NULL;
    if (load_s) *load_s = -1;
    if (call(g_admin, &r, &v, &e) != 0) {
        CHECK(0, "models.generate %s: %s", model, nmzp_error_message(&e));
        nmzp_error_clear(&e);
        return v;
    }
    tx = nmzp_get(v, "texts");
    *text = tx && tx->n == 1 ? nmzp_str(tx->items[0]) : NULL;
    *source = nmzp_get_str(v, "model_cache");
    if (load_s) nmzp_get_num(v, "load_s", load_s);
    nmzp_error_clear(&e);
    return v;
}

/* one predict of a 2-input model: where its net came from ("" = failed) */
static const char *mc_predict(const char *model) {
    static char out[4][16];
    static int k;
    req r;
    nmzp_val *v = NULL;
    begin(&r, "models.predict");
    nmzp_mw_kstr(&r.w, "name", model);
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 0);
    nmzp_mw_int(&r.w, 1);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_arr(&r.w);
    k = (k + 1) % 4;
    snprintf(out[k], sizeof out[k], "%s", call(g_admin, &r, &v, NULL) == 0 && nmzp_get_str(v, "model_cache") ?
                                               nmzp_get_str(v, "model_cache") : "");
    nmzp_val_free(v);
    return out[k];
}

/* server.capabilities model_cache: one number (-1 = absent) */
static double mc_stat(const char *key) {
    nmzp_val *caps = get("server.capabilities", NULL, NULL);
    double d = -1;
    if (!nmzp_get_num(nmzp_get(caps, "model_cache"), key, &d)) d = -1;
    nmzp_val_free(caps);
    return d;
}

static void mc_create(const char *name, const char *a, const char *b, const char *c, const char *d) {
    req r;
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, a);
    nmzp_mw_str(&r.w, b);
    nmzp_mw_str(&r.w, c);
    if (d) nmzp_mw_str(&r.w, d);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "create %s", name);
}

typedef struct mc_arg {
    int ok, same;
    const char *want;
} mc_arg;

static void mc_worker(void *arg) {
    mc_arg *a = (mc_arg *)arg;
    int i;
    for (i = 0; i < 3; i++) {
        const char *t, *src;
        nmzp_val *v = mc_generate("it-mc", 11, &t, &src, NULL);
        a->ok += t != NULL;
        a->same += t && a->want && !strcmp(t, a->want);
        nmzp_val_free(v);
    }
}

static void t_model_cache(void) {
    const char *t1, *t2, *t3, *t4, *s1, *s2, *s3, *s4;
    nmzp_val *v1, *v2, *v3, *v4, *caps;
    double l1 = -1, l2 = -1, last_use, waited = -1;
    char id[24], *t1_copy = NULL;
    int i, has = 0;
    req r;
    proc_stop(&g_proc);
    CHECK(start_server("compute.model_cache_idle_minutes", "1") == 0, "the server starts with model_cache_idle_minutes 1");
    caps = get("server.capabilities", NULL, NULL);
    for (i = 0; caps && nmzp_get(caps, "capabilities") && i < (int)nmzp_get(caps, "capabilities")->n; i++)
        has |= nmzp_str(nmzp_get(caps, "capabilities")->items[i]) &&
               !strcmp(nmzp_str(nmzp_get(caps, "capabilities")->items[i]), "model-cache");
    nmzp_val_free(caps);
    CHECK(has && mc_stat("limit_mb") == 2048 && mc_stat("models") == 0, "model-cache announced; 2048 MiB, empty");
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-mc");
    text_layers(&r, k_prose_gpt);
    nmzp_mw_kstr(&r.w, "dataset", "it-prose");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "a character Transformer it-mc");
    /* a second generate takes the net from the cache and gives the same text */
    v1 = mc_generate("it-mc", 11, &t1, &s1, &l1);
    v2 = mc_generate("it-mc", 11, &t2, &s2, &l2);
    CHECK(s1 && !strcmp(s1, "miss") && s2 && !strcmp(s2, "hit"), "first from the file (%s), then from the cache (%s)",
          s1 ? s1 : "?", s2 ? s2 : "?");
    CHECK(t1 && t2 && !strcmp(t1, t2), "the same text from the cache");
    CHECK(l2 >= 0 && l2 <= l1, "the cache's net in %.4f s, the file's in %.4f s", l2, l1);
    printf("  model cache: it-mc read in %.4f s, then taken from the cache in %.6f s\n", l1, l2);
    if (t1 && (t1_copy = malloc(strlen(t1) + 1)) != NULL) memcpy(t1_copy, t1, strlen(t1) + 1);
    nmzp_val_free(v1);
    nmzp_val_free(v2);
    { /* streamed: the head says hit, the text is the same */
        nmzp_client c;
        nmzp_error e = {0};
        nmzp_buf got;
        nmzp_val *head = NULL;
        begin(&r, "models.generate_stream");
        nmzp_mw_kstr(&r.w, "name", "it-mc");
        nmzp_mw_kstr(&r.w, "prime", "the ");
        nmzp_mw_kint(&r.w, "length", 40);
        nmzp_mw_kint(&r.w, "seed", 11);
        nmzp_mw_end_map(&r.w);
        nmzp_buf_init(&got);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &got, &e) == 0, "generate_stream: %s", nmzp_error_message(&e));
        nmzp_client_free(&c);
        nmzp_buf_free(&r.b);
        CHECK(nmzp_get_str(head, "model_cache") && !strcmp(nmzp_get_str(head, "model_cache"), "hit"),
              "the stream's head: from the cache");
        CHECK(t1_copy && got.len + 4 == strlen(t1_copy) && !memcmp(t1_copy + 4, got.data, got.len),
              "the streamed text is the same");
        nmzp_val_free(head);
        nmzp_buf_free(&got);
        nmzp_error_clear(&e);
    }
    CHECK(mc_stat("models") == 1 && mc_stat("hits") >= 2 && mc_stat("in_use") == 0 && mc_stat("mb") > 0,
          "server.capabilities: 1 model, %g hits, %g MiB", mc_stat("hits"), mc_stat("mb"));
    /* concurrent requests on the same model: each its own net, the same text, nothing left in use */
    {
        plat_thread th[6];
        mc_arg a[6];
        int ok = 0, same = 0;
        for (i = 0; i < 6; i++) {
            a[i].ok = a[i].same = 0;
            a[i].want = t1_copy;
            plat_thread_start(&th[i], mc_worker, &a[i]);
        }
        for (i = 0; i < 6; i++) {
            plat_thread_join(&th[i]);
            ok += a[i].ok;
            same += a[i].same;
        }
        CHECK(ok == 18 && same == 18, "18 concurrent generates: %d answered, %d with the same text", ok, same);
        CHECK(mc_stat("models") == 1 && mc_stat("in_use") == 0, "one copy cached (%g), none in use (%g)",
              mc_stat("models"), mc_stat("in_use"));
    }
    /* retrained: read again, never the old net */
    submit("it-mc", "it-prose", 1, 0, "cpu", id, sizeof id);
    nmzp_val_free(job_end(id));
    v3 = mc_generate("it-mc", 11, &t3, &s3, NULL);
    v4 = mc_generate("it-mc", 11, &t4, &s4, NULL);
    CHECK(s3 && !strcmp(s3, "miss") && s4 && !strcmp(s4, "hit"), "after training: from the file (%s), then cached (%s)",
          s3 ? s3 : "?", s4 ? s4 : "?");
    CHECK(t3 && t4 && !strcmp(t3, t4), "the retrained model's text from the cache is the file's");
    CHECK(t3 && t1_copy && strcmp(t3, t1_copy), "and not the old model's");
    nmzp_val_free(v3);
    nmzp_val_free(v4);
    /* overwritten by an upload (another model's file): read again */
    {
        nmzp_client c;
        nmzp_error e = {0};
        nmzp_buf file;
        nmzp_val *head = NULL;
        const char *tp, *sp, *tm, *sm;
        nmzp_val *vp, *vm;
        begin(&r, "models.download");
        nmzp_mw_kstr(&r.w, "name", "it-prose");
        nmzp_mw_end_map(&r.w);
        nmzp_buf_init(&file);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &file, &e) == 0, "download it-prose: %s", nmzp_error_message(&e));
        nmzp_client_free(&c);
        nmzp_buf_free(&r.b);
        nmzp_val_free(head);
        CHECK(!strcmp(upload(g_admin, "models.upload", "it-mc", NULL, file.data, file.len, NULL), "ok"),
              "it-mc overwritten with it-prose's file");
        nmzp_buf_free(&file);
        vm = mc_generate("it-mc", 11, &tm, &sm, NULL);
        vp = mc_generate("it-prose", 11, &tp, &sp, NULL);
        CHECK(sm && !strcmp(sm, "miss") && tm && tp && !strcmp(tm, tp), "after the upload: from the file (%s), it-prose's text",
              sm ? sm : "?");
        nmzp_val_free(vm);
        nmzp_val_free(vp);
        nmzp_error_clear(&e);
    }
    free(t1_copy);
    /* the idle release: a model unused for model_cache_idle_minutes (1) is freed (the check runs every 10 s) */
    last_use = nmzp_clock();
    for (i = 0; i < 1000; i++) {
        if (mc_stat("models") == 0) {
            waited = nmzp_clock() - last_use;
            break;
        }
        nmzp_sleep_ms(100);
    }
    CHECK(waited >= 40 && waited < 85, "the idle models freed %.0f s after their last use (1 minute idle, checked every 10 s)",
          waited);
    printf("  model cache: idle models freed %.0f s after their last use\n", waited);
    { /* a refused request leaves the net cached: a stream asked of a model of items, then the plain
       * generate that a program sends next, hits it (it was a miss every time) */
        nmzp_client c;
        nmzp_error e = {0};
        nmzp_buf got;
        nmzp_val *head = NULL, *gv;
        const char *gt, *gsrc;
        nmzp_buf_init(&got);
        begin(&r, "models.generate_stream");
        nmzp_mw_kstr(&r.w, "name", "it-names-gpt");
        nmzp_mw_kint(&r.w, "length", 20);
        nmzp_mw_end_map(&r.w);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &got, &e) == 1 && !strcmp(e.name, "invalid_argument"),
              "a stream of a model of items: refused (%s)", e.name);
        nmzp_client_free(&c);
        nmzp_buf_free(&r.b);
        nmzp_val_free(head);
        nmzp_buf_free(&got);
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-names-gpt");
        nmzp_mw_kint(&r.w, "length", 20);
        nmzp_mw_kint(&r.w, "seed", 5);
        gv = NULL;
        gt = NULL;
        CHECK(call(g_admin, &r, &gv, &e) == 0, "models.generate it-names-gpt: %s", nmzp_error_message(&e));
        gsrc = nmzp_get_str(gv, "model_cache");
        CHECK(gsrc && !strcmp(gsrc, "hit"), "the generate after it: from the cache (%s)", gsrc ? gsrc : "?");
        (void)gt;
        nmzp_val_free(gv);
        nmzp_error_clear(&e);
    }
    /* the bound: model_cache_mb 1; two models of 0.6 MiB: the least recently used goes; 2.5 MiB is never kept */
    proc_stop(&g_proc);
    CHECK(start_server("compute.model_cache_mb", "1") == 0, "the server starts with model_cache_mb 1");
    mc_create("it-mc-a", "2", "400", "400", "1");
    mc_create("it-mc-b", "2", "400", "400", "1");
    mc_create("it-mc-big", "2", "800", "800", "1");
    CHECK(!strcmp(mc_predict("it-mc-a"), "miss") && !strcmp(mc_predict("it-mc-a"), "hit"), "a: read, then cached");
    CHECK(!strcmp(mc_predict("it-mc-b"), "miss") && !strcmp(mc_predict("it-mc-b"), "hit"), "b: read, then cached");
    CHECK(!strcmp(mc_predict("it-mc-a"), "miss"), "a went to make room for b (1 MiB)");
    CHECK(mc_stat("models") == 1 && mc_stat("mb") <= 1.0 && mc_stat("evicted") >= 2, "1 model, %.2f MiB, %g evicted",
          mc_stat("mb"), mc_stat("evicted"));
    CHECK(!strcmp(mc_predict("it-mc-big"), "miss") && !strcmp(mc_predict("it-mc-big"), "miss"),
          "a model larger than the cache is never kept");
    /* off */
    proc_stop(&g_proc);
    CHECK(start_server("compute.model_cache_mb", "0") == 0, "the server starts with model_cache_mb 0");
    CHECK(!strcmp(mc_predict("it-mc-a"), "off") && !strcmp(mc_predict("it-mc-a"), "off") && mc_stat("models") == 0,
          "no cache: every request reads its file");
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
}

static void t_held(void) {
    char id[6][24], bid[24], st[24], name[32];
    nmzp_val *v;
    nmzp_error e = {0};
    int i, k;
    req r;
    set_user_queue("2");
    batch_of("it-held", bid, sizeof bid);
    for (i = 0; i < 6; i++) { /* two run (two workers), two wait in the queue, two are held */
        snprintf(name, sizeof name, "it-held%d", i);
        held_job(name, bid, id[i], sizeof id[i], &e);
        CHECK(id[i][0], "job %d of the batch is accepted: %s", i + 1, id[i][0] ? "" : nmzp_error_message(&e));
        if (i == 1) running_wait(id[0], id[1]); /* the first two have left the queue */
    }
    CHECK(!strcmp(job_state(id[2], st, sizeof st), "queued") && !strcmp(job_state(id[3], st, sizeof st), "queued"),
          "the 3rd and 4th wait in the queue (%s)", st);
    v = get("jobs.status", "id", id[4]);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "held") && nmzp_get_str(v, "waiting") &&
              strstr(nmzp_get_str(v, "waiting"), "room in the queue") && strstr(nmzp_get_str(v, "waiting"), "max_queued_jobs 2"),
          "the 5th is held, saying why: %s", v && nmzp_get_str(v, "waiting") ? nmzp_get_str(v, "waiting") : "?");
    nmzp_val_free(v);
    CHECK(count_state("held") == 2, "jobs.list with state held: %d", count_state("held"));
    v = get("batches.status", "id", bid);
    {
        long long h = -1, n = -1;
        nmzp_get_int(nmzp_get(v, "counts"), "held", &h);
        nmzp_get_int(v, "jobs", &n);
        CHECK(h == 2 && n == 6, "the batch counts its held jobs (%lld of %lld)", h, n);
    }
    nmzp_val_free(v);
    held_job("it-held-alone", NULL, name, sizeof name, &e); /* outside a batch the queue's limit holds as before */
    CHECK(!name[0] && !strcmp(e.name, "queue_full"), "a job outside a batch: %s", name[0] ? "accepted" : e.name);
    /* a restart keeps them held (the two that ran are interrupted and queued again by themselves) */
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    CHECK(!strcmp(job_state(id[4], st, sizeof st), "held") && !strcmp(job_state(id[5], st, sizeof st), "held"),
          "both still held after the restart (%s)", st);
    CHECK(log_has("held=2", "the queue after the restart"), "the restart's log line counts them");
    /* a queued job cancelled: the oldest held one takes its place, the next stays held */
    for (k = 0; k < 200 && (count_state("queued") > 2 || count_state("running") < 2); k++) nmzp_sleep_ms(50);
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", !strcmp(job_state(id[2], st, sizeof st), "queued") ? id[2] : id[3]);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel a queued job");
    for (k = 0; k < 60 && strcmp(job_state(id[4], st, sizeof st), "queued"); k++) nmzp_sleep_ms(50);
    CHECK(!strcmp(st, "queued"), "the oldest held job is queued in its place (%s)", st);
    CHECK(!strcmp(job_state(id[5], st, sizeof st), "held"), "the next one stays held (%s)", st);
    /* a held job cancelled ends at once, never having run */
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", id[5]);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel a held job");
    v = get("jobs.status", "id", id[5]);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "cancelled") && nmzp_is_nil(nmzp_get(v, "started")),
          "the held job is cancelled and never started");
    nmzp_val_free(v);
    /* the batch's cancel takes every job of it that has not ended */
    begin(&r, "batches.cancel");
    nmzp_mw_kstr(&r.w, "id", bid);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel the batch");
    for (i = 0; i < 6; i++) nmzp_val_free(job_end(id[i]));
    {
        char states[200] = "";
        for (i = 0, k = 0; i < 6; i++) {
            k += !strcmp(job_state(id[i], st, sizeof st), "cancelled");
            snprintf(states + strlen(states), sizeof states - strlen(states), "%s%s", i ? " " : "", st);
        }
        /* a job still preparing (reading it-big) at the restart's stop failed instead of being interrupted, so it
         * was not resumed and the batch's cancel missed it: now it resumes like a running one */
        CHECK(k == 6, "all 6 jobs of the batch are cancelled (%d: %s)", k, states);
    }
    /* max_held 0: past the limit a batch's job gets queue_full too */
    proc_stop(&g_proc);
    CHECK(start_server("jobs.max_held", "0") == 0, "the server starts with max_held 0");
    batch_of("it-held0", bid, sizeof bid);
    for (i = 0; i < 4; i++) {
        snprintf(name, sizeof name, "it-held%d", i);
        held_job(name, bid, id[i], sizeof id[i], &e);
        if (i == 1) running_wait(id[0], id[1]);
    }
    held_job("it-held4", bid, id[4], sizeof id[4], &e);
    CHECK(id[3][0] && !id[4][0] && !strcmp(e.name, "queue_full"), "with max_held 0 the 5th is refused: %s", e.name);
    begin(&r, "batches.cancel");
    nmzp_mw_kstr(&r.w, "id", bid);
    result(g_admin, &r);
    for (i = 0; i < 4; i++) nmzp_val_free(job_end(id[i]));
    set_user_queue(NULL);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    nmzp_error_clear(&e);
}

/* max_held_per_user, held jobs counted against max_queued_jobs outside a batch, and a batch announced
 * with its number of jobs refused whole when they do not fit */
static void t_hold_limits(void) {
    char id[6][24], bid[24], name[32];
    nmzp_val *v;
    nmzp_error e = {0};
    int i;
    req r;
    proc_stop(&g_proc);
    CHECK(start_server("jobs.max_held_per_user", "1") == 0, "the server starts with max_held_per_user 1");
    { /* an announced batch an earlier run left (the folder is kept between runs) would still reserve room */
        nmzp_val *l = get("batches.list", NULL, NULL);
        const nmzp_val *it = nmzp_get(l, "items");
        size_t k;
        for (k = 0; it && k < it->n; k++)
            if (nmzp_get_str(it->items[k], "label") && !strcmp(nmzp_get_str(it->items[k], "label"), "it-hl-whole")) {
                begin(&r, "batches.delete");
                nmzp_mw_kstr(&r.w, "id", nmzp_get_str(it->items[k], "id"));
                result(g_admin, &r);
            }
        nmzp_val_free(l);
    }
    set_user_queue("2");
    batch_of("it-hl", bid, sizeof bid);
    for (i = 0; i < 5; i++) { /* two run, two wait in the queue, one is held */
        snprintf(name, sizeof name, "it-hl%d", i);
        held_job(name, bid, id[i], sizeof id[i], &e);
        CHECK(id[i][0], "job %d of the batch is accepted: %s", i + 1, id[i][0] ? "" : nmzp_error_message(&e));
        if (i == 1) running_wait(id[0], id[1]);
    }
    held_job("it-hl5", bid, id[5], sizeof id[5], &e);
    CHECK(!id[5][0] && !strcmp(e.name, "queue_full") && strstr(nmzp_error_message(&e), "max_held_per_user 1"),
          "the 6th is refused: one held job is admin's limit (%s)", id[5][0] ? "accepted" : nmzp_error_message(&e));
    held_job("it-hl-alone", NULL, name, sizeof name, &e);
    CHECK(!name[0] && !strcmp(e.name, "queue_full") && strstr(nmzp_error_message(&e), "held batch jobs included"),
          "outside a batch the held job counts against max_queued_jobs (%s)", name[0] ? "accepted" : nmzp_error_message(&e));
    begin(&r, "batches.create");
    nmzp_mw_kstr(&r.w, "label", "it-hl-whole");
    nmzp_mw_kint(&r.w, "jobs", 3);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) != 0 && !strcmp(e.name, "queue_full") && strstr(nmzp_error_message(&e), "a batch of 3 jobs does not fit: 0 "
          "fit now"), "a batch of 3 jobs is refused whole, saying how many fit (%s)", nmzp_error_message(&e));
    nmzp_val_free(v);
    begin(&r, "batches.cancel");
    nmzp_mw_kstr(&r.w, "id", bid);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel the batch");
    for (i = 0; i < 5; i++) nmzp_val_free(job_end(id[i]));
    begin(&r, "batches.create"); /* now 2 fit in the queue and 1 held: 3 fit */
    nmzp_mw_kstr(&r.w, "label", "it-hl-whole");
    nmzp_mw_kint(&r.w, "jobs", 3);
    v = NULL;
    {
        long long ex = 0;
        CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_int(nmzp_get(v, "batch"), "expected", &ex) && ex == 3,
              "a batch of 3 that fits is made, with \"expected\": 3 (%s)", nmzp_error_message(&e));
    }
    if (nmzp_get_str(nmzp_get(v, "batch"), "id")) { /* its reserved room would outlive this run (10 minutes) */
        begin(&r, "batches.delete");
        nmzp_mw_kstr(&r.w, "id", nmzp_get_str(nmzp_get(v, "batch"), "id"));
        CHECK(!strcmp(result(g_admin, &r), "ok"), "delete the announced batch (its reservation goes with it)");
    }
    nmzp_val_free(v);
    set_user_queue(NULL);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    nmzp_error_clear(&e);
}

/* (2.3.0) [jobs] batch_reserve_s: how long an announced batch keeps its room (it was 10 minutes, fixed). With 1 s, a
 * second batch that does not fit beside the first's room fits once that second has passed */
static void t_batch_reserve(void) {
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    char first[24] = "", second[24] = "";
    req r;
    int k;
    proc_stop(&g_proc);
    g_extra2 = "jobs.batch_reserve_s=1";
    CHECK(start_server("jobs.max_held_per_user", "1") == 0, "the server starts with batch_reserve_s 1, max_held_per_user 1");
    g_extra2 = NULL;
    set_user_queue("2");
    for (k = 0; k < 3; k++) { /* a batch of 3 (2 queued, 1 held fit), one more at once (refused), one after 1.5 s */
        if (k == 2) nmzp_sleep_ms(1500);
        begin(&r, "batches.create");
        nmzp_mw_kstr(&r.w, "label", "it-reserve");
        nmzp_mw_kint(&r.w, "jobs", 3);
        v = NULL;
        if (k == 1) {
            CHECK(call(g_admin, &r, &v, &e) != 0 && !strcmp(e.name, "queue_full"),
                  "a second batch of 3 at once: its room is the first's (%s)", e.name);
        } else {
            CHECK(call(g_admin, &r, &v, &e) == 0, "a batch of 3 %s: made (%s)", k ? "after 1.5 s" : "",
                  nmzp_error_message(&e));
            snprintf(k ? second : first, sizeof first, "%s",
                     nmzp_get_str(nmzp_get(v, "batch"), "id") ? nmzp_get_str(nmzp_get(v, "batch"), "id") : "");
        }
        nmzp_val_free(v);
        nmzp_error_clear(&e);
    }
    for (k = 0; k < 2; k++) {
        begin(&r, "batches.delete");
        nmzp_mw_kstr(&r.w, "id", k ? second : first);
        if ((k ? second : first)[0]) result(g_admin, &r);
        else nmzp_buf_free(&r.b);
    }
    set_user_queue(NULL);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
}

/* held jobs move into the queue as soon as a restart has restored it, when the restart left room
 * (here the server's queue_size, 2 before and 16 after), not at the next scheduling pass or sweep */
static void t_held_restart(void) {
    char id[6][24], bid[24], st[24], name[32];
    nmzp_error e = {0};
    double t0, waited = -1;
    int i, k;
    proc_stop(&g_proc);
    CHECK(start_server("jobs.queue_size", "2") == 0, "the server starts with queue_size 2");
    batch_of("it-held-restart", bid, sizeof bid);
    for (i = 0; i < 6; i++) { /* two run, two wait in the queue, two are held */
        snprintf(name, sizeof name, "it-hr%d", i);
        held_job(name, bid, id[i], sizeof id[i], &e);
        CHECK(id[i][0], "job %d of the batch is accepted: %s", i + 1, id[i][0] ? "" : nmzp_error_message(&e));
        if (i == 1) running_wait(id[0], id[1]);
    }
    CHECK(!strcmp(job_state(id[4], st, sizeof st), "held") && !strcmp(job_state(id[5], st, sizeof st), "held"),
          "the 5th and 6th are held with queue_size 2 (%s)", st);
    proc_stop(&g_proc);
    t0 = nmzp_clock();
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with queue_size 16");
    for (k = 0; k < 400; k++) {
        if (!strcmp(job_state(id[4], st, sizeof st), "queued") || !strcmp(st, "preparing") || !strcmp(st, "running")) {
            waited = nmzp_clock() - t0;
            break;
        }
        nmzp_sleep_ms(5);
    }
    CHECK(waited >= 0, "the oldest held job left the held state after the restart (%s)", st);
    printf("  held -> queued %.3f s after the restart began (server start included)\n", waited);
    CHECK(log_has("promoted=2", "the queue after the restart"), "the restart's log line says both held jobs were promoted");
    CHECK(strcmp(job_state(id[5], st, sizeof st), "held"), "the 6th is not held either (%s)", st);
    {
        req r;
        begin(&r, "batches.cancel");
        nmzp_mw_kstr(&r.w, "id", bid);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel the batch");
    }
    for (i = 0; i < 6; i++) nmzp_val_free(job_end(id[i]));
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    nmzp_error_clear(&e);
}

/* a job the server's stop finds preparing (reading its data) is interrupted like a running one and runs again
 * after the restart; it failed before, which the batch cancel of t_held met as a flaky "5 of 6 cancelled". A big
 * file of its own content (no parsed copy cached) keeps the job preparing long enough to stop it there. */
static void t_stop_preparing(void) {
    char id[24], st[24] = "";
    size_t cap = 400000 * 12, w = 0;
    char *big = malloc(cap);
    int i, seen = 0;
    if (!big) return;
    for (i = 0; i < 400000; i++) w += (size_t)snprintf(big + w, cap - w, "%d,%d,%d\n", i & 1, (i >> 3) & 1, (i * 7 + 3) % 2);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-prep", "csv", big, w, NULL), "ok"), "upload it-prep");
    free(big);
    make_xor("it-prep", NULL);
    submit("it-prep", "it-prep", 10000, 1, NULL, id, sizeof id);
    for (i = 0; i < 2000 && id[0]; i++) {
        job_state(id, st, sizeof st);
        if (!strcmp(st, "preparing")) {
            seen = 1;
            break;
        }
        if (strcmp(st, "queued")) break;
        nmzp_sleep_ms(2);
    }
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    job_state(id, st, sizeof st);
    if (seen)
        CHECK(strcmp(st, "failed") && strcmp(st, "interrupted"), "a job stopped while preparing runs again after the "
              "restart (%s)", st);
    else
        printf("  (the job was %s before it could be seen preparing: not checked)\n", st);
    {
        req r;
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", id);
        result(g_admin, &r);
    }
    nmzp_val_free(job_end(id));
}

/* the cpu backend's thread count in server.capabilities; -1 if absent */
static long long cpu_threads_now(void) {
    nmzp_val *caps = get("server.capabilities", NULL, NULL);
    const nmzp_val *b = nmzp_get(caps, "backends");
    long long n = -1;
    size_t i;
    for (i = 0; b && i < b->n; i++)
        if (nmzp_get_str(b->items[i], "name") && !strcmp(nmzp_get_str(b->items[i], "name"), "cpu"))
            nmzp_get_int(b->items[i], "threads", &n);
    nmzp_val_free(caps);
    return n;
}

/* [compute] cpu_threads is the count the library computes with: it set OMP_NUM_THREADS after the OpenMP
 * runtime had read it, and changed nothing */
static void t_cpu_threads(void) {
    const long long t0 = cpu_threads_now();
    long long t1;
    proc_stop(&g_proc);
    CHECK(start_server("compute.cpu_threads", "3") == 0, "the server starts with cpu_threads 3");
    t1 = cpu_threads_now();
    /* a build without OpenMP computes on one thread whatever is set */
    CHECK(t1 == 3 || (t0 == 1 && t1 == 1), "cpu_threads 3: the CPU computes with %lld threads (default %lld)", t1, t0);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    CHECK(cpu_threads_now() == t0, "the default thread count again");
}

static int download_to(const char *name, int params, nmzp_buf *file, nmzp_val **head);

/* [compute] max_ram_mb caps the library's host memory: training that needs more is refused with out_of_memory before
 * its first step, the model's file is as it was, the server keeps running; with the memory back, the same job
 * trains */
static void t_memory_cap(void) {
    nmzp_buf before, after;
    nmzp_val *v = NULL, *head = NULL;
    req r;
    char id[24];
    int i;
    nmzp_buf_init(&before);
    nmzp_buf_init(&after);
    proc_stop(&g_proc);
    CHECK(start_server("compute.max_ram_mb", "1") == 0, "the server starts with max_ram_mb 1");
    mc_create("it-cap", "2", "2048:relu", "1", NULL); /* 25 thousand weights: 0.4 MiB with Adam's two moments */
    CHECK(download_to("it-cap", 1, &before, &head) == 0, "download it-cap");
    nmzp_val_free(head);
    head = NULL;
    { /* a test without a batch: passes that fit, the loss of a small batch written; a batch written that does not fit
       * is refused */
        static const long batch[3] = {400, 8, 0};
        double loss[3] = {0, -1, -2};
        nmzp_error e = {0};
        for (i = 0; i < 3; i++) {
            begin(&r, "models.test");
            nmzp_mw_kstr(&r.w, "name", "it-cap");
            nmzp_mw_kstr(&r.w, "dataset", "it-mid");
            if (batch[i]) nmzp_mw_kint(&r.w, "batch", batch[i]);
            if (call(g_admin, &r, &v, &e) == 0) nmzp_get_num(v, "loss", &loss[i]);
            if (i == 0)
                CHECK(!v && !strcmp(e.name, "out_of_memory"), "test with batch 400 is refused: %s", v ? "ok" : e.name);
            else
                CHECK(v != NULL, "test %s: %s", i == 1 ? "with batch 8" : "without a batch", v ? "ok" : nmzp_error_message(&e));
            nmzp_val_free(v);
            v = NULL;
        }
        CHECK(fabs(loss[2] - loss[1]) <= 1e-6 * fabs(loss[1]), "the same loss: %.9g, %.9g", loss[2], loss[1]);
        nmzp_error_clear(&e);
    }
    for (i = 0; i < 2; i++) {
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-cap");
        nmzp_mw_kstr(&r.w, "dataset", "it-mid");
        nmzp_mw_kstr(&r.w, "device", "cpu");
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 1);
        nmzp_mw_kint(&r.w, "batch", 400); /* 400 rows of 2048 activations, their gradients: 6 MiB */
        nmzp_mw_kint(&r.w, "target_loss", 0);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id, sizeof id, "a job larger than max_ram_mb");
        v = id[0] ? job_end(id) : NULL;
        if (i == 0) {
            const char *m = v ? nmzp_get_str(nmzp_get(v, "error"), "message") : NULL;
            CHECK(v && !strcmp(nmzp_get_str(v, "state"), "failed") &&
                      !strcmp(nmzp_get_str(nmzp_get(v, "error"), "name") ? nmzp_get_str(nmzp_get(v, "error"), "name") : "",
                              "out_of_memory") &&
                      m && strstr(m, "smaller batch"),
                  "a job that needs more than max_ram_mb fails with out_of_memory: %s", m ? m : "?");
            CHECK(server_alive(), "the server is still up");
            CHECK(download_to("it-cap", 1, &after, &head) == 0 && after.len == before.len &&
                      !memcmp(after.data, before.data, before.len),
                  "the model's file is as it was");
            nmzp_val_free(head);
            head = NULL;
            proc_stop(&g_proc);
            CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
        } else {
            CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "with the memory back, the same job trains: %s",
                  v && nmzp_get_str(v, "state") ? nmzp_get_str(v, "state") : "?");
        }
        nmzp_val_free(v);
        v = NULL;
    }
    nmzp_buf_free(&before);
    nmzp_buf_free(&after);
}

static const char *str_or(const nmzp_val *v, const char *key, const char *dflt);

/* 2.3.0: a stage of a plan that does not fit in memory is refused before it trains: it waits paused, saying what it
 * needs and what is available, and the stages after it wait behind it as they are (not cancelled); the server
 * logs the estimate's parts for it. With the memory back, `jobs resume` runs it, and the plan ends */
static void t_memory_plan(void) {
    static const char *const args[] = {"--epochs", "1", "--batch", "50", "--no-shuffle", NULL};
    char csv[200 * 8 + 16], id[4][24], w[400] = "";
    size_t n = 0;
    int k, paused = 0, seen = 0;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    const nmzp_val *jobs;
    req r;
    proc_stop(&g_proc);
    /* (2.3.0) the stages made 1.5 s apart, as a loaded machine may: stage 1 is refused for memory before stage 2 is
     * queued unless no stage starts before the plan is whole (it then failed alone, and its plan was cancelled) */
    plat_setenv("NMZS_TEST_PAUSE", "plan_stage:1500");
    CHECK(start_server("compute.max_ram_mb", "1") == 0, "the server starts with max_ram_mb 1");
    plat_setenv("NMZS_TEST_PAUSE", "");
    n += (size_t)snprintf(csv + n, sizeof csv - n, "a,b,y\n");
    for (k = 0; k < 200; k++) n += (size_t)snprintf(csv + n, sizeof csv - n, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (k ^ (k >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-mplan", "csv", csv, n, NULL), "ok"), "upload it-mplan (200 rows)");
    mc_create("it-mplan", "2", "8192:relu", "1", NULL); /* a mini-batch of 50: 1.6 MiB a layer's activations */
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-mplan");
    nmzp_mw_kstr(&r.w, "dataset", "it-mplan");
    nmzp_mw_kstr(&r.w, "device", "cpu");
    nmzp_mw_kbool(&r.w, "split", 1);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (k = 0; args[k]; k++) nmzp_mw_str(&r.w, args[k]);
    nmzp_mw_end_arr(&r.w);
    CHECK(call(g_admin, &r, &v, &e) == 0, "a plan of 4 stages: %s", nmzp_error_message(&e));
    jobs = nmzp_get(v, "jobs");
    CHECK(jobs && jobs->n == 4, "4 jobs: %d", jobs ? (int)jobs->n : -1);
    if (!jobs || jobs->n != 4) {
        nmzp_val_free(v);
        goto restart;
    }
    for (k = 0; k < 4; k++) snprintf(id[k], sizeof id[k], "%.23s", str_or(nmzp_at(jobs, (size_t)k), "id", ""));
    nmzp_val_free(v);
    for (k = 0; k < 300 && !paused; k++) { /* stage 1 refused: paused, with its reason */
        int p = 0;
        v = get("jobs.status", "id", id[0]);
        nmzp_get_bool(v, "paused", &p);
        if (p && !strcmp(str_or(v, "state", ""), "queued") && strstr(str_or(v, "waiting", ""), "it needs")) {
            paused = 1;
            snprintf(w, sizeof w, "%s", str_or(v, "waiting", ""));
        }
        seen |= !not_ended(str_or(v, "state", "queued"));
        nmzp_val_free(v);
        if (!paused && !seen) nmzp_sleep_ms(100);
    }
    CHECK(paused && strstr(w, "MiB of memory and ") && strstr(w, "MiB is available") && strstr(w, "jobs resume"),
          "stage 1, refused for memory, waits paused: %s", paused ? w : "(it did not)");
    CHECK(log_has(id[0], "message=memory device=cpu fits=no need_mb="), "the log has stage 1's estimate, by part");
    CHECK(log_has(id[0], "gradients_mb=") && log_has(id[0], "refused for memory: paused"),
          "the log has the parts and the refusal");
    for (k = 1; k < 4; k++) { /* the rest of the plan, as it was */
        v = get("jobs.status", "id", id[k]);
        CHECK(v && !strcmp(str_or(v, "state", ""), "queued") && strstr(str_or(v, "waiting", ""), id[k - 1]),
              "stage %d waits behind stage %d, not cancelled: %s (%s)", k + 1, k, str_or(v, "state", "?"),
              str_or(v, "waiting", ""));
        nmzp_val_free(v);
    }
restart: /* the plan as it was after a restart: stage 1 paused with its reason, the rest behind it (the first stage
          * claims the model first, though its later stages are newer) */
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    if (!paused) { nmzp_error_clear(&e); return; }
    for (k = 0; k < 4; k++) {
        int p = 0;
        v = get("jobs.status", "id", id[k]);
        nmzp_get_bool(v, "paused", &p);
        CHECK(v && !strcmp(str_or(v, "state", ""), "queued") && p == (k == 0) &&
                  (k || strstr(str_or(v, "waiting", ""), "paused: it needs")),
              "after the restart, stage %d is queued%s: %s (%s)", k + 1, k ? "" : ", paused with its reason",
              str_or(v, "state", "?"), str_or(v, "waiting", str_err(v)));
        nmzp_val_free(v);
    }
    begin(&r, "jobs.resume");
    nmzp_mw_kstr(&r.w, "id", id[0]);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) == 0, "resume stage 1: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    for (k = 0; k < 4; k++) {
        v = job_end(id[k]);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "with the memory back, stage %d trains: %s %s", k + 1,
              str_or(v, "state", "?"), v ? str_err(v) : "");
        nmzp_val_free(v);
    }
    CHECK(log_has(id[0], "message=memory device=cpu fits=yes"), "the log has stage 1's estimate when it fits");
    nmzp_error_clear(&e);
}

/* a model described without its weights: models.download "parameters": false gives the structure
 * (a structure-only net with the same layers and shapes, far smaller than the file), and
 * models.parameters the values of chosen layers, whole or their first columns: equal to the file's */
static int download_to(const char *name, int params, nmzp_buf *file, nmzp_val **head) {
    req r;
    nmzp_client c;
    nmzp_error e = {0};
    int rc;
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", name);
    if (!params) nmzp_mw_kbool(&r.w, "parameters", 0);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    rc = nmzp_call_download(&c, &r.b, head, nmzp_write_to_buf, file, &e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_error_clear(&e);
    return rc;
}

/* the training steps a model holds (its file, downloaded), -1 when it cannot be read */
static long long steps_of(const char *name) {
    nmzp_buf file;
    nmzp_val *head = NULL;
    char p[1100];
    FILE *f;
    nmz_net *net = NULL;
    long long steps = -1;
    nmzp_buf_init(&file);
    if (download_to(name, 1, &file, &head) == 0) {
        path_in(p, sizeof p, "it-steps.nmz");
        if ((f = fopen(p, "wb")) != NULL) {
            fwrite(file.data, 1, file.len, f);
            fclose(f);
        }
        if (nmz_net_load(&net, p) == NMZ_OK) steps = nmz_net_step(net);
        nmz_net_free(net);
        remove(p);
    }
    nmzp_val_free(head);
    nmzp_buf_free(&file);
    return steps;
}

/* 2.2.0: training updates the model it trains, save=client on a stored model too: stages queued at once chain
 * (each starts from the one before: the steps add up) and the model stays stored, with no NAME.jID; the jobs of a
 * model deleted and made again are marked model_gone, and not that model's */
static void t_train_updates(void) {
    char id[3][24], label[24], msg[64];
    long long v0 = 0, v1 = 0, st[3];
    nmzp_val *v;
    nmzp_error e = {0};
    const nmzp_val *items;
    int k, gone = 0, jid_named = 0;
    size_t i;
    req r;
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-upd");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_str(&r.w, "4:tanh");
    nmzp_mw_str(&r.w, "1:sigmoid");
    nmzp_mw_str(&r.w, "--seed");
    nmzp_mw_str(&r.w, "3");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kstr(&r.w, "save", "server");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "create it-upd (stored on the server)");
    v = get("models.describe", "name", "it-upd");
    nmzp_get_int(v, "version", &v0);
    nmzp_val_free(v);
    for (k = 0; k < 3; k++) { /* queued at once, as `train A B C --stages` with save=client */
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-upd");
        nmzp_mw_kstr(&r.w, "dataset", "it-xor");
        nmzp_mw_kstr(&r.w, "save", "client");
        snprintf(label, sizeof label, "stage%d", k + 1);
        nmzp_mw_kstr(&r.w, "as", label);
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 2);
        nmzp_mw_kint(&r.w, "batch", 1);
        nmzp_mw_end_map(&r.w);
        snprintf(msg, sizeof msg, "stage %d", k + 1);
        submit_req(&r, id[k], sizeof id[k], msg);
    }
    for (k = 0; k < 3; k++) {
        v = job_end(id[k]);
        CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded") && nmzp_get_str(v, "output_model") &&
                  !strcmp(nmzp_get_str(v, "output_model"), "it-upd"),
              "stage %d (%s) succeeded and trained it-upd itself", k + 1, id[k]);
        nmzp_val_free(v);
        snprintf(label, sizeof label, "it-upd@stage%d", k + 1);
        st[k] = steps_of(label);
    }
    CHECK(st[0] == 8 && st[1] == 2 * st[0] && st[2] == 3 * st[0],
          "each stage started from the one before: %lld, %lld, %lld steps (8 a stage)", st[0], st[1], st[2]);
    CHECK(steps_of("it-upd") == st[2], "it-upd is the last stage's model");
    v = get("models.describe", "name", "it-upd");
    nmzp_get_int(v, "version", &v1);
    CHECK(v1 == v0 + 3, "a version a stage: %lld -> %lld", v0, v1);
    CHECK(nmzp_get_str(v, "storage") && !strcmp(nmzp_get_str(v, "storage"), "server"), "it-upd is still stored on the server");
    nmzp_val_free(v);
    begin(&r, "models.list");
    nmzp_mw_kint(&r.w, "limit", 1000);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.list: %s", nmzp_error_message(&e));
    items = nmzp_get(v, "items");
    for (i = 0; items && i < items->n; i++)
        jid_named |= nmzp_get_str(items->items[i], "name") && !strncmp(nmzp_get_str(items->items[i], "name"), "it-upd.j", 8);
    CHECK(items && !jid_named, "no model it-upd.jID");
    nmzp_val_free(v);
    /* deleted and made again: the old jobs are not the new model's */
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "it-upd");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete it-upd");
    mc_create("it-upd", "2", "4", "1", NULL);
    v = get("jobs.status", "id", id[0]);
    CHECK(nmzp_get_bool(v, "model_gone", &gone) && gone, "a job of the deleted it-upd is marked model_gone");
    nmzp_val_free(v);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "it-upd");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete it-upd again");
    nmzp_error_clear(&e);
}

/* a rename writes every record of the model with one time: a second that ends meanwhile (here: a pause at each record)
 * leaves its newest version the newest, which `models delete --latest` restores (Lab's tests saw the older one, now
 * and then) */
static void t_rename_newest(void) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    char id[2][40], label[16];
    int k;
    proc_stop(&g_proc);
    plat_setenv("NMZS_TEST_PAUSE", "rename_record:700");
    CHECK(start_server(NULL, NULL) == 0, "the server starts (a pause at each record a rename writes)");
    plat_setenv("NMZS_TEST_PAUSE", "");
    { /* (its own data: it runs alone with --only too) */
        static const char csv[] = "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n";
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-ren-xor", "csv", csv, sizeof csv - 1, NULL), "ok"),
              "upload it-ren-xor");
    }
    mc_create("it-ren", "2", "4", "1", NULL);
    for (k = 0; k < 2; k++) { /* two versions, it-ren@v1 and the newer it-ren@v2 */
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-ren");
        nmzp_mw_kstr(&r.w, "dataset", "it-ren-xor");
        snprintf(label, sizeof label, "v%d", k + 1);
        nmzp_mw_kstr(&r.w, "as", label);
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 1);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id[k], sizeof id[k], label);
        v = job_end(id[k]);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "version %s (%s)", label, id[k]);
        nmzp_val_free(v);
    }
    begin(&r, "models.rename");
    nmzp_mw_kstr(&r.w, "name", "it-ren");
    nmzp_mw_kstr(&r.w, "new_name", "it-ren2");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "rename it-ren to it-ren2 (over a second: 3 records, 0.7 s each)");
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "it-ren2");
    nmzp_mw_kbool(&r.w, "latest", 1);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "restored_from", ""), "it-ren2@v2"),
          "the latest state deleted: it-ren2 goes on from its newest version, it-ren2@v2 (%s)",
          v ? str_or(v, "restored_from", "?") : nmzp_error_message(&e));
    nmzp_val_free(v);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "it-ren2");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete it-ren2");
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again (no pauses)");
    nmzp_error_clear(&e);
}

static const char *str_or(const nmzp_val *v, const char *key, const char *dflt) {
    const char *s = v ? nmzp_get_str(v, key) : NULL;
    return s ? s : dflt;
}

/* a job's epochs as its history has them: each epoch's learning rate, in order (at most max); the count */
static int epoch_rates(const char *id, double *lr, int max) {
    req r;
    nmzp_val *v = NULL;
    const nmzp_val *h;
    size_t i;
    int n = 0;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    nmzp_mw_kbool(&r.w, "history", 1);
    if (call(g_admin, &r, &v, NULL) != 0) {
        nmzp_val_free(v);
        return 0;
    }
    h = nmzp_get(v, "history");
    for (i = 0; h && i < h->n && n < max; i++)
        if (nmzp_get_num(h->items[i], "learning_rate", &lr[n])) n++;
    nmzp_val_free(v);
    return n;
}

/* a plan's request: model it-plan trained on it-plan, cut into parts of 50 rows (the server's split_rows here), 2
 * epochs of 5 updates a stage, warmup over the first quarter of the plan's updates */
static void plan_req(req *r) {
    static const char *const args[] = {"--epochs", "2", "--batch", "10", "--lr", "0.2", "--schedule", "warmup-cosine",
                                       "--warmup", "25%", "--no-shuffle", NULL};
    int k;
    begin(r, "jobs.train");
    nmzp_mw_kstr(&r->w, "model", "it-plan");
    nmzp_mw_kstr(&r->w, "dataset", "it-plan");
    nmzp_mw_kbool(&r->w, "split", 1);
    nmzp_mw_key(&r->w, "args");
    nmzp_mw_arr(&r->w);
    for (k = 0; args[k]; k++) nmzp_mw_str(&r->w, args[k]);
    nmzp_mw_end_arr(&r->w);
}

/* 2.3.0: a training job of one epoch measures its loss and accuracy as it trains (measured_in_training, in its
 * result, its epoch event and its file, kept across a restart; no evaluating pass: the timing line's evaluating_s
 * is 0), with the same validation as before; a job of two epochs makes the pass after each, and its file is
 * written as before (no such key) */
static void t_one_epoch(void) {
    static const char *const create[] = {"2", "4:tanh", "1", "--loss", "mse", "--seed", "4", NULL};
    char rows[120 * 8 + 16], id[2][24], a[64], path[1100], name[64];
    size_t n = 0;
    int k, b[2] = {-1, -1};
    double vl[2] = {NAN, NAN}, loss1 = NAN;
    nmzp_val *v;
    n += (size_t)snprintf(rows + n, sizeof rows - n, "a,b,y\n");
    for (k = 0; k < 120; k++) n += (size_t)snprintf(rows + n, sizeof rows - n, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (k ^ (k >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-one", "csv", rows, n, NULL), "ok"), "upload it-one");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-one-val", "csv", rows, 6 + 4 * 6, NULL), "ok"),
          "upload it-one-val");
    for (k = 0; k < 2; k++) {
        req r;
        int q;
        snprintf(name, sizeof name, "it-one%d", k + 1);
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", name);
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        for (q = 0; create[q]; q++) nmzp_mw_str(&r.w, create[q]);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "create %s", name);
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", name);
        nmzp_mw_kstr(&r.w, "dataset", "it-one");
        nmzp_mw_kstr(&r.w, "validation", "it-one-val");
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", k + 1);
        nmzp_mw_kint(&r.w, "batch", 10);
        nmzp_mw_kint(&r.w, "target_loss", 0);
        nmzp_mw_kint(&r.w, "patience", 0);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id[k], sizeof id[k], name);
    }
    for (k = 0; k < 2; k++) {
        const nmzp_val *res;
        v = job_end(id[k]);
        res = nmzp_get(v, "result");
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "job %s (%d epoch(s)) succeeded", id[k], k + 1);
        CHECK(res && nmzp_get_bool(res, "measured_in_training", &b[k]) && b[k] == !k,
              "job %s (%d epoch(s)): measured_in_training %d", id[k], k + 1, b[k]);
        nmzp_get_num(res, "val_loss", &vl[k]);
        if (!k) nmzp_get_num(res, "loss", &loss1);
        nmzp_val_free(v);
        snprintf(a, sizeof a, "id=%s message=timing", id[k]);
        CHECK(log_has(a, k ? "validating_s=" : "evaluating_s=0.0000 "), "job %s's timing line%s", id[k],
              k ? "" : ": no evaluating pass"); /* (two epochs of 120 rows: its passes may take less than 0.1 ms) */
        snprintf(name, sizeof name, "jobs/%s.json", id[k]);
        path_in(path, sizeof path, name);
        {
            size_t fn = 0;
            char *t = plat_read_file(path, 1 << 20, &fn);
            CHECK(t && (strstr(t, "\"measured_in_training\"") != NULL) == !k, "%s %s measured_in_training", name,
                  k ? "does not say" : "says");
            free(t);
        }
    }
    CHECK(isfinite(loss1) && isfinite(vl[0]) && isfinite(vl[1]), "the losses: %g, val %g and %g", loss1, vl[0], vl[1]);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    for (k = 0; k < 2; k++) {
        int m = -1;
        v = get("jobs.status", "id", id[k]);
        CHECK(nmzp_get_bool(nmzp_get(v, "result"), "measured_in_training", &m) && m == !k,
              "after the restart job %s says measured_in_training %d", id[k], m);
        nmzp_val_free(v);
    }
}

/* (round 5e) the parts of plans' stages cut now: the .data files of DATASETS/.parts (the default project's) */
static int parts_on_disk(void) {
    char sets[1100], dir[1200];
    int n = 0;
    path_in(sets, sizeof sets, "datasets");
    plat_join(dir, sizeof dir, sets, ".parts");
    if (plat_is_dir(dir)) plat_list_dir(dir, ".data", count_file, &n);
    return n;
}

/* 2.2.0 (train-plans): a dataset larger than split_rows is cut into parts, trained as a chain of stages (versions
 * stage1..4, each from the one before: the steps add up) with one learning-rate schedule (the warmup once, then the
 * rate falls to the last stage's end); a second plan's stages go on at stage5; --accumulate's result */
static void t_plans(void) {
    char csv[200 * 24 + 32], id[8][24], name[64];
    size_t n = 0;
    int k, rates = 0, falls = 1;
    double lr[16], rate[8];
    long long v0 = 0, v1 = 0, st[4], parts = 0, stages = 0;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    const nmzp_val *plan, *jobs, *items;
    req r;
    n += (size_t)snprintf(csv + n, sizeof csv - n, "a,b,y\n");
    for (k = 0; k < 200; k++) n += (size_t)snprintf(csv + n, sizeof csv - n, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (k ^ (k >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-plan", "csv", csv, n, NULL), "ok"), "upload it-plan (200 rows)");
    mc_create("it-plan", "2", "4:tanh", "1:sigmoid", NULL);
    v = get("models.describe", "name", "it-plan");
    nmzp_get_int(v, "version", &v0);
    nmzp_val_free(v);
    plan_req(&r);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) == 0, "a plan with split: %s", nmzp_error_message(&e));
    plan = nmzp_get(v, "plan");
    jobs = nmzp_get(v, "jobs");
    items = nmzp_get(plan, "items");
    nmzp_get_int(plan, "stages", &stages);
    nmzp_get_int(nmzp_at(nmzp_get(plan, "datasets"), 0), "parts", &parts);
    CHECK(stages == 4 && parts == 4 && jobs && jobs->n == 4 && items && items->n == 4 && nmzp_get_str(plan, "batch"),
          "200 rows cut into %lld parts of 50: %lld stages, a batch", parts, stages);
    if (!jobs || jobs->n != 4) { /* (nothing to wait for) */
        nmzp_val_free(v);
        nmzp_error_clear(&e);
        return;
    }
    for (k = 0; k < 4; k++) {
        const nmzp_val *it = nmzp_at(items, (size_t)k);
        double f = -1, s = -1;
        snprintf(id[k], sizeof id[k], "%.23s", str_or(nmzp_at(jobs, (size_t)k), "id", ""));
        snprintf(name, sizeof name, "stage%d", k + 1);
        nmzp_get_num(it, "schedule_from", &f);
        nmzp_get_num(it, "schedule_span", &s);
        CHECK(!strcmp(str_or(it, "label", ""), name) && fabs(f - 0.25 * k) < 1e-9 && fabs(s - 0.25) < 1e-9,
              "stage %d: %s, its quarter of the schedule from %g (span %g)", k + 1, str_or(it, "label", "?"), f, s);
        snprintf(name, sizeof name, "it-plan.p%02d", k + 1);
        CHECK(nmzp_str(nmzp_at(nmzp_get(it, "datasets"), 0)) && !strcmp(nmzp_str(nmzp_at(nmzp_get(it, "datasets"), 0)), name),
              "stage %d trains on %s", k + 1, name);
    }
    { /* (round 5e: split-on-demand) nothing cut yet: each part is cut when its stage runs, from the dataset */
        const nmzp_val *pt = nmzp_get(nmzp_at(items, 1), "parts");
        CHECK(!strcmp(str_or(plan, "cut", ""), "per_stage") && pt && pt->n == 1 &&
                  !strcmp(str_or(nmzp_at(pt, 0), "name", ""), "it-plan.p02") &&
                  !strcmp(str_or(nmzp_at(pt, 0), "dataset", ""), "it-plan"),
              "the plan cuts per stage: stage 2's part %s of %s", pt ? str_or(nmzp_at(pt, 0), "name", "?") : "?",
              pt ? str_or(nmzp_at(pt, 0), "dataset", "?") : "?");
    }
    nmzp_val_free(v);
    v = get("datasets.describe", "name", "it-plan.p02");
    CHECK(v == NULL, "the part it-plan.p02 is no dataset of the store (round 5e: cut when its stage runs)");
    nmzp_val_free(v);
    {
        int most = 0, w;
        for (w = 0; w < 400; w++) { /* (the stages are short: looked at while they run) */
            int on = parts_on_disk();
            char est[24];
            if (on > most) most = on;
            job_state(id[3], est, sizeof est);
            if (!not_ended(est)) break;
            nmzp_sleep_ms(5);
        }
        CHECK(most <= 1, "never two parts of it-plan on the disk at once (%d seen)", most);
    }
    for (k = 0; k < 4; k++) {
        v = job_end(id[k]);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "stage %d (%s) succeeded", k + 1, id[k]);
        nmzp_val_free(v);
        snprintf(name, sizeof name, "it-plan@stage%d", k + 1);
        st[k] = steps_of(name);
        lr[0] = lr[1] = 0;
        rates += epoch_rates(id[k], lr, 16) == 2;
        rate[2 * k] = lr[0];
        rate[2 * k + 1] = lr[1];
    }
    CHECK(st[0] == 10 && st[1] == 20 && st[2] == 30 && st[3] == 40,
          "each stage started from the one before: %lld, %lld, %lld, %lld steps (10 a stage)", st[0], st[1], st[2], st[3]);
    CHECK(parts_on_disk() == 0, "the plan's end: no part on the disk");
    v = get("models.describe", "name", "it-plan");
    nmzp_get_int(v, "version", &v1);
    nmzp_val_free(v);
    CHECK(v1 == v0 + 4, "a version a stage: %lld -> %lld", v0, v1);
    /* one schedule: the warmup over stage 1 (updates 1-10), then the rate falls at every epoch to the plan's end */
    for (k = 2; k < 8; k++) falls &= rate[k] < rate[k - 1];
    CHECK(rates == 4 && rate[0] < rate[1] && falls,
          "the rate warms up once and falls over the 4 stages: %.4g %.4g | %.4g %.4g | %.4g %.4g | %.4g %.4g", rate[0],
          rate[1], rate[2], rate[3], rate[4], rate[5], rate[6], rate[7]);
    /* a second plan on the model: its stages are 5..8, the parts (the same bytes) kept */
    plan_req(&r);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) == 0, "a second plan: %s", nmzp_error_message(&e));
    items = nmzp_get(nmzp_get(v, "plan"), "items");
    CHECK(items && items->n == 4 && !strcmp(str_or(nmzp_at(items, 0), "label", ""), "stage5") &&
              !strcmp(str_or(nmzp_at(items, 3), "label", ""), "stage8"),
          "the second plan's stages go on: %s ... %s", items ? str_or(nmzp_at(items, 0), "label", "?") : "?",
          items && items->n ? str_or(nmzp_at(items, items->n - 1), "label", "?") : "?");
    if (!items || items->n != 4) {
        nmzp_val_free(v);
        nmzp_error_clear(&e);
        return;
    }
    for (k = 0; k < 4; k++) snprintf(id[4 + k], sizeof id[4 + k], "%.23s", str_or(nmzp_at(items, (size_t)k), "job", ""));
    nmzp_val_free(v);
    /* its last stage: "after" names the earlier stage it waits for, when there is one. The stages are short, so
     * when it is read the others may have ended, and it may still be queued without one: its turn has come, and
     * the worker of the stage before it keeps the model in memory for it (it starts it next). t_fifo checks
     * "after" on a job that surely waits */
    v = get("jobs.status", "id", id[7]);
    {
        const char *s8 = str_or(v, "state", ""), *af = nmzp_get_str(v, "after");
        int earlier = 0, ended = 1;
        char est[24];
        for (k = 4; k < 7; k++) {
            earlier |= af && !strcmp(af, id[k]);
            /* (states only move on: a stage ended now had ended when stage 8 was read) */
            job_state(id[k], est, sizeof est);
            ended &= !strcmp(est, "succeeded") || !strcmp(est, "failed") || !strcmp(est, "cancelled");
        }
        CHECK(v && (af ? earlier && (!strcmp(s8, "queued") || !strcmp(s8, "held"))
                       : strcmp(s8, "queued") && strcmp(s8, "held") ? 1 : ended),
              "a waiting stage says the earlier stage it runs after, or none is ahead of it: after %s (%s; %s)",
              af ? af : "none", s8, str_or(v, "waiting", "no waiting text"));
    }
    nmzp_val_free(v);
    for (k = 4; k < 8; k++) nmzp_val_free(job_end(id[k]));
    CHECK(steps_of("it-plan@stage8") == 80 && steps_of("it-plan@stage1") == 10, "stage8 has 80 steps; stage1 is kept");
    v = get("jobs.status", "id", id[7]);
    CHECK(v && !nmzp_get(v, "after"), "a finished job runs after nothing");
    nmzp_val_free(v);
    /* models.copy: a saved version as a new model of its own, writable (trained further), the version unchanged */
    {
        static const char *const to[3] = {"it-copy", "it-copy", "it-copy@x"};
        int c, rc[3];
        for (c = 0; c < 3; c++) {
            begin(&r, "models.copy");
            nmzp_mw_kstr(&r.w, "name", "it-plan@stage1");
            nmzp_mw_kstr(&r.w, "new_name", to[c]);
            v = NULL;
            rc[c] = call(g_admin, &r, &v, &e);
            CHECK(c || (v && !strcmp(str_or(v, "copied_from", ""), "it-plan@stage1")), "models.copy: %s", nmzp_error_message(&e));
            nmzp_val_free(v);
        }
        CHECK(rc[0] == 0 && rc[1] != 0 && rc[2] != 0 && steps_of("it-copy") == 10,
              "it-plan@stage1 copied as it-copy (10 steps); a taken name and a version as the copy are refused");
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-copy");
        nmzp_mw_kstr(&r.w, "dataset", "it-plan");
        nmzp_mw_kint(&r.w, "limit", 50); /* (the plan's first part: round 5e keeps no part) */
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "--epochs");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_end_arr(&r.w);
        submit_req(&r, id[1], sizeof id[1], "a job on the copy");
        nmzp_val_free(job_end(id[1]));
        CHECK(steps_of("it-copy") > 10 && steps_of("it-plan@stage1") == 10, "the copy trains on; the version is unchanged");
    }
    /* --accumulate: the result says the update's batch */
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-plan");
    nmzp_mw_kstr(&r.w, "dataset", "it-plan");
    nmzp_mw_kint(&r.w, "limit", 50); /* (the plan's first part) */
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, "1");
    nmzp_mw_str(&r.w, "--batch");
    nmzp_mw_str(&r.w, "5");
    nmzp_mw_str(&r.w, "--accumulate");
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, id[0], sizeof id[0], "a job with --accumulate 2");
    v = job_end(id[0]);
    {
        long long b = 0, a = 0;
        nmzp_get_int(nmzp_get(v, "result"), "batch_size", &b);
        nmzp_get_int(nmzp_get(v, "result"), "accumulate", &a);
        CHECK(b == 5 && a == 2 && steps_of("it-plan") == 90, "--batch 5 --accumulate 2: the result says %lld x %lld; 10 "
              "backward passes over 50 rows (5 updates; %lld steps)", b, a, steps_of("it-plan"));
    }
    nmzp_val_free(v);
    v = NULL;
    { /* (2.3.0's round 5d) a plan's header rule reads a field of any length, as the library's: a first row whose
       * first field is a number of 80 characters is data (it was taken for a header: 99 rows, not 100) */
        char big[100 * 90 + 32], num[96];
        long long rows = 0;
        size_t q = 0;
        memset(num, '0', 80);
        num[0] = '0', num[1] = '.', num[79] = '1', num[80] = '\0';
        q += (size_t)snprintf(big + q, sizeof big - q, "%s,1,0\n", num);
        for (k = 1; k < 100; k++) q += (size_t)snprintf(big + q, sizeof big - q, "%d,%d,%d\n", k & 1, (k >> 1) & 1, k & 1);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-plan-long", "csv", big, q, NULL), "ok"), "upload it-plan-long");
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-plan");
        nmzp_mw_kstr(&r.w, "dataset", "it-plan-long");
        nmzp_mw_kbool(&r.w, "split", 1);
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "--epochs");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_end_arr(&r.w);
        CHECK(call(g_admin, &r, &v, &e) == 0 &&
                  nmzp_get_int(nmzp_at(nmzp_get(nmzp_get(v, "plan"), "datasets"), 0), "rows", &rows) && rows == 100,
              "a first row with a number of 80 characters is data: %lld rows (%s)", rows, nmzp_error_message(&e));
        if (nmzp_get_str(nmzp_get(v, "plan"), "batch")) {
            begin(&r, "batches.cancel");
            nmzp_mw_kstr(&r.w, "id", nmzp_get_str(nmzp_get(v, "plan"), "batch"));
            result(g_admin, &r);
        }
        jobs = nmzp_get(v, "jobs");
        for (k = 0; jobs && k < (int)jobs->n; k++) nmzp_val_free(job_end(str_or(nmzp_at(jobs, (size_t)k), "id", "")));
        nmzp_val_free(v);
    }
    nmzp_error_clear(&e);
}

/* 2.2.0 (train-resume): a job running when the server is killed resumes from its checkpoint when it starts again:
 * the epochs after it, to the same end (the steps of an uninterrupted run); jobs.status says where it went on. The
 * job queued behind it on the model (a plan's next stage) waits for it, then starts from its weights */
static void t_train_resume(void) {
    char csv[3000 * 24], id[24], next[24];
    size_t n = 0;
    int k;
    long long ep = 0, rb = -1, times = 0, epochs = 0, seen = 0;
    nmzp_val *v;
    req r;
    n += (size_t)snprintf(csv + n, sizeof csv - n, "a,b,y\n");
    for (k = 0; k < 3000; k++) n += (size_t)snprintf(csv + n, sizeof csv - n, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (k ^ (k >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-res", "csv", csv, n, NULL), "ok"), "upload it-res (3000 rows)");
    mc_create("it-res", "2", "32:tanh", "1:sigmoid", NULL);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-res");
    nmzp_mw_kstr(&r.w, "dataset", "it-res");
    nmzp_mw_kint(&r.w, "checkpoint_every", 1);
    nmzp_mw_kstr(&r.w, "as", "long"); /* its result, kept while the next job trains the model */
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, "40");
    nmzp_mw_str(&r.w, "--batch");
    nmzp_mw_str(&r.w, "1");
    nmzp_mw_str(&r.w, "--target-loss");
    nmzp_mw_str(&r.w, "0");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, id, sizeof id, "a long job with a checkpoint every epoch");
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-res");
    nmzp_mw_kstr(&r.w, "dataset", "it-res");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, "1");
    nmzp_mw_str(&r.w, "--batch");
    nmzp_mw_str(&r.w, "1");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, next, sizeof next, "a job queued behind it on the model");
    for (k = 0; k < 1200; k++) { /* its checkpoint at epoch 2 at least */
        v = get("jobs.status", "id", id);
        nmzp_get_int(nmzp_get(v, "checkpoint"), "epoch", &seen);
        nmzp_val_free(v);
        if (seen >= 2) break;
        nmzp_sleep_ms(50);
    }
    proc_kill(&g_proc); /* a crash, in the middle of an epoch */
    CHECK(start_server(NULL, NULL) == 0, "the server starts again after the kill");
    v = job_end(id);
    for (k = 0; k < 10 && v && strcmp(str_or(v, "state", ""), "succeeded"); k++) { /* (60 s each) */
        nmzp_val_free(v);
        v = job_end(id);
    }
    nmzp_get_int(nmzp_get(v, "resumed"), "epoch", &ep);
    nmzp_get_int(nmzp_get(v, "resumed"), "batch", &rb);
    nmzp_get_int(nmzp_get(v, "resumed"), "times", &times);
    nmzp_get_int(nmzp_get(v, "result"), "epochs", &epochs);
    CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && ep >= 3 && rb == 0 && times == 1 && epochs == 40,
          "the job resumed from its checkpoint: %s, at epoch %lld (batch %lld, %lld time), %lld epochs in all; its "
          "checkpoint was at epoch %lld when the server was killed", v ? str_or(v, "state", "?") : "gone", ep, rb, times,
          epochs, seen);
    nmzp_val_free(v);
    CHECK(steps_of("it-res@long") == 40LL * 3000, "the steps of an uninterrupted run: %lld", steps_of("it-res@long"));
    v = job_end(next);
    CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && steps_of("it-res") == 41LL * 3000,
          "the job queued behind it ran after it, from its weights: %s, %lld steps", v ? str_or(v, "state", "?") : "gone",
          steps_of("it-res"));
    nmzp_val_free(v);
}

/* 2.3.0: a plan of 4 stages (one epoch of 10 mini-batches each, a checkpoint every 3), the server killed at each
 * point of a checkpoint's write and of a stage's final save in stage 2, then started again: the stage goes on from
 * the checkpoint the file holds (or ends with the result it saved), the rest of the plan runs, and the model at
 * the end is the uninterrupted run's, bit for bit, with every stage's loss and accuracy */
typedef struct crash_case {
    const char *point; /* NMZS_TEST_CRASH */
    const char *log;   /* what stage 2 says after the restart */
} crash_case;

static const crash_case k_crash[] = {
    {"ckpt_begin:5", "epoch 1 after mini-batch 3 of 10"},   /* stage 2's second checkpoint, before it is written */
    {"ckpt_partial:5", "epoch 1 after mini-batch 3 of 10"}, /* its file torn in the middle, not in place */
    {"ckpt_tmp:5", "epoch 1 after mini-batch 3 of 10"},     /* written whole, not in place */
    {"ckpt_renamed:5", "epoch 1 after mini-batch 6 of 10"}, /* in place, its metadata not yet written */
    {"ckpt_meta:5", "epoch 1 after mini-batch 6 of 10"},    /* the job's file not yet written */
    {"ckpt_end:5", "epoch 1 after mini-batch 6 of 10"},     /* all written */
    {"ckpt_tmp:4", "is not this job's: it runs from the start"}, /* the first: the checkpoint is stage 1's */
    {"ckpt_renamed:4", "epoch 1 after mini-batch 3 of 10"},       /* ... over stage 1's, its metadata stage 1's */
    {"final_partial:2", "epoch 1 after mini-batch 9 of 10"},      /* the stage's result, torn */
    {"final_tmp:2", "epoch 1 after mini-batch 9 of 10"},
    {"final_renamed:2", "holds its result"}, /* the result in place, its metadata not yet written */
    {"final_end:2", "holds its result"},     /* the metadata too, not the job's end */
};

/* the model's file as the run left it, without its program data (the job's id differs from run to run) */
static int normalized_model(const char *name, const char *out) {
    nmzp_buf file;
    nmzp_val *head = NULL;
    char p[1100];
    FILE *f;
    nmz_net *net = NULL;
    int ok = 0;
    nmzp_buf_init(&file);
    if (download_to(name, 1, &file, &head) == 0) {
        path_in(p, sizeof p, "it-norm.nmz");
        if ((f = fopen(p, "wb")) != NULL) {
            fwrite(file.data, 1, file.len, f);
            fclose(f);
        }
        ok = nmz_net_load(&net, p) == NMZ_OK && nmz_net_app_data(net) && nmz_net_set_app_data(net, NULL) == NMZ_OK &&
             nmz_net_save(net, out) == NMZ_OK;
        nmz_net_free(net);
        remove(p);
    }
    nmzp_val_free(head);
    nmzp_buf_free(&file);
    return ok;
}

static int same_file(const char *a, const char *b) {
    size_t na = 0, nb = 0;
    char *ta = plat_read_file(a, (size_t)64 << 20, &na), *tb = plat_read_file(b, (size_t)64 << 20, &nb);
    int same = ta && tb && na == nb && !memcmp(ta, tb, na);
    free(ta);
    free(tb);
    return same;
}

/* every job that has not ended, cancelled and waited for: the jobs of earlier tests (the fuzz test's mutated
 * jobs.train requests among them, which on a GPU can run for tens of seconds: device auto) would otherwise run
 * beside the crash tests and count in NMZS_TEST_CRASH's and NMZS_TEST_FAIL's points, which are the server's, not a
 * job's. The number of jobs still not ended after it (0) */
static int cancel_unended(void) {
    int pass, left = -1;
    for (pass = 0; pass < 3 && left; pass++) {
        req r;
        nmzp_val *v = NULL;
        const nmzp_val *items;
        size_t k;
        begin(&r, "jobs.list");
        nmzp_mw_kint(&r.w, "limit", 1000);
        if (call(g_admin, &r, &v, NULL) != 0) {
            nmzp_val_free(v);
            return -1;
        }
        items = nmzp_get(v, "items");
        left = 0;
        for (k = 0; items && k < items->n; k++) {
            const nmzp_val *it = nmzp_at(items, k);
            char id[24];
            nmzp_val *end;
            if (!not_ended(str_or(it, "state", ""))) continue;
            snprintf(id, sizeof id, "%.23s", str_or(it, "id", ""));
            begin(&r, "jobs.cancel");
            nmzp_mw_kstr(&r.w, "id", id);
            result(g_admin, &r);
            end = job_end(id);
            left += end == NULL;
            nmzp_val_free(end);
        }
        nmzp_val_free(v);
    }
    return left;
}

/* the device the crash tests train on: NMZS_IT_DEVICE (cuda for the GPU round), else cpu */
static const char *crash_device(void) {
    const char *d = getenv("NMZS_IT_DEVICE");
    return d && *d ? d : "cpu";
}

/* submits the plan on model, its 4 jobs' ids into id */
static int crash_plan(const char *model, char id[4][24]) {
    static const char *const args[] = {"--epochs", "1", "--batch", "5", NULL};
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    const nmzp_val *jobs;
    req r;
    int k, ok;
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", "it-crash");
    nmzp_mw_kstr(&r.w, "device", crash_device());
    nmzp_mw_kbool(&r.w, "split", 1);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (k = 0; args[k]; k++) nmzp_mw_str(&r.w, args[k]);
    nmzp_mw_end_arr(&r.w);
    if (call(g_admin, &r, &v, &e)) { nmzp_error_clear(&e); return 0; }
    jobs = nmzp_get(v, "jobs");
    ok = jobs && jobs->n == 4;
    for (k = 0; ok && k < 4; k++) snprintf(id[k], 24, "%.23s", str_or(nmzp_at(jobs, (size_t)k), "id", ""));
    nmzp_val_free(v);
    nmzp_error_clear(&e);
    return ok;
}

typedef struct stage_result {
    char state[16];
    double loss, acc;
    long long epochs;
} stage_result;

static void crash_results(char id[4][24], stage_result *out) {
    int k;
    for (k = 0; k < 4; k++) {
        nmzp_val *v = job_end(id[k]);
        const nmzp_val *res = nmzp_get(v, "result");
        snprintf(out[k].state, sizeof out[k].state, "%s", v ? str_or(v, "state", "?") : "gone");
        out[k].loss = out[k].acc = NAN;
        out[k].epochs = -1;
        nmzp_get_num(res, "loss", &out[k].loss);
        nmzp_get_num(res, "accuracy", &out[k].acc);
        nmzp_get_int(res, "epochs", &out[k].epochs);
        nmzp_val_free(v);
    }
}

static void t_crash_resume(void) {
    char csv[200 * 8 + 16], ref_path[1100], got_path[1100], id[4][24], name[64];
    stage_result ref[4], got[4];
    size_t n = 0, c;
    int k, ok;
    req r;
    proc_stop(&g_proc);
    CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "the server starts with a checkpoint every 3 mini-batches");
    CHECK(cancel_unended() == 0, "no job of an earlier test runs beside the crash tests");
    CHECK(count_state("queued") == 0 && count_state("running") == 0 && count_state("preparing") == 0,
          "the server has no job queued or running: queued %d, preparing %d, running %d", count_state("queued"),
          count_state("preparing"), count_state("running"));
    n += (size_t)snprintf(csv + n, sizeof csv - n, "a,b,y\n");
    for (k = 0; k < 200; k++) n += (size_t)snprintf(csv + n, sizeof csv - n, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (k ^ (k >> 1)) & 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-crash", "csv", csv, n, NULL), "ok"), "upload it-crash (200 rows)");
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-crash-base");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_str(&r.w, "16:relu");
    nmzp_mw_str(&r.w, "16:dropout:rate=0.2");
    nmzp_mw_str(&r.w, "1:sigmoid");
    nmzp_mw_str(&r.w, "--seed");
    nmzp_mw_str(&r.w, "5");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "create it-crash-base");
    /* the run without a stop */
    begin(&r, "models.copy");
    nmzp_mw_kstr(&r.w, "name", "it-crash-base");
    nmzp_mw_kstr(&r.w, "new_name", "it-crash-ref");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "copy it-crash-ref");
    ok = crash_plan("it-crash-ref", id);
    CHECK(ok, "the plan of 4 stages, without a stop");
    if (!ok) return;
    crash_results(id, ref);
    for (k = 0; k < 4; k++)
        CHECK(!strcmp(ref[k].state, "succeeded") && ref[k].epochs == 1, "uninterrupted stage %d: %s", k + 1, ref[k].state);
    path_in(ref_path, sizeof ref_path, "it-crash-ref.nmz");
    CHECK(normalized_model("it-crash-ref", ref_path), "the uninterrupted run's model");
    path_in(got_path, sizeof got_path, "it-crash-got.nmz");
    for (c = 0; c < sizeof k_crash / sizeof k_crash[0]; c++) {
        const crash_case *cc = &k_crash[c];
        int code = 0, gone, same = 0, k2;
        snprintf(name, sizeof name, "it-crash-%u", (unsigned)c);
        begin(&r, "models.copy");
        nmzp_mw_kstr(&r.w, "name", "it-crash-base");
        nmzp_mw_kstr(&r.w, "new_name", name);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "copy %s", name);
        proc_stop(&g_proc);
        plat_setenv("NMZS_TEST_CRASH", cc->point);
        CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "%s: the server starts", cc->point);
        plat_setenv("NMZS_TEST_CRASH", "");
        ok = crash_plan(name, id);
        CHECK(ok, "%s: the plan", cc->point);
        gone = proc_wait(&g_proc, 120000, &code) == 0;
        CHECK(gone, "%s: the server ended at that point", cc->point);
        if (!gone) proc_kill(&g_proc);
        CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "%s: the server starts again", cc->point);
        if (!ok) continue;
        crash_results(id, got);
        for (k2 = 0; k2 < 4; k2++)
            CHECK(!strcmp(got[k2].state, "succeeded") && got[k2].epochs == 1 && got[k2].loss == ref[k2].loss &&
                      got[k2].acc == ref[k2].acc,
                  "%s: stage %d %s, loss %.17g (uninterrupted %.17g), accuracy %.17g (%.17g)", cc->point, k2 + 1,
                  got[k2].state, got[k2].loss, ref[k2].loss, got[k2].acc, ref[k2].acc);
        CHECK(log_has(id[1], cc->log), "%s: stage 2 after the restart: \"%s\"", cc->point, cc->log);
        same = normalized_model(name, got_path) && same_file(ref_path, got_path);
        CHECK(same, "%s: the model at the plan's end is the uninterrupted run's, bit for bit", cc->point);
        remove(got_path);
    }
    /* a stage that fails in the middle (stage 2's 7th mini-batch, after its checkpoint at 6), with the rest of the
     * plan behind it: paused with the failure's reason, the rest waiting; jobs.resume runs it again from its
     * checkpoint, and the plan ends as the uninterrupted run did */
    {
        const char *rid[2] = {"it-crash-fail", "it-crash-cancel"};
        int run;
        for (run = 0; run < 2; run++) {
            int paused = 0, p = 0;
            char w[900] = "";
            nmzp_val *v = NULL;
            nmzp_error e = {0};
            begin(&r, "models.copy");
            nmzp_mw_kstr(&r.w, "name", "it-crash-base");
            nmzp_mw_kstr(&r.w, "new_name", rid[run]);
            CHECK(!strcmp(result(g_admin, &r), "ok"), "copy %s", rid[run]);
            proc_stop(&g_proc);
            plat_setenv("NMZS_TEST_FAIL", "train_batch:17");
            CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "the server starts, to fail stage 2");
            plat_setenv("NMZS_TEST_FAIL", "");
            ok = crash_plan(rid[run], id);
            CHECK(ok, "the plan that fails in stage 2");
            if (!ok) continue;
            v = job_end(id[0]);
            nmzp_val_free(v);
            for (k = 0; k < 600 && !paused; k++) {
                v = get("jobs.status", "id", id[1]);
                p = 0;
                nmzp_get_bool(v, "paused", &p);
                if (p && !strcmp(str_or(v, "state", ""), "queued") && strstr(str_or(v, "waiting", ""), "it failed")) {
                    paused = 1;
                    snprintf(w, sizeof w, "%s", str_or(v, "waiting", ""));
                }
                nmzp_val_free(v);
                if (!paused) nmzp_sleep_ms(100);
            }
            CHECK(paused && strstr(w, "NMZS_TEST_FAIL") && strstr(w, "jobs resume") && strstr(w, "jobs cancel"),
                  "stage 2 failed: paused, with the failure's reason: %s", paused ? w : "(it did not)");
            CHECK(log_has(id[1], "it failed: paused"), "the log says stage 2 failed and is paused");
            for (k = 2; k < 4; k++) {
                v = get("jobs.status", "id", id[k]);
                CHECK(v && !strcmp(str_or(v, "state", ""), "queued") && strstr(str_or(v, "waiting", ""), id[k - 1]),
                      "stage %d waits behind stage %d, not cancelled: %s (%s)", k + 1, k, str_or(v, "state", "?"),
                      str_or(v, "waiting", ""));
                nmzp_val_free(v);
            }
            if (!paused) continue;
            begin(&r, run ? "jobs.cancel" : "jobs.resume");
            nmzp_mw_kstr(&r.w, "id", id[1]);
            v = NULL;
            CHECK(call(g_admin, &r, &v, &e) == 0, "%s stage 2: %s", run ? "cancel" : "resume", nmzp_error_message(&e));
            nmzp_val_free(v);
            crash_results(id, got);
            for (k = 0; k < 4; k++) {
                const int want_ok = !run || k == 0;
                CHECK(!strcmp(got[k].state, want_ok ? "succeeded" : "cancelled") &&
                          (!want_ok || (got[k].loss == ref[k].loss && got[k].acc == ref[k].acc)),
                      "%s stage 2: stage %d %s (loss %.17g, uninterrupted %.17g)", run ? "cancelled" : "resumed", k + 1,
                      got[k].state, got[k].loss, ref[k].loss);
            }
            if (!run) {
                CHECK(log_has(id[1], "goes on from its checkpoint: epoch 1 after mini-batch 6 of 10"),
                      "resumed, stage 2 goes on from its checkpoint");
                CHECK(normalized_model(rid[run], got_path) && same_file(ref_path, got_path),
                      "the model at the plan's end is the uninterrupted run's, bit for bit");
                remove(got_path);
            }
            nmzp_error_clear(&e);
        }
        { /* a job with nothing behind it fails as before */
            char lone[24];
            nmzp_val *v;
            proc_stop(&g_proc);
            plat_setenv("NMZS_TEST_FAIL", "train_batch:2");
            CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "the server starts, to fail a lone job");
            plat_setenv("NMZS_TEST_FAIL", "");
            begin(&r, "jobs.train");
            nmzp_mw_kstr(&r.w, "model", "it-crash-base");
            nmzp_mw_kstr(&r.w, "dataset", "it-crash");
            nmzp_mw_kstr(&r.w, "device", "cpu");
            nmzp_mw_key(&r.w, "args");
            nmzp_mw_arr(&r.w);
            nmzp_mw_str(&r.w, "--epochs");
            nmzp_mw_str(&r.w, "1");
            nmzp_mw_end_arr(&r.w);
            submit_req(&r, lone, sizeof lone, "a lone job");
            v = job_end(lone);
            CHECK(v && !strcmp(str_or(v, "state", ""), "failed") && strstr(str_err(v), "NMZS_TEST_FAIL"),
                  "a lone job that fails: failed, as before: %s (%s)", v ? str_or(v, "state", "?") : "gone",
                  v ? str_err(v) : "");
            nmzp_val_free(v);
        }
    }
    { /* a clean stop (as before an upgrade) while stage 2 trains, after its second checkpoint, with stages 3 and 4
       * behind it: they wait for it after the restart (they failed: "model ... is being trained by job ...", in
       * 2.2.0 too), it goes on from its checkpoint, and the plan ends as the uninterrupted run did */
        int code = 0;
        begin(&r, "models.copy");
        nmzp_mw_kstr(&r.w, "name", "it-crash-base");
        nmzp_mw_kstr(&r.w, "new_name", "it-crash-stop");
        CHECK(!strcmp(result(g_admin, &r), "ok"), "copy it-crash-stop");
        proc_stop(&g_proc);
        plat_setenv("NMZS_TEST_STOP", "ckpt_end:5");
        CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "the server starts, to stop in stage 2");
        plat_setenv("NMZS_TEST_STOP", "");
        ok = crash_plan("it-crash-stop", id);
        CHECK(ok, "the plan to stop");
        CHECK(proc_wait(&g_proc, 120000, &code) == 0, "the server stopped cleanly in stage 2");
        CHECK(start_server("jobs.checkpoint_batches", "3") == 0, "the server starts after the clean stop");
        if (ok) {
            crash_results(id, got);
            for (k = 0; k < 4; k++)
                CHECK(!strcmp(got[k].state, "succeeded") && got[k].loss == ref[k].loss && got[k].acc == ref[k].acc,
                      "a clean stop: stage %d %s, loss %.17g (uninterrupted %.17g)", k + 1, got[k].state, got[k].loss,
                      ref[k].loss);
            CHECK(log_has(id[1], "epoch 1 after mini-batch 6 of 10"), "a clean stop: stage 2 goes on from its checkpoint");
            CHECK(normalized_model("it-crash-stop", got_path) && same_file(ref_path, got_path),
                  "a clean stop: the model at the plan's end is the uninterrupted run's, bit for bit");
            remove(got_path);
        }
    }
    { /* a model's file written again with the same bytes (the folder copied, say: a new time): after a restart
       * the model is described again, as the same version */
        char mp[1100], ver_name[80];
        long long v0 = 0, v1 = 0;
        size_t fn = 0;
        char *bytes;
        nmzp_val *v = get("models.describe", "name", "it-crash-ref");
        nmzp_get_int(v, "version", &v0);
        nmzp_val_free(v);
        snprintf(ver_name, sizeof ver_name, "models/it-crash-ref.nmz");
        path_in(mp, sizeof mp, ver_name);
        proc_stop(&g_proc);
        nmzp_sleep_ms(20); /* (a later time) */
        bytes = plat_read_file(mp, (size_t)64 << 20, &fn);
        CHECK(bytes && plat_write_file(mp, bytes, fn) == 0, "the model's file written again, the same bytes");
        free(bytes);
        CHECK(start_server(NULL, NULL) == 0, "the server starts after the copy");
        v = get("models.describe", "name", "it-crash-ref");
        nmzp_get_int(v, "version", &v1);
        nmzp_val_free(v);
        CHECK(v0 >= 1 && v1 == v0, "a copied model keeps its version: %lld, then %lld", v0, v1);
        CHECK(log_has("it-crash-ref", "described afresh, the same version"), "the log says it was described again");
    }
    remove(ref_path);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
}

/* (2.3.0) a job's progress at each epoch is written without waiting for the disk: its file is synced at its state's
 * changes and with its checkpoints, which the crash tests cover. 5000 epochs on 4 rows, with NMZS_TEST_CRASH ending
 * the server at the 40th synced write of a running job's file: the job ends, the server lives (before, each epoch
 * synced the file: the server ended at epoch 40, and the run took tens of seconds) */
static void t_epoch_sync(void) {
    const char *csv = "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n";
    char id[24] = "", st[24] = "?";
    double t0, took;
    int k;
    proc_stop(&g_proc);
    plat_setenv("NMZS_TEST_CRASH", "job_sync:40");
    CHECK(start_server(NULL, NULL) == 0, "the server starts (a running job's 40th synced write ends it)");
    plat_setenv("NMZS_TEST_CRASH", "");
    CHECK(cancel_unended() == 0, "no job of an earlier test runs beside it");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-sync", "csv", csv, strlen(csv), NULL), "ok"), "upload it-sync");
    make_xor("it-sync", NULL);
    t0 = nmzp_clock();
    submit("it-sync", "it-sync", 5000, 1, "cpu", id, sizeof id);
    for (k = 0; id[0] && k < 6000 && not_ended(job_state(id, st, sizeof st)) && server_alive(); k++) nmzp_sleep_ms(50);
    took = nmzp_clock() - t0;
    CHECK(!strcmp(st, "succeeded") && server_alive(), "5000 epochs on 4 rows: %s, the server %s, in %.1f s", st,
          server_alive() ? "lives" : "ended at its 40th synced write of the job's file", took);
    printf("epoch_sync: 5000 epochs on 4 rows in %.2f s\n", took);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    {
        nmzp_val *v = get("jobs.status", "id", id);
        long long ep = 0;
        nmzp_get_int(nmzp_get(v, "progress"), "epoch", &ep);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && ep == 5000,
              "after a restart the job is read back as it ended: %s, epoch %lld", str_or(v, "state", "?"), ep);
        nmzp_val_free(v);
    }
}

/* (2.3.0) an ID.progress of another job of the same id (an older server deleted that job and left the file; the id
 * was given again once every job was gone) is never read as this job: an existing job's is ignored and removed at
 * the start, and a new job of that id removes it before its first ID.json. Before, the newer "writes" won: after a
 * restart, the new job read back as the deleted one (another model, another state) */
static void stale_progress(const char *id, long long seq) {
    char jobs[1100], path[1200], name[64], text[600];
    path_in(jobs, sizeof jobs, "jobs");
    snprintf(name, sizeof name, "%s.progress", id);
    plat_join(path, sizeof path, jobs, name);
    snprintf(text, sizeof text,
             "{\"id\": \"%s\", \"writes\": 1000000, \"type\": \"train\", \"seq\": %lld, \"project\": \"\", "
             "\"owner\": \"admin\", \"model\": \"it-stale-ghost\", \"dataset\": \"it-stale-ghost\", \"state\": "
             "\"running\", \"created\": 1000, \"epoch\": 7, \"epochs\": 9}\n",
             id, seq);
    CHECK(plat_write_file(path, text, strlen(text)) == 0, "a stale %s of another job", name);
}

static int progress_file_there(const char *id) {
    char jobs[1100], path[1200], name[64];
    path_in(jobs, sizeof jobs, "jobs");
    snprintf(name, sizeof name, "%s.progress", id);
    plat_join(path, sizeof path, jobs, name);
    return plat_file_size(path) >= 0;
}

static void t_stale_progress(void) {
    const char *csv = "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n";
    char a[24] = "", b[24] = "", next[24];
    long long seq;
    nmzp_val *v;
    req r;
    CHECK(cancel_unended() == 0, "no job of an earlier test runs beside it");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-stale", "csv", csv, strlen(csv), NULL), "ok"), "upload it-stale");
    make_xor("it-stale", NULL);
    submit("it-stale", "it-stale", 3, 0, "cpu", a, sizeof a);
    v = job_end(a);
    CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "job %s succeeded", a);
    nmzp_val_free(v);
    seq = atoll(a + 1);
    snprintf(next, sizeof next, "j%lld", seq + 1); /* (a is the newest: the next job after a restart is this) */
    proc_stop(&g_proc);
    stale_progress(a, seq);
    stale_progress(next, seq + 1);
    CHECK(start_server(NULL, NULL) == 0, "the server starts with the stale files");
    v = get("jobs.status", "id", a);
    CHECK(v && !strcmp(str_or(v, "model", ""), "it-stale") && !strcmp(str_or(v, "state", ""), "succeeded"),
          "%s reads back as itself (%s, %s), not as the stale file's job", a, v ? str_or(v, "model", "?") : "gone",
          v ? str_or(v, "state", "?") : "");
    nmzp_val_free(v);
    CHECK(!progress_file_there(a), "%s.progress of another job is removed at the start", a);
    proc_stop(&g_proc);
    plat_setenv("NMZS_TEST_FAIL", "train_batch:1"); /* (a job that ends before it writes its own progress) */
    CHECK(start_server(NULL, NULL) == 0, "the server starts, to fail the next job at its first mini-batch");
    plat_setenv("NMZS_TEST_FAIL", "");
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-stale");
    nmzp_mw_kstr(&r.w, "dataset", "it-stale");
    nmzp_mw_kstr(&r.w, "device", "cpu");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, b, sizeof b, "a new job of the stale file's id");
    CHECK(!strcmp(b, next), "the new job has the stale file's id: %s (%s)", b, next);
    v = job_end(b);
    CHECK(v && !strcmp(str_or(v, "state", ""), "failed"), "%s failed before its own progress", b);
    nmzp_val_free(v);
    CHECK(!progress_file_there(next), "the new job removed %s.progress", next);
    stale_progress(next, seq + 1); /* again, as if a crash came between the two: the start ignores it */
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    v = get("jobs.status", "id", next);
    CHECK(v && !strcmp(str_or(v, "model", ""), "it-stale") && !strcmp(str_or(v, "state", ""), "failed"),
          "after a restart, %s reads back as itself (%s, %s)", next, v ? str_or(v, "model", "?") : "gone",
          v ? str_or(v, "state", "?") : "");
    nmzp_val_free(v);
    CHECK(!progress_file_there(next), "and the stale %s.progress is gone", next);
}

/* (2.3.0) no-fixed-limits: a HELLO's client name and version of any length (they were at most 64 and 32 bytes),
 * logged whole; the rest (tags, validations, an import's files, names) is the conformance suite's */
static void t_no_fixed_limits(void) {
    char client[301], version[201], welcome[16], health[16];
    memset(client, 'c', 300);
    client[300] = '\0';
    memcpy(client, "it-client-", 10);
    memset(version, '9', 200);
    version[200] = '\0';
    hello_as(NMZP_PROTOCOL_MINOR, client, version, welcome, health);
    CHECK(welcome[0] && health[0], "a HELLO with a client name of 300 bytes and a version of 200: welcomed (%s, %s)",
          welcome[0] ? welcome : "no WELCOME", health[0] ? health : "no answer");
    CHECK(log_has(client, version), "the log names the client and its version whole");
    { /* (2.3.0) what a user may not do, with a name of 250 characters: the message whole (it was cut at 299 bytes) */
        req r;
        nmzp_val *v = NULL;
        nmzp_error e = {0};
        char want[400];
        memset(want, 'r', 250);
        snprintf(want + 250, sizeof want - 250, " may not do jobs.train (needs train)");
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-none");
        nmzp_mw_kstr(&r.w, "dataset", "it-none");
        CHECK(call(g_long_reader, &r, &v, &e) != 0 && !strcmp(e.name, "forbidden") && !strcmp(nmzp_error_message(&e), want),
              "a reader of a 250-character name: forbidden, the message whole (%zu bytes)", strlen(nmzp_error_message(&e)));
        nmzp_val_free(v);
        nmzp_error_clear(&e);
    }
}

static void t_structure(void) {
    nmzp_buf full, st, vals;
    nmzp_val *head = NULL;
    char pf[1100], ps[1100];
    nmz_net *nf = NULL, *ns = NULL;
    FILE *f;
    int i, j, ok = 1, b = 0;
    nmzp_buf_init(&full);
    nmzp_buf_init(&st);
    nmzp_buf_init(&vals);
    CHECK(download_to("it-xor", 1, &full, &head) == 0, "download it-xor");
    nmzp_val_free(head);
    head = NULL;
    CHECK(download_to("it-xor", 0, &st, &head) == 0, "download it-xor's structure");
    CHECK(head && nmzp_get_bool(head, "parameters", &b) && !b, "the head says: no parameters");
    nmzp_val_free(head);
    head = NULL;
    CHECK(st.len > 0 && st.len < full.len, "the structure (%zu bytes) is smaller than the file (%zu)", st.len, full.len);
    path_in(pf, sizeof pf, "it-full.nmz");
    path_in(ps, sizeof ps, "it-structure.nmz");
    if ((f = fopen(pf, "wb")) != NULL) {
        fwrite(full.data, 1, full.len, f);
        fclose(f);
    }
    if ((f = fopen(ps, "wb")) != NULL) {
        fwrite(st.data, 1, st.len, f);
        fclose(f);
    }
    CHECK(nmz_net_load(&nf, pf) == NMZ_OK && nmz_net_load(&ns, ps) == NMZ_OK && nmz_net_is_structure_only(ns) &&
              !nmz_net_is_structure_only(nf) && nmz_net_layer_count(nf) == nmz_net_layer_count(ns),
          "the structure loads as a structure-only net with the file's layers");
    { /* every value of layer 0, then the first column of every layer: equal to the file's */
        req r;
        nmzp_client c;
        nmzp_error e = {0};
        int pass;
        for (pass = 0; pass < 2 && nf; pass++) {
            const unsigned char *p, *end;
            size_t got = 0, want = 0;
            nmzp_buf_free(&vals);
            nmzp_buf_init(&vals);
            begin(&r, "models.parameters");
            nmzp_mw_kstr(&r.w, "name", "it-xor");
            if (pass == 0) {
                nmzp_mw_key(&r.w, "layers");
                nmzp_mw_arr(&r.w);
                nmzp_mw_int(&r.w, 0);
                nmzp_mw_end_arr(&r.w);
            } else {
                nmzp_mw_kint(&r.w, "max_columns", 1);
            }
            nmzp_mw_end_map(&r.w);
            nmzp_client_init(&c, "127.0.0.1", g_port, g_reader); /* read permission is enough */
            CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &vals, &e) == 0, "models.parameters: %s", nmzp_error_message(&e));
            nmzp_client_free(&c);
            nmzp_buf_free(&r.b);
            /* (2.3.0) every number fits u32: today's layout, no "wide", also to a client that said wide_sizes */
            CHECK(nmzp_is_nil(nmzp_get(head, "wide")), "models.parameters: sizes that fit u32 keep the u32 layout");
            nmzp_val_free(head);
            head = NULL;
            p = (const unsigned char *)vals.data;
            end = p + vals.len;
            while (p + 16 <= end) { /* layer, parameter, rank, shape, columns kept, values */
                uint32_t li = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24, pi = p[4] | p[5] << 8 | p[6] << 16 | (uint32_t)p[7] << 24;
                uint32_t rank = p[8] | p[9] << 8 | p[10] << 16 | (uint32_t)p[11] << 24, keep;
                const nmz_tensor *t;
                size_t cols, rows, rr, c2;
                p += 12 + 4 * rank;
                keep = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
                p += 4;
                if ((int)li >= nmz_net_layer_count(nf) || (int)pi >= nmz_layer_param_count(nmz_net_layer(nf, (int)li))) {
                    ok = 0;
                    break;
                }
                t = nmz_layer_param_value(nmz_net_layer(nf, (int)li), (int)pi);
                cols = (size_t)t->shape[t->rank - 1];
                rows = t->size / cols;
                if (keep != (pass ? 1u : cols) || (size_t)(end - p) < rows * keep * 4) {
                    ok = 0;
                    break;
                }
                for (rr = 0; rr < rows; rr++)
                    for (c2 = 0; c2 < keep; c2++, p += 4) ok &= !memcmp(p, &t->data[rr * cols + c2], 4);
                got++;
            }
            for (i = pass ? 0 : 0; i < (pass ? nmz_net_layer_count(nf) : 1); i++)
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(nf, i)); j++) want++;
            CHECK(ok && p == end && got == want, "models.parameters (%s): %zu tensors, the file's values",
                  pass ? "the first column of every layer" : "layer 0", got);
        }
        nmzp_error_clear(&e);
    }
    {
        req r;
        nmzp_client c;
        nmzp_error e = {0};
        nmzp_buf none;
        nmzp_buf_init(&none);
        begin(&r, "models.parameters");
        nmzp_mw_kstr(&r.w, "name", "it-xor");
        nmzp_mw_key(&r.w, "layers");
        nmzp_mw_arr(&r.w);
        nmzp_mw_int(&r.w, 99);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_end_map(&r.w);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &none, &e) == 1 && !strcmp(e.name, "bad_request"),
              "a layer that does not exist: bad_request (%s)", nmzp_error_message(&e));
        nmzp_client_free(&c);
        nmzp_buf_free(&r.b);
        nmzp_buf_free(&none);
        nmzp_val_free(head);
        head = NULL;
        nmzp_error_clear(&e);
    }
    nmz_net_free(nf);
    nmz_net_free(ns);
    plat_remove(pf);
    plat_remove(ps);
    nmzp_buf_free(&full);
    nmzp_buf_free(&st);
    nmzp_buf_free(&vals);
}

/* 2.3.0: no fixed limits. An error's message of more than 700 bytes comes back whole (an invalid name of 900, an
 * unknown operation of 200: it was cut at 47 and called a missing "op"); a batch's label of 300 bytes (at most 128);
 * a training option's value of 271 bytes (lr_steps: at most 62) stored and shown whole (the config line was cut at
 * 511); a CSV whose header is longer than 64 KiB, cut into parts that each start with the whole header */
static void t_limits(void) {
    char name[901], op[201], label[301], steps[400] = "";
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    int k;
    memset(name, 'n', 900);
    name[0] = '-'; /* (not a valid name: names start with a letter or digit) */
    name[900] = '\0';
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", name);
    CHECK(call(g_admin, &r, &v, &e) == 1 && !strcmp(e.name, "invalid_name") && strstr(nmzp_error_message(&e), name) &&
              strlen(nmzp_error_message(&e)) > 900,
          "an invalid name of 900 bytes is named whole in the error (%s, %lu bytes)", e.name,
          (unsigned long)strlen(nmzp_error_message(&e)));
    nmzp_val_free(v);
    v = NULL;
    memset(op, 'o', 200);
    memcpy(op, "models.", 7);
    op[200] = '\0';
    begin(&r, op);
    CHECK(call(g_admin, &r, &v, &e) == 1 && !strcmp(e.name, "unknown_operation") && strstr(nmzp_error_message(&e), op),
          "an unknown operation of 200 bytes: unknown_operation, named whole (%s)", e.name);
    nmzp_val_free(v);
    v = NULL;
    memset(label, 'l', 300);
    label[300] = '\0';
    v = get("batches.create", "label", label);
    CHECK(v && nmzp_get_str(nmzp_get(v, "batch"), "label") && !strcmp(nmzp_get_str(nmzp_get(v, "batch"), "label"), label),
          "a batch's label of 300 bytes, whole");
    nmzp_val_free(v);
    v = NULL;
    /* lr_steps of 16 steps, 271 bytes: models.set stores it; the reply's config and training settings say it whole */
    for (k = 0; k < 16; k++)
        snprintf(steps + strlen(steps), sizeof steps - strlen(steps), "%s0.0%07dx%d", k ? "," : "", 1234567 + k, 10 + k);
    mc_create("it-limits", "2", "4:tanh", "1", NULL);
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", "it-limits");
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kstr(&r.w, "schedule", "steps");
    nmzp_mw_kstr(&r.w, "lr_steps", steps);
    nmzp_mw_end_map(&r.w);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.set with lr_steps of %lu bytes: %s", (unsigned long)strlen(steps),
          nmzp_error_message(&e));
    {
        const char *cfg = str_or(v, "config", ""), *ls = str_or(nmzp_get(v, "training"), "lr-steps", "");
        int xs = 0;
        const char *p;
        for (p = ls; (p = strchr(p, 'x')) != NULL; p++) xs++;
        CHECK(strstr(cfg, " x10") && strstr(cfg, " x25"), "the config line has the first step and the last: %.80s...", cfg);
        CHECK(xs == 16 && strstr(ls, "x25"), "the setting lr-steps has the 16 steps (%d): %.60s...", xs, ls);
    }
    nmzp_val_free(v);
    v = NULL;
    /* a header of 300 names of 230 bytes (69 KiB; it was cut at 64 KiB in every part), 100 rows cut into parts */
    {
        nmzp_buf csv;
        size_t head = 0;
        long long parts = 0, sum = 0;
        const nmzp_val *items;
        char id[24] = "";
        nmzp_buf_init(&csv);
        for (k = 0; k < 300; k++) {
            char col[240];
            memset(col, 'c', 230);
            snprintf(col + 224, sizeof col - 224, "%06d", k);
            if (k) nmzp_buf_add(&csv, ",", 1);
            nmzp_buf_add(&csv, col, strlen(col));
        }
        nmzp_buf_add(&csv, "\n", 1);
        head = csv.len;
        for (k = 0; k < 100; k++) {
            int c;
            for (c = 0; c < 300; c++) nmzp_buf_add(&csv, c ? (c == 299 ? ",1" : ",0.5") : "0.5", c ? (c == 299 ? 2 : 4) : 3);
            nmzp_buf_add(&csv, "\n", 1);
        }
        CHECK(head > 65536, "a header of %lu bytes", (unsigned long)head);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-wide", "csv", csv.data, csv.len, NULL), "ok"), "upload it-wide");
        mc_create("it-wide", "299", "2:tanh", "1", NULL);
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-wide");
        nmzp_mw_kstr(&r.w, "dataset", "it-wide");
        nmzp_mw_kbool(&r.w, "split", 1);
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 1);
        nmzp_mw_kint(&r.w, "batch", 10);
        nmzp_mw_end_map(&r.w);
        CHECK(call(g_admin, &r, &v, &e) == 0, "a plan with split on it-wide: %s", nmzp_error_message(&e));
        nmzp_get_int(nmzp_at(nmzp_get(nmzp_get(v, "plan"), "datasets"), 0), "parts", &parts);
        items = nmzp_get(nmzp_get(v, "plan"), "items");
        for (k = 0; items && k < (int)items->n; k++) { /* (round 5e: the parts the stages cut, as the plan says) */
            const nmzp_val *pt = nmzp_get(nmzp_at(items, (size_t)k), "parts");
            size_t q;
            for (q = 0; pt && q < pt->n; q++) {
                long long sz = 0;
                nmzp_get_int(nmzp_at(pt, q), "bytes", &sz);
                sum += sz;
            }
        }
        CHECK(parts >= 2 && sum == (long long)csv.len + (parts - 1) * (long long)head,
              "%lld parts, each the whole header and its rows: %lld bytes in all (%lu + %lld headers)", parts, sum,
              (unsigned long)csv.len, parts - 1);
        for (k = 0; items && k < (int)items->n; k++) { /* (the stages end before the next test) */
            nmzp_val *j;
            snprintf(id, sizeof id, "%.23s", str_or(nmzp_at(items, (size_t)k), "job", ""));
            j = id[0] ? job_end(id) : NULL;
            nmzp_val_free(j);
        }
        nmzp_val_free(v);
        v = NULL;
        nmzp_buf_free(&csv);
    }
    nmzp_error_clear(&e);
}

/* the server's files are its own: a tokens file and an audit log left readable by others were made
 * private at start-up with a warning; everything the server wrote since (models, datasets, the cache, job
 * files, accounts, the logs) has no group or other permission bits (POSIX) */
#if !defined(_WIN32)
static int g_open_files;
static void walk_private(const char *dir) {
    DIR *d = opendir(dir);
    struct dirent *e;
    struct stat st;
    if (!d) return;
    if (!stat(dir, &st) && (st.st_mode & 077)) {
        g_open_files++;
        printf("  open directory: %s (%o)\n", dir, (unsigned)(st.st_mode & 0777));
    }
    while ((e = readdir(d)) != NULL) {
        char full[1200];
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") || plat_join(full, sizeof full, dir, e->d_name) ||
            stat(full, &st))
            continue;
        if (S_ISDIR(st.st_mode)) {
            walk_private(full);
        } else if (S_ISREG(st.st_mode) && (st.st_mode & 077)) {
            g_open_files++;
            printf("  open file: %s (%o)\n", full, (unsigned)(st.st_mode & 0777));
        }
    }
    closedir(d);
}
#endif

#if defined(_WIN32)
/* Windows: who the DACL lets in, read here independently of the server's win_private. 0 = only this
 * process's user, SYSTEM and the Administrators (and *protected = no entries inherited from above), 1 = someone
 * else too (or no DACL: everyone), -1 = not readable */
static int g_open_files, g_dacls;
static int dacl_open(const wchar_t *wp, int *protected_dacl) {
    PACL dacl = NULL;
    PSECURITY_DESCRIPTOR sd = NULL;
    SECURITY_DESCRIPTOR_CONTROL ctl = 0;
    DWORD rev = 0, i, len = 0;
    ACL_SIZE_INFORMATION info;
    SID_IDENTIFIER_AUTHORITY nt = {SECURITY_NT_AUTHORITY};
    BYTE tokbuf[256];
    PSID user, sys = NULL, adm = NULL;
    HANDLE tok;
    DWORD got;
    int open = 0;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return -1;
    if (!GetTokenInformation(tok, TokenUser, tokbuf, sizeof tokbuf, &len)) {
        CloseHandle(tok);
        return -1;
    }
    CloseHandle(tok);
    user = ((TOKEN_USER *)tokbuf)->User.Sid;
    AllocateAndInitializeSid(&nt, 1, SECURITY_LOCAL_SYSTEM_RID, 0, 0, 0, 0, 0, 0, 0, &sys);
    AllocateAndInitializeSid(&nt, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS, 0, 0, 0, 0, 0, 0, &adm);
    memset(&info, 0, sizeof info);
    got = sys && adm ? GetNamedSecurityInfoW(wp, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, NULL, NULL, &dacl, NULL, &sd)
                     : ERROR_INVALID_PARAMETER;
    if (got == ERROR_FILE_NOT_FOUND || got == ERROR_PATH_NOT_FOUND) {
        open = -2; /* gone since it was listed: an atomic replace's temporary file, renamed meanwhile */
    } else if (got != ERROR_SUCCESS) {
        open = -1;
    } else if (!dacl || !GetAclInformation(dacl, &info, sizeof info, AclSizeInformation)) {
        open = 1;
    } else {
        GetSecurityDescriptorControl(sd, &ctl, &rev);
        *protected_dacl = (ctl & SE_DACL_PROTECTED) != 0;
        for (i = 0; i < info.AceCount; i++) {
            ACE_HEADER *h;
            if (!GetAce(dacl, i, (LPVOID *)&h)) open = 1;
            else if (h->AceType == ACCESS_ALLOWED_ACE_TYPE) {
                PSID sid = (PSID)&((ACCESS_ALLOWED_ACE *)h)->SidStart;
                if (!EqualSid(sid, user) && !EqualSid(sid, sys) && !EqualSid(sid, adm)) open = 1;
            }
        }
    }
    if (sd) LocalFree(sd);
    if (sys) FreeSid(sys);
    if (adm) FreeSid(adm);
    return open;
}

static void check_private(const wchar_t *wp, int want_protected) {
    int prot = 0, o = dacl_open(wp, &prot);
    if (o == -2) return; /* no longer there (a job's .tmp renamed while the folder was walked) */
    g_dacls++;
    if (o != 0 || (want_protected && !prot)) {
        g_open_files++;
        printf("  open: %ls (%s)\n", wp, o < 0 ? "DACL not readable" : o ? "someone else may read it" : "not protected");
    }
}

static void walk_private(const wchar_t *dir) {
    wchar_t pattern[1200];
    WIN32_FIND_DATAW fd;
    HANDLE h;
    check_private(dir, 0);
    _snwprintf(pattern, 1200, L"%ls\\*", dir);
    if ((h = FindFirstFileW(pattern, &fd)) == INVALID_HANDLE_VALUE) return;
    do {
        wchar_t full[1200];
        if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
        _snwprintf(full, 1200, L"%ls\\%ls", dir, fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) walk_private(full);
        else check_private(full, 0);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}
#endif

static void t_private_files(void) {
#if defined(_WIN32)
    /* the same on Windows: the loose tokens file and audit log were fixed with a warning; everything the server
     * wrote since lets in only the server's account, SYSTEM and the Administrators; the fixed files and the
     * directories the server made private have protected DACLs (nothing inherited from the test's directory) */
    const char *names[] = {"models", "datasets", "jobs", "accounts.json", "audit.log", "server.log", "tokens.conf"};
    char p[1100];
    size_t k;
    CHECK(log_has("readable by others", "file=tokens") && log_has("readable by others", "file=audit"),
          "the tokens file and the audit log left open were made private, with a warning");
    g_open_files = g_dacls = 0;
    for (k = 0; k < sizeof names / sizeof names[0]; k++) {
        wchar_t wp[1100];
        path_in(p, sizeof p, names[k]);
        if (!plat_is_dir(p) && !plat_exists(p)) continue;
        MultiByteToWideChar(CP_UTF8, 0, p, -1, wp, 1100);
        if (plat_is_dir(p)) {
            check_private(wp, 1);
            walk_private(wp);
        } else {
            check_private(wp, 1);
        }
    }
    CHECK(g_dacls > 7 && g_open_files == 0, "every file and directory the server wrote is its own: %d DACLs read, %d open",
          g_dacls, g_open_files);
#else
    const char *names[] = {"models", "datasets", "jobs", "accounts.json", "audit.log", "server.log", "tokens.conf"};
    char p[1100];
    size_t k;
    struct stat st;
    CHECK(log_has("readable by others", "file=tokens") && log_has("readable by others", "file=audit"),
          "the tokens file and the audit log left open were made private, with a warning");
    path_in(p, sizeof p, "tokens.conf");
    CHECK(!stat(p, &st) && (st.st_mode & 0777) == 0600, "the tokens file is 0600 (%o)", (unsigned)(st.st_mode & 0777));
    g_open_files = 0;
    for (k = 0; k < sizeof names / sizeof names[0]; k++) {
        path_in(p, sizeof p, names[k]);
        if (plat_is_dir(p)) walk_private(p);
        else if (!stat(p, &st) && (st.st_mode & 077)) {
            g_open_files++;
            printf("  open file: %s (%o)\n", p, (unsigned)(st.st_mode & 0777));
        }
    }
    CHECK(g_open_files == 0, "every file and directory the server wrote is its own (%d open)", g_open_files);
#endif
}

static void t_log(void) {
    size_t n;
    char *text = plat_read_file(g_log, (size_t)64 << 20, &n);
    CHECK(text && strstr(text, "event=request") && strstr(text, "result=ok"), "request lines in the log");
    CHECK(text && strstr(text, "event=connection") && strstr(text, "permissions="), "connection lines in the log");
    CHECK(text && strstr(text, "event=job") && strstr(text, "state=succeeded"), "job lines in the log");
    CHECK(text && !strstr(text, g_admin) && !strstr(text, g_reader), "no token in the log");
    free(text);
}

static int t_gpu(void) {
    nmzp_val *caps = get("server.capabilities", NULL, NULL), *j;
    const nmzp_val *b;
    size_t i;
    int cuda = 0, k;
    char ida[24], idb[24], st[24], names[4096];
    b = nmzp_get(caps, "backends");
    for (i = 0; b && i < b->n; i++) {
        int av = 0;
        if (nmzp_get_str(b->items[i], "name") && !strcmp(nmzp_get_str(b->items[i], "name"), "cuda") &&
            nmzp_get_bool(b->items[i], "available", &av) && av)
            cuda = 1;
    }
    nmzp_val_free(caps);
    if (!cuda) {
        printf("no usable GPU on this server: the GPU checks are skipped\n");
        return 77;
    }
    { /* a names text */
        static const char *const nm[] = {"Anna", "Ben", "Clara", "David", "Emma", "Felix", "Greta", "Hugo", "Ida",
                                         "Jonas", "Klara", "Leon", "Mia", "Noah", "Olga", "Paul", "Rosa", "Simon",
                                         "Tara", "Vera", "Wim", "Xenia", "Yann", "Zoe", NULL};
        size_t w = 0;
        int rep;
        for (rep = 0; rep < 8; rep++)
            for (k = 0; nm[k]; k++) w += (size_t)snprintf(names + w, sizeof names - w, "%s\n", nm[k]);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-names", "text", names, w, NULL), "ok"), "upload names");
    }
    {
        req r;
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-gpu");
        {
            static const char *const gpt[] = {"32", "32:embed", "32:heads=4:ff=96:dropout=0.1", "32:heads=4:ff=96:dropout=0.1",
                                              "41:out", NULL};
            text_layers(&r, gpt);
        }
        nmzp_mw_kstr(&r.w, "dataset", "it-names");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "a Transformer for the GPU");
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-cpu");
        {
            static const char *const lstm[] = {"16", "16:embed", "64:lstm", "41:out", NULL};
            text_layers(&r, lstm);
        }
        nmzp_mw_kstr(&r.w, "dataset", "it-names");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "an LSTM for the CPU");
    }
    submit("it-gpu", "it-names", 3, 0, "cuda", ida, sizeof ida);
    submit("it-cpu", "it-names", 3, 0, "cpu", idb, sizeof idb);
    for (k = 0; k < 1200; k++) { /* 120 s */
        char sa[24], sb[24];
        job_state(ida, sa, sizeof sa);
        job_state(idb, sb, sizeof sb);
        if (!not_ended(sa) && !not_ended(sb)) break;
        nmzp_sleep_ms(100);
    }
    j = get("jobs.status", "id", ida);
    {
        double peak = 0;
        CHECK(j && !strcmp(nmzp_get_str(j, "state"), "succeeded"), "the GPU job succeeded: %s",
              j && nmzp_get_str(nmzp_get(j, "error"), "message") ? nmzp_get_str(nmzp_get(j, "error"), "message") : "");
        CHECK(j && nmzp_get_str(j, "device") && !strcmp(nmzp_get_str(j, "device"), "cuda"), "it ran on cuda");
        CHECK(j && nmzp_get_num(j, "gpu_memory_peak_mb", &peak) && peak > 0, "it reports its GPU memory");
    }
    nmzp_val_free(j);
    CHECK(!strcmp(job_state(idb, st, sizeof st), "succeeded"), "the CPU job beside it succeeded (%s)", st);
    j = get("jobs.status", "id", idb);
    CHECK(j && nmzp_get_str(j, "device") && !strcmp(nmzp_get_str(j, "device"), "cpu"), "it ran on the CPU");
    nmzp_val_free(j);
    {
        req r;
        nmzp_val *v = NULL;
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-gpu");
        nmzp_mw_kint(&r.w, "length", 20);
        nmzp_mw_kint(&r.w, "count", 3);
        nmzp_mw_kstr(&r.w, "device", "cuda");
        CHECK(call(g_admin, &r, &v, NULL) == 0 && nmzp_get_str(v, "device") && !strcmp(nmzp_get_str(v, "device"), "cuda"),
              "generate on the GPU");
        nmzp_val_free(v);
    }
    return 0;
}

/* --------------------------------------------- the GPU stays flat */

/* Every request runs on a server thread of its own, and every thread that
 * computes on the GPU holds a CUDA stream, a cuBLAS handle and buffers.
 * Those once stayed on the card when the thread ended (~8 MiB each on
 * Windows), until the card was full and Windows paged it to the host: the
 * same epoch took 28 times longer. 500 requests and jobs from separate
 * connections and client threads: the per-thread states stay as many as
 * compute at once, the device's free memory stays flat, and an epoch of a
 * fixed workload stays within twice its time at the start. */

static void flat_predicts(void *arg) {
    load_arg *a = (load_arg *)arg;
    int i, k;
    for (i = 0; i < a->n; i++) {
        req r;
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", "it-flat");
        nmzp_mw_kstr(&r.w, "device", "cuda");
        nmzp_mw_key(&r.w, "inputs");
        nmzp_mw_arr(&r.w);
        for (k = 0; k < 16; k++) nmzp_mw_float(&r.w, 0.05 * (k - i % 9));
        nmzp_mw_end_arr(&r.w);
        a->ok += hammer_one(g_reader, &r, "predict", a);
    }
}

/* a job of the fixed workload: its seconds, -1 when it did not succeed */
static double flat_job(long long epochs) {
    req r;
    nmzp_val *v = NULL;
    char id[24] = "", st[24] = "";
    double el = -1;
    int k;
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-flat-mlp");
    nmzp_mw_kstr(&r.w, "dataset", "it-flat-data");
    nmzp_mw_kstr(&r.w, "device", "cuda");
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", epochs);
    nmzp_mw_kint(&r.w, "batch", 64);
    nmzp_mw_kint(&r.w, "target_loss", 0);
    nmzp_mw_kint(&r.w, "patience", 0);
    nmzp_mw_end_map(&r.w);
    if (call(g_admin, &r, &v, NULL) == 0 && nmzp_get_str(v, "id")) snprintf(id, sizeof id, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
    if (!id[0]) return -1;
    for (k = 0; k < 2400; k++) { /* 120 s */
        job_state(id, st, sizeof st);
        if (!not_ended(st)) break; /* preparing is not the end either */
        nmzp_sleep_ms(50);
    }
    v = get("jobs.status", "id", id);
    if (!v || !nmzp_get_str(v, "state") || strcmp(nmzp_get_str(v, "state"), "succeeded") ||
        !nmzp_get_num(nmzp_get(v, "progress"), "elapsed_s", &el))
        el = -1;
    nmzp_val_free(v);
    return el;
}

/* an epoch of the fixed workload (16 batches of 64 rows through 128-256-64-1 on the GPU: about 8 ms on a GTX 1660
 * Ti): a job of 101 epochs less a job of 1, over 100 epochs. What a job costs besides its epochs (preparing, setup)
 * is in both and cancels; what varies from job to job is small beside the 100 epochs (about 0.8 s). With 20 epochs
 * (about 0.16 s) it was not: the check failed with -0.0002 -> 0.0086 s and 0.0126 -> 0.0337 s. */
static double flat_epoch(void) {
    double one = flat_job(1), many = flat_job(101);
    return one < 0 || many < 0 ? -1 : (many - one) / 100.0;
}

/* the cuda backend's figures from server.capabilities: 0 = found */
static int flat_figures(long long *states, double *free_mb, double *used_mb) {
    nmzp_val *caps = get("server.capabilities", NULL, NULL);
    const nmzp_val *b = nmzp_get(caps, "backends");
    size_t i;
    int found = -1;
    for (i = 0; b && i < b->n; i++) {
        const nmzp_val *x = b->items[i];
        if (nmzp_get_str(x, "name") && !strcmp(nmzp_get_str(x, "name"), "cuda") && nmzp_get_int(x, "thread_states", states) &&
            nmzp_get_num(x, "memory_free_mb", free_mb) && nmzp_get_num(x, "memory_used_mb", used_mb))
            found = 0;
    }
    nmzp_val_free(caps);
    return found;
}

static void t_gpu_flat(void) {
    enum { CLIENTS = 4, WAVES = 20, PER = 6 }; /* 20 waves of 4 x 6 predictions and a job: 500 */
    static char csv[1 << 20];
    plat_thread t[CLIENTS];
    load_arg a[CLIENTS];
    long long s0 = -1, s1 = -1;
    double f0 = 0, f1 = 0, u0 = 0, u1 = 0, e0, e1;
    size_t w = 0;
    int i, k, wave, ok = 0, jobs_ok = 0;
    const char *why = "";
    unsigned x = 12345u;
    for (k = 0; k < 128; k++) w += (size_t)snprintf(csv + w, sizeof csv - w, "f%d,", k);
    w += (size_t)snprintf(csv + w, sizeof csv - w, "y\n");
    for (i = 0; i < 1024; i++) {
        double s = 0;
        for (k = 0; k < 128; k++) {
            double v;
            x = x * 1664525u + 1013904223u;
            v = (double)(x >> 8) / 16777216.0 - 0.5;
            if (k < 8) s += v;
            w += (size_t)snprintf(csv + w, sizeof csv - w, "%.4f,", v);
        }
        w += (size_t)snprintf(csv + w, sizeof csv - w, "%.4f\n", s / 4);
    }
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-flat-data", "csv", csv, w, NULL), "ok"), "upload the workload");
    {
        req r;
        static const char *const small[] = {"16", "32", "1:linear", NULL}, *const mlp[] = {"128", "256", "64", "1:linear", NULL};
        const char *const *specs[2] = {small, mlp};
        const char *names[2] = {"it-flat", "it-flat-mlp"};
        for (k = 0; k < 2; k++) {
            begin(&r, "models.create");
            nmzp_mw_kstr(&r.w, "name", names[k]);
            nmzp_mw_key(&r.w, "args");
            nmzp_mw_arr(&r.w);
            for (i = 0; specs[k][i]; i++) nmzp_mw_str(&r.w, specs[k][i]);
            nmzp_mw_end_arr(&r.w);
            nmzp_mw_kbool(&r.w, "overwrite", 1);
            CHECK(!strcmp(result(g_admin, &r), "ok"), "create %s", names[k]);
        }
    }
    /* one wave first: the device, cuBLAS and as many states as compute at once start here, once */
    for (i = 0; i < CLIENTS; i++) {
        a[i].ok = 0;
        a[i].n = PER;
        a[i].why[0] = '\0';
        plat_thread_start(&t[i], flat_predicts, &a[i]);
    }
    for (i = 0; i < CLIENTS; i++) plat_thread_join(&t[i]);
    CHECK(flat_job(1) >= 0, "a first training job (what the first one sets up is not in the reference)");
    e0 = flat_epoch();
    CHECK(flat_figures(&s0, &f0, &u0) == 0, "server.capabilities has the cuda backend's thread_states and memory");
    for (wave = 0; wave < WAVES; wave++) {
        for (i = 0; i < CLIENTS; i++) {
            a[i].ok = 0;
            a[i].n = PER;
            a[i].why[0] = '\0';
            plat_thread_start(&t[i], flat_predicts, &a[i]);
        }
        for (i = 0; i < CLIENTS; i++) {
            plat_thread_join(&t[i]);
            ok += a[i].ok;
            if (a[i].why[0] && !why[0]) why = a[i].why;
        }
        jobs_ok += flat_job(1) >= 0;
    }
    CHECK(ok == WAVES * CLIENTS * PER && jobs_ok == WAVES, "%d of %d predictions and %d of %d jobs on the GPU (%s)", ok,
          WAVES * CLIENTS * PER, jobs_ok, WAVES, why);
    CHECK(flat_figures(&s1, &f1, &u1) == 0, "the figures after the requests");
    e1 = flat_epoch();
    printf("gpu flat: %d requests and jobs; per-thread GPU states %lld -> %lld; device free %.0f -> %.0f MiB; library "
           "%.1f -> %.1f MiB; epoch %.4f -> %.4f s\n",
           WAVES * (CLIENTS * PER + 1), s0, s1, f0, f1, u0, u1, e0, e1);
    CHECK(s1 >= 1 && s1 <= CLIENTS + 8, "per-thread GPU states stay as many as compute at once: %lld", s1);
    CHECK(f0 - f1 < 64.0, "the device's free memory stays flat: %.0f -> %.0f MiB", f0, f1);
    CHECK(u1 - u0 < 32.0, "the library's GPU memory stays flat: %.1f -> %.1f MiB", u0, u1);
    printf("  an epoch of the fixed workload: %.4f s, after the waves %.4f s\n", e0, e1);
    CHECK(e0 > 0 && e1 > 0 && e1 <= 2.0 * e0 + 0.005, "an epoch of the fixed workload stays near its reference: %.4f -> %.4f s",
          e0, e1);
}

/* --------------------------- the GPU driver line of a released GPU */

/* the cuda backend's item in server.capabilities (free the whole answer with nmzp_val_free(*all)) */
static const nmzp_val *cuda_item(nmzp_val **all) {
    const nmzp_val *b;
    size_t i;
    *all = get("server.capabilities", NULL, NULL);
    b = nmzp_get(*all, "backends");
    for (i = 0; b && i < b->n; i++)
        if (nmzp_get_str(b->items[i], "name") && !strcmp(nmzp_get_str(b->items[i], "name"), "cuda")) return b->items[i];
    return NULL;
}

static int same_str(const char *a, const char *b) { return (!a && !b) || (a && b && !strcmp(a, b)); }

/* ------------------------------------------------ chat on the GPU */

/* one request on the chat connection c (a session belongs to its connection): 0 = answered (*v) */
static int chat_call(nmzp_client *c, req *r, nmzp_val **v, nmzp_error *e) {
    int rc;
    nmzp_mw_end_map(&r->w);
    rc = nmzp_call(c, &r->b, v, e);
    nmzp_buf_free(&r->b);
    return rc;
}

/* holding.sessions of the cuda backend, -1 when it is not there */
static long long gpu_sessions(void) {
    nmzp_val *all = NULL;
    const nmzp_val *cu = cuda_item(&all);
    long long n = -1;
    if (!cu || !nmzp_get_int(nmzp_get(cu, "holding"), "sessions", &n)) n = -1;
    nmzp_val_free(all);
    return n;
}

/* a chat turn on c: the answer's bytes into got, the head's device into dev, END's reused and cached */
static int chat_turn(nmzp_client *c, const char *sid, const char *prime, nmzp_buf *got, char *dev, size_t dn,
                     long long *reused, long long *cached) {
    req r;
    nmzp_val *head = NULL, *end = NULL;
    nmzp_error e = {0};
    int rc;
    begin(&r, "chat.turn");
    nmzp_mw_kstr(&r.w, "session", sid);
    nmzp_mw_kstr(&r.w, "prime", prime);
    nmzp_mw_kint(&r.w, "length", 24);
    nmzp_mw_kint(&r.w, "seed", 3);
    nmzp_mw_end_map(&r.w);
    memset(&e, 0, sizeof e);
    rc = nmzp_call_download_end(c, &r.b, &head, nmzp_write_to_buf, got, &end, &e);
    nmzp_buf_free(&r.b);
    CHECK(rc == 0, "chat.turn: %s", nmzp_error_message(&e));
    snprintf(dev, dn, "%s", head && nmzp_get_str(head, "device") ? nmzp_get_str(head, "device") : "");
    if (!nmzp_get_int(end, "reused", reused)) *reused = -1;
    if (!nmzp_get_int(end, "cached", cached)) *cached = -1;
    nmzp_val_free(head);
    nmzp_val_free(end);
    nmzp_error_clear(&e);
    return rc;
}

static double gpu_used_mb(void);

/* A chat session on the GPU: chat.open with device cuda says so, its turns stream from the GPU with the model and
 * the attention cache kept there between turns (the library's GPU memory grows at the first turn, stays through the
 * second, which reuses the first's positions, and drops at chat.close), holding.sessions counts it and
 * server.release is conflict while it is open; its end frees it (sessions 0). A session on the CPU beside it
 * answers the same turns (device cpu) and does not hold the GPU. */
/* (round 6b) step-by-step generation on the GPU: models.predict with ids (past the context of 128) on cuda gives
 * the CPU's list, and says it ran there */
static void t_gpu_predict_ids(void) {
    static const char *const devs[2] = {"cuda", "cpu"};
    int32_t ids[200];
    long long gid[8], cid[8];
    double gp[8], cp[8];
    size_t got[2] = {0, 0}, k;
    int d;
    req r;
    for (k = 0; k < 200; k++) ids[k] = (int32_t)((k * 5 + 1) % 18);
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-gpu-steps");
    text_layers(&r, k_prose_gpt);
    nmzp_mw_kstr(&r.w, "dataset", "it-chat-prose");
    nmzp_mw_kint(&r.w, "seed", 6);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "a character Transformer for step-by-step generation");
    for (d = 0; d < 2; d++) {
        nmzp_val *v = NULL;
        nmzp_error e = {0};
        const nmzp_val *nx;
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", "it-gpu-steps");
        nmzp_mw_key(&r.w, "ids");
        nmzp_mw_i32(&r.w, ids, 200);
        nmzp_mw_kint(&r.w, "top", 8);
        nmzp_mw_kstr(&r.w, "device", devs[d]);
        CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "device", ""), devs[d]),
              "predict ids on %s: %s (device %s)", devs[d], nmzp_error_message(&e), str_or(v, "device", "?"));
        nx = nmzp_get(v, "next");
        for (k = 0; nx && k < nx->n && k < 8; k++) {
            nmzp_get_int(nx->items[k], "id", d ? &cid[k] : &gid[k]);
            nmzp_get_num(nx->items[k], "p", d ? &cp[k] : &gp[k]);
        }
        got[d] = nx ? nx->n : 0;
        nmzp_val_free(v);
        nmzp_error_clear(&e);
    }
    CHECK(got[0] == 8 && got[1] == 8, "eight units on each device (%lu, %lu)", (unsigned long)got[0], (unsigned long)got[1]);
    for (k = 0; got[0] == 8 && got[1] == 8 && k < 8; k++)
        CHECK(fabs(gp[k] - cp[k]) < 1e-4 && (gid[k] == cid[k] || fabs(gp[k] - cp[k]) < 1e-6 ||
                                             (k + 1 < 8 && fabs(gp[k] - gp[k + 1]) < 1e-5) || (k && fabs(gp[k] - gp[k - 1]) < 1e-5)),
              "unit %lu: the GPU's %lld (%g), the CPU's %lld (%g)", (unsigned long)k, gid[k], gp[k], cid[k], cp[k]);
}

static void t_gpu_chat(void) {
    static const char *const devs[2] = {"cuda", "cpu"};
    char *text = malloc(20000);
    size_t w = 0;
    int d;
    req r;
    CHECK(text != NULL, "out of memory");
    if (!text) return;
    while (w < 18000)
        w += (size_t)snprintf(text + w, 20000 - w, "the cat sat on the mat and the dog ate the bone while the bird sang. ");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-chat-prose", "text", text, w, NULL), "ok"), "upload prose");
    free(text);
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-chat");
    text_layers(&r, k_prose_gpt);
    nmzp_mw_kstr(&r.w, "dataset", "it-chat-prose");
    nmzp_mw_kint(&r.w, "seed", 5);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "a character Transformer to chat with");
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", "it-chat");
    nmzp_mw_kstr(&r.w, "chat_user", "the cat sang ");
    nmzp_mw_kstr(&r.w, "chat_agent", "the dog sang ");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "its chat format");
    for (d = 0; d < 2; d++) {
        nmzp_client c;
        nmzp_val *v = NULL;
        nmzp_error e = {0};
        nmzp_buf got;
        char sid[40] = "", dev[8] = "";
        long long reused = -1, cached = -1, reused2 = -1, cached2 = -1;
        double mb[4] = {-1, -1, -1, -1}; /* the library's GPU memory: opened, after each turn, closed */
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        nmzp_client_program(&c, "server_it", NULL);
        c.timeout_ms = 120000;
        begin(&r, "chat.open");
        nmzp_mw_kstr(&r.w, "name", "it-chat");
        nmzp_mw_kstr(&r.w, "device", devs[d]);
        CHECK(chat_call(&c, &r, &v, &e) == 0 && nmzp_get_str(v, "session") && nmzp_get_str(v, "device") &&
                  !strcmp(nmzp_get_str(v, "device"), devs[d]),
              "chat.open on %s: the session says so", devs[d]);
        if (v && nmzp_get_str(v, "session")) snprintf(sid, sizeof sid, "%s", nmzp_get_str(v, "session"));
        nmzp_val_free(v);
        CHECK(gpu_sessions() == (d == 0), "holding.sessions %lld with a session on %s", gpu_sessions(), devs[d]);
        mb[0] = gpu_used_mb();
        nmzp_buf_init(&got);
        chat_turn(&c, sid, "the cat sang a bone the dog sang ", &got, dev, sizeof dev, &reused, &cached);
        CHECK(!strcmp(dev, devs[d]) && got.len > 0 && reused == 0 && cached > 32,
              "the first turn on %s (device %s): %lu bytes, %lld positions reused, %lld cached", devs[d], dev,
              (unsigned long)got.len, reused, cached);
        nmzp_buf_free(&got);
        mb[1] = gpu_used_mb();
        nmzp_buf_init(&got);
        chat_turn(&c, sid, "the cat sang a bone the dog sang the mat the cat sang the bird the dog sang ", &got, dev,
                  sizeof dev, &reused2, &cached2);
        CHECK(!strcmp(dev, devs[d]) && reused2 >= 32,
              "the second turn on %s takes the first's positions from the cache (%lld reused, %lld cached)", devs[d],
              reused2, cached2);
        nmzp_buf_free(&got);
        mb[2] = gpu_used_mb();
        if (d == 0) {
            begin(&r, "server.release");
            CHECK(!strcmp(result(g_admin, &r), "conflict"), "server.release while a chat session holds the GPU: conflict");
        }
        begin(&r, "chat.close");
        nmzp_mw_kstr(&r.w, "session", sid);
        CHECK(chat_call(&c, &r, &v, &e) == 0, "chat.close: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        CHECK(gpu_sessions() == 0, "holding.sessions %lld after chat.close", gpu_sessions());
        mb[3] = gpu_used_mb();
        if (d == 0) {
            CHECK(mb[0] >= 0 && mb[1] > mb[0] && mb[2] >= mb[1] && mb[3] < mb[2],
                  "the session's model and cache stay on the GPU between turns and leave at chat.close: library GPU "
                  "memory %.3f MiB opened, %.3f and %.3f after the turns, %.3f closed",
                  mb[0], mb[1], mb[2], mb[3]);
            printf("gpu chat: library GPU memory %.3f MiB opened, %.3f after the first turn, %.3f after the second (%lld "
                   "of %lld positions reused), %.3f after chat.close\n",
                   mb[0], mb[1], mb[2], reused2, cached2, mb[3]);
        }
        nmzp_client_free(&c);
        nmzp_error_clear(&e);
    }
    { /* a session ends with its connection too, and gives the GPU back to the count */
        nmzp_client c;
        nmzp_val *v = NULL;
        nmzp_error e = {0};
        int k;
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        nmzp_client_program(&c, "server_it", NULL);
        begin(&r, "chat.open");
        nmzp_mw_kstr(&r.w, "name", "it-chat");
        nmzp_mw_kstr(&r.w, "device", "cuda");
        CHECK(chat_call(&c, &r, &v, &e) == 0, "chat.open on cuda again: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        CHECK(gpu_sessions() == 1, "one session holds the GPU (%lld)", gpu_sessions());
        nmzp_client_free(&c);
        for (k = 0; k < 100 && gpu_sessions() != 0; k++) nmzp_sleep_ms(50);
        CHECK(gpu_sessions() == 0, "its connection closed: holding.sessions %lld", gpu_sessions());
        nmzp_error_clear(&e);
    }
}

/* After a release, server.capabilities answered without gpu_driver, cudnn and cudnn_reason: `show device`
 * lost its driver line whenever the GPU was idle. Now the released answer has them, equal to the live
 * answer before the release, and the GPU stays released (memory_free_mb nil: nothing was asked of it). */
static void t_gpu_released(void) {
    nmzp_val *live_all = NULL, *rel_all = NULL, *again_all = NULL;
    const nmzp_val *live = cuda_item(&live_all), *rel, *again;
    long long convs_live = -1, convs_rel = -2;
    int released = 0, released2 = 0;
    req r;
    CHECK(live && nmzp_get_str(live, "gpu_driver"), "the live answer has the GPU driver");
    CHECK(live && (nmzp_get_str(live, "cudnn") || nmzp_get_str(live, "cudnn_reason")), "and cuDNN or why not");
    begin(&r, "server.release");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "server.release");
    rel = cuda_item(&rel_all);
    CHECK(rel && nmzp_get_bool(nmzp_get(rel, "holding"), "released", &released) && released, "the GPU is released");
    CHECK(rel && nmzp_is_nil(nmzp_get(rel, "memory_free_mb")), "the answer is the released one (memory_free_mb nil)");
    CHECK(rel && nmzp_get_str(nmzp_get(rel, "holding"), "release_reason") &&
              !strcmp(nmzp_get_str(nmzp_get(rel, "holding"), "release_reason"), "request"),
          "released by the request, and it says so (not an idle release)");
    CHECK(rel && live && same_str(nmzp_get_str(rel, "gpu_driver"), nmzp_get_str(live, "gpu_driver")),
          "released: the GPU driver %s, as live (%s)", rel ? nmzp_get_str(rel, "gpu_driver") : "?",
          live ? nmzp_get_str(live, "gpu_driver") : "?");
    CHECK(rel && live && same_str(nmzp_get_str(rel, "cudnn"), nmzp_get_str(live, "cudnn")) &&
              same_str(nmzp_get_str(rel, "cudnn_reason"), nmzp_get_str(live, "cudnn_reason")),
          "released: cuDNN %s, as live", rel && nmzp_get_str(rel, "cudnn") ? nmzp_get_str(rel, "cudnn") : "(not there)");
    CHECK(rel && live && nmzp_get_int(live, "cudnn_convs", &convs_live) && nmzp_get_int(rel, "cudnn_convs", &convs_rel) &&
              convs_live == convs_rel,
          "released: cudnn_convs %lld, as live (%lld)", convs_rel, convs_live);
    CHECK(rel && live && nmzp_get_str(live, "compute_capability") &&
              same_str(nmzp_get_str(rel, "compute_capability"), nmzp_get_str(live, "compute_capability")),
          "released: compute capability %s, as live (%s)",
          rel && nmzp_get_str(rel, "compute_capability") ? nmzp_get_str(rel, "compute_capability") : "(not there)",
          live && nmzp_get_str(live, "compute_capability") ? nmzp_get_str(live, "compute_capability") : "(not there)");
    again = cuda_item(&again_all); /* answering did not start the GPU again */
    CHECK(again && nmzp_get_bool(nmzp_get(again, "holding"), "released", &released2) && released2 &&
              nmzp_is_nil(nmzp_get(again, "memory_free_mb")) &&
              same_str(nmzp_get_str(again, "gpu_driver"), nmzp_get_str(rel, "gpu_driver")),
          "asked again: still released, the same driver line");
    {
        const char *drv = nmzp_get_str(rel, "gpu_driver"), *dn = nmzp_get_str(rel, "cudnn");
        const char *why = nmzp_get_str(rel, "cudnn_reason");
        printf("gpu released: driver %s, cuDNN %s\n", drv ? drv : "?", dn ? dn : why ? why : "?");
    }
    nmzp_val_free(live_all);
    nmzp_val_free(rel_all);
    nmzp_val_free(again_all);
}

/* --------------- the model cache on the GPU and a GPU job beside a cached model */

/* the library's GPU memory now, MiB (-1: not in the answer, e.g. a released GPU) */
static double gpu_used_mb(void) {
    nmzp_val *all = NULL;
    const nmzp_val *c = cuda_item(&all);
    double mb = -1;
    if (!c || !nmzp_get_num(c, "memory_used_mb", &mb)) mb = -1;
    nmzp_val_free(all);
    return mb;
}

/* one predict of it-gc on the GPU: its outputs' bytes into out (n of them; 0 = failed), and where the net
 * came from ("hit", "miss") into source */
static size_t gc_predict(unsigned char *out, size_t cap, char *source, size_t sn) {
    req r;
    nmzp_val *v = NULL;
    const unsigned char *b;
    size_t n = 0;
    int k;
    begin(&r, "models.predict");
    nmzp_mw_kstr(&r.w, "name", "it-gc");
    nmzp_mw_kstr(&r.w, "device", "cuda");
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < 64; k++) nmzp_mw_float(&r.w, 0.01 * (k % 13) - 0.06);
    nmzp_mw_end_arr(&r.w);
    snprintf(source, sn, "%s", "");
    if (call(g_admin, &r, &v, NULL) == 0 && (b = nmzp_bin(nmzp_get(v, "outputs"), &n)) != NULL && n <= cap) {
        memcpy(out, b, n);
        snprintf(source, sn, "%s", nmzp_get_str(v, "model_cache") ? nmzp_get_str(v, "model_cache") : "?");
    } else {
        n = 0;
    }
    nmzp_val_free(v);
    return n;
}

/* the model cache on a real GPU: a cached net keeps its parameters on the device between requests (65 MiB here), the
 * same outputs. A GPU job starts by taking those device copies back (the log says so) and the host copy
 * stays: the next GPU request is a hit again, uploads, and gives the same outputs. A release frees the
 * device copy the same way. */
static void t_gpu_cache(void) {
    unsigned char o1[64], o2[64], o3[64], o4[64];
    size_t n1, n2, n3, n4;
    char s1[16], s2[16], s3[16], s4[16];
    double u0, u1, u2, u3, el;
    req r;
    mc_create("it-gc", "64", "4096", "4096", "1:linear"); /* 17 M parameters: 65 MiB */
    u0 = gpu_used_mb();
    n1 = gc_predict(o1, sizeof o1, s1, sizeof s1);
    n2 = gc_predict(o2, sizeof o2, s2, sizeof s2);
    CHECK(n1 > 0 && !strcmp(s1, "miss") && n2 == n1 && !strcmp(s2, "hit") && !memcmp(o1, o2, n1),
          "on the GPU: first from the file (%s), then from the cache (%s), the same outputs", s1, s2);
    u1 = gpu_used_mb();
    CHECK(u0 >= 0 && u1 - u0 >= 50, "the cached net's parameters stay on the GPU: %.1f -> %.1f MiB", u0, u1);
    el = flat_job(1); /* it-flat-mlp on the GPU (t_gpu_flat) */
    CHECK(el >= 0, "a GPU job beside the cached model succeeded");
    CHECK(log_has("the model cache gave back the GPU copies of", "event=job"),
          "the job's log line says the cached models' GPU copies went first");
    u2 = gpu_used_mb();
    CHECK(u2 >= 0 && u1 - u2 >= 50, "after the job the cached copy is off the GPU: %.1f -> %.1f MiB", u1, u2);
    n3 = gc_predict(o3, sizeof o3, s3, sizeof s3);
    CHECK(n3 == n1 && !strcmp(s3, "hit") && !memcmp(o1, o3, n1),
          "the next GPU request is a hit (%s; the host copy, uploaded again), the same outputs", s3);
    u3 = gpu_used_mb();
    CHECK(u3 - u2 >= 50, "and its parameters are on the GPU again: %.1f -> %.1f MiB", u2, u3);
    { /* the release counts the cached copy it gave back, and nothing stays: the CUDA context goes */
        nmzp_val *v = NULL;
        double freed = -1, held = -1;
        begin(&r, "server.release");
        CHECK(call(g_admin, &r, &v, NULL) == 0 && nmzp_get_num(v, "freed_mb", &freed) && nmzp_get_num(v, "held_mb", &held),
              "server.release with a model cached on the GPU");
        CHECK(freed >= u3 - u2 - 1, "it says %.1f MiB given back: the cached copy's %.1f MiB included", freed, u3 - u2);
        CHECK(held == 0, "nothing stays on the GPU (%.1f MiB held): the CUDA context goes too", held);
        CHECK(log_has("message=released", "cached_models=1"), "the release gave back the cached model's GPU copy");
        nmzp_val_free(v);
    }
    n4 = gc_predict(o4, sizeof o4, s4, sizeof s4);
    CHECK(n4 == n1 && !strcmp(s4, "hit") && !memcmp(o1, o4, n1),
          "after the release: a hit (%s), uploaded again, the same outputs", s4);
    printf("gpu cache: library GPU memory %.1f MiB, %.1f with the cached net, %.1f after a GPU job, %.1f with it "
           "uploaded again\n",
           u0, u1, u2, u3);
}

/* ------------------------------------ a job's GPU memory is its own */

/* a GPU job of MODEL on it-flat-data, one epoch: its gpu_memory_peak_mb (-1 when it did not succeed) */
static double peak_job(const char *model) {
    req r;
    nmzp_val *v = NULL;
    char id[24] = "", st[24] = "";
    double peak = -1;
    int k;
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", "it-flat-data");
    nmzp_mw_kstr(&r.w, "device", "cuda");
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 1);
    nmzp_mw_kint(&r.w, "batch", 64);
    nmzp_mw_kint(&r.w, "target_loss", 0);
    nmzp_mw_kstr(&r.w, "optimizer", "adam");
    nmzp_mw_end_map(&r.w);
    if (call(g_admin, &r, &v, NULL) == 0 && nmzp_get_str(v, "id")) snprintf(id, sizeof id, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
    if (!id[0]) return -1;
    for (k = 0; k < 2400; k++) { /* 120 s */
        job_state(id, st, sizeof st);
        if (!not_ended(st)) break;
        nmzp_sleep_ms(50);
    }
    v = get("jobs.status", "id", id);
    if (!v || !nmzp_get_str(v, "state") || strcmp(nmzp_get_str(v, "state"), "succeeded") ||
        !nmzp_get_num(v, "gpu_memory_peak_mb", &peak))
        peak = -1;
    nmzp_val_free(v);
    return peak;
}

/* a job's "GPU memory at most" is its own, not the process's highest since the start (which made every job after
 * a large one report the large one's). A large job (17 M parameters with Adam: four copies, 265 MiB), then a small one, then
 * the large one again: each reports its own peak. */
static void t_gpu_job_peaks(void) {
    double big1, small, big2;
    mc_create("it-peak-big", "128", "4096", "4096", "1:linear");
    big1 = peak_job("it-peak-big");
    small = peak_job("it-flat-mlp");
    big2 = peak_job("it-peak-big");
    CHECK(big1 >= 250 && big2 >= 250, "a large job's GPU peak is at least its weights and Adam's state: %.1f, %.1f MiB",
          big1, big2);
    CHECK(small > 0 && small < 30, "the small job after it reports its own peak, not the large one's: %.1f MiB", small);
    CHECK((big1 > big2 ? big1 - big2 : big2 - big1) < 0.05 * big1, "the large job again: the same peak (%.1f, %.1f MiB)", big1, big2);
    printf("gpu job peaks: %.1f MiB (17 M parameters), then %.1f MiB (a small MLP), then %.1f MiB again\n", big1, small,
           big2);
}

/* ------------------------------------------------------------- main */

/* ---------------------------------- step, gradcheck, reinit, set */

static long long model_version(const char *name) {
    nmzp_val *v = get("models.describe", "name", name);
    long long ver = -1;
    nmzp_get_int(v, "version", &ver);
    nmzp_val_free(v);
    return ver;
}

/* models.step on xor's 1 0 -> 1: the head (the caller frees it), the trace's lines into lines */
static nmzp_val *step_xor(const char *token, const char *name, int trace, nmzp_buf *lines, nmzp_error *e) {
    req r;
    nmzp_client c;
    nmzp_val *head = NULL;
    int rc;
    begin(&r, "models.step");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 1);
    nmzp_mw_int(&r.w, 0);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_key(&r.w, "target");
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 1);
    nmzp_mw_end_arr(&r.w);
    if (trace) nmzp_mw_kbool(&r.w, "trace", 1);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, token);
    rc = nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, lines, e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    if (rc != 0) {
        nmzp_val_free(head);
        return NULL;
    }
    return head;
}

/* the model as the library loads it (a whole download) */
static nmz_net *download_net(const char *name) {
    req r;
    nmzp_client c;
    nmzp_val *head = NULL;
    nmzp_buf file;
    nmzp_error e = {0};
    char path[1100];
    nmz_net *net = NULL;
    begin(&r, "models.download");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_end_map(&r.w);
    nmzp_buf_init(&file);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    if (nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &file, &e) == 0) {
        path_in(path, sizeof path, "ops-download.nmz");
        plat_write_file(path, file.data, file.len);
        if (nmz_net_load(&net, path) != NMZ_OK) net = NULL;
        plat_remove(path);
    }
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_buf_free(&file);
    nmzp_val_free(head);
    nmzp_error_clear(&e);
    return net;
}

static const char *set_args(const char *name, const char *a, const char *b, const char *c, const char *d) {
    req r;
    begin(&r, "models.set");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, a);
    nmzp_mw_str(&r.w, b);
    if (c) nmzp_mw_str(&r.w, c);
    if (d) nmzp_mw_str(&r.w, d);
    nmzp_mw_end_arr(&r.w);
    return result(g_admin, &r);
}

static const char *reinit(const char *name, long long seed) {
    req r;
    begin(&r, "models.reinit");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kint(&r.w, "seed", seed);
    return result(g_admin, &r);
}

static void t_model_ops(void) {
    nmzp_val *h, *v = NULL;
    nmzp_buf lines;
    nmzp_error e = {0};
    nmz_net *net;
    long long ver, step = 0, events = -1, t = 0;
    double L = NAN, La = NAN;
    long topt = 0;
    req r;
    char id[24], st[24];
    int k, b = 0;
    printf("model ops: step, gradcheck, reinit, set\n");
    make_xor("it-ops", NULL);
    ver = model_version("it-ops");
    /* set: the stored training settings, in place */
    CHECK(!strcmp(set_args("it-ops", "--optimizer", "adam", "--lr", "0.05"), "ok"), "models.set");
    CHECK(model_version("it-ops") == ver, "set changes the version in place (%lld)", model_version("it-ops"));
    CHECK(!strcmp(set_args("it-ops", "--frob", "1", NULL, NULL), "invalid_argument"), "an unknown setting");
    /* step: one step, in place; the next goes on from the optimizer's state */
    nmzp_buf_init(&lines);
    h = step_xor(g_admin, "it-ops", 0, &lines, &e);
    CHECK(h != NULL, "models.step: %s", h ? "" : nmzp_error_message(&e));
    nmzp_get_int(h, "step", &step);
    nmzp_get_int(h, "events", &events);
    nmzp_get_num(h, "loss", &L);
    nmzp_get_num(h, "loss_after", &La);
    CHECK(step == 1 && events == 0 && lines.len == 0, "step 1 without a trace (step %lld, %lld events)", step, events);
    CHECK(isfinite(L) && isfinite(La) && La < L, "the loss went down: %g -> %g", L, La);
    nmzp_val_free(h);
    CHECK(model_version("it-ops") == ver, "a step changes the version in place");
    h = step_xor(g_admin, "it-ops", 1, &lines, &e);
    nmzp_get_int(h, "step", &step);
    nmzp_get_int(h, "events", &events);
    CHECK(h && step == 2 && events > 0 && lines.len > 0, "step 2 with its trace (%lld events)", events);
    nmzp_val_free(h);
    nmzp_buf_free(&lines);
    net = download_net("it-ops");
    CHECK(net && nmz_net_step(net) == 2 && nmz_net_optimizer_state(net, &topt) == NMZ_OPT_ADAM && topt == 2,
          "the stored model has 2 steps and Adam's t = 2 (%ld)", topt);
    nmz_net_free(net);
    nmzp_buf_init(&lines);
    CHECK(step_xor(g_reader, "it-ops", 0, &lines, &e) == NULL && !strcmp(e.name, "forbidden"), "a reader cannot step");
    nmzp_buf_free(&lines);
    /* gradcheck: it reads the model */
    begin(&r, "models.gradcheck");
    nmzp_mw_kstr(&r.w, "name", "it-ops");
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    nmzp_mw_float(&r.w, 0.3);
    nmzp_mw_float(&r.w, 0.7);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_key(&r.w, "target");
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 1);
    nmzp_mw_end_arr(&r.w);
    CHECK(call(g_reader, &r, &v, &e) == 0, "models.gradcheck: %s", nmzp_error_message(&e));
    nmzp_get_int(v, "checked", &t);
    nmzp_get_bool(v, "passed", &b);
    CHECK(t > 0 && b, "gradcheck passed (%lld checked)", t);
    nmzp_val_free(v);
    v = NULL;
    /* reinit: a new version, the steps reset */
    CHECK(!strcmp(reinit("it-ops", 5), "ok"), "models.reinit");
    CHECK(model_version("it-ops") == ver + 1, "reinit is a new version (%lld)", model_version("it-ops"));
    net = download_net("it-ops");
    CHECK(net && nmz_net_step(net) == 0, "reinit resets the steps");
    nmz_net_free(net);
    /* a training job of the model: step, set and reinit wait for it (conflict) */
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-ops-xor", "csv", k_xor, strlen(k_xor), NULL), "ok"), "upload");
    submit("it-ops", "it-ops-xor", 10000, 1, NULL, id, sizeof id);
    nmzp_buf_init(&lines);
    CHECK(step_xor(g_admin, "it-ops", 0, &lines, &e) == NULL && !strcmp(e.name, "conflict") && strstr(nmzp_error_message(&e), id),
          "a step while job %s trains the model: %s", id, e.name);
    nmzp_buf_free(&lines);
    CHECK(!strcmp(set_args("it-ops", "--lr", "0.1", NULL, NULL), "conflict"), "set while it trains");
    CHECK(!strcmp(reinit("it-ops", 6), "conflict"), "reinit while it trains");
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel %s", id);
    for (k = 0; k < 300 && not_ended(job_state(id, st, sizeof st)); k++) nmzp_sleep_ms(100);
    nmzp_buf_init(&lines);
    h = step_xor(g_admin, "it-ops", 0, &lines, &e);
    CHECK(h != NULL, "a step after the job ended: %s", h ? "" : nmzp_error_message(&e));
    nmzp_val_free(h);
    nmzp_buf_free(&lines);
    nmzp_error_clear(&e);
}

/* a model that reads BPE tokens (built here, uploaded): its text goes through its tokenizer in models.predict,
 * models.attention and models.step, and the answers name tokens */
static void t_token_model(void) {
    char text_path[1100], model_path[1100], vocab_arg[1100];
    /* 280 tokens: 256 bytes and 24 merges (its text below gives 34 at most) */
    char *args[11] = {"text", "32", "16:embed", "16:heads=2", "280:out", "--vocab", NULL, "--bpe", "280", "--seed", "4"};
    const char *sample = "the cat sat on the mat and the dog ate the bone";
    nmz_model_env env;
    nmz_net *net = NULL;
    nmzp_val *v = NULL, *head = NULL;
    nmzp_error e = {0};
    nmzp_buf lines;
    nmzp_client c;
    FILE *f;
    req r;
    long long n = 0, id = -1, step = 0;
    size_t len = 0;
    char *file;
    int i;
    printf("a model that reads tokens: predict, attention and step on a text\n");
    path_in(text_path, sizeof text_path, "it-bpe.txt");
    path_in(model_path, sizeof model_path, "it-bpe.nmz");
    f = fopen(text_path, "wb");
    CHECK(f != NULL, "write %s", text_path);
    if (!f) { nmzp_error_clear(&e); return; }
    for (i = 0; i < 200; i++) fprintf(f, "%s while the bird sang.\n", sample);
    fclose(f);
    snprintf(vocab_arg, sizeof vocab_arg, "%s", text_path);
    args[6] = vocab_arg;
    memset(&env, 0, sizeof env);
    CHECK(nmz_model_new(11, args, &env, &net) == NMZ_OK && nmz_net_unit_count(net) == 280, "a BPE model: %s",
          nmz_last_error());
    CHECK(net && nmz_net_save(net, model_path) == NMZ_OK, "saved");
    nmz_net_free(net);
    file = plat_read_file(model_path, (size_t)64 << 20, &len);
    CHECK(file && !strcmp(upload(g_admin, "models.upload", "it-bpe", NULL, file, len, NULL), "ok"), "uploaded");
    free(file);
    /* predict: the next token */
    begin(&r, "models.predict");
    nmzp_mw_kstr(&r.w, "name", "it-bpe");
    nmzp_mw_kstr(&r.w, "text", sample);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.predict on a text: %s", nmzp_error_message(&e));
    {
        const nmzp_val *nx = nmzp_get(v, "next");
        const nmzp_val *first = nx && nx->type == NMZP_ARRAY && nx->n == 10 ? nx->items[0] : NULL;
        CHECK(first && nmzp_get_str(first, "token") && nmzp_get_int(first, "id", &id) && id >= 0 && id < 280 &&
                  !nmzp_get(first, "char"),
              "ten next tokens, each its text and id (the first: %s, %lld)",
              first && nmzp_get_str(first, "token") ? nmzp_get_str(first, "token") : "?", id);
    }
    nmzp_val_free(v);
    v = NULL;
    /* attention: its length in tokens */
    begin(&r, "models.attention");
    nmzp_mw_kstr(&r.w, "name", "it-bpe");
    nmzp_mw_kstr(&r.w, "text", sample);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.attention on a text: %s", nmzp_error_message(&e));
    CHECK(nmzp_get_int(v, "tokens", &n) && n > 1 && n < (long long)strlen(sample) && !nmzp_get(v, "characters"),
          "its length in tokens (%lld)", n);
    nmzp_val_free(v);
    v = NULL;
    /* step: one training step on the text, its trace with it */
    begin(&r, "models.step");
    nmzp_mw_kstr(&r.w, "name", "it-bpe");
    nmzp_mw_kstr(&r.w, "text", sample);
    nmzp_mw_kbool(&r.w, "trace", 1);
    nmzp_mw_end_map(&r.w);
    nmzp_buf_init(&lines);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    CHECK(nmzp_call_download(&c, &r.b, &head, nmzp_write_to_buf, &lines, &e) == 0, "models.step on a text: %s",
          nmzp_error_message(&e));
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_get_int(head, "step", &step);
    CHECK(step == 1 && lines.len > 0, "step 1 with its trace (%lu bytes)", (unsigned long)lines.len);
    nmzp_val_free(head);
    nmzp_buf_free(&lines);
    plat_remove(text_path);
    plat_remove(model_path);
    nmzp_error_clear(&e);
}

/* a cancelled training job does not take the read-only jobs queued behind it; a running job asked to stop
 * says "cancelling" */
static void t_cancel_readonly(void) {
    char a[24], b[24];
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    printf("cancel: read-only jobs behind a cancelled training job run\n");
    make_xor("it-b8", NULL);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-b8", "csv", k_xor, strlen(k_xor), NULL), "ok"), "upload");
    submit("it-b8", "it-big", 10000, 1, NULL, a, sizeof a); /* long enough to be running when cancelled */
    begin(&r, "jobs.predict");
    nmzp_mw_kstr(&r.w, "model", "it-b8");
    nmzp_mw_kstr(&r.w, "dataset", "it-b8");
    b[0] = '\0';
    CHECK(call(g_admin, &r, &v, &e) == 0, "a predict job behind it: %s", nmzp_error_message(&e));
    if (nmzp_get_str(v, "id")) snprintf(b, sizeof b, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
    v = NULL;
    running_wait(a, a);
    begin(&r, "jobs.cancel");
    nmzp_mw_kstr(&r.w, "id", a);
    CHECK(call(g_admin, &r, &v, &e) == 0, "cancel %s: %s", a, nmzp_error_message(&e));
    CHECK(nmzp_get_str(v, "state") && !strcmp(nmzp_get_str(v, "state"), "cancelling"), "a running job asked to stop says "
          "cancelling: %s", nmzp_get_str(v, "state") ? nmzp_get_str(v, "state") : "?");
    nmzp_val_free(v);
    v = job_end(a);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "cancelled"), "the training job ends cancelled (%s: %s)",
          v && nmzp_get_str(v, "state") ? nmzp_get_str(v, "state") : "?",
          v && nmzp_get_str(nmzp_get(v, "error"), "message") ? nmzp_get_str(nmzp_get(v, "error"), "message") : "");
    nmzp_val_free(v);
    v = job_end(b);
    CHECK(v && !strcmp(nmzp_get_str(v, "state"), "succeeded"), "the predict job behind it still runs: %s",
          v && nmzp_get_str(v, "state") ? nmzp_get_str(v, "state") : "?");
    nmzp_val_free(v);
    nmzp_error_clear(&e);
}

/* a text model trains on a csv dataset's input,output rows, each a sequence of its own */
static void t_text_rows(void) {
    static const char rows[] = "topic,input,output\n1,hello,\" my name is Mo_done_\"\n2,hi,\" I am a developer_done_\"\n"
                               "3,hey,\" NeuroMZ is a tool_done_\"\n4,yo,\" C is fast_done_\"\n5,ok,\" bye_done_\"\n";
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    char id[24], st[24];
    long long n_train = 0, n_val = 0;
    int k, random = 0;
    printf("text rows: a text model's csv dataset\n");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-rows", "csv", rows, strlen(rows), NULL), "ok"), "upload the rows");
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "it-rows");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "text"); /* the text model syntax: text LENGTH ... */
    nmzp_mw_str(&r.w, "64");
    nmzp_mw_str(&r.w, "8:embed");
    nmzp_mw_str(&r.w, "8:heads=2");
    nmzp_mw_str(&r.w, "26:out");
    nmzp_mw_str(&r.w, "--vocab");
    nmzp_mw_str(&r.w, "it-rows");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(call(g_admin, &r, &v, &e) == 0, "a text model from the rows' vocabulary: %s", nmzp_error_message(&e));
    CHECK(v && nmzp_get_str(v, "line") && !strcmp(nmzp_get_str(v, "line"), "text 64 -> embed 8 -> block 8 -> out 26"),
          "its one line: %s", v && nmzp_get_str(v, "line") ? nmzp_get_str(v, "line") : "none");
    nmzp_val_free(v);
    v = NULL;
    { /* no length refused; the model's length, temperature and end (models.set), and a request's own */
        nmzp_val *g = NULL;
        const nmzp_val *tx, *gs;
        long long gl = 0;
        double gt = 0;
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-rows");
        nmzp_mw_kstr(&r.w, "prime", "hi");
        CHECK(call(g_admin, &r, &g, &e) != 0 && !strcmp(e.name, "invalid_argument") && strstr(nmzp_error_message(&e), "no output length"),
              "no length: refused (%s)", nmzp_error_message(&e));
        nmzp_val_free(g);
        g = NULL;
        begin(&r, "models.set");
        nmzp_mw_kstr(&r.w, "name", "it-rows");
        nmzp_mw_kint(&r.w, "length", 12);
        nmzp_mw_kfloat(&r.w, "temperature", 0.5);
        nmzp_mw_kstr(&r.w, "end", "o");
        CHECK(call(g_admin, &r, &g, &e) == 0, "models.set length, temperature, end: %s", nmzp_error_message(&e));
        gs = nmzp_get(g, "generate");
        CHECK(nmzp_get_int(gs, "length", &gl) && gl == 12 && nmzp_get_num(gs, "temperature", &gt) && fabs(gt - 0.5) < 1e-6 &&
                  nmzp_get_str(gs, "end") && !strcmp(nmzp_get_str(gs, "end"), "o"),
              "its reply says them");
        nmzp_val_free(g);
        g = NULL;
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-rows");
        nmzp_mw_kstr(&r.w, "prime", "hi");
        nmzp_mw_kint(&r.w, "seed", 3);
        CHECK(call(g_admin, &r, &g, &e) == 0, "the model's length: %s", nmzp_error_message(&e));
        tx = nmzp_get(g, "texts");
        CHECK(tx && tx->n == 1 && nmzp_str(tx->items[0]) && strlen(nmzp_str(tx->items[0])) <= 2 + 12 &&
                  !strchr(nmzp_str(tx->items[0]) + 2, 'o'),
              "at most 12 characters after the prime, ended before the end text: '%s'",
              tx && tx->n ? nmzp_str(tx->items[0]) : "");
        nmzp_val_free(g);
        g = NULL;
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-rows");
        nmzp_mw_kstr(&r.w, "prime", "hi");
        nmzp_mw_kint(&r.w, "length", 3);
        nmzp_mw_kstr(&r.w, "end", "");
        CHECK(call(g_admin, &r, &g, &e) == 0, "a request's own length and no end: %s", nmzp_error_message(&e));
        tx = nmzp_get(g, "texts");
        CHECK(tx && tx->n == 1 && nmzp_str(tx->items[0]) && strlen(nmzp_str(tx->items[0])) == 2 + 3, "3 characters: '%s'",
              tx && tx->n ? nmzp_str(tx->items[0]) : "");
        nmzp_val_free(g);
    }
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-rows");
    nmzp_mw_kstr(&r.w, "dataset", "it-rows");
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 2);
    nmzp_mw_kfloat(&r.w, "val", 0.4);
    nmzp_mw_end_map(&r.w);
    id[0] = '\0';
    CHECK(call(g_admin, &r, &v, &e) == 0, "train on the rows: %s", nmzp_error_message(&e));
    if (nmzp_get_str(v, "id")) snprintf(id, sizeof id, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
    for (k = 0; k < 300 && not_ended(job_state(id, st, sizeof st)); k++) nmzp_sleep_ms(100);
    CHECK(!strcmp(st, "succeeded"), "the job %s %s", id, st);
    v = get("jobs.status", "id", id);
    nmzp_get_int(nmzp_get(v, "result"), "train_samples", &n_train);
    nmzp_get_int(nmzp_get(v, "result"), "val_samples", &n_val);
    nmzp_get_bool(nmzp_get(v, "result"), "val_random", &random);
    CHECK(n_train == 3 && n_val == 2 && random, "3 rows train, 2 validate, taken at random (%lld, %lld, %d)", n_train, n_val,
          random);
    nmzp_val_free(v);
    { /* models.grow: two blocks more, the same test loss and the same text; then it trains on */
        double loss[2] = {-1, -2};
        char text[2][64] = {"", "?"};
        for (k = 0; k < 2; k++) {
            if (k) {
                begin(&r, "models.grow");
                nmzp_mw_kstr(&r.w, "name", "it-rows");
                nmzp_mw_kint(&r.w, "add", 2);
                v = NULL;
                CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_str(v, "line") &&
                          !strcmp(nmzp_get_str(v, "line"), "text 64 -> embed 8 -> block 8 x3 -> out 26"),
                      "models.grow by 2: %s", v && nmzp_get_str(v, "line") ? nmzp_get_str(v, "line") : nmzp_error_message(&e));
                nmzp_val_free(v);
            }
            begin(&r, "models.test");
            nmzp_mw_kstr(&r.w, "name", "it-rows");
            nmzp_mw_kstr(&r.w, "dataset", "it-rows");
            v = NULL;
            if (call(g_admin, &r, &v, &e) == 0) nmzp_get_num(v, "loss", &loss[k]);
            nmzp_val_free(v);
            begin(&r, "models.generate");
            nmzp_mw_kstr(&r.w, "name", "it-rows");
            nmzp_mw_kstr(&r.w, "prime", "hi");
            nmzp_mw_kint(&r.w, "length", 8);
            nmzp_mw_kint(&r.w, "seed", 3);
            v = NULL;
            if (call(g_admin, &r, &v, &e) == 0 && nmzp_get(v, "texts") && nmzp_get(v, "texts")->n)
                snprintf(text[k], sizeof text[k], "%s", nmzp_str(nmzp_get(v, "texts")->items[0]));
            nmzp_val_free(v);
        }
        CHECK(loss[0] > 0 && fabs(loss[0] - loss[1]) <= 1e-6 * loss[0] && !strcmp(text[0], text[1]),
              "grown, the same test loss (%.7g, %.7g) and text ('%s', '%s')", loss[0], loss[1], text[0], text[1]);
        begin(&r, "jobs.train"); /* as the job before it: 5 rows, 2 of them to validate */
        nmzp_mw_kstr(&r.w, "model", "it-rows");
        nmzp_mw_kstr(&r.w, "dataset", "it-rows");
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 1);
        nmzp_mw_kfloat(&r.w, "val", 0.4);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id, sizeof id, "a job on the grown model");
        v = job_end(id);
        CHECK(!strcmp(str_or(v, "state", ""), "succeeded"), "the grown model trains on: %s (%s)", str_or(v, "state", "?"),
              str_or(nmzp_get(v, "error"), "message", ""));
        nmzp_val_free(v);
    }
    { /* attention modes: a full block is kept with the model and trains, but cannot generate (nor sample) */
        const char *mode[2] = {"8:attn=full", "8:attn=prefix"};
        const char *line[2] = {"text 64 -> embed 8 -> block 8 attn=full -> out 26",
                               "text 64 -> embed 8 -> block 8 attn=prefix -> out 26"};
        for (k = 0; k < 2; k++) {
            begin(&r, "models.create");
            nmzp_mw_kstr(&r.w, "name", "it-attn");
            nmzp_mw_key(&r.w, "args");
            nmzp_mw_arr(&r.w);
            nmzp_mw_str(&r.w, "text");
            nmzp_mw_str(&r.w, "64");
            nmzp_mw_str(&r.w, "8:embed");
            nmzp_mw_str(&r.w, mode[k]);
            nmzp_mw_str(&r.w, "26:out");
            nmzp_mw_str(&r.w, "--vocab");
            nmzp_mw_str(&r.w, "it-rows");
            nmzp_mw_end_arr(&r.w);
            nmzp_mw_kbool(&r.w, "overwrite", 1);
            v = NULL;
            CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_str(v, "line") && !strcmp(nmzp_get_str(v, "line"), line[k]),
                  "%s: %s", mode[k], v && nmzp_get_str(v, "line") ? nmzp_get_str(v, "line") : nmzp_error_message(&e));
            nmzp_val_free(v);
            { /* read back from the store: the block's description has the mode */
                const nmzp_val *ls;
                const char *d = "";
                size_t i;
                v = get("models.describe", "name", "it-attn");
                ls = nmzp_get(v, "layers");
                for (i = 0; ls && i < ls->n; i++)
                    if (!strncmp(str_or(ls->items[i], "description", ""), "block", 5)) d = str_or(ls->items[i], "description", "");
                CHECK(strstr(d, k ? "block 8 attn=prefix (" : "block 8 attn=full (") != NULL, "stored: %s", d);
                nmzp_val_free(v);
            }
            begin(&r, "models.generate");
            nmzp_mw_kstr(&r.w, "name", "it-attn");
            nmzp_mw_kstr(&r.w, "prime", "hi");
            nmzp_mw_kint(&r.w, "length", 4);
            v = NULL;
            if (k == 0)
                CHECK(call(g_admin, &r, &v, &e) != 0 && !strcmp(e.name, "invalid_argument") && strstr(nmzp_error_message(&e), "attn=full"),
                      "generate with a full block: refused (%s)", nmzp_error_message(&e));
            else
                CHECK(call(g_admin, &r, &v, &e) == 0, "generate with a prefix block (no prefix: causal): %s", nmzp_error_message(&e));
            nmzp_val_free(v);
            begin(&r, "jobs.train");
            nmzp_mw_kstr(&r.w, "model", "it-attn");
            nmzp_mw_kstr(&r.w, "dataset", "it-rows");
            if (k == 0) nmzp_mw_kstr(&r.w, "sample", "hi");
            nmzp_mw_key(&r.w, "options");
            nmzp_mw_map(&r.w);
            nmzp_mw_kint(&r.w, "epochs", 1);
            nmzp_mw_kfloat(&r.w, "val", 0.4);
            nmzp_mw_end_map(&r.w);
            submit_req(&r, id, sizeof id, "a job on the attention model");
            v = job_end(id);
            if (k == 0)
                CHECK(!strcmp(str_or(v, "state", ""), "failed") &&
                          strstr(str_or(nmzp_get(v, "error"), "message", ""), "attn=full"),
                      "a full block's sample: the job fails (%s: %s)", str_or(v, "state", "?"),
                      str_or(nmzp_get(v, "error"), "message", ""));
            else
                CHECK(!strcmp(str_or(v, "state", ""), "succeeded"), "a prefix block trains: %s (%s)", str_or(v, "state", "?"),
                      str_or(nmzp_get(v, "error"), "message", ""));
            nmzp_val_free(v);
        }
    }
    { /* (2.3.0) [jobs] kept_samples: the newest 10 of 12 sample texts by default; every one with 0 (it was 10, fixed).
       * [limits] generate_attempts (it was 50, fixed): distinct items of a names model, with 1 try an item at most */
        int pass;
        for (pass = 0; pass < 2; pass++) {
            const nmzp_val *tx;
            if (pass) {
                proc_stop(&g_proc);
                g_extra2 = "limits.generate_attempts=1";
                CHECK(start_server("jobs.kept_samples", "0") == 0, "the server starts with kept_samples 0, generate_attempts 1");
                g_extra2 = NULL;
            } else {
                static const char *const layers[] = {"16", "16:embed", "16:heads=2", "12:out", NULL};
                /* (11 letters and the line's end; 24 short lines: a model of items, one a line) */
                char names[200];
                size_t nn = 0;
                int q;
                for (q = 0; q < 4; q++) nn += (size_t)snprintf(names + nn, sizeof names - nn, "anna\nbob\ncarla\ndan\nelin\nfrode\n");
                CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-items5", "text", names, nn, NULL), "ok"),
                      "upload it-items5");
                begin(&r, "models.create");
                nmzp_mw_kstr(&r.w, "name", "it-items5");
                text_layers(&r, layers);
                nmzp_mw_kstr(&r.w, "dataset", "it-items5");
                nmzp_mw_kbool(&r.w, "overwrite", 1);
                CHECK(call(g_admin, &r, &v, &e) == 0, "a names model: %s", nmzp_error_message(&e));
                nmzp_val_free(v);
                v = NULL;
            }
            {
                long long att = -1;
                begin(&r, "models.generate");
                nmzp_mw_kstr(&r.w, "name", "it-items5");
                nmzp_mw_kint(&r.w, "count", 5);
                nmzp_mw_kint(&r.w, "length", 8);
                CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_int(v, "attempts", &att) && att >= 1 &&
                          (pass ? att <= 5 : att <= 250) && nmzp_get(v, "items") && nmzp_get(v, "items")->n <= (size_t)att,
                      "5 names with generate_attempts %s: %lld attempts (%s)", pass ? "1" : "50", att, nmzp_error_message(&e));
                nmzp_val_free(v);
                v = NULL;
            }
            begin(&r, "jobs.train");
            nmzp_mw_kstr(&r.w, "model", "it-rows");
            nmzp_mw_kstr(&r.w, "dataset", "it-rows");
            nmzp_mw_kstr(&r.w, "sample", "hi");
            nmzp_mw_kint(&r.w, "sample_length", 4);
            nmzp_mw_key(&r.w, "options");
            nmzp_mw_map(&r.w);
            nmzp_mw_kint(&r.w, "epochs", 12);
            nmzp_mw_kint(&r.w, "target_loss", 0); /* (12 whole epochs: it does not stop early) */
            nmzp_mw_kfloat(&r.w, "val", 0.4);    /* (5 rows: 3 to train on, 2 to validate) */
            nmzp_mw_end_map(&r.w);
            submit_req(&r, id, sizeof id, "12 epochs with a sample each");
            v = job_end(id);
            tx = nmzp_get(nmzp_get(v, "sample"), "texts");
            CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && tx && tx->n == (pass ? 12u : 10u),
                  "12 epochs with kept_samples %s: %zu texts kept (%s)", pass ? "0" : "10 (the default)", tx ? tx->n : 0,
                  str_or(v, "state", "?"));
            nmzp_val_free(v);
            v = NULL;
        }
        proc_stop(&g_proc);
        CHECK(start_server(NULL, NULL) == 0, "the server starts again with its defaults");
    }
    { /* an image model: images kept by hash (checked), its CSV naming them, training and generate with an image */
        static const unsigned char red[] = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x02, 0x00, 0x00, 0x00, 0x26, 0x93, 0x09, 0x29, 0x00, 0x00, 0x00, 0x12, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x78, 0x26, 0x27, 0x07, 0x44, 0x0c, 0x10, 0x40, 0x1c, 0x07, 0x00, 0x0d, 0x53, 0x09, 0x11, 0x1e, 0x53, 0x7f, 0x5d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
        static const unsigned char blue[] = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x02, 0x00, 0x00, 0x00, 0x26, 0x93, 0x09, 0x29, 0x00, 0x00, 0x00, 0x13, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x03, 0x39, 0xb9, 0x67, 0x40, 0xc4, 0x40, 0x1c, 0x07, 0x00, 0xca, 0x64, 0x09, 0x11, 0x10, 0xc9, 0x71, 0x95, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
        /* the blue one at 8x8: refused, or with "resize" fitted to the model's 4x4 */
        static const unsigned char blue8[] = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x08, 0x02, 0x00, 0x00, 0x00, 0x4b, 0x6d, 0x29, 0xdc, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x40, 0x02, 0x72, 0x72, 0xcf, 0xe0, 0x88, 0x61, 0x68, 0x49, 0x00, 0x00, 0x38, 0x0b, 0x24, 0x41, 0xc1, 0x3c, 0xf3, 0x8d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
        const unsigned char *img[2] = {red, blue};
        size_t isz[2] = {sizeof red, sizeof blue}, i;
        char hex[2][65], csv[2400];
        unsigned char both[sizeof red + sizeof blue];
        nmzp_client c;
        for (i = 0; i < 2; i++) nmzp_sha256_hex(img[i], isz[i], hex[i]);
        memcpy(both, red, sizeof red);
        memcpy(both + sizeof red, blue, sizeof blue);
        for (k = 0; k < 3; k++) { /* missing, a wrong file (refused), the two */
            begin(&r, k == 0 ? "images.missing" : "images.upload");
            nmzp_mw_key(&r.w, "hashes");
            nmzp_mw_arr(&r.w);
            for (i = 0; i < 2; i++) nmzp_mw_str(&r.w, hex[k == 1 ? 1 - i : i]);
            nmzp_mw_end_arr(&r.w);
            if (k) {
                nmzp_mw_key(&r.w, "sizes");
                nmzp_mw_arr(&r.w);
                for (i = 0; i < 2; i++) nmzp_mw_int(&r.w, (long long)isz[i]);
                nmzp_mw_end_arr(&r.w);
                nmzp_mw_kint(&r.w, "size", (long long)sizeof both);
            }
            nmzp_mw_end_map(&r.w);
            v = NULL;
            nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
            if (k == 0) {
                const nmzp_val *m;
                CHECK(nmzp_call(&c, &r.b, &v, &e) == 0 && (m = nmzp_get(v, "missing")) && m->n == 2,
                      "images.missing: both (%s)", nmzp_error_message(&e));
            } else if (k == 1) {
                CHECK(nmzp_call_upload_mem(&c, &r.b, both, sizeof both, &v, &e) != 0 && !strcmp(e.name, "integrity_error"),
                      "images.upload of files not of their hashes: integrity_error (%s)", e.name);
            } else {
                long long stored = 0;
                CHECK(nmzp_call_upload_mem(&c, &r.b, both, sizeof both, &v, &e) == 0 && nmzp_get_int(v, "stored", &stored) &&
                          stored == 2,
                      "images.upload: %s", nmzp_error_message(&e));
            }
            nmzp_client_free(&c);
            nmzp_buf_free(&r.b);
            nmzp_val_free(v);
        }
        { /* (2.3.0) any number of images and any size a call: they were at most 10 000 and 256 MiB. 10 001 hashes
           * (missing: all but the two), an upload of the red one 10 001 times, then one image of 257 MiB */
            const size_t many = 10001, big = (size_t)257 << 20;
            unsigned char *bytes = malloc(many * sizeof red > big ? many * sizeof red : big);
            char fake[65], bighex[65], path[1200];
            long long stored = 0;
            const nmzp_val *m = NULL;
            for (k = 0; k < 3 && bytes; k++) {
                size_t n = k == 2 ? 1 : many;
                begin(&r, k == 0 ? "images.missing" : "images.upload");
                nmzp_mw_key(&r.w, "hashes");
                nmzp_mw_arr(&r.w);
                if (k == 2) {
                    memcpy(bytes, red, 8); /* a PNG's signature, then anything: the server checks its hash */
                    for (i = 8; i < big; i++) bytes[i] = (unsigned char)(i * 2654435761u >> 24);
                    nmzp_sha256_hex(bytes, big, bighex);
                    nmzp_mw_str(&r.w, bighex);
                } else {
                    for (i = 0; i < n; i++) {
                        if (k == 0 && i >= 2) snprintf(fake, sizeof fake, "%064zx", i);
                        nmzp_mw_str(&r.w, k == 0 && i >= 2 ? fake : hex[k == 0 ? i : 0]);
                    }
                }
                nmzp_mw_end_arr(&r.w);
                if (k) {
                    nmzp_mw_key(&r.w, "sizes");
                    nmzp_mw_arr(&r.w);
                    for (i = 0; i < n; i++) nmzp_mw_int(&r.w, k == 2 ? (long long)big : (long long)sizeof red);
                    nmzp_mw_end_arr(&r.w);
                    nmzp_mw_kint(&r.w, "size", k == 2 ? (long long)big : (long long)(n * sizeof red));
                    if (k == 1)
                        for (i = 0; i < n; i++) memcpy(bytes + i * sizeof red, red, sizeof red);
                }
                nmzp_mw_end_map(&r.w);
                v = NULL;
                nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
                if (k == 0)
                    CHECK(nmzp_call(&c, &r.b, &v, &e) == 0 && (m = nmzp_get(v, "missing")) && m->n == many - 2,
                          "images.missing of 10 001 hashes: %zu missing (%s)", m ? m->n : 0, nmzp_error_message(&e));
                else
                    CHECK(nmzp_call_upload_mem(&c, &r.b, bytes, k == 2 ? big : n * sizeof red, &v, &e) == 0 &&
                              nmzp_get_int(v, "stored", &stored) && stored == (long long)n,
                          "images.upload of %s: stored %lld (%s)", k == 2 ? "one image of 257 MiB" : "10 001 images",
                          stored, nmzp_error_message(&e));
                nmzp_client_free(&c);
                nmzp_buf_free(&r.b);
                nmzp_val_free(v);
                nmzp_error_clear(&e);
            }
            free(bytes);
            snprintf(fake, sizeof fake, "%.64s", bighex);
            snprintf(path, sizeof path, "datasets/.images/%s.png", fake);
            {
                char full[1300];
                path_in(full, sizeof full, path);
                CHECK(plat_file_size(full) == (long long)big, "the image of 257 MiB is stored whole");
                plat_remove(full); /* (the test's folder keeps no 257 MiB) */
            }
        }
        snprintf(csv, sizeof csv, "image,text\n");
        for (i = 0; i < 20; i++)
            snprintf(csv + strlen(csv), sizeof csv - strlen(csv), "sha256:%s,%s\n", hex[i % 2], i % 2 ? "blue" : "red");
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-caps", "csv", csv, strlen(csv), NULL), "ok"), "upload it-caps");
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-join");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        {
            const char *a[] = {"join(", "image", "3x4x4", "16:patch:k=2", "+", "text", "8", "16:embed", ")",
                               "16:attn=prefix", "96:out", "--seed", "5", "--lr", "0.01"};
            for (i = 0; i < sizeof a / sizeof a[0]; i++) nmzp_mw_str(&r.w, a[i]);
        }
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "line", ""), "join( image 3x4x4 + text 8 ) 16 -> block 16 "
                                                                              "attn=prefix -> out 96"),
              "a join model: %s", v ? str_or(v, "line", "") : nmzp_error_message(&e));
        nmzp_val_free(v);
        v = get("models.describe", "name", "it-join");
        {
            const nmzp_val *im = nmzp_get(v, "image");
            long long d[3] = {0, 0, 0};
            for (i = 0; im && i < im->n && i < 3; i++) nmzp_int(im->items[i], &d[i]);
            CHECK(im && im->n == 3 && d[0] == 3 && d[1] == 4 && d[2] == 4, "describe: image [3, 4, 4]");
        }
        nmzp_val_free(v);
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "it-join");
        nmzp_mw_kstr(&r.w, "dataset", "it-caps");
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 60);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id, sizeof id, "a job on the join model");
        v = job_end(id);
        CHECK(!strcmp(str_or(v, "state", ""), "succeeded"), "the join model trains: %s (%s)", str_or(v, "state", "?"),
              str_or(nmzp_get(v, "error"), "message", ""));
        nmzp_val_free(v);
        for (k = 0; k < 4; k++) { /* with its image (or one of 8x8 resized): the text about it; without, or 8x8: refused */
            begin(&r, "models.generate");
            nmzp_mw_kstr(&r.w, "name", "it-join");
            nmzp_mw_kint(&r.w, "seed", 1);
            nmzp_mw_kfloat(&r.w, "temperature", 0.1);
            if (k != 1) nmzp_mw_kbin(&r.w, "image", k ? blue8 : blue, k ? sizeof blue8 : sizeof blue);
            if (k == 3) nmzp_mw_kbool(&r.w, "resize", 1);
            v = NULL;
            if (k == 2) {
                CHECK(call(g_admin, &r, &v, &e) != 0 && strstr(nmzp_error_message(&e), "8x8") && strstr(nmzp_error_message(&e), "--resize"),
                      "generate with an image of another size: %s", nmzp_error_message(&e));
            } else if (k != 1) {
                const nmzp_val *t;
                const char *s1;
                CHECK(call(g_admin, &r, &v, &e) == 0 && (t = nmzp_get(v, "texts")) && t->n == 1 &&
                          (s1 = nmzp_str(t->items[0])) && !strcmp(s1, "blue"),
                      "generate with the image%s: the text about it (%s)", k ? " resized" : "", nmzp_error_message(&e));
            } else {
                CHECK(call(g_admin, &r, &v, &e) != 0 && strstr(nmzp_error_message(&e), "image"), "generate without the image: %s",
                      nmzp_error_message(&e));
            }
            nmzp_val_free(v);
        }
        /* an image-output model on the same CSV (its text ignored): noisy inputs, PSNR, a PNG back */
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-den");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        {
            const char *a[] = {"3x4x4", "res(", "4:conv:k=3", "3:conv:k=3", ")", "3:out", "--seed", "1"};
            for (i = 0; i < sizeof a / sizeof a[0]; i++) nmzp_mw_str(&r.w, a[i]);
        }
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) == 0, "an image-output model: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        v = get("models.describe", "name", "it-den");
        {
            const nmzp_val *im = nmzp_get(v, "image_output");
            long long d[3] = {0, 0, 0};
            for (i = 0; im && i < im->n && i < 3; i++) nmzp_int(im->items[i], &d[i]);
            CHECK(im && im->n == 3 && d[0] == 3 && d[1] == 4 && d[2] == 4, "describe: image_output [3, 4, 4]");
        }
        nmzp_val_free(v);
        for (k = 0; k < 2; k++) { /* without noise: refused at submission; with it: trains, its PSNR in the result */
            begin(&r, "jobs.train");
            nmzp_mw_kstr(&r.w, "model", "it-den");
            nmzp_mw_kstr(&r.w, "dataset", "it-caps");
            if (k) {
                nmzp_mw_kfloat(&r.w, "noise", 25);
                nmzp_mw_kint(&r.w, "noise_seed", 2);
            }
            nmzp_mw_key(&r.w, "options");
            nmzp_mw_map(&r.w);
            nmzp_mw_kint(&r.w, "epochs", 3);
            nmzp_mw_kfloat(&r.w, "val", 0.2);
            nmzp_mw_end_map(&r.w);
            if (!k) {
                CHECK(call(g_admin, &r, &v, &e) != 0 && e.code == NMZP_E_INVALID_ARGUMENT &&
                          strstr(nmzp_error_message(&e), "trains on noisy copies of its images: give --noise N"),
                      "train without noise: refused at submission (%s)", nmzp_error_message(&e));
                nmzp_val_free(v);
                continue;
            }
            submit_req(&r, id, sizeof id, "a job on the image-output model");
            v = job_end(id);
            {
                double ps = 0, vps = 0;
                const nmzp_val *res = nmzp_get(v, "result");
                CHECK(!strcmp(str_or(v, "state", ""), "succeeded") && nmzp_get_num(res, "psnr", &ps) &&
                          nmzp_get_num(res, "val_psnr", &vps) && ps > 5 && vps > 5,
                      "the image-output model trains, PSNR %.2f / val %.2f dB (%s)", ps, vps,
                      str_or(nmzp_get(v, "error"), "message", ""));
            }
            nmzp_val_free(v);
        }
        begin(&r, "models.test");
        nmzp_mw_kstr(&r.w, "name", "it-den");
        nmzp_mw_kstr(&r.w, "dataset", "it-caps");
        nmzp_mw_kfloat(&r.w, "noise", 25);
        v = NULL;
        {
            double ps = 0, ips = 0;
            CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_num(v, "psnr", &ps) && nmzp_get_num(v, "input_psnr", &ips) &&
                      ips > 15 && ips < 30 && nmzp_is_nil(nmzp_get(v, "accuracy")),
                  "models.test with noise: PSNR %.2f dB, the noisy input's %.2f dB (%s)", ps, ips, nmzp_error_message(&e));
        }
        nmzp_val_free(v);
        begin(&r, "models.generate");
        nmzp_mw_kstr(&r.w, "name", "it-den");
        nmzp_mw_kbin(&r.w, "image", red, sizeof red);
        v = NULL;
        {
            const nmzp_val *png;
            CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "kind", ""), "image") && (png = nmzp_get(v, "image")) &&
                      png->type == NMZP_BIN && png->len > 8 && !memcmp(png->s, "\x89PNG", 4),
                  "generate on the image-output model: a PNG (%s)", nmzp_error_message(&e));
        }
        nmzp_val_free(v);
        begin(&r, "models.test"); /* (2.3.0's round 5d) noise past the old 255: any finite sigma above 0 */
        nmzp_mw_kstr(&r.w, "name", "it-den");
        nmzp_mw_kstr(&r.w, "dataset", "it-caps");
        nmzp_mw_kfloat(&r.w, "noise", 1000);
        v = NULL;
        {
            double ps = 0, ips = 0;
            CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_num(v, "psnr", &ps) && nmzp_get_num(v, "input_psnr", &ips) &&
                      ips < 15,
                  "models.test with noise 1000: the noisy input's PSNR %.2f dB (%s)", ips, nmzp_error_message(&e));
        }
        nmzp_val_free(v);
        begin(&r, "models.test"); /* noise 0 is still refused */
        nmzp_mw_kstr(&r.w, "name", "it-den");
        nmzp_mw_kstr(&r.w, "dataset", "it-caps");
        nmzp_mw_kfloat(&r.w, "noise", 0);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) != 0 && e.code == NMZP_E_BAD_REQUEST && strstr(nmzp_error_message(&e), "a finite number above 0"),
              "noise 0: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        begin(&r, "models.test"); /* noise for a model without an image output */
        nmzp_mw_kstr(&r.w, "name", "it-join");
        nmzp_mw_kstr(&r.w, "dataset", "it-caps");
        nmzp_mw_kfloat(&r.w, "noise", 25);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) != 0 && strstr(nmzp_error_message(&e), "image-output"), "noise on a join model: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        /* a diffusion model on the same CSV: text to image, its draws from noise_seed, generate's PNGs */
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "it-dif");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        {
            const char *a[] = {"join(", "text", "8", "8:embed", "+", "image", "3x4x4", "8:patch:k=2", ")", "8:attn=full",
                               "3:unpatch:k=2", "3:out", "--diffusion", "--seed", "1"};
            for (i = 0; i < sizeof a / sizeof a[0]; i++) nmzp_mw_str(&r.w, a[i]);
        }
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "line", ""), "join( text 8 + image 3x4x4 + timestep ) 8 -> "
                                                                              "block 8 attn=full -> unpatch 3x4x4"),
              "a diffusion model: %s", v ? str_or(v, "line", "") : nmzp_error_message(&e));
        nmzp_val_free(v);
        v = get("models.describe", "name", "it-dif");
        {
            const nmzp_val *df = nmzp_get(v, "diffusion");
            long long T = 0;
            CHECK(df && nmzp_get_int(df, "timesteps", &T) && T == 1000 && !strcmp(str_or(df, "predicts", ""), "noise") &&
                      nmzp_get(v, "image_output") && nmzp_get(v, "image"),
                  "describe: diffusion, image and image_output");
        }
        nmzp_val_free(v);
        begin(&r, "jobs.train"); /* no noise needed: it draws its own */
        nmzp_mw_kstr(&r.w, "model", "it-dif");
        nmzp_mw_kstr(&r.w, "dataset", "it-caps");
        nmzp_mw_kint(&r.w, "noise_seed", 2);
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 3);
        nmzp_mw_kfloat(&r.w, "val", 0.2);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id, sizeof id, "a job on the diffusion model");
        v = job_end(id);
        {
            double l = 0;
            CHECK(!strcmp(str_or(v, "state", ""), "succeeded") && nmzp_get_num(nmzp_get(v, "result"), "loss", &l) && l > 0,
                  "the diffusion model trains, loss %g (%s)", l, str_or(nmzp_get(v, "error"), "message", ""));
        }
        nmzp_val_free(v);
        {
            double l[2] = {0, 0};
            for (k = 0; k < 3; k++) { /* the same noise_seed: the same mse; noise: refused */
                begin(&r, "models.test");
                nmzp_mw_kstr(&r.w, "name", "it-dif");
                nmzp_mw_kstr(&r.w, "dataset", "it-caps");
                nmzp_mw_kint(&r.w, "noise_seed", 3);
                if (k == 2) nmzp_mw_kfloat(&r.w, "noise", 25);
                v = NULL;
                if (k < 2)
                    CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_num(v, "loss", &l[k]) && l[k] > 0 &&
                              nmzp_is_nil(nmzp_get(v, "accuracy")),
                          "models.test on the diffusion model: mse %g (%s)", l[k], nmzp_error_message(&e));
                else
                    CHECK(call(g_admin, &r, &v, &e) != 0 && strstr(nmzp_error_message(&e), "draws its own"), "noise on a diffusion model: %s",
                          nmzp_error_message(&e));
                nmzp_val_free(v);
            }
            CHECK(l[0] == l[1], "models.test's draws are fixed: %g, %g", l[0], l[1]);
        }
        {
            const nmzp_val *im;
            unsigned char first[4096];
            size_t n1 = 0;
            for (k = 0; k < 2; k++) { /* 2 images, then 1 of the same seed: the first again */
                begin(&r, "models.generate");
                nmzp_mw_kstr(&r.w, "name", "it-dif");
                nmzp_mw_kstr(&r.w, "prime", "blue");
                nmzp_mw_kint(&r.w, "steps", 5);
                nmzp_mw_kint(&r.w, "seed", 7);
                nmzp_mw_kint(&r.w, "count", k ? 1 : 2);
                v = NULL;
                CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "kind", ""), "images") && (im = nmzp_get(v, "images")) &&
                          im->type == NMZP_ARRAY && im->n == (size_t)(k ? 1 : 2) && im->items[0]->type == NMZP_BIN &&
                          !memcmp(im->items[0]->s, "\x89PNG", 4) && im->items[0]->len < sizeof first,
                      "generate on the diffusion model: %d PNG(s) (%s)", k ? 1 : 2, nmzp_error_message(&e));
                if (!k && v && (im = nmzp_get(v, "images")) && im->n && im->items[0]->len < sizeof first) {
                    n1 = im->items[0]->len;
                    memcpy(first, im->items[0]->s, n1);
                } else if (k && v && (im = nmzp_get(v, "images")) && im->n) {
                    CHECK(im->items[0]->len == n1 && !memcmp(im->items[0]->s, first, n1), "the seed's first image again");
                }
                nmzp_val_free(v);
            }
        }
        begin(&r, "models.generate"); /* (2.3.0's round 5d) guidance past the old 100: any finite value of 0 or more */
        nmzp_mw_kstr(&r.w, "name", "it-dif");
        nmzp_mw_kstr(&r.w, "prime", "red");
        nmzp_mw_kint(&r.w, "steps", 5);
        nmzp_mw_kfloat(&r.w, "guidance", 250);
        v = NULL;
        {
            const nmzp_val *im;
            CHECK(call(g_admin, &r, &v, &e) == 0 && (im = nmzp_get(v, "images")) && im->n >= 1,
                  "generate on the diffusion model with guidance 250 (%s)", nmzp_error_message(&e));
        }
        nmzp_val_free(v);
        begin(&r, "models.generate"); /* below 0 is still refused */
        nmzp_mw_kstr(&r.w, "name", "it-dif");
        nmzp_mw_kfloat(&r.w, "guidance", -1);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) != 0 && e.code == NMZP_E_BAD_REQUEST && strstr(nmzp_error_message(&e), "guidance is a finite number"),
              "guidance -1: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        begin(&r, "models.generate"); /* steps beyond the model's timesteps */
        nmzp_mw_kstr(&r.w, "name", "it-dif");
        nmzp_mw_kint(&r.w, "steps", 5000);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) != 0 && strstr(nmzp_error_message(&e), "steps"), "generate with 5000 steps: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        begin(&r, "models.generate"); /* more images than max_generate_count (64): refused at once, saying the limit */
        nmzp_mw_kstr(&r.w, "name", "it-dif");
        nmzp_mw_kint(&r.w, "count", 65);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) != 0 && e.code == NMZP_E_INVALID_ARGUMENT &&
                  strstr(nmzp_error_message(&e), "max_generate_count 64") && strstr(nmzp_error_message(&e), "smaller --count"),
              "generate of 65 images: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
    }
    nmzp_error_clear(&e);
}

/* ------------------------- training stages of one model, one after the other on the GPU */

/* a training job of MODEL on DATASET on the GPU (Adam, batch 64): its id into id ("" when refused); win: on
 * windows of 4 rows of f0..f7, each scaled by its own mean and deviation */
static void stage_job(const char *model, const char *dataset, long long epochs, int win, char *id, size_t n) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", dataset);
    nmzp_mw_kstr(&r.w, "device", "cuda");
    if (win) {
        nmzp_mw_kstr(&r.w, "inputs", "f0..f7");
        nmzp_mw_kstr(&r.w, "targets", "y");
        nmzp_mw_key(&r.w, "window");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "size", 4);
        nmzp_mw_kstr(&r.w, "scale", "zscore");
        nmzp_mw_end_map(&r.w);
    }
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", epochs);
    nmzp_mw_kint(&r.w, "batch", 64);
    nmzp_mw_kint(&r.w, "target_loss", 0);
    nmzp_mw_kint(&r.w, "patience", 0);
    nmzp_mw_kstr(&r.w, "optimizer", "adam");
    nmzp_mw_end_map(&r.w);
    id[0] = '\0';
    if (call(g_admin, &r, &v, NULL) == 0 && nmzp_get_str(v, "id")) snprintf(id, n, "%.23s", nmzp_get_str(v, "id"));
    nmzp_val_free(v);
}

/* the job's end, waited for up to 120 s: 1 = it succeeded */
static int stage_done(const char *id) {
    char st[24] = "";
    int k;
    for (k = 0; k < 2400 && id[0]; k++) {
        job_state(id, st, sizeof st);
        if (!not_ended(st)) break;
        nmzp_sleep_ms(50);
    }
    return !strcmp(st, "succeeded");
}

/* the largest difference between two nets' parameters (-1: missing, or not the same shapes) */
static double param_diff(nmz_net *a, nmz_net *b) {
    double d = 0;
    int i, j;
    size_t k;
    if (!a || !b || nmz_net_layer_count(a) != nmz_net_layer_count(b)) return -1;
    for (i = 0; i < nmz_net_layer_count(a); i++) {
        if (nmz_layer_param_count(nmz_net_layer(a, i)) != nmz_layer_param_count(nmz_net_layer(b, i))) return -1;
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(a, i)); j++) {
            const nmz_tensor *ta = nmz_layer_param_value(nmz_net_layer(a, i), j);
            const nmz_tensor *tb = nmz_layer_param_value(nmz_net_layer(b, i), j);
            if (ta->size != tb->size) return -1;
            for (k = 0; k < (size_t)ta->size; k++) {
                double x = fabs((double)ta->data[k] - (double)tb->data[k]);
                if (x > d) d = x;
            }
        }
    }
    return d;
}

/* three stages of MODEL (models.reinit 7 first): queued at once (together) or each after the one before
 * ended (win: on windows); their ids into ids */
static int stages_of(const char *model, int together, int win, char ids[3][24]) {
    static const char *const data[3] = {"it-flat-data", "it-stage-b", "it-flat-data"};
    static const long long epochs[3] = {200, 3, 3}; /* the first long enough to read the second's data meanwhile */
    int k, ok = 1;
    CHECK(!strcmp(reinit(model, 7), "ok"), "models.reinit %s", model);
    for (k = 0; k < 3; k++) {
        stage_job(model, data[k], epochs[k], win, ids[k], sizeof ids[k]);
        if (!together) ok &= stage_done(ids[k]);
    }
    for (k = 0; together && k < 3; k++) ok &= stage_done(ids[k]);
    return ok;
}

/* the stages together (tg) give the weights of the same stages apart (ap; ap2 again: the GPU's own run-to-run
 * difference) */
static void stages_same(const char *tg, const char *ap, const char *ap2, const char *what) {
    nmz_net *n_tg = download_net(tg), *n_ap = download_net(ap), *n_ap2 = download_net(ap2);
    double d = param_diff(n_tg, n_ap), d_gpu = param_diff(n_ap, n_ap2);
    CHECK(d >= 0 && d_gpu >= 0 && d <= d_gpu, "%s: the stages together give the weights of the stages apart: %.3g apart, "
                                               "the GPU's own run-to-run difference %.3g",
          what, d, d_gpu);
    printf("gpu stages (%s): weights after the stages together vs apart differ by at most %.3g (run to run: %.3g)\n",
           what, d, d_gpu);
    nmz_net_free(n_tg);
    nmz_net_free(n_ap);
    nmz_net_free(n_ap2);
}

/* Training stages queued on one model (train --stages) run one after the other. The job after a stage starts
 * from the net that stage left in memory, still on the GPU, not from the file it saved, and its datasets are
 * made while the stage trains (windows with their scales): no idle GPU between the stages. The result is that
 * of the same stages each submitted after the one before ended, so each read from its file (the GPU's own
 * run-to-run difference, if any, measured on a second such chain); with rows and with windows. */
static void t_gpu_stages(void) {
    static char csv[1 << 20];
    char tg[3][24], ap[3][24], ap2[3][24], a[200], b[200];
    size_t w = 0;
    unsigned x = 777u;
    int i, k, ok;
    for (k = 0; k < 128; k++) w += (size_t)snprintf(csv + w, sizeof csv - w, "f%d,", k);
    w += (size_t)snprintf(csv + w, sizeof csv - w, "y\n");
    for (i = 0; i < 1024; i++) { /* it-flat-data's columns, another target */
        double s = 0;
        for (k = 0; k < 128; k++) {
            double v;
            x = x * 1664525u + 1013904223u;
            v = (double)(x >> 8) / 16777216.0 - 0.5;
            if (k >= 120) s += v;
            w += (size_t)snprintf(csv + w, sizeof csv - w, "%.4f,", v);
        }
        w += (size_t)snprintf(csv + w, sizeof csv - w, "%.4f\n", s / 4);
    }
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-stage-b", "csv", csv, w, NULL), "ok"), "upload it-stage-b");
    mc_create("it-stages", "128", "256", "64", "1:linear");
    mc_create("it-stages-apart", "128", "256", "64", "1:linear");
    mc_create("it-stages-apart2", "128", "256", "64", "1:linear");
    ok = stages_of("it-stages", 1, 0, tg);
    CHECK(ok, "three stages queued at once: %s %s %s succeeded", tg[0], tg[1], tg[2]);
    snprintf(a, sizeof a, "id=%s message=timing", tg[0]);
    CHECK(log_has(a, "model=file"), "the first stage read the model from its file");
    for (k = 1; k < 3; k++) {
        snprintf(a, sizeof a, "the model as job %s left it, still in memory (on the GPU)", tg[k - 1]);
        snprintf(b, sizeof b, "id=%s ", tg[k]);
        CHECK(log_has(a, b), "stage %d started from the net stage %d left on the GPU (%s)", k + 1, k, tg[k]);
        snprintf(a, sizeof a, "id=%s message=timing", tg[k]);
        CHECK(log_has(a, "model=memory"), "its timing line says model=memory");
    }
    for (k = 1; k < 3; k++) {
        snprintf(a, sizeof a, "id=%s message=timing", tg[k]);
        CHECK(log_has(a, "data=prepared"), "stage %d's dataset (the second's new to the server) was made during stage %d",
              k + 1, k);
    }
    ok = stages_of("it-stages-apart", 0, 0, ap);
    CHECK(ok, "the same three stages, each after the one before ended: succeeded");
    for (k = 0; k < 3; k++) {
        snprintf(a, sizeof a, "id=%s message=timing", ap[k]);
        CHECK(log_has(a, "model=file"), "stage %d alone read the model from its file", k + 1);
    }
    CHECK(stages_of("it-stages-apart2", 0, 0, ap2), "and once more (the GPU's own run-to-run difference)");
    stages_same("it-stages", "it-stages-apart", "it-stages-apart2", "rows");
    /* on windows: the next stage's lazy windows made ahead, with their scales */
    mc_create("it-stw", "32", "64", "16", "1:linear");
    mc_create("it-stw-apart", "32", "64", "16", "1:linear");
    mc_create("it-stw-apart2", "32", "64", "16", "1:linear");
    CHECK(stages_of("it-stw", 1, 1, tg), "three stages on windows queued at once: %s %s %s succeeded", tg[0], tg[1], tg[2]);
    for (k = 1; k < 3; k++) {
        snprintf(a, sizeof a, "id=%s message=timing", tg[k]);
        CHECK(log_has(a, "model=memory") && log_has(a, "data=prepared"),
              "stage %d on windows: the net in memory, its windows made during stage %d", k + 1, k);
    }
    CHECK(stages_of("it-stw-apart", 0, 1, ap) && stages_of("it-stw-apart2", 0, 1, ap2),
          "the same stages on windows, each after the one before ended, twice");
    stages_same("it-stw", "it-stw-apart", "it-stw-apart2", "windows");
}

/* it-xor, the dataset and the model trained on it, that most tests use */
static void setup_xor(void) {
    char id[24], st[24];
    int k;
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-xor", "csv", k_xor, strlen(k_xor), NULL), "ok"), "upload xor");
    make_xor("it-xor", NULL);
    submit("it-xor", "it-xor", 0, 0, NULL, id, sizeof id);
    for (k = 0; k < 300 && strcmp(job_state(id, st, sizeof st), "succeeded"); k++) nmzp_sleep_ms(100);
    CHECK(!strcmp(st, "succeeded"), "train it-xor: %s", st);
}

/* ------------------------------------------------- 2.3.0's round 5e: data and storage */
#if !defined(_WIN32)
#include <unistd.h> /* link */
#endif

/* rows of xor (a,b,y), from `from` on: the same rows give the same bytes */
static size_t xor_rows(char *out, size_t cap, int rows, int from) {
    size_t n = 0;
    int k;
    n += (size_t)snprintf(out + n, cap - n, "a,b,y\n");
    for (k = from; k < from + rows && n < cap; k++)
        n += (size_t)snprintf(out + n, cap - n, "%d,%d,%d\n", k & 1, (k >> 1) & 1, (k ^ (k >> 1)) & 1);
    return n;
}

/* the lines of the server's log with both needles */
static int log_count(const char *a, const char *b) {
    size_t n = 0;
    char *t = plat_read_file(g_log, (size_t)1 << 30, &n), *p, *line;
    int c = 0;
    for (line = t; line && *line; line = p ? p + 1 : NULL) {
        p = strchr(line, '\n');
        if (p) *p = '\0';
        c += strstr(line, a) && (!b || strstr(line, b));
        if (!p) break;
    }
    free(t);
    return c;
}

/* a short training job, to its end: its state */
static const char *train_on(const char *model, const char *dataset, const char *validation, const char *as, int epochs,
                            char *id, size_t idn) {
    static char st[24];
    req r;
    char e[16];
    nmzp_val *v;
    snprintf(e, sizeof e, "%d", epochs);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", dataset);
    if (validation) nmzp_mw_kstr(&r.w, "validation", validation);
    if (as) nmzp_mw_kstr(&r.w, "as", as);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, e);
    nmzp_mw_str(&r.w, "--optimizer");
    nmzp_mw_str(&r.w, "adam");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, id, idn, "a training job");
    v = id[0] ? job_end(id) : NULL;
    snprintf(st, sizeof st, "%s", v ? str_or(v, "state", "?") : "none");
    nmzp_val_free(v);
    return st;
}

/* an array of maps (key) has one named name */
static const nmzp_val *named_in(const nmzp_val *v, const char *key, const char *name) {
    const nmzp_val *a = nmzp_get(v, key);
    size_t i;
    for (i = 0; a && a->type == NMZP_ARRAY && i < a->n; i++)
        if (!strcmp(str_or(a->items[i], "name", ""), name)) return a->items[i];
    return NULL;
}

/* an array of strs has s */
static int has_str(const nmzp_val *a, const char *s) {
    size_t i;
    for (i = 0; a && a->type == NMZP_ARRAY && i < a->n; i++)
        if (nmzp_str(a->items[i]) && !strcmp(nmzp_str(a->items[i]), s)) return 1;
    return 0;
}

static int ds_delete(const char *const *names, const char *const *models, int dry, nmzp_val **v, nmzp_error *e) {
    req r;
    int k;
    begin(&r, "datasets.delete");
    if (names) {
        nmzp_mw_key(&r.w, "names");
        nmzp_mw_arr(&r.w);
        for (k = 0; names[k]; k++) nmzp_mw_str(&r.w, names[k]);
        nmzp_mw_end_arr(&r.w);
    }
    if (models) {
        nmzp_mw_key(&r.w, "models");
        nmzp_mw_arr(&r.w);
        for (k = 0; models[k]; k++) nmzp_mw_str(&r.w, models[k]);
        nmzp_mw_end_arr(&r.w);
    }
    if (dry) nmzp_mw_kbool(&r.w, "dry_run", 1);
    *v = NULL;
    return call(g_admin, &r, v, e);
}

/* the bytes of the files in one of the test server's folders (models, datasets), not its subfolders */
static void bytes_one(const char *name, void *ud) {
    long long *b = (long long *)ud;
    char p[1300];
    plat_join(p, sizeof p, (const char *)(b + 1), name);
    if (plat_file_size(p) > 0 && !plat_is_dir(p)) b[0] += plat_file_size(p);
}

static long long folder_bytes(const char *what) {
    union {
        long long b[1 + 1200 / sizeof(long long)];
    } u;
    memset(&u, 0, sizeof u);
    path_in((char *)(u.b + 1), 1100, what);
    plat_list_dir((const char *)(u.b + 1), "", bytes_one, u.b);
    return u.b[0];
}

/* (round 5e: split-on-demand) a plan cuts each stage's part just before it runs and deletes it after: never two
 * parts of a dataset on the disk; a stop in the middle of a stage cuts its part again on the resume; an upload over
 * a dataset whose parts are still to be cut is refused; a plan made the old way (its parts datasets) runs as before */
static void t_split_demand(void) {
    static char csv[400 * 24 + 32];
    char id[8][24], est[24], name[64];
    size_t n = xor_rows(csv, sizeof csv, 400, 0);
    int k, most = 0, w, ran = 0;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    const nmzp_val *items;
    req r;
    static const char *const args[] = {"--epochs", "400", "--batch", "1", "--no-shuffle", "--target-loss", "0", NULL};
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-sd", "csv", csv, n, NULL), "ok"), "upload it-sd (400 rows)");
    mc_create("it-sd", "2", "4:tanh", "1:sigmoid", NULL);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-sd");
    nmzp_mw_kstr(&r.w, "dataset", "it-sd");
    nmzp_mw_kbool(&r.w, "split", 1);
    nmzp_mw_kint(&r.w, "checkpoint_every", 1);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (k = 0; args[k]; k++) nmzp_mw_str(&r.w, args[k]);
    nmzp_mw_end_arr(&r.w);
    CHECK(call(g_admin, &r, &v, &e) == 0, "a plan of 8 stages: %s", nmzp_error_message(&e));
    nmzp_error_clear(&e);
    items = nmzp_get(nmzp_get(v, "plan"), "items");
    if (!items || items->n != 8) {
        CHECK(0, "8 stages (%zu)", items ? items->n : 0);
        nmzp_val_free(v);
        return;
    }
    for (k = 0; k < 8; k++) snprintf(id[k], sizeof id[k], "%.23s", str_or(nmzp_at(items, (size_t)k), "job", ""));
    nmzp_val_free(v);
    v = get("jobs.status", "id", id[7]);
    {
        const nmzp_val *pt = nmzp_get(v, "parts");
        int on = -1;
        nmzp_get_bool(nmzp_at(pt, 0), "on_disk", &on);
        CHECK(pt && pt->n == 1 && !strcmp(str_or(nmzp_at(pt, 0), "name", ""), "it-sd.p08") && on == 0,
              "a waiting stage says its part, not on the disk (%s, on_disk %d)", pt ? str_or(nmzp_at(pt, 0), "name", "?") : "none", on);
    }
    nmzp_val_free(v);
    n = xor_rows(csv, sizeof csv, 400, 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-sd", "csv", csv, n, NULL), "conflict"),
          "an upload over it-sd while its stages wait to cut their parts: conflict");
    for (w = 0; w < 6000; w++) { /* stage 3 running: the server stops in the middle of it */
        int on = parts_on_disk();
        if (on > most) most = on;
        job_state(id[2], est, sizeof est);
        if (!strcmp(est, "running")) {
            ran = 1;
            break;
        }
        if (!not_ended(est)) break;
        nmzp_sleep_ms(10);
    }
    CHECK(ran, "stage 3 runs (%s)", est);
    proc_stop(&g_proc);
    CHECK(log_count(id[2], "cut for its stage") == 1, "stage 3 cut its part once before the stop");
    CHECK(start_server(NULL, NULL) == 0, "the server starts again in the middle of the plan");
    for (w = 0; w < 30000; w++) {
        int on = parts_on_disk();
        if (on > most) most = on;
        job_state(id[7], est, sizeof est);
        if (!not_ended(est)) break;
        nmzp_sleep_ms(10);
    }
    for (k = 0; k < 8; k++) {
        v = job_end(id[k]);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "stage %d (%s) succeeded: %s", k + 1, id[k], str_err(v));
        nmzp_val_free(v);
    }
    CHECK(log_count(id[2], "cut for its stage") >= 2, "the stage stopped in the middle cut its part again on the resume");
    CHECK(most <= 1 && parts_on_disk() == 0, "never two parts on the disk (%d at most), none at the end", most);
    v = get("datasets.describe", "name", "it-sd");
    CHECK(v && !nmzp_get(v, "parts") && has_str(nmzp_get(v, "models"), "it-sd"),
          "it-sd: no part left, and it trained it-sd (its \"models\")");
    nmzp_val_free(v);
    /* a plan of the old way: its stages train on datasets NAME.p01 ... (as a 5d server cut them), kept as they are */
    n = xor_rows(csv, sizeof csv, 100, 0);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-old", "csv", csv, n, NULL), "ok"), "upload it-old");
    n = xor_rows(csv, sizeof csv, 50, 0);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-old.p01", "csv", csv, n, NULL), "ok"), "upload it-old.p01");
    n = xor_rows(csv, sizeof csv, 50, 50);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "it-old.p02", "csv", csv, n, NULL), "ok"), "upload it-old.p02");
    mc_create("it-oldm", "2", "4:tanh", "1:sigmoid", NULL);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "it-oldm");
    nmzp_mw_key(&r.w, "datasets");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "it-old.p01");
    nmzp_mw_str(&r.w, "it-old.p02");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "stages", 1);
    v = NULL;
    CHECK(call(g_admin, &r, &v, &e) == 0, "a plan on the parts of the old way: %s", nmzp_error_message(&e));
    nmzp_error_clear(&e);
    items = nmzp_get(nmzp_get(v, "plan"), "items");
    for (k = 0; items && k < (int)items->n && k < 2; k++) {
        nmzp_val *jv;
        snprintf(name, sizeof name, "%.23s", str_or(nmzp_at(items, (size_t)k), "job", ""));
        jv = job_end(name);
        CHECK(jv && !strcmp(str_or(jv, "state", ""), "succeeded") && !nmzp_get(jv, "parts"),
              "old-way stage %d succeeded, cutting nothing (%s)", k + 1, str_err(jv));
        nmzp_val_free(jv);
    }
    nmzp_val_free(v);
    v = get("datasets.describe", "name", "it-old.p01");
    CHECK(v && !strcmp(str_or(v, "part_of", ""), "it-old") && has_str(nmzp_get(v, "models"), "it-oldm"),
          "it-old.p01 stays a dataset: a part of it-old, linked to it-oldm");
    nmzp_val_free(v);
    v = get("datasets.describe", "name", "it-old");
    {
        long long pc = 0;
        nmzp_get_int(nmzp_get(v, "parts"), "count", &pc);
        CHECK(v && pc == 2 && has_str(nmzp_get(v, "models"), "it-oldm"), "it-old: its 2 old parts, and linked too (%lld)", pc);
    }
    nmzp_val_free(v);
}

/* (round 5e: datasets-delete-many, delete-preview) datasets.delete by a pattern, by model, by name; parts with their
 * dataset; only a waiting or running job blocks; dry_run; what it really frees, and why bytes stay; datasets.truncate */
static void t_datasets_delete(void) {
    static char csv[200 * 24 + 32];
    char id[24], p1[1100], p2[1200], cf[1200];
    size_t n;
    nmzp_val *v = NULL, *d = NULL;
    nmzp_error e = {0};
    const nmzp_val *it;
    long long listed = 0, freed = 0, before, after;
    int k;
    static const char *const sets[] = {"dd-a1", "dd-a2", "dd-b1", "dd-shared", NULL};
    req r;
    for (k = 0; sets[k]; k++) {
        n = xor_rows(csv, sizeof csv, 40 + 10 * k, k);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", sets[k], "csv", csv, n, NULL), "ok"), "upload %s", sets[k]);
    }
    mc_create("dd-ma", "2", "4:tanh", "1:sigmoid", NULL);
    mc_create("dd-mb", "2", "4:tanh", "1:sigmoid", NULL);
    CHECK(!strcmp(train_on("dd-ma", "dd-a1", "dd-a2", NULL, 1, id, sizeof id), "succeeded"), "dd-ma on dd-a1 (validated on dd-a2)");
    CHECK(!strcmp(train_on("dd-ma", "dd-shared", NULL, NULL, 1, id, sizeof id), "succeeded"), "dd-ma on dd-shared");
    CHECK(!strcmp(train_on("dd-mb", "dd-b1", NULL, NULL, 1, id, sizeof id), "succeeded"), "dd-mb on dd-b1");
    CHECK(!strcmp(train_on("dd-mb", "dd-shared", NULL, NULL, 1, id, sizeof id), "succeeded"), "dd-mb on dd-shared");
    v = get("datasets.describe", "name", "dd-shared");
    CHECK(has_str(nmzp_get(v, "models"), "dd-ma") && has_str(nmzp_get(v, "models"), "dd-mb"), "dd-shared trained both models");
    nmzp_val_free(v);
    { /* * alone, and a pattern whose datasets belong to two models: refused, naming them */
        static const char *const all[] = {"*", NULL}, *const dd[] = {"dd-*", NULL};
        CHECK(ds_delete(all, NULL, 0, &v, &e) != 0 && !strcmp(e.name, "invalid_argument") &&
                  strstr(nmzp_error_message(&e), "* alone"),
              "* alone is refused: %s", nmzp_error_message(&e));
        nmzp_error_clear(&e);
        nmzp_val_free(v);
        CHECK(ds_delete(dd, NULL, 0, &v, &e) != 0 && !strcmp(e.name, "invalid_argument") &&
                  strstr(nmzp_error_message(&e), "dd-ma") && strstr(nmzp_error_message(&e), "dd-mb"),
              "dd-* belongs to two models: refused, naming them: %s", nmzp_error_message(&e));
        nmzp_error_clear(&e);
        nmzp_val_free(v);
    }
    { /* a pattern of one model's datasets, as a dry run first: nothing deleted, what it would free said */
        static const char *const da[] = {"dd-a*", NULL};
        CHECK(ds_delete(da, NULL, 1, &v, &e) == 0, "dd-a* as a dry run: %s", nmzp_error_message(&e));
        nmzp_get_int(v, "listed", &listed);
        nmzp_get_int(v, "freed", &freed);
        CHECK(named_in(v, "deleted", "dd-a1") && named_in(v, "deleted", "dd-a2") && !named_in(v, "deleted", "dd-b1") &&
                  listed > 0 && freed >= listed && nmzp_get(v, "blocked"),
              "the dry run lists dd-a1 and dd-a2: listed %lld, freed %lld", listed, freed);
        nmzp_val_free(v);
        d = get("datasets.describe", "name", "dd-a1");
        CHECK(d != NULL, "a dry run deletes nothing");
        nmzp_val_free(d);
    }
    { /* by model: its datasets go, one another model uses too is kept (unlinked from it) */
        static const char *const ma[] = {"dd-ma", NULL};
        CHECK(ds_delete(NULL, ma, 0, &v, &e) == 0, "datasets of dd-ma: %s", nmzp_error_message(&e));
        it = named_in(v, "unlinked", "dd-shared");
        CHECK(named_in(v, "deleted", "dd-a1") && named_in(v, "deleted", "dd-a2") && it &&
                  has_str(nmzp_get(it, "kept_for"), "dd-mb") && !named_in(v, "deleted", "dd-shared"),
              "dd-a1 and dd-a2 (its validation too) deleted; dd-shared kept for dd-mb, unlinked");
        it = named_in(v, "models", "dd-ma");
        {
            int known = 0;
            nmzp_get_bool(it, "known", &known);
            CHECK(it && known, "dd-ma's datasets were known");
        }
        nmzp_val_free(v);
        d = get("datasets.describe", "name", "dd-shared");
        CHECK(d && !has_str(nmzp_get(d, "models"), "dd-ma") && has_str(nmzp_get(d, "models"), "dd-mb"),
              "dd-shared: linked to dd-mb only");
        nmzp_val_free(d);
        d = get("datasets.describe", "name", "dd-a1");
        CHECK(d == NULL, "dd-a1 is gone");
        nmzp_val_free(d);
    }
    { /* a model with no known datasets: said */
        static const char *const none[] = {"dd-nomodel", NULL};
        CHECK(ds_delete(NULL, none, 1, &v, &e) == 0 && named_in(v, "models", "dd-nomodel") &&
                  str_or(named_in(v, "models", "dd-nomodel"), "note", NULL),
              "a model with no dataset known: a note (%s)", str_or(named_in(v, "models", "dd-nomodel"), "note", "none"));
        nmzp_val_free(v);
    }
    { /* by name: a dataset two models use goes for both */
        static const char *const sh[] = {"dd-shared", NULL};
        CHECK(ds_delete(sh, NULL, 0, &v, &e) == 0 && named_in(v, "deleted", "dd-shared"), "dd-shared by name: deleted");
        nmzp_val_free(v);
    }
    { /* a dataset with its parts (NAME.pNN, the old way's) */
        static const char *const pp[] = {"dd-p", NULL};
        n = xor_rows(csv, sizeof csv, 40, 0);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "dd-p", "csv", csv, n, NULL), "ok") &&
                  !strcmp(upload(g_admin, "datasets.upload", "dd-p.p01", "csv", csv, n / 2, NULL), "ok") &&
                  !strcmp(upload(g_admin, "datasets.upload", "dd-p.p02", "csv", csv + n / 2, n - n / 2, NULL), "ok"),
              "upload dd-p and its parts");
        CHECK(ds_delete(pp, NULL, 0, &v, &e) == 0 && has_str(nmzp_get(named_in(v, "deleted", "dd-p"), "parts"), "dd-p.p02"),
              "dd-p deleted with its parts");
        nmzp_val_free(v);
        d = get("datasets.describe", "name", "dd-p.p01");
        CHECK(d == NULL, "its part dd-p.p01 is gone");
        nmzp_val_free(d);
    }
    { /* only a waiting or running job blocks: the dry run names it; the delete is refused; then it goes */
        static const char *const bb[] = {"dd-b1", NULL};
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "dd-mb");
        nmzp_mw_kstr(&r.w, "dataset", "dd-b1");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "--epochs");
        nmzp_mw_str(&r.w, "10000");
        nmzp_mw_str(&r.w, "--batch");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_str(&r.w, "--target-loss");
        nmzp_mw_str(&r.w, "0");
        nmzp_mw_end_arr(&r.w);
        submit_req(&r, id, sizeof id, "a long job on dd-b1");
        CHECK(ds_delete(bb, NULL, 1, &v, &e) == 0 && named_in(v, "blocked", "dd-b1") &&
                  has_str(nmzp_get(named_in(v, "blocked", "dd-b1"), "jobs"), id),
              "the dry run says job %s blocks dd-b1", id);
        nmzp_val_free(v);
        {
            static const char *const pat[] = {"dd-b*", NULL}, *const mb[] = {"dd-mb", NULL};
            CHECK(ds_delete(pat, NULL, 1, &v, &e) == 0 && named_in(v, "blocked", "dd-b1"), "a pattern's dry run: blocked too (%s)",
                  nmzp_error_message(&e));
            nmzp_error_clear(&e);
            nmzp_val_free(v);
            CHECK(ds_delete(NULL, mb, 1, &v, &e) == 0 && named_in(v, "blocked", "dd-b1"), "a model's dry run: blocked too (%s)",
                  nmzp_error_message(&e));
            nmzp_error_clear(&e);
            nmzp_val_free(v);
        }
        for (k = 0; k < 2; k++) { /* models.delete of the model it trains, and --latest: a dry run says the job */
            begin(&r, "models.delete");
            nmzp_mw_kstr(&r.w, "name", "dd-mb");
            if (k) nmzp_mw_kbool(&r.w, "latest", 1);
            nmzp_mw_kbool(&r.w, "dry_run", 1);
            v = NULL;
            CHECK(call(g_admin, &r, &v, &e) == 0 && !strcmp(str_or(v, "blocked_by", ""), id),
                  "models.delete%s dd-mb as a dry run while %s trains it: blocked_by %s (%s)", k ? " latest" : "", id,
                  str_or(v, "blocked_by", "none"), nmzp_error_message(&e));
            nmzp_error_clear(&e);
            nmzp_val_free(v);
            begin(&r, "models.delete");
            nmzp_mw_kstr(&r.w, "name", "dd-mb");
            if (k) nmzp_mw_kbool(&r.w, "latest", 1);
            CHECK(!strcmp(result(g_admin, &r), "conflict"), "then the real call: conflict");
        }
        begin(&r, "datasets.truncate");
        nmzp_mw_kbool(&r.w, "dry_run", 1);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) == 0 && named_in(v, "deleted", "dd-b1") &&
                  has_str(nmzp_get(nmzp_get(v, "waiting_or_running"), "jobs"), id),
              "datasets.truncate as a dry run while a job waits or runs: every dataset listed, and the job (%s)",
              nmzp_error_message(&e));
        nmzp_error_clear(&e);
        nmzp_val_free(v);
        begin(&r, "datasets.truncate");
        CHECK(!strcmp(result(g_admin, &r), "conflict"), "datasets.truncate while a job waits or runs: conflict");
        CHECK(ds_delete(bb, NULL, 0, &v, &e) != 0 && !strcmp(e.name, "conflict"), "deleting it: conflict (%s)",
              nmzp_error_message(&e));
        nmzp_error_clear(&e);
        nmzp_val_free(v);
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", id);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel it");
        nmzp_val_free(job_end(id));
        CHECK(ds_delete(bb, NULL, 0, &v, &e) == 0 && named_in(v, "deleted", "dd-b1"), "then dd-b1 is deleted: %s",
              nmzp_error_message(&e));
        nmzp_val_free(v);
    }
    { /* what it frees: the same content twice shares its parsed copy (kept, said), then the second frees it; a
       * file with a second name on the disk frees nothing of it (kept, said) */
        static const char *const s1[] = {"dd-s1", NULL}, *const s2[] = {"dd-s2", NULL};
        n = xor_rows(csv, sizeof csv, 60, 0);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "dd-s1", "csv", csv, n, NULL), "ok") &&
                  !strcmp(upload(g_admin, "datasets.upload", "dd-s2", "csv", csv, n, NULL), "ok"),
              "upload dd-s1 and dd-s2, the same bytes");
        CHECK(!strcmp(train_on("dd-mb", "dd-s1", NULL, NULL, 1, id, sizeof id), "succeeded"), "a job parses dd-s1");
        before = folder_bytes("datasets") + folder_bytes("datasets/.cache");
        CHECK(ds_delete(s1, NULL, 0, &v, &e) == 0, "delete dd-s1: %s", nmzp_error_message(&e));
        after = folder_bytes("datasets") + folder_bytes("datasets/.cache");
        nmzp_get_int(v, "listed", &listed);
        nmzp_get_int(v, "freed", &freed);
        {
            const nmzp_val *kept = nmzp_get(v, "kept");
            CHECK(kept && kept->n == 1 && strstr(str_or(nmzp_at(kept, 0), "why", ""), "same content") &&
                      freed == before - after && listed == (long long)n,
                  "dd-s1: listed %lld, freed %lld (the disk: %lld), its parsed copy kept for dd-s2 (%s)", listed, freed,
                  before - after, kept && kept->n ? str_or(nmzp_at(kept, 0), "why", "?") : "none");
        }
        nmzp_val_free(v);
        before = folder_bytes("datasets") + folder_bytes("datasets/.cache");
        CHECK(ds_delete(s2, NULL, 0, &v, &e) == 0, "delete dd-s2: %s", nmzp_error_message(&e));
        after = folder_bytes("datasets") + folder_bytes("datasets/.cache");
        nmzp_get_int(v, "freed", &freed);
        CHECK(freed == before - after && freed > (long long)n, "dd-s2 frees its parsed copy too: %lld (the disk: %lld)",
              freed, before - after);
        nmzp_val_free(v);
#if !defined(_WIN32)
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "dd-h", "csv", csv, n, NULL), "ok"), "upload dd-h");
        path_in(p1, sizeof p1, "datasets");
        plat_join(p2, sizeof p2, p1, "dd-h.data");
        path_in(cf, sizeof cf, "dd-h-link");
        plat_remove(cf);
        CHECK(link(p2, cf) == 0, "a second name of dd-h's file");
        {
            static const char *const hh[] = {"dd-h", NULL};
            CHECK(ds_delete(hh, NULL, 0, &v, &e) == 0, "delete dd-h");
            nmzp_get_int(v, "freed", &freed);
            nmzp_get_int(v, "listed", &listed);
            CHECK(freed < listed && nmzp_get(v, "kept") && nmzp_get(v, "kept")->n == 1 &&
                      strstr(str_or(nmzp_at(nmzp_get(v, "kept"), 0), "why", ""), "hard link"),
                  "dd-h: its file has a second name: freed %lld of %lld, said", freed, listed);
            nmzp_val_free(v);
        }
        plat_remove(cf);
#endif
    }
    { /* datasets.truncate, with no job waiting or running: a dry run, then every dataset */
        n = xor_rows(csv, sizeof csv, 30, 0);
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "dd-t", "csv", csv, n, NULL), "ok"), "upload dd-t");
        begin(&r, "datasets.truncate");
        nmzp_mw_kbool(&r.w, "dry_run", 1);
        v = NULL;
        CHECK(call(g_admin, &r, &v, &e) == 0 && named_in(v, "deleted", "dd-t") &&
                  nmzp_get(nmzp_get(v, "waiting_or_running"), "jobs") &&
                  nmzp_get(nmzp_get(v, "waiting_or_running"), "jobs")->n == 0,
              "datasets.truncate dry run: dd-t listed, no job in the way: %s", nmzp_error_message(&e));
        nmzp_error_clear(&e);
        nmzp_val_free(v);
        d = get("datasets.describe", "name", "dd-t");
        CHECK(d != NULL, "dd-t is still there");
        nmzp_val_free(d);
        /* (not truncated here: the tests after this one use their datasets; accounts_it truncates a project) */
    }
}

/* a version keeps its weights only (want 1) or its optimizer state too (want 0), within 30 s */
static int wait_weights_only(const char *name, int want) {
    int k, wo = 0;
    for (k = 0; k < (want ? 300 : 20); k++) {
        nmzp_val *v = get("models.describe", "name", name);
        wo = 0;
        nmzp_get_bool(v, "weights_only", &wo);
        nmzp_val_free(v);
        if (want && wo) return 1;
        if (!want && wo) return 0;
        nmzp_sleep_ms(100);
    }
    return !want;
}

/* (round 5e: delete-preview) models.delete: what a model or a version really frees (the disk measured), dry_run,
 * delete --latest's copy */
static void t_model_freed(void) {
    char id[24];
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    long long before, after, listed = 0, freed = 0;
    static char csv[100 * 24 + 32];
    size_t n = xor_rows(csv, sizeof csv, 100, 0);
    int k;
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "mf-d", "csv", csv, n, NULL), "ok"), "upload mf-d");
    mc_create("mf", "2", "16:tanh", "1:sigmoid", NULL);
    for (k = 1; k <= 3; k++) {
        char as[16];
        snprintf(as, sizeof as, "v%d", k);
        CHECK(!strcmp(train_on("mf", "mf-d", NULL, as, 1, id, sizeof id), "succeeded"), "mf@%s", as);
    }
    CHECK(wait_weights_only("mf@v1", 1) && wait_weights_only("mf@v2", 1), "mf@v1 and mf@v2 keep their weights only");
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "mf");
    nmzp_mw_kbool(&r.w, "dry_run", 1);
    before = folder_bytes("models");
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.delete mf as a dry run: %s", nmzp_error_message(&e));
    nmzp_get_int(v, "listed", &listed);
    nmzp_get_int(v, "freed", &freed);
    CHECK(listed > 0 && freed >= listed && folder_bytes("models") == before && nmzp_get(v, "deleted")->n >= 4,
          "the dry run lists mf and 3 versions: listed %lld, freed %lld, nothing deleted", listed, freed);
    nmzp_val_free(v);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "mf@v1");
    before = folder_bytes("models");
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.delete mf@v1: %s", nmzp_error_message(&e));
    after = folder_bytes("models");
    nmzp_get_int(v, "freed", &freed);
    nmzp_get_int(v, "listed", &listed);
    CHECK(freed == before - after && freed > listed && listed > 0,
          "a version frees what it lists (and its metadata): freed %lld, the disk %lld, listed %lld", freed,
          before - after, listed);
    nmzp_val_free(v);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "mf");
    nmzp_mw_kbool(&r.w, "latest", 1);
    nmzp_mw_kbool(&r.w, "dry_run", 1);
    CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get(v, "kept") && nmzp_get(v, "kept")->n == 1 &&
              strstr(str_or(nmzp_at(nmzp_get(v, "kept"), 0), "why", ""), "copy of its newest version"),
          "delete --latest (dry run): mf becomes a copy of its newest version, which stays: said (%s)",
          nmzp_error_message(&e));
    nmzp_val_free(v);
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "name", "mf");
    before = folder_bytes("models");
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.delete mf (with its versions): %s", nmzp_error_message(&e));
    after = folder_bytes("models");
    nmzp_get_int(v, "freed", &freed);
    CHECK(freed == before - after && freed > 0, "the model and its versions: freed %lld, the disk %lld", freed, before - after);
    nmzp_val_free(v);
    v = get("datasets.describe", "name", "mf-d");
    CHECK(v && !has_str(nmzp_get(v, "models"), "mf"), "the model deleted: mf-d is linked to it no more");
    nmzp_val_free(v);
}

static long long size_of_model(const char *name) {
    long long sz = -1;
    nmzp_val *v = get("models.describe", "name", name);
    nmzp_get_int(v, "size", &sz);
    nmzp_val_free(v);
    return sz;
}

/* (round 5e: weights-only-versions) with [storage] version_optimizer_state = newest (the default), the older versions
 * of a model keep their weights only (a third of the file with Adam); the newest, MODEL@checkpoint and MODEL keep the
 * optimizer state; a version a waiting job names stays as it is until none does; everything reads a weights-only
 * version as before, and training a copy of one starts the optimizer from zero and says so. "every" keeps them all */
static void t_weights_only(void) {
    char id[24], busy[2][24], pid[24];
    static char csv[200 * 24 + 32];
    size_t n = xor_rows(csv, sizeof csv, 200, 0);
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    long long s1, s2, s3, sm, sizes[2][6], steps1, steps2;
    int k, cfg;
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "wo-d", "csv", csv, n, NULL), "ok"), "upload wo-d");
    mc_create("wo", "2", "64:tanh", "1:sigmoid", NULL);
    for (k = 1; k <= 3; k++) {
        char as[16];
        snprintf(as, sizeof as, "v%d", k);
        CHECK(!strcmp(train_on("wo", "wo-d", NULL, as, 1, id, sizeof id), "succeeded"), "wo@%s (Adam)", as);
    }
    CHECK(wait_weights_only("wo@v1", 1) && wait_weights_only("wo@v2", 1), "wo@v1 and wo@v2 keep their weights only");
    CHECK(wait_weights_only("wo@v3", 0) && wait_weights_only("wo", 0), "wo@v3 (the newest) and wo keep the optimizer state");
    s1 = size_of_model("wo@v1");
    s2 = size_of_model("wo@v2");
    s3 = size_of_model("wo@v3");
    sm = size_of_model("wo");
    CHECK(s1 > 0 && llabs(s1 - s2) * 20 < s1 && llabs(s3 - sm) * 20 < s3 && s3 > 2 * s1,
          "the sizes: v1 %lld, v2 %lld (weights only); v3 %lld, wo %lld", s1, s2, s3, sm);
    steps1 = steps_of("wo@v1");
    CHECK(steps1 > 0, "a weights-only version downloads and loads (%lld steps)", steps1);
    begin(&r, "models.predict");
    nmzp_mw_kstr(&r.w, "name", "wo@v1");
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 0);
    nmzp_mw_int(&r.w, 1);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_arr(&r.w);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "models.predict on a weights-only version");
    begin(&r, "models.copy");
    nmzp_mw_kstr(&r.w, "name", "wo@v1");
    nmzp_mw_kstr(&r.w, "new_name", "wo-copy");
    CHECK(!strcmp(result(g_admin, &r), "ok"), "models.copy wo@v1 wo-copy");
    CHECK(!strcmp(train_on("wo-copy", "wo-d", NULL, NULL, 1, id, sizeof id), "succeeded"), "the copy trains");
    v = get("jobs.status", "id", id);
    CHECK(v && !strcmp(str_or(v, "optimizer_state", ""), "reset") && nmzp_get(v, "notes") && nmzp_get(v, "notes")->n == 1,
          "its job says the optimizer's state started from zero: %s",
          nmzp_get(v, "notes") ? nmzp_str(nmzp_at(nmzp_get(v, "notes"), 0)) : "no note");
    nmzp_val_free(v);
    steps2 = steps_of("wo-copy");
    CHECK(steps2 > steps1, "the copy went on from the version's weights (%lld > %lld steps)", steps2, steps1);
    CHECK(!strcmp(train_on("wo", "wo-d", NULL, NULL, 1, id, sizeof id), "succeeded"), "wo itself trains on");
    v = get("jobs.status", "id", id);
    CHECK(v && !nmzp_get(v, "optimizer_state"), "wo keeps its optimizer state: no reset");
    nmzp_val_free(v);
    { /* a version a waiting job names stays as it is: a predict job on wo@v3 held back while v4 is saved */
        static const char *const big[] = {"--epochs", "10000", "--batch", "1", "--target-loss", "0", NULL};
        int b;
        for (b = 0; b < 2; b++) { /* both workers busy */
            char nm[24];
            snprintf(nm, sizeof nm, "wo-busy%d", b);
            mc_create(nm, "2", "4:tanh", "1:sigmoid", NULL);
            begin(&r, "jobs.train");
            nmzp_mw_kstr(&r.w, "model", nm);
            nmzp_mw_kstr(&r.w, "dataset", "wo-d");
            nmzp_mw_key(&r.w, "args");
            nmzp_mw_arr(&r.w);
            for (k = 0; big[k]; k++) nmzp_mw_str(&r.w, big[k]);
            nmzp_mw_end_arr(&r.w);
            submit_req(&r, busy[b], sizeof busy[b], "a long job");
        }
        begin(&r, "jobs.predict");
        nmzp_mw_kstr(&r.w, "model", "wo@v3");
        nmzp_mw_kstr(&r.w, "dataset", "wo-d");
        submit_req(&r, pid, sizeof pid, "a predict job on wo@v3");
        begin(&r, "jobs.pause");
        nmzp_mw_kstr(&r.w, "id", pid);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "paused");
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "wo");
        nmzp_mw_kstr(&r.w, "dataset", "wo-d");
        nmzp_mw_kstr(&r.w, "as", "v4");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        nmzp_mw_str(&r.w, "--epochs");
        nmzp_mw_str(&r.w, "1");
        nmzp_mw_end_arr(&r.w);
        submit_req(&r, id, sizeof id, "wo@v4");
        for (b = 0; b < 2; b++) {
            begin(&r, "jobs.cancel");
            nmzp_mw_kstr(&r.w, "id", busy[b]);
            CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel %s", busy[b]);
        }
        v = job_end(id);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "wo@v4 saved");
        nmzp_val_free(v);
        nmzp_sleep_ms(1500);
        CHECK(wait_weights_only("wo@v3", 0), "wo@v3 keeps its state while the paused job names it");
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", pid);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "cancel the predict job");
        CHECK(wait_weights_only("wo@v3", 1), "then wo@v3 keeps its weights only");
    }
    /* the disk of a model of 5 versions, under both settings (the report's numbers) */
    for (cfg = 0; cfg < 2; cfg++) {
        char m[16];
        proc_stop(&g_proc);
        CHECK(start_server("storage.version_optimizer_state", cfg ? "every" : "newest") == 0, "the server with %s",
              cfg ? "every" : "newest");
        snprintf(m, sizeof m, "wo5-%s", cfg ? "every" : "newest");
        mc_create(m, "2", "256:tanh", "256:tanh", "1:sigmoid"); /* (66,561 weights: 0.5 MiB) */
        for (k = 1; k <= 5; k++) {
            char as[16], ver[40];
            snprintf(as, sizeof as, "v%d", k);
            CHECK(!strcmp(train_on(m, "wo-d", NULL, as, 1, id, sizeof id), "succeeded"), "%s@%s", m, as);
            snprintf(ver, sizeof ver, "%s@v%d", m, k);
            (void)ver;
        }
        if (!cfg) {
            char ver[40];
            snprintf(ver, sizeof ver, "%s@v4", m);
            CHECK(wait_weights_only(ver, 1), "newest: %s keeps its weights only", ver);
        } else {
            nmzp_sleep_ms(1500);
        }
        sizes[cfg][0] = size_of_model(m);
        for (k = 1; k <= 5; k++) {
            char ver[40];
            snprintf(ver, sizeof ver, "%s@v%d", m, k);
            sizes[cfg][k] = size_of_model(ver);
            if (cfg) CHECK(wait_weights_only(ver, 0), "every: %s keeps its state", ver);
        }
        printf("  disk of a model and 5 versions, %s: model %lld, v1..v5 %lld %lld %lld %lld %lld, total %lld\n",
               cfg ? "every" : "newest", sizes[cfg][0], sizes[cfg][1], sizes[cfg][2], sizes[cfg][3], sizes[cfg][4],
               sizes[cfg][5], sizes[cfg][0] + sizes[cfg][1] + sizes[cfg][2] + sizes[cfg][3] + sizes[cfg][4] + sizes[cfg][5]);
    }
    CHECK(llabs(sizes[0][5] - sizes[1][5]) * 100 < sizes[1][5] && sizes[0][1] * 2 < sizes[1][1],
          "newest takes less: v1 %lld against %lld (v5 %lld and %lld)", sizes[0][1], sizes[1][1], sizes[0][5], sizes[1][5]);
    v = get("server.info", NULL, NULL);
    CHECK(v && !strcmp(str_or(nmzp_get(v, "storage"), "version_optimizer_state", ""), "every"),
          "server.info says the setting");
    nmzp_val_free(v);
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server as before");
    nmzp_error_clear(&e);
}

/* (round 5e: payload-limits) [limits] max_payload_values and max_payload_depth: what one request may hold, said in
 * WELCOME; an answer stays within what the client's HELLO says it reads (the defaults when it says nothing) */
/* (round 6a: split-messages) a job of 300000 tags (more values than a default client reads at once) to a client of
 * default limits that splits: its status, a list with it, and a subscription's head arrive split and whole; and the
 * same to a client that does not split are refused, as before */
static void t_split_answers(const char *id) {
    req r;
    nmzp_val *v = NULL, *head = NULL;
    nmzp_error e = {0};
    nmzp_client c;
    int rc, k;
    const nmzp_val *items;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    rc = call(g_admin, &r, &v, &e);
    CHECK(rc == 0 && nmzp_get(v, "tags") && nmzp_get(v, "tags")->n == 300000,
          "a client of default limits that splits reads the status whole: %s", nmzp_error_message(&e));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    v = NULL;
    begin(&r, "jobs.list");
    nmzp_mw_kstr(&r.w, "tag", "t");
    rc = call(g_admin, &r, &v, &e);
    items = nmzp_get(v, "items");
    {
        int found = 0;
        for (k = 0; items && k < (int)items->n; k++)
            if (!strcmp(str_or(items->items[k], "id", ""), id))
                found = nmzp_get(items->items[k], "tags") && nmzp_get(items->items[k], "tags")->n == 300000;
        CHECK(rc == 0 && found, "jobs.list with that job, split: the job whole in it (%s)", nmzp_error_message(&e));
    }
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    v = NULL;
    g_old_client = 1;
    begin(&r, "jobs.list");
    nmzp_mw_kstr(&r.w, "tag", "t");
    rc = call(g_admin, &r, &v, &e);
    g_old_client = 0;
    CHECK(rc == 1 && e.code == NMZP_E_PAYLOAD_TOO_LARGE, "the same list to a client that does not split: refused (%s)",
          nmzp_error_message(&e));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    v = NULL;
    for (k = 0; k < 2; k++) { /* a subscription's head (the job): split to one, refused to the other */
        begin(&r, "jobs.subscribe");
        nmzp_mw_kstr(&r.w, "id", id);
        nmzp_mw_end_map(&r.w);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        c.timeout_ms = 120000;
        c.split_in = !k;
        head = NULL;
        rc = nmzp_call_events(&c, &r.b, &head, leave_at_once, NULL, &e);
        if (!k)
            CHECK((rc == 0 || (rc == 1 && e.code == NMZP_E_CANCELLED)) && nmzp_get(nmzp_get(head, "job"), "tags") &&
                      nmzp_get(nmzp_get(head, "job"), "tags")->n == 300000,
                  "a subscription's head of 300000 values, split: whole (%s)", nmzp_error_message(&e));
        else
            CHECK(rc == 1 && e.code == NMZP_E_PAYLOAD_TOO_LARGE, "the same head to a client that does not split: refused (%s)",
                  nmzp_error_message(&e));
        nmzp_val_free(head);
        nmzp_client_free(&c);
        nmzp_buf_free(&r.b);
        nmzp_error_clear(&e);
    }
    { /* a client that splits, with no more memory than its limits: still whole (the joined message is bounded by
       * memory only); and a WELCOME has "split" only when the HELLO had it */
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        c.timeout_ms = 120000;
        begin(&r, "server.info");
        nmzp_mw_end_map(&r.w);
        rc = nmzp_call(&c, &r.b, &v, &e);
        nmzp_buf_free(&r.b);
        CHECK(rc == 0 && c.split == 1, "a client that splits: the WELCOME said split (%d)", c.split);
        nmzp_val_free(v);
        v = NULL;
        nmzp_client_free(&c);
        nmzp_error_clear(&e);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        c.split_in = 0;
        begin(&r, "server.info");
        nmzp_mw_end_map(&r.w);
        rc = nmzp_call(&c, &r.b, &v, &e);
        nmzp_buf_free(&r.b);
        CHECK(rc == 0 && c.split == 0, "a client that does not: no split in the WELCOME (%d)", c.split);
        nmzp_val_free(v);
        v = get("server.capabilities", NULL, NULL);
        {
            const nmzp_val *caps = nmzp_get(v, "capabilities");
            int has = 0;
            for (k = 0; caps && k < (int)caps->n; k++)
                if (nmzp_str(caps->items[k]) && !strcmp(nmzp_str(caps->items[k]), "split-messages")) has = 1;
            CHECK(has, "the capabilities name split-messages");
        }
        nmzp_val_free(v);
        v = NULL;
        nmzp_client_free(&c);
        nmzp_error_clear(&e);
    }
}

static void t_payload_limits(void) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    nmzp_client c;
    char id[24];
    int k, rc;
    uint64_t mv = 0;
    int64_t md = 0;
    static char csv[40 * 24 + 32];
    size_t n = xor_rows(csv, sizeof csv, 40, 0);
    /* a default server: a client refuses to send a request past 262144 values (the WELCOME's) */
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "pl");
    nmzp_mw_key(&r.w, "tags");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < 300000; k++) nmzp_mw_str(&r.w, "t");
    nmzp_mw_end_arr(&r.w);
    g_old_client = 1; /* (round 6a) a client that does not split */
    rc = call(g_admin, &r, &v, &e);
    g_old_client = 0;
    CHECK(rc != 0 && strstr(nmzp_error_message(&e), "262144 values"), "300000 values to a default server: refused (%s)",
          nmzp_error_message(&e));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    v = NULL;
    /* (round 6a: split-messages) a client that splits sends it: the server reads it whole (the model is not there yet,
     * so it is refused for that, not for its size) */
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "pl-none");
    nmzp_mw_kstr(&r.w, "dataset", "pl-none");
    nmzp_mw_key(&r.w, "tags");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < 300000; k++) nmzp_mw_str(&r.w, "t");
    nmzp_mw_end_arr(&r.w);
    rc = call(g_admin, &r, &v, &e);
    CHECK(rc == 1 && e.code == NMZP_E_NOT_FOUND, "300000 values to a default server, split: read whole (%s: %s)",
          e.name ? e.name : "answered", nmzp_error_message(&e));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    v = NULL;
    proc_stop(&g_proc);
    g_extra2 = "limits.max_payload_depth=64";
    CHECK(start_server("limits.max_payload_values", "1000000") == 0, "the server takes 1000000 values and depth 64");
    g_extra2 = NULL;
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "pl-d", "csv", csv, n, NULL), "ok"), "upload pl-d");
    mc_create("pl", "2", "4:tanh", "1:sigmoid", NULL);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    nmzp_client_set_limits(&c, 2000000, 100); /* this client reads up to 2000000 values */
    c.timeout_ms = 120000;
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "pl");
    nmzp_mw_kstr(&r.w, "dataset", "pl-d");
    nmzp_mw_key(&r.w, "tags");
    nmzp_mw_arr(&r.w);
    for (k = 0; k < 300000; k++) nmzp_mw_str(&r.w, "t");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_map(&r.w);
    v = NULL;
    rc = nmzp_call(&c, &r.b, &v, &e);
    nmzp_buf_free(&r.b);
    nmzp_client_limits_out(&c, &mv, &md);
    CHECK(rc == 0 && mv == 1000000 && md == 64, "a job of 300000 tags, sent (the WELCOME said %llu values, depth %lld): %s",
          (unsigned long long)mv, (long long)md, nmzp_error_message(&e));
    snprintf(id, sizeof id, "%s", str_or(v, "id", ""));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    /* its status: 300000 values and more, read by this client; refused to a client that said nothing */
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    nmzp_mw_end_map(&r.w);
    v = NULL;
    rc = nmzp_call(&c, &r.b, &v, &e);
    nmzp_buf_free(&r.b);
    CHECK(rc == 0 && nmzp_get(v, "tags") && nmzp_get(v, "tags")->n == 300000, "this client reads its status whole: %s",
          nmzp_error_message(&e));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    nmzp_client_free(&c);
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    v = NULL;
    g_old_client = 1; /* (round 6a) a client that neither says it reads more nor splits */
    rc = call(g_admin, &r, &v, &e);
    g_old_client = 0;
    CHECK(rc != 0 && !strcmp(e.name, "payload_too_large") && strstr(nmzp_error_message(&e), "262144"),
          "a client that did not say it reads more: payload_too_large (%s)", nmzp_error_message(&e));
    nmzp_error_clear(&e);
    nmzp_val_free(v);
    v = NULL;
    t_split_answers(id);
    nmzp_val_free(job_end(id)); /* (a short job) */
    begin(&r, "jobs.delete"); /* (a list of jobs with it holds more than a default client reads: the later tests') */
    nmzp_mw_kstr(&r.w, "id", id);
    CHECK(!strcmp(result(g_admin, &r), "ok"), "delete the job of 300000 tags");
    /* depth: 40 levels to the server of 64 (an unknown key), then 70 refused by it */
    for (k = 0; k < 2; k++) {
        int d, depth = k ? 70 : 40;
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        nmzp_client_set_limits(&c, 0, 200);
        begin(&r, "server.info");
        nmzp_mw_key(&r.w, "deep");
        for (d = 1; d < depth; d++) nmzp_mw_arr(&r.w);
        for (d = 1; d < depth; d++) nmzp_mw_end_arr(&r.w);
        nmzp_mw_end_map(&r.w);
        v = NULL;
        rc = nmzp_call(&c, &r.b, &v, &e);
        nmzp_buf_free(&r.b);
        CHECK(k ? rc != 0 && strstr(nmzp_error_message(&e), "64") : rc == 0, "a request %d levels deep to a server of 64: %s",
              depth, rc ? nmzp_error_message(&e) : "ok");
        nmzp_error_clear(&e);
        nmzp_val_free(v);
        nmzp_client_free(&c);
    }
    proc_stop(&g_proc);
    CHECK(start_server(NULL, NULL) == 0, "the server as before");
}

/* (round 5e: 7a) "after" in a waiting stage's status names the stage just before it, at every look, and so never
 * changes while it waits: a state told once by an event stays right (it named the stage that ran then, and a
 * client that follows a stage by its events showed "after j1804" while j1808 ran) */
static void t_after_live(void) {
    static char csv[200 * 24 + 32];
    size_t n = xor_rows(csv, sizeof csv, 200, 0);
    char id[4][24], est[24];
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    const nmzp_val *items;
    int k, w, wrong = 0, looked = 0;
    static const char *const args[] = {"--epochs", "1500", "--batch", "1", "--target-loss", "0", NULL};
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "al-d", "csv", csv, n, NULL), "ok"), "upload al-d");
    mc_create("al", "2", "4:tanh", "1:sigmoid", NULL);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "al");
    nmzp_mw_kstr(&r.w, "dataset", "al-d");
    nmzp_mw_kbool(&r.w, "split", 1);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (k = 0; args[k]; k++) nmzp_mw_str(&r.w, args[k]);
    nmzp_mw_end_arr(&r.w);
    CHECK(call(g_admin, &r, &v, &e) == 0, "a plan of 4 stages: %s", nmzp_error_message(&e));
    items = nmzp_get(nmzp_get(v, "plan"), "items");
    CHECK(items && items->n == 4, "4 stages");
    for (k = 0; items && k < 4 && k < (int)items->n; k++)
        snprintf(id[k], sizeof id[k], "%.23s", str_or(nmzp_at(items, (size_t)k), "job", ""));
    nmzp_val_free(v);
    for (w = 0; w < 20000; w++) {
        for (k = 1; k < 4; k++) {
            v = get("jobs.status", "id", id[k]);
            if (!strcmp(str_or(v, "state", ""), "queued")) {
                looked++;
                if (nmzp_get_str(v, "after") && strcmp(nmzp_get_str(v, "after"), id[k - 1])) { /* (none: the
                                                     * one before just ended, and it starts next) */
                    wrong++;
                    if (wrong < 5) printf("  stage %d after %s, not %s\n", k + 1, str_or(v, "after", "-"), id[k - 1]);
                }
            }
            nmzp_val_free(v);
        }
        job_state(id[3], est, sizeof est);
        if (!not_ended(est)) break;
        nmzp_sleep_ms(20);
    }
    CHECK(looked > 0 && !wrong, "a waiting stage is \"after\" the stage just before it, at every look (%d looks, %d not)",
          looked, wrong);
    for (k = 0; k < 4; k++) {
        v = job_end(id[k]);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "stage %d succeeded", k + 1);
        nmzp_val_free(v);
    }
    nmzp_error_clear(&e);
}


/* (round 5e) the server starts on a fresh folder (the links' backfill runs once: it once took the jobs' lock twice and
 * hung there), and again with kept job records, with and without the backfill done before */
static void t_start_again(void) {
    static char csv[40 * 24 + 32];
    char id[24], sets[1100], mark[1200];
    size_t n = xor_rows(csv, sizeof csv, 40, 0);
    int k, before;
    nmzp_val *v;
    CHECK(server_alive(), "the server started on a fresh folder");
    CHECK(log_count("linked from the kept job records", NULL) >= 1, "the backfill ran at the fresh start");
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "sa-d", "csv", csv, n, NULL), "ok"), "upload sa-d");
    mc_create("sa", "2", "4:tanh", "1:sigmoid", NULL);
    CHECK(!strcmp(train_on("sa", "sa-d", NULL, NULL, 1, id, sizeof id), "succeeded"), "a job record kept");
    path_in(sets, sizeof sets, "datasets");
    plat_join(mark, sizeof mark, sets, ".models-linked");
    for (k = 0; k < 2; k++) { /* k 0: the backfill to do again (its mark removed), k 1: done */
        proc_stop(&g_proc);
        if (!k) plat_remove(mark);
        before = log_count("linked from the kept job records", NULL);
        CHECK(start_server(NULL, NULL) == 0 && server_alive(), "the server starts again with job records (%s)",
              k ? "the backfill done" : "the backfill to do");
        CHECK(log_count("linked from the kept job records", NULL) == before + !k, "the backfill ran %s", k ? "no more" : "again");
        v = get("datasets.describe", "name", "sa-d");
        CHECK(v && has_str(nmzp_get(v, "models"), "sa"), "sa-d trained sa (its \"models\")");
        nmzp_val_free(v);
        v = get("jobs.status", "id", id);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "the job record read back");
        nmzp_val_free(v);
    }
}

/* (round 6a) the new operations and keys: tokenize, the vocabulary's listing and review, a model's kind and context,
 * predict's "top", a batch paused after its running stage and resumed, a plan item's whole version, a project's use by
 * kind and last use, each validation dataset's loss, and the capabilities that say so */
static int has_capability(const char *cap) {
    nmzp_val *v = get("server.capabilities", NULL, NULL);
    const nmzp_val *caps = nmzp_get(v, "capabilities");
    size_t k;
    int has = 0;
    for (k = 0; caps && k < caps->n; k++)
        if (nmzp_str(caps->items[k]) && !strcmp(nmzp_str(caps->items[k]), cap)) has = 1;
    nmzp_val_free(v);
    return has;
}

static nmzp_val *vocab_remove(const char *text, int dry, long long version, nmzp_error *e) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, "models.vocab_remove");
    nmzp_mw_kstr(&r.w, "name", "r6-bpe");
    nmzp_mw_key(&r.w, "tokens");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, text);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "dry_run", dry);
    if (version > 0) nmzp_mw_kint(&r.w, "version", version);
    if (call(g_admin, &r, &v, e) != 0) {
        nmzp_val_free(v);
        return NULL;
    }
    return v;
}

static void t_round6a(void) {
    static const char *const bpe[] = {"text", "32", "16:embed", "16:heads=2", "280:out", "--vocab", "r6-text", "--bpe",
                                      "280", "--seed", "4", NULL};
    static const char *const caps[] = {"split-messages", "tokenize", "vocab-review", "model-summary", "batch-pause",
                                       "project-info", "val-per-file", "count-options", NULL};
    const char *sample = "the cat sat on the mat and the dog ate the bone";
    static char text[200 * 96], csv[200 * 24 + 32];
    char merged[256] = "", id[24], bid[32] = "";
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    size_t n = 0, k;
    long long count = -1, version = 0, ver2 = 0, mid = -1, total = 0;
    int i;
    printf("round 6a: tokenize, the vocabulary's review, kinds, top, a batch paused, projects, validations\n");
    for (i = 0; caps[i]; i++) CHECK(has_capability(caps[i]), "the capability %s", caps[i]);
    for (i = 0; i < 200; i++) n += (size_t)snprintf(text + n, sizeof text - n, "%s while the bird sang.\n", sample);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6-text", "text", text, n, NULL), "ok"), "upload r6-text");
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "r6-bpe");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 0; bpe[i]; i++) nmzp_mw_str(&r.w, bpe[i]);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(call(g_admin, &r, &v, &e) == 0, "a BPE model learned from the dataset r6-text: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    /* tokenize */
    begin(&r, "models.tokenize");
    nmzp_mw_kstr(&r.w, "name", "r6-bpe");
    nmzp_mw_kstr(&r.w, "text", sample);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.tokenize: %s", nmzp_error_message(&e));
    {
        const nmzp_val *toks = nmzp_get(v, "tokens"), *labels = nmzp_get(v, "labels");
        size_t idn = 0;
        nmzp_buf joined;
        nmzp_buf_init(&joined);
        nmzp_get_int(v, "count", &count);
        nmzp_bin(nmzp_get(v, "ids"), &idn);
        for (k = 0; toks && k < toks->n; k++) nmzp_buf_add(&joined, toks->items[k]->s, toks->items[k]->len);
        CHECK(count > 1 && count < (long long)strlen(sample) && idn == (size_t)count * 4 && toks && toks->n == (size_t)count &&
                  labels && labels->n == (size_t)count && joined.len == strlen(sample) &&
                  !memcmp(joined.data, sample, joined.len) && !strcmp(str_or(v, "tokenizer", ""), "bpe"),
              "%lld tokens, each its id, bytes and label; together the text", count);
        nmzp_buf_free(&joined);
    }
    nmzp_val_free(v);
    v = NULL;
    for (i = 0; i < 2; i++) { /* a special token's text: the token, or (special false) plain text */
        long long sp = -1;
        const unsigned char *ids;
        size_t idn = 0, q;
        int found = 0;
        begin(&r, "models.tokenize");
        nmzp_mw_kstr(&r.w, "name", "r6-bpe");
        nmzp_mw_kstr(&r.w, "text", "a<|endoftext|>b");
        if (i) nmzp_mw_kbool(&r.w, "special", 0);
        CHECK(call(g_admin, &r, &v, &e) == 0, "models.tokenize with a special token: %s", nmzp_error_message(&e));
        nmzp_int(nmzp_at(nmzp_get(v, "special_ids"), 0), &sp);
        ids = nmzp_bin(nmzp_get(v, "ids"), &idn);
        for (q = 0; ids && q + 4 <= idn; q += 4) {
            int32_t x;
            nmzp_i32_read(ids + q, 1, &x);
            found |= x == sp;
        }
        CHECK(sp >= 0 && found == !i, "<|endoftext|> %s (special %s)", found ? "is its token" : "is plain text",
              i ? "false" : "true");
        nmzp_val_free(v);
        v = NULL;
    }
    begin(&r, "models.tokenize");
    nmzp_mw_kstr(&r.w, "name", "it-xor");
    nmzp_mw_kstr(&r.w, "text", "x");
    CHECK(call(g_admin, &r, &v, &e) == 1 && e.code == NMZP_E_INVALID_ARGUMENT && !strchr(nmzp_error_message(&e), '_'),
          "a model that reads no text: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* the listing: a page, then the merged tokens from 256 on */
    begin(&r, "models.vocab");
    nmzp_mw_kstr(&r.w, "name", "r6-bpe");
    nmzp_mw_kint(&r.w, "limit", 100);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.vocab: %s", nmzp_error_message(&e));
    {
        int ed = 0;
        long long target = 0;
        nmzp_get_int(v, "size", &total);
        nmzp_get_int(v, "target", &target);
        nmzp_get_bool(v, "editable", &ed);
        nmzp_get_int(v, "version", &version);
        CHECK(total == 280 && target == 280 && nmzp_get(v, "items") && nmzp_get(v, "items")->n == 100 &&
                  !strcmp(str_or(v, "next", ""), "100") && ed &&
                  !strcmp(str_or(nmzp_get(v, "source"), "dataset", ""), "r6-text") && nmzp_get(v, "rules"),
              "280 tokens, a page of 100, learned from r6-text, reviewable (%lld, %s)", total, str_or(v, "why_not", ""));
    }
    nmzp_val_free(v);
    v = NULL;
    begin(&r, "models.vocab");
    nmzp_mw_kstr(&r.w, "name", "r6-bpe");
    nmzp_mw_kstr(&r.w, "cursor", "256");
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.vocab from 256: %s", nmzp_error_message(&e));
    {
        const nmzp_val *items = nmzp_get(v, "items");
        for (k = 0; items && k < items->n && !merged[0]; k++) {
            const nmzp_val *it = items->items[k];
            int req_ = 0, sp = 0;
            nmzp_get_bool(it, "required", &req_);
            nmzp_get_bool(it, "special", &sp);
            if (nmzp_get(it, "merge") && nmzp_get(it, "merge")->n == 2 && !req_ && !sp && nmzp_get_str(it, "text") &&
                strlen(nmzp_get_str(it, "text")) < sizeof merged) {
                snprintf(merged, sizeof merged, "%s", nmzp_get_str(it, "text"));
                nmzp_get_int(it, "id", &mid);
            }
        }
        CHECK(merged[0] && mid >= 256, "a merged token in the listing: '%s' (%lld), its two parts", merged, mid);
    }
    nmzp_val_free(v);
    v = NULL;
    /* the review: a dry run, a stale version refused, the removal (a new version, the places filled again) */
    if (merged[0]) {
        long long cnt = 0, size = 0;
        int asked = 0;
        v = vocab_remove(merged, 1, 0, &e);
        CHECK(v != NULL, "a dry run: %s", nmzp_error_message(&e));
        nmzp_get_int(v, "count", &cnt);
        for (k = 0; nmzp_get(v, "remove") && k < nmzp_get(v, "remove")->n; k++) {
            long long x = -1;
            int a = 0;
            nmzp_get_int(nmzp_get(v, "remove")->items[k], "id", &x);
            nmzp_get_bool(nmzp_get(v, "remove")->items[k], "asked", &a);
            if (x == mid && a) asked = 1;
        }
        nmzp_get_int(v, "version", &ver2);
        CHECK(cnt >= 1 && asked && ver2 == version, "the dry run lists %lld token(s) that would go, '%s' among them", cnt,
              merged);
        nmzp_val_free(v);
        v = vocab_remove(merged, 0, version + 5, &e);
        CHECK(!v && e.code == NMZP_E_CONFLICT, "a removal for another version: refused (%s)", nmzp_error_message(&e));
        nmzp_val_free(v);
        nmzp_error_clear(&e);
        v = vocab_remove(merged, 0, version, &e);
        CHECK(v != NULL, "the removal: %s", nmzp_error_message(&e));
        nmzp_get_int(v, "size", &size);
        nmzp_get_int(nmzp_get(v, "model"), "version", &ver2);
        CHECK(size == 280 && ver2 == version + 1 && nmzp_get(v, "added") && nmzp_get(v, "added")->n >= (size_t)cnt,
              "back to 280 tokens, %lu added, a new version (%lld)", nmzp_get(v, "added") ? (unsigned long)nmzp_get(v, "added")->n : 0UL, ver2);
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        begin(&r, "models.vocab"); /* the listing says what was removed */
        nmzp_mw_kstr(&r.w, "name", "r6-bpe");
        nmzp_mw_kint(&r.w, "limit", 1);
        CHECK(call(g_admin, &r, &v, &e) == 0, "models.vocab after the removal: %s", nmzp_error_message(&e));
        {
            const nmzp_val *rt = nmzp_get(v, "removed_tokens");
            long long rm = 0;
            int seen = 0;
            nmzp_get_int(nmzp_get(v, "source") ? v : NULL, "removed", &rm);
            for (k = 0; rt && k < rt->n; k++)
                if (rt->items[k]->len == strlen(merged) && !memcmp(rt->items[k]->s, merged, rt->items[k]->len)) seen = 1;
            CHECK(seen && rm == (long long)rt->n && rm >= 1, "'%s' among the %lld removed tokens it lists", merged, rm);
        }
        nmzp_val_free(v);
        v = NULL;
    }
    /* the list's kind and context */
    v = get("models.list", NULL, NULL);
    {
        const nmzp_val *it = named_in(v, "items", "r6-bpe"), *x = named_in(v, "items", "it-xor");
        long long ctx = -1;
        nmzp_get_int(it, "context", &ctx);
        CHECK(it && !strcmp(str_or(it, "kind", ""), "text") && ctx > 0 && x && str_or(x, "kind", NULL) &&
                  !nmzp_get(x, "context"),
              "models.list: r6-bpe a %s model of context %lld; it-xor a %s one, without context", str_or(it, "kind", "?"),
              ctx, str_or(x, "kind", "?"));
    }
    nmzp_val_free(v);
    v = NULL;
    /* predict's top */
    for (i = 0; i < 2; i++) {
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", "r6-bpe");
        nmzp_mw_kstr(&r.w, "text", sample);
        nmzp_mw_kint(&r.w, "top", i ? 0 : 3);
        if (!i)
            CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get(v, "next") && nmzp_get(v, "next")->n == 3,
                  "predict top 3: three next tokens (%s)", nmzp_error_message(&e));
        else
            CHECK(call(g_admin, &r, &v, &e) == 1 && e.code == NMZP_E_BAD_REQUEST, "top 0: refused (%s)",
                  nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
    }
    /* trained: the review is refused, before anything is asked */
    {
        CHECK(!strcmp(train_on("r6-bpe", "r6-text", NULL, NULL, 1, id, sizeof id), "succeeded"), "r6-bpe trains an epoch");
        v = vocab_remove(merged[0] ? merged : "the", 1, 0, &e);
        CHECK(!v && e.code == NMZP_E_CONFLICT && strstr(nmzp_error_message(&e), "trained"),
              "a dry run on a trained model: refused (%s)", nmzp_error_message(&e));
        nmzp_val_free(v);
        nmzp_error_clear(&e);
        begin(&r, "models.vocab");
        nmzp_mw_kstr(&r.w, "name", "r6-bpe");
        nmzp_mw_kint(&r.w, "limit", 1);
        v = NULL;
        {
            int ed = 1;
            CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get_bool(v, "editable", &ed) && !ed && nmzp_get_str(v, "why_not"),
                  "the listing says why not: %s", str_or(v, "why_not", "?"));
        }
        nmzp_val_free(v);
        v = NULL;
    }
    /* a plan paused after its running stage, resumed, cancelled; its items' whole versions */
    n = xor_rows(csv, sizeof csv, 200, 0);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6-plan", "csv", csv, n, NULL), "ok"), "upload r6-plan");
    mc_create("r6-plan", "2", "4:tanh", "1:sigmoid", NULL);
    {
        static const char *const big[] = {"--epochs", "10000", "--batch", "1", "--target-loss", "0", NULL};
        const nmzp_val *items, *paused;
        long long bp = -1;
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "r6-plan");
        nmzp_mw_kstr(&r.w, "dataset", "r6-plan");
        nmzp_mw_kbool(&r.w, "split", 1);
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        for (i = 0; big[i]; i++) nmzp_mw_str(&r.w, big[i]);
        nmzp_mw_end_arr(&r.w);
        CHECK(call(g_admin, &r, &v, &e) == 0, "a plan of long stages: %s", nmzp_error_message(&e));
        items = nmzp_get(nmzp_get(v, "plan"), "items");
        snprintf(bid, sizeof bid, "%s", str_or(nmzp_get(v, "plan"), "batch", ""));
        CHECK(items && items->n >= 3 && !strcmp(str_or(items->items[0], "version", ""), "r6-plan@stage1") &&
                  !strcmp(str_or(items->items[1], "version", ""), "r6-plan@stage2"),
              "its items name their versions whole: %s, ...", items && items->n ? str_or(items->items[0], "version", "?") : "?");
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "batches.pause");
        nmzp_mw_kstr(&r.w, "id", bid);
        CHECK(call(g_admin, &r, &v, &e) == 0, "batches.pause: %s", nmzp_error_message(&e));
        paused = nmzp_get(v, "paused");
        nmzp_get_int(nmzp_get(v, "batch"), "paused", &bp);
        CHECK(paused && paused->n >= 2 && bp == (long long)paused->n, "%lu waiting stages paused, the batch says %lld",
              paused ? (unsigned long)paused->n : 0UL, bp);
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "batches.pause");
        nmzp_mw_kstr(&r.w, "id", bid);
        CHECK(call(g_admin, &r, &v, &e) == 1 && e.code == NMZP_E_CONFLICT, "paused again: refused (%s)", nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        begin(&r, "batches.resume");
        nmzp_mw_kstr(&r.w, "id", bid);
        CHECK(call(g_admin, &r, &v, &e) == 0 && nmzp_get(v, "resumed") && nmzp_get(v, "resumed")->n >= 2,
              "batches.resume: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "batches.cancel");
        nmzp_mw_kstr(&r.w, "id", bid);
        CHECK(!strcmp(result(g_admin, &r), "ok"), "the plan cancelled");
    }
    /* a project's use by kind, and its last use */
    v = get("projects.describe", NULL, NULL);
    {
        long long lu = 0, models = -1;
        nmzp_get_int(v, "last_used", &lu);
        nmzp_get_int(nmzp_get(v, "usage_detail"), "models", &models);
        CHECK(lu > 0 && models > 0 && nmzp_get(v, "description"), "the project: %lld bytes of models, last used %lld", models,
              lu);
    }
    nmzp_val_free(v);
    v = NULL;
    /* each validation dataset's loss, from the one pass */
    n = xor_rows(csv, sizeof csv, 40, 0);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6-v1", "csv", csv, n, NULL), "ok"), "upload r6-v1");
    n = xor_rows(csv, sizeof csv, 24, 1);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6-v2", "csv", csv, n, NULL), "ok"), "upload r6-v2");
    mc_create("r6-val", "2", "4:tanh", "1:sigmoid", NULL);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "r6-val");
    nmzp_mw_kstr(&r.w, "dataset", "r6-plan");
    nmzp_mw_key(&r.w, "validations");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "r6-v1");
    nmzp_mw_str(&r.w, "r6-v2");
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kint(&r.w, "health_rows", 8);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, id, sizeof id, "a job with two validation datasets");
    nmzp_val_free(job_end(id));
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    nmzp_mw_kbool(&r.w, "history", 1);
    CHECK(call(g_admin, &r, &v, &e) == 0, "its status: %s", nmzp_error_message(&e));
    {
        const nmzp_val *pv = nmzp_get(nmzp_get(v, "progress"), "val_losses"), *rv = nmzp_get(nmzp_get(v, "result"), "val_losses");
        const nmzp_val *h = nmzp_get(v, "history");
        int epochs = 0;
        double a = NAN, b = NAN;
        for (k = 0; h && k < h->n; k++)
            if (nmzp_get(h->items[k], "val_losses") && nmzp_get(h->items[k], "val_losses")->n == 2) epochs++;
        nmzp_num(nmzp_at(pv, 0), &a);
        nmzp_num(nmzp_at(pv, 1), &b);
        CHECK(!strcmp(str_or(v, "state", ""), "succeeded") && pv && pv->n == 2 && rv && rv->n == 2 && epochs == 2 &&
                  isfinite(a) && isfinite(b),
              "each validation dataset's loss: %g and %g (2 epochs of history with both, and the result)", a, b);
    }
    nmzp_val_free(v);
    v = NULL;
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "r6-val");
    nmzp_mw_kstr(&r.w, "dataset", "r6-plan");
    nmzp_mw_kint(&r.w, "health_rows", 0);
    CHECK(call(g_admin, &r, &v, &e) == 1 && e.code == NMZP_E_BAD_REQUEST, "health_rows 0: refused (%s)",
          nmzp_error_message(&e));
    nmzp_val_free(v);
    nmzp_error_clear(&e);
}

/* (round 6a) the sample events of a subscription: their count, and whether one held U+FFFD */
typedef struct sample_seen {
    int samples, replaced;
} sample_seen;

static int count_samples(void *user, const char *event, long long seq, const nmzp_val *data) {
    sample_seen *s = user;
    const char *t = nmzp_get_str(data, "text");
    (void)seq;
    if (!strcmp(event, "sample")) {
        s->samples++;
        if (t && strstr(t, "\xef\xbf\xbd")) s->replaced = 1;
    }
    return 0;
}

/* (round 6a) a job's answers and events, read whole and valid: its status, the list, a subscription (0 = all read) */
static int job_reads(const char *id, sample_seen *seen, int *replaced_in_status) {
    req r;
    nmzp_val *v = NULL, *head = NULL;
    nmzp_error e = {0};
    nmzp_client c;
    int ok = 1, rc;
    const nmzp_val *texts;
    size_t k;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    nmzp_mw_kbool(&r.w, "history", 1);
    ok &= call(g_admin, &r, &v, &e) == 0;
    texts = nmzp_get(nmzp_get(v, "sample"), "texts");
    *replaced_in_status = 0;
    for (k = 0; texts && k < texts->n; k++)
        if (str_or(texts->items[k], "text", NULL) && strstr(str_or(texts->items[k], "text", ""), "\xef\xbf\xbd"))
            *replaced_in_status = 1;
    ok &= texts && texts->n > 0;
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.list");
    if (call(g_admin, &r, &v, &e) != 0) {
        fprintf(stderr, "  jobs.list: %s\n", nmzp_error_message(&e));
        ok = 0;
    } else {
        const nmzp_val *items = nmzp_get(v, "items");
        int found = 0;
        for (k = 0; items && k < items->n; k++) found |= !strcmp(str_or(items->items[k], "id", ""), id);
        ok &= found;
    }
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.subscribe");
    nmzp_mw_kstr(&r.w, "id", id);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    c.timeout_ms = 60000;
    memset(seen, 0, sizeof *seen);
    rc = nmzp_call_events(&c, &r.b, &head, count_samples, seen, &e);
    ok &= rc == 0 && seen->samples > 0;
    if (rc) fprintf(stderr, "  subscription: %s\n", nmzp_error_message(&e));
    nmzp_val_free(head);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    nmzp_error_clear(&e);
    return ok ? 0 : -1;
}

/* (round 6a) a BPE model's --sample: its texts can stop inside a character (nmz_net_generate's tokens are bytes):
 * every answer, event and record is valid UTF-8 (each bad sequence as U+FFFD), and so are a record and events kept
 * with bad bytes by a server before this one, after a restart */
static void t_sample_utf8(void) {
    static const char *const bpe[] = {"text", "32", "16:embed", "16:heads=2", "280:out", "--vocab", "r6-text", "--bpe",
                                      "280", "--seed", "5", NULL};
    char id[24] = "", jobs[1100], path[1200], name[48], *text;
    size_t len;
    sample_seen seen;
    int rs = 0, i;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    printf("round 6a: a BPE model's samples, valid UTF-8 however they end\n");
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", "r6-smp");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 0; bpe[i]; i++) nmzp_mw_str(&r.w, bpe[i]);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(call(g_admin, &r, &v, &e) == 0, "a BPE model r6-smp: %s", nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.train");
    nmzp_mw_kstr(&r.w, "model", "r6-smp");
    nmzp_mw_kstr(&r.w, "dataset", "r6-text");
    nmzp_mw_kstr(&r.w, "sample", "hello");
    nmzp_mw_kint(&r.w, "sample_length", 40);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "--epochs");
    nmzp_mw_str(&r.w, "2");
    nmzp_mw_end_arr(&r.w);
    submit_req(&r, id, sizeof id, "a BPE job with --sample");
    v = id[0] ? job_end(id) : NULL;
    CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "it succeeds (%s)", v ? str_or(v, "state", "?") : "none");
    nmzp_val_free(v);
    v = NULL;
    CHECK(id[0] && job_reads(id, &seen, &rs) == 0, "its status, the list and its events are read whole (%d samples)",
          seen.samples);
    if (!id[0]) return;
    /* a record and an event kept with bad bytes (as a server before this one wrote them): read after a restart */
    proc_stop(&g_proc);
    path_in(jobs, sizeof jobs, "jobs");
    snprintf(name, sizeof name, "%s.json", id);
    plat_join(path, sizeof path, jobs, name);
    text = plat_read_file(path, SIZE_MAX, &len);
    {
        char *at = text ? strstr(text, "\"texts\"") : NULL, *q = at ? strstr(at, "\"text\":\"") : NULL;
        if (!at) q = text ? strstr(text, "\"samples\"") : NULL, q = q ? strstr(q, "\"text\":\"") : NULL;
        CHECK(q != NULL, "the job's record holds its samples");
        if (q) { /* its first text: "ab" then a character cut short */
            char *end = strchr(q + 8, '"');
            if (end) {
                size_t pre = (size_t)(q + 8 - text), post = len - (size_t)(end - text);
                char *o = malloc(pre + 4 + post + 1);
                if (o) {
                    memcpy(o, text, pre);
                    memcpy(o + pre, "ab\xe4\xb8", 4);
                    memcpy(o + pre + 4, end, post);
                    o[pre + 4 + post] = '\0';
                    plat_write_file(path, o, pre + 4 + post);
                    free(o);
                }
            }
        }
    }
    free(text);
    snprintf(name, sizeof name, "%s.events", id);
    plat_join(path, sizeof path, jobs, name);
    text = plat_read_file(path, SIZE_MAX, &len);
    if (text) { /* one more sample event, its text cut inside a character: {"epoch": 3, "text": "a\xe4"} */
        long long last = 0;
        const char *line = text;
        char add[128];
        while (line && *line) {
            long long x = atoll(line);
            if (x > last) last = x;
            line = strchr(line, '\n');
            if (line) line++;
        }
        snprintf(add, sizeof add, "%s%lld sample 82a565706f636803a474657874a261e4\n",
                 len && text[len - 1] != '\n' ? "\n" : "", last + 1);
        {
            char *o = malloc(len + strlen(add) + 1);
            if (o) {
                memcpy(o, text, len);
                memcpy(o + len, add, strlen(add) + 1);
                plat_write_file(path, o, len + strlen(add));
                free(o);
            }
        }
    }
    CHECK(text != NULL, "the job's events file");
    free(text);
    CHECK(start_server(NULL, NULL) == 0, "the server starts again");
    CHECK(job_reads(id, &seen, &rs) == 0 && rs && seen.replaced,
          "the kept bad bytes are sent as U+FFFD: its status, the list and its events read whole (%d samples)",
          seen.samples);
}

/* (round 6b, capability predict-ids) step-by-step generation: models.predict over a text, then over the answer's
 * ids with a chosen unit appended, for a BPE Transformer, a character Transformer and a character LSTM; each list
 * the library's own on the model's file (as the program's local models give it); an id out of range, an empty
 * sequence or text (after the model's end of a text; refused for a model with none), top past the vocabulary, a sequence past the context, special tokens, and the keys round-4a clients
 * read */
static nmzp_val *predict_step(const char *name, const char *text, const int32_t *ids, size_t n, long long top,
                              int special, nmzp_error *e) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, "models.predict");
    nmzp_mw_kstr(&r.w, "name", name);
    if (text) nmzp_mw_kstr(&r.w, "text", text);
    if (ids) {
        nmzp_mw_key(&r.w, "ids");
        nmzp_mw_i32(&r.w, ids, n);
    }
    if (top > 0) nmzp_mw_kint(&r.w, "top", top);
    if (special) nmzp_mw_kbool(&r.w, "special", 1);
    if (call(g_admin, &r, &v, e) != 0) {
        nmzp_val_free(v);
        return NULL;
    }
    return v;
}

/* the model's file, downloaded and read (NULL: it could not be) */
static nmz_net *downloaded_net(const char *name) {
    nmzp_buf file;
    nmzp_val *head = NULL;
    char p[1100];
    FILE *f;
    nmz_net *net = NULL;
    nmzp_buf_init(&file);
    if (download_to(name, 1, &file, &head) == 0) {
        path_in(p, sizeof p, "it-r6b.nmz");
        if ((f = fopen(p, "wb")) != NULL) {
            fwrite(file.data, 1, file.len, f);
            fclose(f);
        }
        if (nmz_net_load(&net, p) != NMZ_OK) net = NULL;
        remove(p);
    }
    nmzp_val_free(head);
    nmzp_buf_free(&file);
    return net;
}

/* the answer's ids (malloc'd, *n of them; NULL when it has none) */
static int32_t *answer_ids(const nmzp_val *v, size_t *n) {
    size_t nb = 0;
    const unsigned char *b = nmzp_bin(nmzp_get(v, "ids"), &nb);
    int32_t *ids;
    *n = 0;
    if (!b || nb % 4 || !(ids = malloc(nb + 4))) return NULL;
    nmzp_i32_read(b, nb / 4, ids);
    *n = nb / 4;
    return ids;
}

/* 1 when the answer's next units are the library's after ids (the same ids in the same order, the same
 * probabilities, each unit's bytes and label as the library gives them, "char" or "token" as before); else 0 and why */
static int same_as_library(const nmzp_val *v, nmz_net *net, const int32_t *ids, size_t n, long long top, char *why,
                           size_t wn) {
    const nmzp_val *nx = nmzp_get(v, "next");
    nmz_next_unit *u = NULL;
    int64_t m = 0, k;
    int *iv = malloc((n ? n : 1) * sizeof *iv), ok = 1;
    size_t i;
    snprintf(why, wn, "ok");
    if (!iv) return 0;
    for (i = 0; i < n; i++) iv[i] = ids[i];
    if (nmz_net_next_units(net, iv, (int64_t)n, top, &u, &m) != NMZ_OK) {
        snprintf(why, wn, "the library: %s", nmz_last_error());
        free(iv);
        return 0;
    }
    free(iv);
    if (!nx || (int64_t)nx->n != m) {
        snprintf(why, wn, "%lu next units, the library %lld", nx ? (unsigned long)nx->n : 0UL, (long long)m);
        ok = 0;
    }
    for (k = 0; ok && k < m; k++) {
        const nmzp_val *it = nx->items[k];
        long long id = -1;
        double p = -1;
        size_t bl = 0, ll = nmz_net_unit_label_size(net, u[k].id, 0);
        const unsigned char *b = nmzp_bin(nmzp_get(it, "bytes"), &bl);
        unsigned char lb[64];
        char *lab = malloc(ll ? ll : 1);
        const char *shown = nmzp_get_str(it, nmz_net_vocab(net) ? "char" : "token");
        if (lab) nmz_net_unit_label(net, u[k].id, 0, lab, ll ? ll : 1);
        nmzp_get_int(it, "id", &id);
        nmzp_get_num(it, "p", &p);
        if (id != u[k].id || fabs(p - u[k].p) > 1e-6) {
            snprintf(why, wn, "unit %lld: id %lld p %g, the library's %d %g", (long long)k, id, p, u[k].id, u[k].p);
            ok = 0;
        } else if (!b || bl != nmz_net_unit_bytes(net, u[k].id, lb, sizeof lb) || (bl <= sizeof lb && memcmp(b, lb, bl))) {
            snprintf(why, wn, "unit %lld (id %lld): its bytes are not the unit's", (long long)k, id);
            ok = 0;
        } else if (!lab || !nmzp_get_str(it, "label") || strcmp(nmzp_get_str(it, "label"), lab)) {
            snprintf(why, wn, "unit %lld: label '%s', the library's '%s'", (long long)k, str_or(it, "label", "(none)"),
                     lab ? lab : "?");
            ok = 0;
        } else if (!shown || (nmz_net_vocab(net) ? (strlen(shown) != bl || memcmp(shown, b, bl)) : strcmp(shown, lab) != 0)) {
            snprintf(why, wn, "unit %lld: no \"%s\" as round-4a clients read it", (long long)k,
                     nmz_net_vocab(net) ? "char" : "token");
            ok = 0;
        }
        free(lab);
    }
    free(u);
    return ok;
}

/* models.vocab_remove of one token of a model (not a dry run), its answer (NULL: refused, e) */
static nmzp_val *vocab_remove_of(const char *name, const char *token, nmzp_error *e) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, "models.vocab_remove");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "tokens");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, token);
    nmzp_mw_end_arr(&r.w);
    if (call(g_admin, &r, &v, e) != 0) {
        nmzp_val_free(v);
        return NULL;
    }
    return v;
}

static void t_round6b(void) {
    static const char *const models[3][12] = {
        {"text", "16", "16:embed", "16:heads=2", "280:out", "--vocab", "r6b-text", "--bpe", "280", "--seed", "4", NULL},
        {"text", "8", "16:embed", "16:heads=2", "96:out", "--seed", "2", NULL},
        {"text", "16", "8:embed", "16:lstm", "96:out", "--seed", "3", NULL}};
    static const char *const names[3] = {"r6b-bpe", "r6b-chr", "r6b-lstm"};
    const char *sample = "the cat sat on the mat and the dog ate the bone";
    static char text[200 * 96];
    char why[256];
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    size_t n = 0, k;
    int i, mi;
    printf("round 6b: step-by-step generation (predict-ids)\n");
    CHECK(has_capability("predict-ids"), "the capability predict-ids");
    for (i = 0; i < 200; i++) n += (size_t)snprintf(text + n, sizeof text - n, "%s while the bird sang.\n", sample);
    CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6b-text", "text", text, n, NULL), "ok"), "upload r6b-text");
    for (mi = 0; mi < 3; mi++) {
        nmz_net *net;
        int32_t *seq = NULL;
        size_t ns = 0;
        int step, V;
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", names[mi]);
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        for (i = 0; models[mi][i]; i++) nmzp_mw_str(&r.w, models[mi][i]);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(call(g_admin, &r, &v, &e) == 0, "models.create %s: %s", names[mi], nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        net = downloaded_net(names[mi]);
        CHECK(net != NULL, "%s: its file, read by the library", names[mi]);
        if (!net) continue;
        V = nmz_net_unit_count(net);
        /* the prime as text: its ids are the library's encoding of it */
        v = predict_step(names[mi], "the cat", NULL, 0, 5, 0, &e);
        CHECK(v != NULL, "%s: predict a text: %s", names[mi], nmzp_error_message(&e));
        seq = v ? answer_ids(v, &ns) : NULL;
        {
            int *enc = NULL;
            int64_t ne = 0;
            int same = seq && nmz_net_encode(net, "the cat", 7, &enc, &ne, NULL) == NMZ_OK && (size_t)ne == ns;
            for (k = 0; same && k < ns; k++) same = enc[k] == seq[k];
            free(enc);
            CHECK(same && v && !strcmp(str_or(v, "text", ""), "the cat"), "%s: the answer's ids are the text's (%lu)",
                  names[mi], (unsigned long)ns);
        }
        CHECK(v && seq && same_as_library(v, net, seq, ns, 5, why, sizeof why), "%s, \"the cat\": %s", names[mi], why);
        /* step by step: each time the ids sent back with a unit of the list appended */
        for (step = 0; v && seq && step < 4; step++) {
            const nmzp_val *nx = nmzp_get(v, "next");
            long long id = -1;
            int32_t *grown = realloc(seq, (ns + 1) * sizeof *seq), *back;
            size_t nb = 0;
            if (!grown) break;
            seq = grown;
            nmzp_get_int(nx && nx->n ? nx->items[(size_t)step % nx->n] : NULL, "id", &id);
            seq[ns++] = (int32_t)id;
            nmzp_val_free(v);
            v = predict_step(names[mi], NULL, seq, ns, 5, 0, &e);
            CHECK(v != NULL, "%s, step %d: predict ids: %s", names[mi], step + 1, nmzp_error_message(&e));
            back = v ? answer_ids(v, &nb) : NULL;
            CHECK(back && nb == ns && !memcmp(back, seq, ns * sizeof *seq) && !nmzp_get(v, "text"),
                  "%s, step %d: the answer's ids are those sent (%lu of %lu)", names[mi], step + 1, (unsigned long)nb,
                  (unsigned long)ns);
            free(back);
            CHECK(v && same_as_library(v, net, seq, ns, 5, why, sizeof why), "%s, step %d: %s", names[mi], step + 1, why);
        }
        nmzp_val_free(v);
        v = NULL;
        /* top past the vocabulary: every unit once */
        v = seq ? predict_step(names[mi], NULL, seq, ns, 100000, 0, &e) : NULL;
        CHECK(v && nmzp_get(v, "next") && (int)nmzp_get(v, "next")->n == V &&
                  same_as_library(v, net, seq, ns, 100000, why, sizeof why),
              "%s: top 100000 gives all %d units (%s %s)", names[mi], V, nmzp_error_message(&e), why);
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        /* refusals: an id out of range (V and -1), an empty sequence, ids of 6 bytes, text and ids both */
        for (i = 0; seq && i < 2; i++) {
            int32_t keep = seq[0];
            seq[0] = i ? -1 : V;
            v = predict_step(names[mi], NULL, seq, ns, 5, 0, &e);
            CHECK(!v && e.code == NMZP_E_INVALID_ARGUMENT && strstr(nmzp_error_message(&e), "is not in the model's") &&
                      !strchr(nmzp_error_message(&e), '_'),
                  "%s: an id of %d: refused (%s)", names[mi], seq[0], nmzp_error_message(&e));
            seq[0] = keep;
            nmzp_val_free(v);
            v = NULL;
            nmzp_error_clear(&e);
        }
        for (i = 0; i < 2; i++) { /* an empty sequence or text: it begins after the model's end of a text */
            int32_t end = (int32_t)nmz_net_end_unit(net), *back;
            size_t nb = 0;
            v = i ? predict_step(names[mi], "", NULL, 0, 5, 0, &e)
                  : predict_step(names[mi], NULL, seq ? seq : (int32_t *)&V, 0, 5, 0, &e);
            back = v ? answer_ids(v, &nb) : NULL;
            CHECK(end >= 0 && back && nb == 1 && back[0] == end && same_as_library(v, net, &end, 1, 5, why, sizeof why) &&
                      (!i || !strcmp(str_or(v, "text", "?"), "")),
                  "%s: an empty %s begins after the end of a text (%d): %s %s", names[mi], i ? "text" : "sequence", end,
                  nmzp_error_message(&e), why);
            free(back);
            nmzp_val_free(v);
            v = NULL;
            nmzp_error_clear(&e);
        }
        begin(&r, "models.predict");
        nmzp_mw_kstr(&r.w, "name", names[mi]);
        nmzp_mw_key(&r.w, "ids");
        nmzp_mw_bin(&r.w, "abcdef", 6);
        CHECK(call(g_admin, &r, &v, &e) == 1 && e.code == NMZP_E_INVALID_ARGUMENT, "%s: ids of 6 bytes: refused (%s)",
              names[mi], nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        v = seq ? predict_step(names[mi], "the", seq, ns, 5, 0, &e) : NULL;
        CHECK(!v && e.code == NMZP_E_BAD_REQUEST, "%s: text and ids both: refused (%s)", names[mi], nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        free(seq);
        seq = NULL;
        /* a sequence past the context (16, 8; the LSTM has none): the library's list, the last window's */
        {
            int *enc = NULL;
            int64_t ne = 0;
            int64_t ctx = nmz_net_context_length(net);
            if (nmz_net_encode(net, text, 2000, &enc, &ne, NULL) == NMZ_OK && ne > 0 &&
                (seq = malloc((size_t)ne * sizeof *seq)) != NULL) {
                for (k = 0; k < (size_t)ne; k++) seq[k] = enc[k];
                v = predict_step(names[mi], NULL, seq, (size_t)ne, 5, 0, &e);
                CHECK(v && same_as_library(v, net, seq, (size_t)ne, 5, why, sizeof why),
                      "%s: %lld ids past the context of %lld: %s %s", names[mi], (long long)ne, (long long)ctx,
                      nmzp_error_message(&e), why);
                if (v && ctx > 0 && ne > ctx) {
                    nmzp_val *w2 = predict_step(names[mi], NULL, seq + ne - ctx, (size_t)ctx, 5, 0, &e);
                    const nmzp_val *a = nmzp_get(v, "next"), *b = nmzp_get(w2, "next");
                    int same = a && b && a->n == b->n;
                    for (k = 0; same && k < a->n; k++) {
                        long long x = -1, y = -2;
                        double px = -1, py = -2;
                        nmzp_get_int(a->items[k], "id", &x);
                        nmzp_get_int(b->items[k], "id", &y);
                        nmzp_get_num(a->items[k], "p", &px);
                        nmzp_get_num(b->items[k], "p", &py);
                        same = x == y && px == py;
                    }
                    CHECK(same, "%s: %lld ids and their last %lld give the same list", names[mi], (long long)ne,
                          (long long)ctx);
                    nmzp_val_free(w2);
                }
                nmzp_val_free(v);
                v = NULL;
                nmzp_error_clear(&e);
                free(seq);
                seq = NULL;
            }
            free(enc);
        }
        if (mi == 0) { /* BPE: a special token's text, read as the token with "special", as text without */
            int b2;
            int eot = nmz_bpe_find(nmz_net_tokenizer(net), "<|endoftext|>");
            for (b2 = 0; b2 < 2; b2++) {
                int found = 0;
                v = predict_step(names[mi], "a<|endoftext|>b", NULL, 0, 3, !b2, &e);
                seq = v ? answer_ids(v, &ns) : NULL;
                for (k = 0; seq && k < ns; k++) found |= seq[k] == eot;
                CHECK(v && eot >= 0 && found == !b2, "<|endoftext|> %s with special %s", found ? "is its token" : "is text",
                      b2 ? "false" : "true");
                free(seq);
                seq = NULL;
                nmzp_val_free(v);
                v = NULL;
            }
        }
        nmz_net_free(net);
    }
    { /* the stored model's revision: the same across predicts, another after a vocab_remove or an upload */
        char rev[3][96] = {"", "", ""};
        int32_t one = 1;
        for (i = 0; i < 2; i++) {
            v = predict_step("r6b-bpe", NULL, &one, 1, 2, 0, &e);
            snprintf(rev[i], sizeof rev[i], "%s", str_or(v, "revision", ""));
            nmzp_val_free(v);
            v = NULL;
            nmzp_error_clear(&e);
        }
        CHECK(rev[0][0] && !strcmp(rev[0], rev[1]), "r6b-bpe: the same revision in two predicts ('%s', '%s')", rev[0], rev[1]);
        v = vocab_remove_of("r6b-bpe", " the", &e);
        CHECK(v != NULL, "vocab_remove on r6b-bpe: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        nmzp_error_clear(&e);
        v = predict_step("r6b-bpe", NULL, &one, 1, 2, 0, &e);
        snprintf(rev[2], sizeof rev[2], "%s", str_or(v, "revision", ""));
        nmzp_val_free(v);
        v = NULL;
        CHECK(rev[2][0] && strcmp(rev[2], rev[0]), "after a vocab_remove: another revision ('%s', before '%s')", rev[2],
              rev[0]);
        { /* an upload of the character model, changed */
            nmz_net *cn = downloaded_net("r6b-chr");
            char p[1100];
            size_t fn = 0;
            char *file = NULL;
            v = predict_step("r6b-chr", NULL, &one, 1, 2, 0, &e);
            snprintf(rev[0], sizeof rev[0], "%s", str_or(v, "revision", ""));
            nmzp_val_free(v);
            v = NULL;
            path_in(p, sizeof p, "it-r6b-up.nmz");
            if (cn) {
                int li = nmz_net_layer_count(cn) - 1;
                nmz_layer *l;
                while (li > 0 && !nmz_layer_param_count(nmz_net_layer(cn, li))) li--; /* the last layer with weights */
                l = nmz_net_layer(cn, li);
                for (k = 0; l && k < (size_t)nmz_layer_param_count(l); k++)
                    if (nmz_layer_param_value(l, (int)k)) nmz_layer_param_value(l, (int)k)->data[0] += 0.5f;
                if (nmz_net_save(cn, p) == NMZ_OK) file = plat_read_file(p, 1 << 28, &fn);
                nmz_net_free(cn);
                remove(p);
            }
            CHECK(file && !strcmp(upload(g_admin, "models.upload", "r6b-chr", NULL, file, fn, NULL), "ok"),
                  "r6b-chr uploaded, changed");
            free(file);
            v = predict_step("r6b-chr", NULL, &one, 1, 2, 0, &e);
            snprintf(rev[1], sizeof rev[1], "%s", str_or(v, "revision", ""));
            nmzp_val_free(v);
            v = NULL;
            CHECK(rev[0][0] && rev[1][0] && strcmp(rev[0], rev[1]), "after an upload: another revision ('%s', before '%s')",
                  rev[1], rev[0]);
        }
    }
    { /* a model with no end of a text (no line break in its vocabulary): an empty text or sequence is refused */
        static const char *const nonl[] = {"text", "8", "8:embed", "8:lstm", "4:out", "--vocab", "r6b-nonl", "--seed", "1", NULL};
        nmz_net *net;
        int32_t none = 0;
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6b-nonl", "text", "abc cab bca abc cab bca", 23, NULL), "ok"),
              "upload r6b-nonl");
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "r6b-nonl");
        nmzp_mw_key(&r.w, "args");
        nmzp_mw_arr(&r.w);
        for (i = 0; nonl[i]; i++) nmzp_mw_str(&r.w, nonl[i]);
        nmzp_mw_end_arr(&r.w);
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(call(g_admin, &r, &v, &e) == 0, "models.create r6b-nonl: %s", nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        net = downloaded_net("r6b-nonl");
        CHECK(net && nmz_net_end_unit(net) == -1, "r6b-nonl has no end of a text");
        nmz_net_free(net);
        for (i = 0; i < 2; i++) {
            v = i ? predict_step("r6b-nonl", "", NULL, 0, 3, 0, &e) : predict_step("r6b-nonl", NULL, &none, 0, 3, 0, &e);
            CHECK(!v && e.code == NMZP_E_INVALID_ARGUMENT && strstr(nmzp_error_message(&e), "no end of a text") &&
                      !strchr(nmzp_error_message(&e), '_'),
                  "an empty %s for a model with no end of a text: refused (%s)", i ? "text" : "sequence",
                  nmzp_error_message(&e));
            nmzp_val_free(v);
            v = NULL;
            nmzp_error_clear(&e);
        }
        v = predict_step("r6b-nonl", "cab", NULL, 0, 3, 0, &e); /* a text of its own: as any */
        CHECK(v && nmzp_get(v, "next") && nmzp_get(v, "next")->n == 3, "r6b-nonl predicts after a text (%s)",
              nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
    }
    /* a model that reads no text */
    {
        int32_t one = 0;
        v = predict_step("it-xor", NULL, &one, 1, 3, 0, &e);
        CHECK(!v && e.code == NMZP_E_INVALID_ARGUMENT, "ids for it-xor: refused (%s)", nmzp_error_message(&e));
        nmzp_val_free(v);
        nmzp_error_clear(&e);
    }
}

/* (round 6b) a text holding a 0x00 byte, whole: a BPE model made to write token 0 (the byte 0x00), uploaded;
 * models.generate's texts and a training job's samples keep their bytes past it (strlen stopped there) */
static void t_nul_texts(void) {
    nmz_net *net = downloaded_net("r6b-bpe");
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    char p[1100], id[24] = "";
    int found = 0, i, k;
    const nmzp_val *tx;
    printf("round 6b: generated texts with a 0x00 byte, whole\n");
    CHECK(net != NULL, "r6b-bpe read");
    if (!net) return;
    for (i = nmz_net_layer_count(net) - 1; i >= 0 && !found; i--) { /* the output's bias: token 0 all but certain */
        nmz_layer *l = nmz_net_layer(net, i);
        for (k = 0; k < nmz_layer_param_count(l) && !found; k++) {
            nmz_tensor *b = nmz_layer_param_value(l, k);
            if (!strcmp(nmz_layer_param_name(l, k), "b") && b && (int64_t)b->size == nmz_net_unit_count(net)) {
                b->data[0] = 200.0f;
                found = 1;
            }
        }
    }
    CHECK(found, "r6b-bpe has an output bias");
    path_in(p, sizeof p, "it-r6b-nul.nmz");
    CHECK(nmz_net_save(net, p) == NMZ_OK, "saved: %s", nmz_last_error());
    nmz_net_free(net);
    {
        size_t n = 0;
        char *file = plat_read_file(p, 1 << 28, &n);
        CHECK(file && !strcmp(upload(g_admin, "models.upload", "r6b-nul", NULL, file, n, NULL), "ok"), "r6b-nul uploaded");
        free(file);
        remove(p);
    }
    begin(&r, "models.generate");
    nmzp_mw_kstr(&r.w, "name", "r6b-nul");
    nmzp_mw_kstr(&r.w, "prime", "the");
    nmzp_mw_kint(&r.w, "length", 5);
    nmzp_mw_kint(&r.w, "count", 2);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.generate r6b-nul: %s", nmzp_error_message(&e));
    tx = nmzp_get(v, "texts");
    for (k = 0; tx && k < (int)tx->n; k++)
        CHECK(tx->items[k]->len == 8 && !memcmp(tx->items[k]->s, "the\0\0\0\0\0", 8),
              "text %d: the prime and five 0x00 bytes, whole (%lu bytes)", k, (unsigned long)tx->items[k]->len);
    CHECK(tx && tx->n == 2, "two texts");
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    begin(&r, "jobs.train"); /* a sample after each epoch */
    nmzp_mw_kstr(&r.w, "model", "r6b-nul");
    nmzp_mw_kstr(&r.w, "dataset", "r6b-text");
    nmzp_mw_kstr(&r.w, "sample", "the");
    nmzp_mw_kint(&r.w, "sample_length", 4);
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", 1);
    nmzp_mw_kfloat(&r.w, "lr", 1e-6);
    nmzp_mw_end_map(&r.w);
    submit_req(&r, id, sizeof id, "an epoch of r6b-nul with a sample");
    v = job_end(id);
    tx = nmzp_get(nmzp_get(v, "sample"), "texts");
    {
        const nmzp_val *t0 = tx && tx->n ? nmzp_get(tx->items[0], "text") : NULL;
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && t0 && t0->len == 4 && !memcmp(t0->s, "\0\0\0\0", 4),
              "the job's sample: four 0x00 bytes, whole (%lu bytes, %s)", t0 ? (unsigned long)t0->len : 0UL,
              str_or(v, "state", "?"));
    }
    nmzp_val_free(v);
}

/* (round 6c) the network explorer on this server: models.stages as the library lists the downloaded model's
 * stages, models.stage_weights equal to its slices, models.stage_values equal to the library's values on it (the
 * same ids), a reader may ask; a training job's sample prime holding a 0x00 byte, whole across a restart; a chat
 * turn's prime with a 0x00 byte read whole (it was refused) */
static void t_round6c(void) {
    nmz_net *net = downloaded_net("r6b-bpe");
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    int hid = -1, last = -1, i, ok;
    char id[24] = "";
    printf("round 6c: the network explorer; a 0x00 byte in a job sample and a chat prime\n");
    CHECK(has_capability("explore"), "the capability explore");
    CHECK(net != NULL, "r6b-bpe read");
    if (!net) return;
    hid = nmz_net_stage_find(net, "block 1 \xC2\xB7 ffn hidden");
    last = nmz_net_stage_count(net) - 1;
    begin(&r, "models.stages");
    nmzp_mw_kstr(&r.w, "name", "r6b-bpe");
    CHECK(call(g_reader, &r, &v, &e) == 0, "models.stages as a reader: %s", nmzp_error_message(&e));
    {
        const nmzp_val *st = nmzp_get(v, "stages");
        ok = st && (int)st->n == nmz_net_stage_count(net);
        for (i = 0; ok && i < (int)st->n; i++) {
            nmz_stage s;
            long long u = -1, src = -2;
            ok = nmz_net_stage(net, i, &s) == NMZ_OK && nmzp_get_str(st->items[i], "name") &&
                 !strcmp(nmzp_get_str(st->items[i], "name"), s.name) && nmzp_get_int(st->items[i], "units", &u) &&
                 u == s.units && nmzp_get_int(st->items[i], "source", &src) && src == s.source;
        }
        CHECK(ok && hid > 0, "models.stages: the library's %d stages of the model, by name, units and source",
              nmz_net_stage_count(net));
    }
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    if (hid > 0) { /* the weights of ffn hidden: the downloaded model's, whole and a slice */
        nmz_stage s;
        float *w1, *w2, *b1, *b2;
        size_t nw;
        nmz_net_stage(net, hid, &s);
        nw = (size_t)(s.units * s.inputs);
        w1 = malloc(nw * sizeof *w1), w2 = malloc(nw * sizeof *w2), b1 = malloc((size_t)s.units * sizeof *b1),
        b2 = malloc((size_t)s.units * sizeof *b2);
        CHECK(w1 && w2 && b1 && b2 && nmz_net_stage_weights(net, hid, 0, s.units, 0, s.inputs, w1, b1) == NMZ_OK, "the library's slice");
        begin(&r, "models.stage_weights");
        nmzp_mw_kstr(&r.w, "name", "r6b-bpe");
        nmzp_mw_kint(&r.w, "stage", hid);
        nmzp_mw_kint(&r.w, "from", 0);
        nmzp_mw_kint(&r.w, "count", s.units);
        CHECK(call(g_reader, &r, &v, &e) == 0, "models.stage_weights: %s", nmzp_error_message(&e));
        {
            size_t lw = 0, lb = 0;
            const unsigned char *pw = nmzp_bin(nmzp_get(v, "weights"), &lw), *pb = nmzp_bin(nmzp_get(v, "bias"), &lb);
            if (pw && lw == 4 * nw) nmzp_f32_read(pw, nw, w2);
            if (pb && lb == 4 * (size_t)s.units) nmzp_f32_read(pb, (size_t)s.units, b2);
            CHECK(pw && lw == 4 * nw && pb && lb == 4 * (size_t)s.units && w1 && w2 && b1 && b2 &&
                      !memcmp(w1, w2, nw * sizeof *w1) && !memcmp(b1, b2, (size_t)s.units * sizeof *b1) &&
                      nmzp_get_str(v, "revision"),
                  "models.stage_weights: the model's weights and biases of ffn hidden, byte for byte (%zu bytes)", lw);
        }
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        free(w1), free(w2), free(b1), free(b2);
    }
    if (hid > 0) { /* the values of a text: the library's on the same ids */
        nmz_stage sh, sl;
        float z1[64], a1[300], z2[64], a2[300];
        size_t nb = 0;
        const unsigned char *bi;
        int32_t ids[64];
        int iv[64];
        int64_t n = 0, nz, na;
        long long pos = -2;
        nmz_net_stage(net, hid, &sh);
        nmz_net_stage(net, last, &sl);
        nz = sh.units < 64 ? sh.units : 64;
        na = sl.units < 300 ? sl.units : 300;
        begin(&r, "models.stage_values");
        nmzp_mw_kstr(&r.w, "name", "r6b-bpe");
        nmzp_mw_kstr(&r.w, "text", "the cat sat on");
        nmzp_mw_key(&r.w, "asks");
        nmzp_mw_arr(&r.w);
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "stage", hid);
        nmzp_mw_kint(&r.w, "from", 0);
        nmzp_mw_kint(&r.w, "count", nz);
        nmzp_mw_end_map(&r.w);
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "stage", last);
        nmzp_mw_kint(&r.w, "from", 0);
        nmzp_mw_kint(&r.w, "count", na);
        nmzp_mw_end_map(&r.w);
        nmzp_mw_end_arr(&r.w);
        CHECK(call(g_reader, &r, &v, &e) == 0, "models.stage_values: %s", nmzp_error_message(&e));
        bi = nmzp_bin(nmzp_get(v, "ids"), &nb);
        if (bi && nb % 4 == 0 && nb / 4 <= 64) {
            n = (int64_t)(nb / 4);
            nmzp_i32_read(bi, (size_t)n, ids);
            for (i = 0; i < n; i++) iv[i] = ids[i];
        }
        {
            const nmzp_val *vs = nmzp_get(v, "values");
            size_t l1 = 0, l2 = 0;
            const unsigned char *pz = nmzp_bin(nmzp_get(nmzp_at(vs, 0), "z"), &l1), *pa = nmzp_bin(nmzp_get(nmzp_at(vs, 1), "a"), &l2);
            nmz_stage_ask ask[2];
            double worst = 0;
            int64_t k;
            memset(ask, 0, sizeof ask);
            ask[0].stage = hid, ask[0].count = nz, ask[0].z = z1;
            ask[1].stage = last, ask[1].count = na, ask[1].a = a1;
            ok = n > 0 && nmzp_get_int(v, "pos", &pos) && pos == n - 1 && pz && l1 == 4 * (size_t)nz && pa &&
                 l2 == 4 * (size_t)na && nmzp_get(v, "labels") && nmzp_get(v, "labels")->n == (size_t)n &&
                 nmz_net_stage_values(net, iv, n, NULL, -1, ask, 2) == NMZ_OK;
            if (ok) {
                nmzp_f32_read(pz, (size_t)nz, z2);
                nmzp_f32_read(pa, (size_t)na, a2);
                for (k = 0; k < nz; k++) worst = fmax(worst, fabs((double)z1[k] - z2[k]));
                for (k = 0; k < na; k++) worst = fmax(worst, fabs((double)a1[k] - a2[k]));
            }
            CHECK(ok && worst < 1e-4, "models.stage_values: the library's values at the text's last unit (pos %lld of %lld "
                                      "ids; the largest difference %g)", pos, (long long)n, worst);
        }
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
    }
    nmz_net_free(net);
    { /* a job's sample prime with a 0x00 byte: whole in the job, and after a restart */
        int pass;
        begin(&r, "jobs.train");
        nmzp_mw_kstr(&r.w, "model", "r6b-nul");
        nmzp_mw_kstr(&r.w, "dataset", "r6b-text");
        nmzp_mw_key(&r.w, "sample");
        nmzp_mw_strn(&r.w, "t\0he", 4);
        nmzp_mw_kint(&r.w, "sample_length", 4);
        nmzp_mw_key(&r.w, "options");
        nmzp_mw_map(&r.w);
        nmzp_mw_kint(&r.w, "epochs", 1);
        nmzp_mw_kfloat(&r.w, "lr", 1e-6);
        nmzp_mw_end_map(&r.w);
        submit_req(&r, id, sizeof id, "an epoch of r6b-nul with a sample prime of 4 bytes, one of them 0x00");
        for (pass = 0; pass < 2; pass++) {
            const nmzp_val *sm, *pr, *tx, *t0;
            v = pass ? get("jobs.status", "id", id) : job_end(id);
            sm = nmzp_get(v, "sample");
            pr = nmzp_get(sm, "prime");
            tx = nmzp_get(sm, "texts");
            t0 = tx && tx->n ? nmzp_get(tx->items[0], "text") : NULL;
            CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && pr && pr->len == 4 && !memcmp(pr->s, "t\0he", 4) &&
                      t0 && t0->len == 4 && !memcmp(t0->s, "\0\0\0\0", 4),
                  "%s: the job's sample prime whole (%lu bytes, 4) and its text (%lu bytes, four 0x00)",
                  pass ? "after a restart" : "the job", pr ? (unsigned long)pr->len : 0UL, t0 ? (unsigned long)t0->len : 0UL);
            nmzp_val_free(v);
            v = NULL;
            if (!pass) {
                proc_stop(&g_proc);
                CHECK(start_server(NULL, NULL) == 0, "the server starts again");
            }
        }
    }
    { /* a chat turn's prime with a 0x00 byte: the conversation read whole (it was refused) */
        nmzp_client c;
        nmzp_val *head = NULL, *end = NULL;
        nmzp_buf got;
        char sid[64] = "";
        int rc;
        begin(&r, "models.set");
        nmzp_mw_kstr(&r.w, "name", "r6b-nul");
        nmzp_mw_kstr(&r.w, "chat_user", "the cat ");
        nmzp_mw_kstr(&r.w, "chat_agent", "the dog ");
        CHECK(!strcmp(result(g_admin, &r), "ok"), "r6b-nul's chat format");
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        nmzp_client_program(&c, "server_it", NULL);
        c.timeout_ms = 120000;
        begin(&r, "chat.open");
        nmzp_mw_kstr(&r.w, "name", "r6b-nul");
        CHECK(chat_call(&c, &r, &v, &e) == 0 && nmzp_get_str(v, "session"), "chat.open r6b-nul: %s", nmzp_error_message(&e));
        if (v && nmzp_get_str(v, "session")) snprintf(sid, sizeof sid, "%s", nmzp_get_str(v, "session"));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        begin(&r, "chat.turn");
        nmzp_mw_kstr(&r.w, "session", sid);
        nmzp_mw_key(&r.w, "prime");
        nmzp_mw_bin(&r.w, "the\0cat", 7);
        nmzp_mw_kint(&r.w, "length", 3);
        nmzp_mw_end_map(&r.w);
        nmzp_buf_init(&got);
        rc = nmzp_call_download_end(&c, &r.b, &head, nmzp_write_to_buf, &got, &end, &e);
        nmzp_buf_free(&r.b);
        CHECK(rc == 0 && got.len == 3 && !memcmp(got.data, "\0\0\0", 3), "chat.turn with a 0x00 byte in its prime: "
              "answered (%s, %lu bytes)", rc == 0 ? "ok" : nmzp_error_message(&e), (unsigned long)got.len);
        nmzp_buf_free(&got);
        nmzp_val_free(head);
        nmzp_val_free(end);
        nmzp_error_clear(&e);
        begin(&r, "chat.close");
        nmzp_mw_kstr(&r.w, "session", sid);
        chat_call(&c, &r, &v, &e);
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        nmzp_client_free(&c);
    }
}

/* the --conformance suite against this server (with what the tests left on it), when given */
static void run_conformance(void) {
    if (!g_conf[0]) return;
    {
        proc cp;
        char host[64], out[1100];
        const char *cargv[10];
        int code = -1;
        snprintf(host, sizeof host, "127.0.0.1:%d", g_port);
        path_in(out, sizeof out, "conformance.log");
        plat_remove(out);
        cargv[0] = g_conf;
        cargv[1] = "--host";
        cargv[2] = host;
        cargv[3] = "--token";
        cargv[4] = g_admin;
        cargv[5] = "--read-token";
        cargv[6] = g_reader;
        cargv[7] = NULL;
        CHECK(proc_start(&cp, cargv, out) == 0, "start the conformance suite");
        CHECK(proc_wait(&cp, 600000, &code) == 0 && code == 0, "the conformance suite passed (exit %d)", code);
        {
            size_t n;
            char *t = plat_read_file(out, 1 << 20, &n);
            if (t) fputs(t, stdout);
            free(t);
        }
    }
}

/* ------------------------------------------------- 2.3.0's round 6d: retrieval */

/* a job to its end within seconds: its final object (caller frees), NULL after them */
static nmzp_val *job_end_within(const char *id, int seconds) {
    int k;
    for (k = 0; k < seconds * 10; k++) {
        nmzp_val *v = get("jobs.status", "id", id);
        const char *st = nmzp_get_str(v, "state");
        if (st && !not_ended(st)) return v;
        nmzp_val_free(v);
        nmzp_sleep_ms(100);
    }
    return NULL;
}

/* a collection's op on name: 0 answered (*v), 1 an ERROR (e) */
static int coll_op(const char *token, const char *op, const char *name, req *r, nmzp_val **v, nmzp_error *e) {
    (void)op;
    if (name) nmzp_mw_kstr(&r->w, "name", name);
    return call(token, r, v, e);
}

/* a collect job's live batch events: one with 0 < done < total in bytes, chunks and items so far (round 6d) */
typedef struct collect_seen {
    int batches, between;
    long long chunks, added;
} collect_seen;

static int collect_events(void *user, const char *event, long long seq, const nmzp_val *data) {
    collect_seen *s = user;
    long long done = -1, total = -1, chunks = 0, added = -1;
    const char *unit = nmzp_get_str(data, "unit");
    (void)seq;
    if (strcmp(event, "batch")) return 0;
    s->batches++;
    nmzp_get_int(data, "done", &done);
    nmzp_get_int(data, "total", &total);
    nmzp_get_int(data, "chunks", &chunks);
    nmzp_get_int(data, "added", &added);
    if (done > 0 && done < total && unit && !strcmp(unit, "bytes") && chunks > 0) {
        s->between++;
        s->chunks = chunks;
        s->added = added;
    }
    return 0;
}

/* a file into a collection: the answer's job id, "" after an error (e) */
static int coll_upload(const char *name, const char *file, const char *data, size_t n, long long chunk, long long overlap,
                       char *id, size_t idn, nmzp_error *e) {
    req r;
    nmzp_client c;
    nmzp_val *v = NULL;
    int rc;
    id[0] = '\0';
    begin(&r, "collections.upload");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "file", file);
    nmzp_mw_kint(&r.w, "size", (long long)n);
    if (chunk > 0) nmzp_mw_kint(&r.w, "chunk", chunk);
    if (overlap >= 0) nmzp_mw_kint(&r.w, "overlap", overlap);
    nmzp_mw_end_map(&r.w);
    nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
    c.timeout_ms = 120000;
    rc = nmzp_call_upload_mem(&c, &r.b, data, n, &v, e);
    nmzp_client_free(&c);
    nmzp_buf_free(&r.b);
    if (rc == 0 && nmzp_get_str(nmzp_get(v, "job"), "id")) snprintf(id, idn, "%.23s", nmzp_get_str(nmzp_get(v, "job"), "id"));
    nmzp_val_free(v);
    return rc;
}

static nmzp_val *coll_search(const char *token, const char *name, const char *text, size_t tn, long long k, int exact,
                             nmzp_error *e) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, "collections.search");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "text");
    nmzp_mw_strn(&r.w, text, tn);
    if (k > 0) nmzp_mw_kint(&r.w, "k", k);
    if (exact) nmzp_mw_kbool(&r.w, "exact", 1);
    if (call(token, &r, &v, e) != 0) {
        nmzp_val_free(v);
        return NULL;
    }
    return v;
}

static long long int_or(const nmzp_val *v, const char *key, long long dflt) {
    long long x;
    return nmzp_get_int(v, key, &x) ? x : dflt;
}

static void coll_create(const char *name, const char *model) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    begin(&r, "collections.create");
    nmzp_mw_kstr(&r.w, "model", model);
    CHECK(coll_op(g_admin, "collections.create", name, &r, &v, &e) == 0 &&
              int_or(nmzp_get(v, "collection"), "items", -1) == 0 &&
              !strcmp(str_or(nmzp_get(v, "collection"), "model", ""), model),
          "collections.create %s of %s: %s", name, model, nmzp_error_message(&e));
    nmzp_val_free(v);
    nmzp_error_clear(&e);
}

static void make_text_model(const char *name, const char *const *args) {
    req r;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    int i;
    begin(&r, "models.create");
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    for (i = 0; args[i]; i++) nmzp_mw_str(&r.w, args[i]);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.create %s: %s", name, nmzp_error_message(&e));
    nmzp_val_free(v);
    nmzp_error_clear(&e);
}

/* the items of a source, in id order: their (start, end), *n of them (caller frees); the page size the server's */
static long long *source_spans(const char *coll, const char *source, size_t *n) {
    long long *sp = NULL;
    size_t cap = 0;
    char cursor[32] = "";
    *n = 0;
    for (;;) {
        req r;
        nmzp_val *v = NULL;
        const nmzp_val *it;
        size_t k;
        begin(&r, "collections.items");
        nmzp_mw_kstr(&r.w, "name", coll);
        nmzp_mw_kstr(&r.w, "source", source);
        nmzp_mw_kint(&r.w, "limit", 1000);
        if (cursor[0]) nmzp_mw_kstr(&r.w, "cursor", cursor);
        if (call(g_admin, &r, &v, NULL) != 0) {
            nmzp_val_free(v);
            break;
        }
        it = nmzp_get(v, "items");
        for (k = 0; it && k < it->n; k++) {
            if (*n + 1 > cap) {
                size_t nc = cap ? cap * 2 : 1024;
                long long *ns = realloc(sp, nc * 2 * sizeof *ns);
                if (!ns) break;
                sp = ns;
                cap = nc;
            }
            sp[2 * *n] = int_or(it->items[k], "start", -1);
            sp[2 * *n + 1] = int_or(it->items[k], "end", -1);
            (*n)++;
        }
        if (!nmzp_get_str(v, "next")) {
            nmzp_val_free(v);
            break;
        }
        snprintf(cursor, sizeof cursor, "%s", nmzp_get_str(v, "next"));
        nmzp_val_free(v);
    }
    return sp;
}

typedef struct span_list {
    long long *sp;
    size_t n, cap;
} span_list;

static int span_add(void *user, size_t start, size_t end, int64_t line) {
    span_list *l = user;
    (void)line;
    if (l->n == l->cap) {
        size_t nc = l->cap ? l->cap * 2 : 1024;
        long long *ns = realloc(l->sp, nc * 2 * sizeof *ns);
        if (!ns) return 1;
        l->sp = ns;
        l->cap = nc;
    }
    l->sp[2 * l->n] = (long long)start;
    l->sp[2 * l->n + 1] = (long long)end;
    l->n++;
    return 0;
}

/* (round 6d) a text's embedding (models.embed) as the library makes it; collections: create, add (texts with a 0x00
 * byte and invalid UTF-8), search (the library's scores, best first; a reader may search, not add), a file uploaded
 * (a collect job: progress in bytes, the library's chunks exactly), its items and sources; a restart with collections
 * present (and an HNSW index from hnsw_min_items on, near the exact search); a collect job interrupted by the server's
 * stop going on after the restart with no chunk twice; a model whose vectors changed refused; remove; storage usage;
 * delete (dry run first). The numeric model's stage_values "pos" resolved; a 0x00 byte in generate's new_only check. */
static void t_round6d(void) {
    static const char *const emb_args[] = {"text", "128", "16:embed", "16:heads=2", "96:out", "--seed", "5", NULL};
    static const char *const lstm_args[] = {"text", "32", "8:embed", "12:lstm", "96:out", "--seed", "6", NULL};
    static const char *const lstm2_args[] = {"text", "32", "8:embed", "20:lstm", "96:out", "--seed", "6", NULL};
    static const char *const texts[3] = {"the cat sat on the mat", "a dog ran in the park", "stocks fell on monday"};
    static const char *const words[] = {"river", "stone", "cloud", "apple", "night", "green", "music", "paper", "light",
                                        "water", "field", "horse", "table", "glass", "storm", "bread", NULL};
    nmz_net *net;
    nmzp_val *v = NULL;
    nmzp_error e = {0};
    req r;
    char id[24] = "", *book = NULL, *big = NULL;
    size_t nbook = 0, nbig = 0, k;
    long long added = 0;
    int i, ok;
    printf("round 6d: embeddings, collections, search, RAG's parts\n");
    CHECK(has_capability("collections"), "the capability collections");
    { /* a round-4a client keeps the first 1023 bytes of the capabilities joined by commas: every one it knows is in
       * them (the newer ones come after them, the first of them round 5e's datasets-delete-many) */
        nmzp_val *cv = get("server.capabilities", NULL, NULL);
        const nmzp_val *caps = nmzp_get(cv, "capabilities");
        size_t at = 0, q, first_new = 0, gen = 0;
        for (q = 0; caps && q < caps->n; q++) {
            const char *cs = nmzp_str(caps->items[q]);
            if (!cs) continue;
            if (!first_new && !strcmp(cs, "datasets-delete-many")) first_new = at + 1;
            if (!strcmp(cs, "generate-settings")) gen = at + 1;
            at += (at ? 1 : 0) + strlen(cs);
        }
        CHECK(first_new > 0 && first_new - 1 <= 1023 && gen > 0 && gen < first_new,
              "the capabilities a round-4a client knows come first, in its 1023 bytes (the newer ones from byte %lu; "
              "generate-settings at %lu)", (unsigned long)(first_new ? first_new - 1 : 0), (unsigned long)(gen ? gen - 1 : 0));
        nmzp_val_free(cv);
    }
    make_text_model("r6d-emb", emb_args);
    make_text_model("r6d-lstm", lstm_args);
    net = downloaded_net("r6d-emb");
    CHECK(net != NULL, "r6d-emb read");
    if (!net) return;
    /* leftovers of an earlier run */
    begin(&r, "collections.delete");
    nmzp_mw_key(&r.w, "names");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "r6d*");
    nmzp_mw_end_arr(&r.w);
    call(g_admin, &r, &v, NULL);
    nmzp_val_free(v);
    v = NULL;
    /* models.embed: the library's vector, length 1, either pool; a reader may */
    for (i = 0; i < 2; i++) {
        float want[16], got[16];
        size_t nb = 0;
        const unsigned char *b;
        double worst = 0, norm = 0;
        begin(&r, "models.embed");
        nmzp_mw_kstr(&r.w, "name", "r6d-emb");
        nmzp_mw_kstr(&r.w, "text", "the cat sat");
        nmzp_mw_kstr(&r.w, "pool", i ? "last" : "mean");
        CHECK(call(g_reader, &r, &v, &e) == 0, "models.embed (%s) as a reader: %s", i ? "last" : "mean", nmzp_error_message(&e));
        b = nmzp_bin(nmzp_get(v, "vector"), &nb);
        ok = b && nb == 64 && int_or(v, "dim", 0) == 16 && int_or(v, "tokens", 0) == 11 &&
             !strcmp(str_or(v, "pool", ""), i ? "last" : "mean") &&
             nmz_net_embed_text(net, "the cat sat", 11, i ? NMZ_EMBED_LAST : NMZ_EMBED_MEAN, want, NULL) == NMZ_OK;
        if (ok) {
            nmzp_f32_read(b, 16, got);
            for (k = 0; k < 16; k++) worst = fmax(worst, fabs((double)want[k] - got[k])), norm += (double)got[k] * got[k];
        }
        CHECK(ok && worst < 1e-5 && fabs(norm - 1) < 1e-4, "models.embed (%s): the library's vector (largest difference %g, "
              "length %g)", i ? "last" : "mean", worst, sqrt(norm));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
    }
    begin(&r, "models.embed");
    nmzp_mw_kstr(&r.w, "name", "it-xor");
    nmzp_mw_kstr(&r.w, "text", "x");
    CHECK(call(g_admin, &r, &v, &e) == 1 && !strcmp(e.name, "invalid_argument") && strstr(nmzp_error_message(&e), "embedding"),
          "models.embed of a numeric model: refused (%s: %s)", e.name, nmzp_error_message(&e));
    nmzp_val_free(v);
    v = NULL;
    nmzp_error_clear(&e);
    /* create */
    coll_create("r6d-docs", "r6d-emb");
    begin(&r, "collections.create");
    nmzp_mw_kstr(&r.w, "model", "r6d-emb");
    CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 1 && !strcmp(e.name, "conflict"), "again: conflict (%s)", e.name);
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.create");
    nmzp_mw_kstr(&r.w, "model", "it-xor");
    CHECK(coll_op(g_admin, "", "r6d-xor", &r, &v, &e) == 1 && !strcmp(e.name, "invalid_argument"),
          "a collection of a numeric model's vectors: refused (%s: %s)", e.name, nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.create");
    nmzp_mw_kstr(&r.w, "model", "r6d-emb");
    CHECK(coll_op(g_admin, "", "12", &r, &v, &e) == 1 && !strcmp(e.name, "invalid_name"), "a name that is a number: "
          "refused (%s: %s)", e.name, nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.create");
    nmzp_mw_kstr(&r.w, "model", "r6d-emb");
    CHECK(coll_op(g_reader, "", "r6d-r", &r, &v, &e) == 1 && !strcmp(e.name, "forbidden"), "a reader creates: %s", e.name);
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    /* add: three texts, then one with a 0x00 byte and one with a byte that is not UTF-8 */
    begin(&r, "collections.add");
    nmzp_mw_key(&r.w, "texts");
    nmzp_mw_arr(&r.w);
    for (i = 0; i < 3; i++) nmzp_mw_str(&r.w, texts[i]);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_key(&r.w, "sources");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "a.txt");
    nmzp_mw_str(&r.w, "a.txt");
    nmzp_mw_str(&r.w, "b.txt");
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 0, "collections.add three texts: %s", nmzp_error_message(&e));
    {
        const nmzp_val *ids = nmzp_get(v, "ids");
        CHECK(ids && ids->n == 3 && ids->items[0]->i == 0 && ids->items[2]->i == 2 &&
                  int_or(nmzp_get(v, "collection"), "items", -1) == 3,
              "their ids 0, 1, 2; the collection holds 3");
    }
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.add");
    nmzp_mw_key(&r.w, "texts");
    nmzp_mw_arr(&r.w);
    nmzp_mw_bin(&r.w, "nul\0here", 8);
    nmzp_mw_bin(&r.w, "bad \xff byte", 10);
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 0, "collections.add a 0x00 byte and a bad byte: %s",
          nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.items");
    nmzp_mw_key(&r.w, "ids");
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 3);
    nmzp_mw_int(&r.w, 4);
    nmzp_mw_int(&r.w, 77);
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_reader, "", "r6d-docs", &r, &v, &e) == 0, "collections.items by id: %s", nmzp_error_message(&e));
    {
        const nmzp_val *it = nmzp_get(v, "items"), *ms = nmzp_get(v, "missing");
        const nmzp_val *t3 = it && it->n == 2 ? nmzp_get(it->items[0], "text") : NULL;
        const nmzp_val *t4 = it && it->n == 2 ? nmzp_get(it->items[1], "text") : NULL;
        CHECK(t3 && t3->type == NMZP_STR && t3->len == 8 && !memcmp(t3->s, "nul\0here", 8), "the 0x00 byte kept (%lu bytes)",
              t3 ? (unsigned long)t3->len : 0UL);
        CHECK(t4 && t4->type == NMZP_STR && t4->len == 12 && !memcmp(t4->s, "bad \xEF\xBF\xBD byte", 12),
              "the bad byte as U+FFFD in the answer's str");
        CHECK(ms && ms->n == 1 && ms->items[0]->i == 77, "id 77 missing");
    }
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    /* search: the library's scores, best first; a reader may */
    {
        static const char *const all[5] = {"the cat sat on the mat", "a dog ran in the park", "stocks fell on monday",
                                           "nul\0here", "bad \xff byte"};
        static const size_t lens[5] = {22, 21, 21, 8, 10};
        float q[16], d[5][16];
        double want[5], worst = 0;
        const nmzp_val *hits;
        v = coll_search(g_reader, "r6d-docs", texts[0], strlen(texts[0]), 3, 0, &e);
        CHECK(v != NULL, "collections.search as a reader: %s", nmzp_error_message(&e));
        hits = nmzp_get(v, "hits");
        ok = hits && hits->n == 3 && !strcmp(str_or(v, "method", ""), "exact") &&
             nmz_net_embed_text(net, texts[0], strlen(texts[0]), NMZ_EMBED_MEAN, q, NULL) == NMZ_OK;
        for (i = 0; ok && i < 5; i++) {
            int j;
            ok = nmz_net_embed_text(net, all[i], lens[i], NMZ_EMBED_MEAN, d[i], NULL) == NMZ_OK;
            want[i] = 0;
            for (j = 0; j < 16; j++) want[i] += (double)q[j] * d[i][j];
        }
        for (k = 0; ok && k < 3; k++) {
            long long hid = int_or(hits->items[k], "id", -1);
            double sc = 0;
            nmzp_get_num(hits->items[k], "score", &sc);
            ok = hid >= 0 && hid < 5 && sc <= 1.0001;
            if (ok) worst = fmax(worst, fabs(sc - want[hid]));
            if (ok && k) {
                double prev = 0;
                nmzp_get_num(hits->items[k - 1], "score", &prev);
                ok = prev >= sc;
            }
        }
        CHECK(ok && int_or(hits->items[0], "id", -1) == 0 && worst < 1e-4 && !strcmp(str_or(hits->items[0], "source", ""), "a.txt"),
              "the nearest is the text itself, scores the library's (largest difference %g), best first (ok %d, id %lld, "
              "source %s)", worst, ok, hits && hits->n ? int_or(hits->items[0], "id", -1) : -1LL,
              hits && hits->n ? str_or(hits->items[0], "source", "?") : "?");
        nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    }
    begin(&r, "collections.add");
    nmzp_mw_key(&r.w, "texts");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "x");
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_reader, "", "r6d-docs", &r, &v, &e) == 1 && !strcmp(e.name, "forbidden"), "a reader adds: %s", e.name);
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    /* a file: a collect job, its progress in bytes, the library's chunks exactly */
    {
        size_t cap = 64 * 1024;
        int line;
        book = malloc(cap);
        for (line = 0; book && nbook < cap - 200; line++) {
            int w, nw = 4 + line % 9;
            for (w = 0; w < nw; w++)
                nbook += (size_t)snprintf(book + nbook, cap - nbook, "%s%s", w ? " " : "", words[(line * 7 + w * 3) % 16]);
            nbook += (size_t)snprintf(book + nbook, cap - nbook, "%s", line % 3 ? ". " : ".\n");
        }
    }
    CHECK(coll_upload("r6d-docs", "book.txt", book, nbook, 60, 8, id, sizeof id, &e) == 0 && id[0],
          "collections.upload book.txt (%lu bytes): %s", (unsigned long)nbook, nmzp_error_message(&e));
    nmzp_error_clear(&e);
    v = id[0] ? job_end_within(id, 600) : NULL;
    {
        const nmzp_val *res = nmzp_get(v, "result"), *pr = v; /* (done, total, unit: the job's) */
        span_list want;
        long long *got;
        size_t ng = 0;
        memset(&want, 0, sizeof want);
        added = int_or(res, "added", -1);
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && !strcmp(str_or(v, "type", ""), "collect") &&
                  !strcmp(str_or(v, "collection", ""), "r6d-docs") && added > 10 &&
                  int_or(res, "chunks", -1) == added + int_or(res, "skipped", -1) && int_or(pr, "total", -1) == (long long)nbook &&
                  int_or(pr, "done", -1) == (long long)nbook && !strcmp(str_or(pr, "unit", ""), "bytes"),
              "the collect job: %s, %lld chunks added, progress %lld of %lld %s (%s)", str_or(v, "state", "?"), added,
              int_or(pr, "done", -1), int_or(pr, "total", -1), str_or(pr, "unit", "?"), str_err(v));
        nmz_net_chunk_text(net, book, nbook, 60, 8, span_add, &want);
        got = source_spans("r6d-docs", "book.txt", &ng);
        CHECK(got && ng == want.n && (long long)ng == added && !memcmp(got, want.sp, ng * 2 * sizeof *got),
              "its items: the library's %lu chunks of the file, in order (%lu)", (unsigned long)want.n, (unsigned long)ng);
        free(got);
        free(want.sp);
    }
    nmzp_val_free(v), v = NULL;
    begin(&r, "collections.items");
    nmzp_mw_kstr(&r.w, "source", "book.txt");
    nmzp_mw_kint(&r.w, "limit", 3);
    CHECK(coll_op(g_reader, "", "r6d-docs", &r, &v, &e) == 0, "collections.items of book.txt: %s", nmzp_error_message(&e));
    {
        const nmzp_val *it = nmzp_get(v, "items");
        ok = it && it->n == 3 && nmzp_get_str(v, "next");
        for (k = 0; ok && k < it->n; k++) {
            long long s = int_or(it->items[k], "start", -1), en = int_or(it->items[k], "end", -1), ln = int_or(it->items[k], "line", -1), l = 1;
            const nmzp_val *t = nmzp_get(it->items[k], "text");
            size_t p;
            for (p = 0; s >= 0 && p < (size_t)s && p < nbook; p++) l += book[p] == '\n';
            ok = t && s >= 0 && en > s && (size_t)en <= nbook && t->len == (size_t)(en - s) && !memcmp(t->s, book + s, t->len) &&
                 ln == l;
        }
        CHECK(ok, "a page of 3: each the file's bytes from start to end, on its line, and a next page");
    }
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.sources");
    CHECK(coll_op(g_reader, "", "r6d-docs", &r, &v, &e) == 0, "collections.sources: %s", nmzp_error_message(&e));
    {
        const nmzp_val *it = nmzp_get(v, "items");
        int seen = 0;
        for (k = 0; it && k < it->n; k++)
            if (!strcmp(str_or(it->items[k], "source", ""), "book.txt") && int_or(it->items[k], "items", -1) == added) seen = 1;
        CHECK(seen && int_or(v, "total", -1) == 3, "book.txt with its %lld items among the 3 sources (a.txt, b.txt, "
              "book.txt; single texts have none: %lld)", added, int_or(v, "total", -1));
    }
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    { /* a resumable upload cut in the middle, then resumed: the job reads the whole file */
        char sha[65];
        nmzp_client c;
        req rr;
        nmzp_val *rv = NULL;
        long long held = -1;
        int q;
        const size_t half = nbook / 2;
        nmzp_sha256_hex(book, nbook, sha);
        coll_create("r6d-res", "r6d-emb");
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        if (!nmzp_client_connect(&c, &e)) {
            begin(&rr, "collections.upload");
            nmzp_mw_kstr(&rr.w, "name", "r6d-res");
            nmzp_mw_kstr(&rr.w, "file", "book.txt");
            nmzp_mw_kint(&rr.w, "size", (long long)nbook);
            nmzp_mw_kint(&rr.w, "chunk", 60);
            nmzp_mw_kint(&rr.w, "overlap", 8);
            nmzp_mw_kbool(&rr.w, "resume", 1);
            nmzp_mw_kint(&rr.w, "offset", 0);
            nmzp_mw_kstr(&rr.w, "sha256", sha);
            nmzp_mw_end_map(&rr.w);
            nmzp_client_send(&c, NMZP_REQUEST, NMZP_MORE, 7, rr.b.data, rr.b.len);
            nmzp_buf_free(&rr.b);
            nmzp_client_send(&c, NMZP_DATA, NMZP_MORE, 7, book, half);
            nmzp_sleep_ms(300);
        }
        nmzp_client_free(&c); /* cut */
        nmzp_error_clear(&e);
        for (q = 0; q < 100 && held != (long long)half; q++) {
            begin(&rr, "collections.upload_offset");
            nmzp_mw_kstr(&rr.w, "name", "r6d-res");
            nmzp_mw_kint(&rr.w, "size", (long long)nbook);
            nmzp_mw_kstr(&rr.w, "sha256", sha);
            if (call(g_admin, &rr, &rv, NULL) == 0) held = int_or(rv, "offset", -1);
            nmzp_val_free(rv), rv = NULL;
            if (held != (long long)half) nmzp_sleep_ms(50);
        }
        CHECK(held == (long long)half, "collections.upload_offset: the server holds %lld bytes of the cut upload (%lu)", held,
              (unsigned long)half);
        begin(&rr, "collections.upload");
        nmzp_mw_kstr(&rr.w, "name", "r6d-res");
        nmzp_mw_kstr(&rr.w, "file", "book.txt");
        nmzp_mw_kint(&rr.w, "size", (long long)nbook);
        nmzp_mw_kint(&rr.w, "chunk", 60);
        nmzp_mw_kint(&rr.w, "overlap", 8);
        nmzp_mw_kbool(&rr.w, "resume", 1);
        nmzp_mw_kint(&rr.w, "offset", held > 0 ? held : 0);
        nmzp_mw_kstr(&rr.w, "sha256", sha);
        nmzp_mw_end_map(&rr.w);
        nmzp_client_init(&c, "127.0.0.1", g_port, g_admin);
        CHECK(nmzp_call_upload_mem(&c, &rr.b, book + (held > 0 ? held : 0), nbook - (size_t)(held > 0 ? held : 0), &rv, &e) == 0 &&
                  nmzp_get_str(nmzp_get(rv, "job"), "id"),
              "the rest of the upload: %s", nmzp_error_message(&e));
        nmzp_client_free(&c);
        nmzp_buf_free(&rr.b);
        id[0] = '\0';
        if (nmzp_get_str(nmzp_get(rv, "job"), "id")) snprintf(id, sizeof id, "%.23s", nmzp_get_str(nmzp_get(rv, "job"), "id"));
        nmzp_val_free(rv), rv = NULL;
        nmzp_error_clear(&e);
        v = id[0] ? job_end_within(id, 600) : NULL;
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded") && int_or(nmzp_get(v, "result"), "added", -1) == added,
              "its collect job: %s, %lld chunks (%lld, as the file sent at once)", str_or(v, "state", "?"),
              int_or(nmzp_get(v, "result"), "added", -1), added);
        nmzp_val_free(v), v = NULL;
        begin(&rr, "collections.delete");
        nmzp_mw_kstr(&rr.w, "name", "r6d-res");
        CHECK(call(g_admin, &rr, &rv, NULL) == 0, "r6d-res deleted");
        nmzp_val_free(rv), rv = NULL;
    }
    /* a restart with collections present; an index from 50 items on */
    proc_stop(&g_proc);
    CHECK(start_server("collections.hnsw_min_items", "50") == 0, "the server starts again (hnsw_min_items 50)");
    v = get("collections.describe", "name", "r6d-docs");
    CHECK(v && int_or(v, "items", -1) == 5 + added && !strcmp(str_or(v, "model", ""), "r6d-emb") &&
              nmzp_get(v, "index_building") && nmzp_get(v, "index_building")->type == NMZP_BOOL,
          "after the restart: r6d-docs, %lld items (index_building said)", int_or(v, "items", -1));
    nmzp_val_free(v), v = NULL;
    { /* its index built by the server's builder (that open started it): the searches meanwhile exact, then through it */
        int q, wrong = 0, built = 0;
        for (q = 0; q < 6000 && !built; q++) {
            nmzp_val *a = coll_search(g_admin, "r6d-docs", "alpha beta", 10, 3, 0, &e);
            const char *mth = str_or(a, "method", "");
            nmzp_error_clear(&e);
            built = !strcmp(mth, "hnsw");
            wrong += !a || (!built && strcmp(mth, "exact"));
            nmzp_val_free(a);
            if (!built) nmzp_sleep_ms(100);
        }
        CHECK(built && !wrong, "searches exact while the index is built, then through it (%d searches)", q);
        v = get("collections.describe", "name", "r6d-docs");
        CHECK(v && nmzp_get(v, "index_building") && !nmzp_get(v, "index_building")->b && nmzp_get(v, "indexed") &&
                  nmzp_get(v, "indexed")->b,
              "then: indexed, not building");
        nmzp_val_free(v), v = NULL;
    }
    {
        int agree = 0, n1 = 0, q;
        for (q = 0; q < 20; q++) {
            char qt[64];
            nmzp_val *a, *b;
            snprintf(qt, sizeof qt, "%s %s %s", words[q % 16], words[(q * 5 + 1) % 16], words[(q * 3 + 2) % 16]);
            a = coll_search(g_admin, "r6d-docs", qt, strlen(qt), 5, 0, &e);
            nmzp_error_clear(&e);
            b = coll_search(g_admin, "r6d-docs", qt, strlen(qt), 5, 1, &e);
            nmzp_error_clear(&e);
            if (a && b && !strcmp(str_or(a, "method", ""), "hnsw") && !strcmp(str_or(b, "method", ""), "exact")) {
                const nmzp_val *ha = nmzp_get(a, "hits"), *hb = nmzp_get(b, "hits");
                size_t y;
                double kth = 2;
                n1++;
                /* by score: the file repeats its lines, so items of the same text (the same vector) tie, in any order */
                if (hb && hb->n) nmzp_get_num(hb->items[hb->n - 1], "score", &kth);
                for (y = 0; ha && hb && y < ha->n; y++) {
                    double sc = -2;
                    nmzp_get_num(ha->items[y], "score", &sc);
                    agree += sc >= kth - 1e-6;
                }
            }
            nmzp_val_free(a);
            nmzp_val_free(b);
        }
        CHECK(n1 == 20 && agree >= 90, "20 searches through the index and exact: %d of 100 nearest the same", agree);
    }
    /* interrupted by the server's stop: goes on after the restart, no chunk twice */
    {
        size_t cap = 1u << 20;
        int line, w, seen_running = 0, q;
        long long done = 0, total = 0, chunks = 0, added_so_far = 0;
        big = malloc(cap);
        for (line = 0; big && nbig < cap - 200; line++) {
            int nw = 5 + line % 11;
            for (w = 0; w < nw; w++)
                nbig += (size_t)snprintf(big + nbig, cap - nbig, "%s%s", w ? " " : "", words[(line * 11 + w * 5) % 16]);
            nbig += (size_t)snprintf(big + nbig, cap - nbig, "%s", line % 4 ? ". " : ".\n");
        }
        coll_create("r6d-big", "r6d-emb");
        CHECK(coll_upload("r6d-big", "big.txt", big, nbig, 100, 10, id, sizeof id, &e) == 0 && id[0],
              "collections.upload big.txt (%lu bytes): %s", (unsigned long)nbig, nmzp_error_message(&e));
        nmzp_error_clear(&e);
        for (q = 0; id[0] && q < 600 && !seen_running; q++) {
            v = get("jobs.status", "id", id);
            done = int_or(v, "done", 0);
            total = int_or(v, "total", 0);
            chunks = int_or(v, "chunks", 0);
            added_so_far = int_or(v, "added", -1);
            seen_running = !strcmp(str_or(v, "state", ""), "running") && done > 0 && done < total && chunks > 0 &&
                           added_so_far > 0 && !strcmp(str_or(v, "unit", ""), "bytes") &&
                           nmzp_get(v, "progress") && nmzp_get(v, "progress")->type == NMZP_MAP;
            nmzp_val_free(v), v = NULL;
            if (!seen_running) nmzp_sleep_ms(20);
        }
        CHECK(seen_running, "the job runs, its progress between its start and end: %lld of %lld bytes, %lld chunks, %lld "
              "added", done, total, chunks, added_so_far);
        proc_stop(&g_proc);
        CHECK(start_server(NULL, NULL) == 0, "the server starts again");
        if (id[0]) { /* followed as a client does: its live batch events say the bytes, chunks and items so far */
            req sr;
            nmzp_client sc;
            nmzp_val *head = NULL;
            collect_seen cs;
            int rc;
            memset(&cs, 0, sizeof cs);
            begin(&sr, "jobs.subscribe");
            nmzp_mw_kstr(&sr.w, "id", id);
            nmzp_mw_end_map(&sr.w);
            nmzp_client_init(&sc, "127.0.0.1", g_port, g_admin);
            sc.timeout_ms = 600000;
            rc = nmzp_call_events(&sc, &sr.b, &head, collect_events, &cs, &e);
            CHECK(rc == 0 && cs.between > 0 && cs.added > 0,
                  "its subscription: %d batch events, %d between start and end (%lld chunks, %lld added) (%s)", cs.batches,
                  cs.between, cs.chunks, cs.added, nmzp_error_message(&e));
            nmzp_error_clear(&e);
            nmzp_val_free(head);
            nmzp_client_free(&sc);
            nmzp_buf_free(&sr.b);
        }
        v = id[0] ? job_end_within(id, 600) : NULL;
        CHECK(v && !strcmp(str_or(v, "state", ""), "succeeded"), "the collect job after the restart: %s (%s)",
              str_or(v, "state", "?"), str_err(v));
        {
            span_list want;
            long long *got;
            size_t ng = 0;
            memset(&want, 0, sizeof want);
            nmz_net_chunk_text(net, big, nbig, 100, 10, span_add, &want);
            got = source_spans("r6d-big", "big.txt", &ng);
            CHECK(got && ng == want.n && !memcmp(got, want.sp, ng * 2 * sizeof *got) &&
                      int_or(nmzp_get(v, "result"), "added", -1) >= (long long)ng,
                  "its items: the library's %lu chunks of the file, each once, in order (%lu; the job added %lld, some "
                  "again after the stop)", (unsigned long)want.n, (unsigned long)ng, int_or(nmzp_get(v, "result"), "added", -1));
            free(got);
            free(want.sp);
        }
        nmzp_val_free(v), v = NULL;
    }
    /* a model whose vectors changed: refused in a sentence */
    coll_create("r6d-m2", "r6d-lstm");
    begin(&r, "collections.add");
    nmzp_mw_key(&r.w, "texts");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "one line");
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_admin, "", "r6d-m2", &r, &v, &e) == 0, "r6d-m2: a text added: %s", nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    make_text_model("r6d-lstm", lstm2_args); /* 20 values a vector now */
    v = coll_search(g_admin, "r6d-m2", "one", 3, 1, 0, &e);
    CHECK(!v && !strcmp(e.name, "invalid_argument") && strstr(nmzp_error_message(&e), "r6d-m2") &&
              strstr(nmzp_error_message(&e), "12"),
          "searched with r6d-lstm of 20 values: refused (%s: %s)", e.name, nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    begin(&r, "collections.add");
    nmzp_mw_key(&r.w, "texts");
    nmzp_mw_arr(&r.w);
    nmzp_mw_str(&r.w, "two");
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_admin, "", "r6d-m2", &r, &v, &e) == 1 && !strcmp(e.name, "invalid_argument"),
          "added to with it: refused (%s: %s)", e.name, nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    /* remove */
    begin(&r, "collections.remove");
    nmzp_mw_key(&r.w, "ids");
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 0);
    nmzp_mw_int(&r.w, 999999);
    nmzp_mw_end_arr(&r.w);
    CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 0 && int_or(v, "removed", -1) == 1 && nmzp_get(v, "missing") &&
              nmzp_get(v, "missing")->n == 1,
          "remove ids 0 and 999999: 1 removed, 1 missing (%s)", nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    for (i = 0; i < 2; i++) {
        begin(&r, "collections.remove");
        nmzp_mw_kstr(&r.w, "source", "book.txt");
        if (!i)
            CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 0 && int_or(v, "removed", -1) == added,
                  "remove source book.txt: %lld removed (%s)", int_or(v, "removed", -1), nmzp_error_message(&e));
        else
            CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 1 && !strcmp(e.name, "not_found"), "again: %s", e.name);
        nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    }
    v = coll_search(g_admin, "r6d-docs", texts[0], strlen(texts[0]), 10, 0, &e);
    CHECK(v && nmzp_get(v, "hits") && nmzp_get(v, "hits")->n == 4, "a search finds the 4 items left: %s",
          nmzp_error_message(&e));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    /* usage */
    v = get("storage.usage", NULL, NULL);
    CHECK(v && int_or(v, "collections", 0) > (long long)nbig && int_or(v, "datasets", 0) >= int_or(v, "collections", 0) &&
              int_or(v, "used", -1) == int_or(v, "models", 0) + int_or(v, "datasets", 0) + int_or(v, "jobs", 0) +
                                           int_or(v, "uploads", 0) + int_or(v, "imports", 0),
          "storage.usage: collections %lld bytes, among the datasets' (used: the sum a round-4a client checks)",
          int_or(v, "collections", -1));
    nmzp_val_free(v), v = NULL;
    v = get("collections.list", NULL, NULL);
    CHECK(v && int_or(v, "total", -1) == 3, "collections.list: %lld", int_or(v, "total", -1));
    nmzp_val_free(v), v = NULL;
    /* the project's usage counts every collection (file, index, metadata) at once after an add; the owner's too */
    for (i = 0; i < 2; i++) {
        long long listed = 0, detail = -1, usage = -1, sum = 0, su = -1;
        const nmzp_val *items, *ud;
        size_t y;
        if (i) { /* one more text: counted at once */
            begin(&r, "collections.add");
            nmzp_mw_key(&r.w, "texts");
            nmzp_mw_arr(&r.w);
            nmzp_mw_str(&r.w, "alpha beta gamma, one more line for the usage");
            nmzp_mw_end_arr(&r.w);
            CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 0, "collections.add one more: %s", nmzp_error_message(&e));
            nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
        }
        v = get("collections.list", NULL, NULL);
        items = nmzp_get(v, "items");
        for (y = 0; items && y < items->n; y++) listed += int_or(items->items[y], "size", 0);
        nmzp_val_free(v), v = NULL;
        v = get("projects.describe", NULL, NULL);
        ud = nmzp_get(v, "usage_detail");
        nmzp_get_int(ud, "collections", &detail);
        nmzp_get_int(v, "usage", &usage);
        for (y = 0; ud && ud->type == NMZP_MAP && y < ud->n; y++) sum += (ud->items[y]->type == NMZP_INT ? ud->items[y]->i : 0);
        nmzp_val_free(v), v = NULL;
        v = get("storage.usage", NULL, NULL);
        su = int_or(v, "collections", -1);
        nmzp_val_free(v), v = NULL;
        CHECK(listed > 0 && detail == listed && usage == sum && su == listed,
              "%s: the collections listed %lld bytes, usage_detail.collections %lld, usage %lld (its parts %lld), "
              "storage.usage collections %lld", i ? "after an add" : "the project", listed, detail, usage, sum, su);
    }
    { /* the quota counts them: a quota the rest fits but not with the collections refuses an add */
        long long used, coll, q;
        v = get("storage.usage", NULL, NULL);
        used = int_or(v, "used", -1);
        coll = int_or(v, "collections", -1);
        nmzp_val_free(v), v = NULL;
        q = (used - coll + (1 << 20) - 1) >> 20; /* MiB: at least the rest, less than the rest and the collections */
        if (used > 0 && coll > 0 && (q << 20) < used) {
            begin(&r, "settings.set");
            nmzp_mw_kstr(&r.w, "user", "admin");
            nmzp_mw_kstr(&r.w, "key", "quota_mb");
            nmzp_mw_kint(&r.w, "value", q);
            CHECK(!strcmp(result(g_admin, &r), "ok"), "admin's quota_mb %lld (used %lld bytes, %lld of them collections)", q,
                  used, coll);
            begin(&r, "collections.add");
            nmzp_mw_key(&r.w, "texts");
            nmzp_mw_arr(&r.w);
            nmzp_mw_str(&r.w, "a text over the quota");
            nmzp_mw_end_arr(&r.w);
            CHECK(coll_op(g_admin, "", "r6d-docs", &r, &v, &e) == 1 && !strcmp(e.name, "quota_exceeded"),
                  "an add over the quota the collections fill: %s (%s)", e.name, nmzp_error_message(&e));
            nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
            begin(&r, "settings.set");
            nmzp_mw_kstr(&r.w, "user", "admin");
            nmzp_mw_kstr(&r.w, "key", "quota_mb");
            nmzp_mw_knil(&r.w, "value");
            CHECK(!strcmp(result(g_admin, &r), "ok"), "admin's quota_mb inherited again");
        } else {
            CHECK(0, "a quota between the rest and the collections: used %lld, collections %lld", used, coll);
        }
    }
    /* delete: a dry run, then */
    for (i = 0; i < 2; i++) {
        const nmzp_val *d;
        begin(&r, "collections.delete");
        nmzp_mw_kstr(&r.w, "name", "r6d-m2");
        if (!i) nmzp_mw_kbool(&r.w, "dry_run", 1);
        CHECK(call(g_admin, &r, &v, &e) == 0, "collections.delete%s: %s", i ? "" : " (dry run)", nmzp_error_message(&e));
        d = nmzp_get(v, "deleted");
        CHECK(d && d->n == 1 && int_or(d->items[0], "freed", 0) > 0 && int_or(v, "freed", 0) > 0,
              "%s r6d-m2, %lld bytes", i ? "deleted" : "would delete", int_or(v, "freed", 0));
        nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
        v = get("collections.describe", "name", "r6d-m2");
        CHECK(i ? v == NULL : v != NULL, "r6d-m2 %s", i ? "gone" : "still there");
        nmzp_val_free(v), v = NULL;
    }
    nmz_net_free(net);
    free(book);
    free(big);
    /* a numeric model's stage_values: the position read, not -1 */
    begin(&r, "models.stage_values");
    nmzp_mw_kstr(&r.w, "name", "it-xor");
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    nmzp_mw_float(&r.w, 1.0);
    nmzp_mw_float(&r.w, 0.0);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_kint(&r.w, "pos", -1);
    nmzp_mw_key(&r.w, "asks");
    nmzp_mw_arr(&r.w);
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "stage", 1);
    nmzp_mw_kint(&r.w, "from", 0);
    nmzp_mw_kint(&r.w, "count", 1);
    nmzp_mw_end_map(&r.w);
    nmzp_mw_end_arr(&r.w);
    CHECK(call(g_admin, &r, &v, &e) == 0, "models.stage_values of it-xor: %s", nmzp_error_message(&e));
    CHECK(v && int_or(v, "pos", -1) == 0 && int_or(nmzp_at(nmzp_get(v, "values"), 0), "pos", -1) == 0,
          "pos -1 of a numeric model: 0 in the answer (%lld)", int_or(v, "pos", -9));
    nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
    /* generate's new_only: an item with a 0x00 byte is known (it was cut at the byte) */
    {
        static char lines[400];
        size_t ln = 0;
        nmz_net *inet;
        int zid = -1, found = 0;
        for (i = 0; i < 20; i++) memcpy(lines + ln, i % 2 ? "q\0y\n" : "q\0z\n", 4), ln += 4;
        CHECK(!strcmp(upload(g_admin, "datasets.upload", "r6d-nul-items", "text", lines, ln, NULL), "ok"), "upload r6d-nul-items");
        begin(&r, "models.create");
        nmzp_mw_kstr(&r.w, "name", "r6d-items");
        {
            static const char *const gpt[] = {"8", "8:embed", "8:heads=2", "5:out", NULL};
            text_layers(&r, gpt);
        }
        nmzp_mw_kstr(&r.w, "dataset", "r6d-nul-items");
        nmzp_mw_kbool(&r.w, "overwrite", 1);
        CHECK(call(g_admin, &r, &v, &e) == 0, "a model of items with a 0x00 byte: %s", nmzp_error_message(&e));
        nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
        inet = downloaded_net("r6d-items");
        CHECK(inet != NULL, "r6d-items read");
        if (inet) {
            int *enc = NULL;
            int64_t ne = 0;
            if (nmz_net_encode(inet, "z", 1, &enc, &ne, NULL) == NMZ_OK && ne == 1) zid = enc[0];
            free(enc);
            for (i = nmz_net_layer_count(inet) - 1; i >= 0 && !found && zid >= 0; i--) { /* z all but certain */
                nmz_layer *l = nmz_net_layer(inet, i);
                for (k = 0; k < (size_t)nmz_layer_param_count(l) && !found; k++) {
                    nmz_tensor *b = nmz_layer_param_value(l, (int)k);
                    if (!strcmp(nmz_layer_param_name(l, (int)k), "b") && b && (int64_t)b->size == nmz_net_unit_count(inet)) {
                        b->data[zid] = 200.0f;
                        found = 1;
                    }
                }
            }
            CHECK(found, "r6d-items: z made all but certain");
            {
                char p[1100];
                size_t n = 0;
                char *file;
                path_in(p, sizeof p, "it-r6d-items.nmz");
                nmz_net_save(inet, p);
                file = plat_read_file(p, 1 << 28, &n);
                CHECK(file && !strcmp(upload(g_admin, "models.upload", "r6d-items", NULL, file, n, NULL), "ok"), "uploaded");
                free(file);
                remove(p);
            }
            nmz_net_free(inet);
        }
        for (i = 0; i < 2; i++) {
            const nmzp_val *it;
            begin(&r, "models.generate");
            nmzp_mw_kstr(&r.w, "name", "r6d-items");
            nmzp_mw_key(&r.w, "prime");
            nmzp_mw_strn(&r.w, "q\0", 2);
            nmzp_mw_kint(&r.w, "length", 1);
            nmzp_mw_kint(&r.w, "count", 1);
            nmzp_mw_kstr(&r.w, "dataset", "r6d-nul-items");
            if (i) nmzp_mw_kbool(&r.w, "new_only", 1);
            CHECK(call(g_admin, &r, &v, &e) == 0, "models.generate%s: %s", i ? " new_only" : "", nmzp_error_message(&e));
            it = nmzp_get(v, "items");
            if (!i) {
                const nmzp_val *t = it && it->n == 1 ? nmzp_get(it->items[0], "text") : NULL;
                int known = 0;
                nmzp_get_bool(it && it->n ? it->items[0] : NULL, "known", &known);
                CHECK(t && t->len == 3 && !memcmp(t->s, "q\0z", 3) && known, "\"q\\0z\": known, a line of the dataset "
                      "(%lu bytes, known %d)", t ? (unsigned long)t->len : 0UL, known);
            } else {
                CHECK(it && it->n == 0 && int_or(v, "attempts", 0) >= 1, "new_only: no item (the one it makes is known; %lld "
                      "attempts)", int_or(v, "attempts", 0));
            }
            nmzp_val_free(v), v = NULL, nmzp_error_clear(&e);
        }
    }
}

int main(int argc, char **argv) {
    int i, gpu = 0, rc = 0;
    const char *only = NULL;
    char tokens[1100];
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--server") && i + 1 < argc) snprintf(g_server, sizeof g_server, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--conformance") && i + 1 < argc) snprintf(g_conf, sizeof g_conf, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) snprintf(g_dir, sizeof g_dir, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--gpu")) gpu = 1;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i]; /* (2.3.0) one test, to look at */
    }
    if (!g_server[0] || !g_dir[0]) {
        fprintf(stderr, "usage: server_it --server PATH [--conformance PATH] --dir DIR [--gpu]\n");
        return 2;
    }
    nmzp_net_init();
    plat_mkdirs(g_dir);
    path_in(g_port_file, sizeof g_port_file, "port");
    path_in(g_log, sizeof g_log, "server.log");
    path_in(tokens, sizeof tokens, "tokens.conf");
    {
        char text[900], h1[65], longname[251];
        char models[1100], sets[1100];
        memset(longname, 'r', 250);
        longname[250] = '\0';
        nmzp_sha256_hex(g_admin, strlen(g_admin), h1);
        /* (round 6c) the reader of a 250-character name only for the runs that use it (t_no_fixed_limits): a server
         * before 2.3 (round 4a's) refuses to start with a name that long, and `--only conformance` runs against one */
        if (!only || !strcmp(only, "no_fixed_limits"))
            snprintf(text, sizeof text, "# the integration test's tokens\nadmin admin sha256:%s\nreader read %s\n%s read %s\n",
                     h1, g_reader, longname, g_long_reader);
        else
            snprintf(text, sizeof text, "# the integration test's tokens\nadmin admin sha256:%s\nreader read %s\n", h1, g_reader);
        plat_write_file(tokens, text, strlen(text));
        /* a fresh start: no models, datasets or jobs from an earlier run (every start reads the jobs folder: a
         * day of runs left 765 jobs there, and a job running when the last run's server stopped) */
        path_in(models, sizeof models, "models");
        path_in(sets, sizeof sets, "datasets");
        {
            static char dirs[5][1100];
            int d;
            snprintf(dirs[0], sizeof dirs[0], "%s", models);
            snprintf(dirs[1], sizeof dirs[1], "%s", sets);
            plat_join(dirs[2], sizeof dirs[2], sets, ".partial"); /* and no interrupted upload's bytes */
            path_in(dirs[3], sizeof dirs[3], "jobs");
            plat_join(dirs[4], sizeof dirs[4], sets, ".images"); /* nor images (images.missing counts them) */
            for (d = 0; d < 5; d++) {
                plat_mkdirs(dirs[d]);
                plat_list_dir(dirs[d], "", remove_in, dirs[d]); /* a failed run must not leave models behind */
            }
        }
    }
    plat_remove(g_log);
#if !defined(_WIN32)
    { /* left readable by others (an older server, a copy): the server makes them private (as t_private_files checks) */
        char audit[1100];
        FILE *af;
        path_in(audit, sizeof audit, "audit.log");
        if ((af = fopen(audit, "ab")) != NULL) fclose(af);
        chmod(audit, 0644);
        chmod(tokens, 0644);
    }
#else
    { /* Windows: the same two files as a copy leaves them, with the test directory's inherited entries (the
       * build tree's: Users and Authenticated Users), not the DACL plat_write_file gave the tokens file */
        char audit[1100];
        size_t tn = 0;
        char *tt = plat_read_file(tokens, 1 << 20, &tn);
        FILE *af;
        path_in(audit, sizeof audit, "audit.log");
        plat_remove(audit);
        if ((af = fopen(audit, "ab")) != NULL) fclose(af);
        plat_remove(tokens);
        if (tt && (af = fopen(tokens, "wb")) != NULL) {
            fwrite(tt, 1, tn, af);
            fclose(af);
        }
        free(tt);
    }
#endif
    if (start_server(NULL, NULL)) {
        fprintf(stderr, "FAIL: the server did not start (see %s/server.out)\n", g_dir);
        return 1;
    }
    printf("server on port %d\n", g_port);
    if (only && strcmp(only, "conformance")) { /* (2.3.0) one test that needs nothing before it */
        if (!strcmp(only, "crash_resume")) t_crash_resume();
        else if (!strcmp(only, "rename_newest")) t_rename_newest();
        else if (!strcmp(only, "epoch_sync")) t_epoch_sync();
        else if (!strcmp(only, "stale_progress")) t_stale_progress();
        else if (!strcmp(only, "no_fixed_limits")) t_no_fixed_limits();
        else if (!strcmp(only, "wide_sizes")) setup_xor(), t_wide_sizes();
        else if (!strcmp(only, "memory_plan")) t_memory_plan();
        else if (!strcmp(only, "start_again")) t_start_again(); /* (round 5e) */
        else if (!strcmp(only, "split_demand")) t_split_demand();
        else if (!strcmp(only, "datasets_delete")) t_datasets_delete();
        else if (!strcmp(only, "model_freed")) t_model_freed();
        else if (!strcmp(only, "weights_only")) t_weights_only();
        else if (!strcmp(only, "payload_limits")) t_payload_limits();
        else if (!strcmp(only, "after_live")) t_after_live();
        else if (!strcmp(only, "round6a")) setup_xor(), t_round6a();
        else if (!strcmp(only, "sample_utf8")) setup_xor(), t_round6a(), t_sample_utf8();
        else if (!strcmp(only, "round6b")) setup_xor(), t_round6b(), t_nul_texts();
        else if (!strcmp(only, "round6c")) setup_xor(), t_round6b(), t_nul_texts(), t_round6c();
        else if (!strcmp(only, "round6d")) setup_xor(), t_round6d(), run_conformance(); /* (after it: a client, an
                                                                                           * older one too, with them) */
        else fprintf(stderr, "--only: conformance (the --conformance suite alone), crash_resume, rename_newest, epoch_sync, stale_progress, no_fixed_limits, wide_sizes, "
                     "memory_plan, start_again, split_demand, datasets_delete, model_freed, weights_only, payload_limits, after_live, round6a, round6b, round6c or round6d "
                     "(no other)\n"), g_fails++;
        proc_stop(&g_proc);
        printf("%d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
    if (gpu) {
        rc = t_gpu();
        if (rc != 77) {
            t_gpu_flat();
            t_gpu_cache();
            t_gpu_job_peaks();
            t_gpu_stages();
            t_gpu_chat();
            t_gpu_predict_ids();
            t_gpu_released();
        }
        proc_stop(&g_proc);
        if (rc == 77) return 77;
        printf("%d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
    if (g_conf[0]) run_conformance();
    if (only) { /* (round 6b) --only conformance: the suite alone, against this --server (an older one too) */
        CHECK(g_conf[0], "--only conformance needs --conformance PATH");
        proc_stop(&g_proc);
        printf("%d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
    setup_xor();
    t_protocol_version();
    t_start_again();
    t_malformed();
    t_concurrent_clients();
    t_inflight();
    t_concurrent_jobs();
    t_gaps();
    t_fifo();
    t_dataset_cache();
    t_job_host_peaks();
    t_nmzd_f64();
    t_zstd_upload();
    t_generate_stream();
    t_model_cache();
    t_cancel_queued();
    t_restart();
    t_wide_sizes();
    t_held();
    t_held_restart();
    t_hold_limits();
    t_batch_reserve();
    t_stop_preparing();
    t_cpu_threads();
    t_memory_cap();
    t_memory_plan();
    t_log();
    t_fuzz();
    t_structure();
    t_train_updates();
    t_rename_newest();
    t_plans();
    t_split_demand();
    t_datasets_delete();
    t_model_freed();
    t_weights_only();
    t_payload_limits();
    t_after_live();
    t_one_epoch();
    t_train_resume();
    t_crash_resume();
    t_epoch_sync();
    t_stale_progress();
    t_no_fixed_limits();
    t_model_ops();
    t_token_model();
    t_round6a();
    t_sample_utf8();
    t_round6b();
    t_nul_texts();
    t_round6c();
    t_round6d();
    t_text_rows();
    t_cancel_readonly();
    t_limits();
    t_private_files();
    CHECK(server_alive(), "the server is still up");
    proc_stop(&g_proc);
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
