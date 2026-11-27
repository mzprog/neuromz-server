/* integration.c — the server as a separate process, on a random port:
 *
 *   server_it --server PATH [--conformance PATH] --dir DIR [--gpu]
 *
 *   1. start it with known tokens (an admin and a read-only one)
 *   2. the protocol's conformance suite against it (when given)
 *   3. malformed HTTP (garbage, a huge head, a huge length, a slow client,
 *      random bytes): an error answer or a closed connection, never a crash
 *   4. many clients at once; jobs at once (never more than max_concurrent
 *      running); cancelling a queued job
 *   5. a restart: server models and datasets survive, client models do not
 *   6. the structured log: a line per request and per job event
 *   7. fuzz: mutated API requests (JSON bodies, heads, chunked bodies,
 *      uploads) against the live server — NMZS_FUZZ=N requests (default
 *      300; CI's sanitizer builds send more) — then it must still answer
 *   --gpu: jobs on the GPU (exit 77 = skipped when the server has none) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "plat.h"
#include "proc.h"

static int g_fails, g_checks;
static char g_dir[1024], g_server[1024], g_conf[1024], g_port_file[1100], g_log[1100];
static int g_port;
static const char *g_admin = "it-admin-token-0123456789abcdef";
static const char *g_reader = "it-reader-token-0123456789abcdef";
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
    argv[a++] = "--set";
    argv[a++] = "jobs.max_concurrent=2";
    argv[a++] = "--set";
    argv[a++] = "limits.header_timeout_s=2";
    argv[a++] = "--set";
    argv[a++] = "limits.max_upload_mb=8";
    if (extra_key) {
        static char kv[200];
        snprintf(kv, sizeof kv, "%s=%s", extra_key, extra_value);
        argv[a++] = "--set";
        argv[a++] = kv;
    }
    argv[a] = NULL;
    {
        char out[1100];
        path_in(out, sizeof out, "server.out");
        if (proc_start(&g_proc, argv, out)) return -1;
    }
    for (i = 0; i < 200; i++) { /* 10 s for the port file */
        size_t n;
        char *t = plat_read_file(g_port_file, 64, &n);
        if (t) {
            g_port = atoi(t);
            free(t);
            if (g_port > 0) return 0;
        }
        if (proc_wait(&g_proc, 50, NULL) == 0) return -1; /* it exited */
    }
    return -1;
}

/* --------------------------------------------------------- requests */

static int req(const char *token, const char *method, const char *path, const char *ctype, const char *body,
               size_t n, nmzp_response *r) {
    nmzp_client c;
    int rc;
    nmzp_client_init(&c, "127.0.0.1", g_port, token);
    rc = nmzp_client_request(&c, method, path, body ? (ctype ? ctype : "application/json") : NULL, body,
                             body ? (n ? n : strlen(body)) : 0, NULL, r);
    nmzp_client_close(&c);
    return rc ? -1 : r->status;
}

static int status_of(const char *token, const char *method, const char *path, const char *body) {
    nmzp_response r;
    int st = req(token, method, path, NULL, body, 0, &r);
    nmzp_response_free(&r);
    return st;
}

static nmzp_json *get_json(const char *path) {
    nmzp_response r;
    nmzp_json *j = NULL;
    if (req(g_admin, "GET", path, NULL, NULL, 0, &r) == 200) j = nmzp_json_parse(r.body.data, r.body.len, 64, NULL, 0);
    nmzp_response_free(&r);
    return j;
}

/* send raw bytes, read the answer (until close or 5 s): the status, 0 = closed without one */
static int raw(const char *data, size_t n, int read_back) {
    char err[200], buf[4096];
    nmzp_socket s = nmzp_connect("127.0.0.1", g_port, 3000, err, sizeof err);
    long k;
    int status = 0;
    if (s == NMZP_NO_SOCKET) return -1;
    nmzp_send_all(s, data, n);
    if (read_back) {
        k = nmzp_recv(s, buf, sizeof buf - 1, 8000);
        if (k > 12 && !strncmp(buf, "HTTP/1.1 ", 9)) status = atoi(buf + 9);
    }
    nmzp_close(s);
    return status;
}

static int server_alive(void) { return status_of(NULL, "GET", "/v1/health", NULL) == 200; }

static void remove_in(const char *name, void *dir) {
    char full[1200];
    if (!plat_join(full, sizeof full, (const char *)dir, name)) plat_remove(full);
}

/* send raw bytes and read until the server answers or closes, at most ms */
static void raw_quick(const char *data, size_t n, int ms) {
    char err[200], buf[4096];
    nmzp_socket s = nmzp_connect("127.0.0.1", g_port, 3000, err, sizeof err);
    if (s == NMZP_NO_SOCKET) return;
    nmzp_send_all(s, data, n);
    if (ms > 0) nmzp_recv(s, buf, sizeof buf, ms);
    nmzp_close(s);
}

/* --------------------------------------------------------------- tests */

static void t_malformed(void) {
    char *big;
    size_t i;
    CHECK(raw("GARBAGE\r\n\r\n", 11, 1) == 400, "garbage request line");
    CHECK(raw("GET / HTTP/1.1\r\nHost: x\r\nContent-Length: 10000000000\r\n\r\n", 56, 1) == 413, "a 10 GB body");
    CHECK(raw("GET /v1/health HTTP/1.1\r\n\r\n", 27, 1) == 400, "HTTP/1.1 without Host");
    CHECK(raw("GET /v1/health HTTP/3.0\r\nHost: x\r\n\r\n", 37, 1) == 505, "HTTP/3.0");
    big = malloc(40000);
    memcpy(big, "GET / HTTP/1.1\r\nHost: x\r\nX: ", 28);
    for (i = 28; i < 39996; i++) big[i] = 'a';
    memcpy(big + 39996, "\r\n\r\n", 4);
    CHECK(raw(big, 40000, 1) == 431, "a 40 KB head");
    for (i = 0; i < 40000; i++) big[i] = (char)(i * 7919 % 251);
    raw(big, 40000, 0); /* random bytes */
    free(big);
    { /* a slow client: half a head, then silence past the header timeout (2 s) */
        char err[200], buf[512];
        nmzp_socket s = nmzp_connect("127.0.0.1", g_port, 3000, err, sizeof err);
        long k;
        nmzp_send_all(s, "GET /v1/health HTTP/1.1\r\nHo", 27);
        k = nmzp_recv(s, buf, sizeof buf - 1, 6000);
        CHECK(k > 12 && !strncmp(buf, "HTTP/1.1 408", 12), "a slow client gets 408 within the header timeout");
        nmzp_close(s);
    }
    CHECK(raw("POST /v1/models HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", 66, 1) == 400,
          "a malformed chunked body");
    { /* sizes are checked before the library builds anything */
        nmzp_response r;
        int st = req(g_admin, "POST", "/v1/models", NULL, "{\"name\":\"it-huge\",\"args\":[\"2\",\"1000000:relu\",\"1\"]}",
                     0, &r);
        CHECK(st == 422 && r.body.data && strstr(r.body.data, "max_layer_size"), "a layer of a million units: %d", st);
        nmzp_response_free(&r);
        CHECK(status_of(g_admin, "GET", "/v1/models/it-huge", NULL) == 404, "a refused model is not stored");
    }
    CHECK(server_alive(), "the server survived the malformed requests");
}

typedef struct load_arg {
    int ok, n;
} load_arg;

static void hammer(void *arg) {
    load_arg *a = (load_arg *)arg;
    int i;
    for (i = 0; i < a->n; i++) {
        a->ok += status_of(g_admin, "GET", "/v1/capabilities", NULL) == 200;
        a->ok += status_of(g_reader, "POST", "/v1/models/it-xor/predict", "{\"inputs\": [[0, 1], [1, 1]]}") == 200;
    }
}

static void t_concurrent_clients(void) {
    plat_thread t[8];
    load_arg a[8];
    int i, ok = 0;
    for (i = 0; i < 8; i++) {
        a[i].ok = 0;
        a[i].n = 15;
        plat_thread_start(&t[i], hammer, &a[i]);
    }
    for (i = 0; i < 8; i++) {
        plat_thread_join(&t[i]);
        ok += a[i].ok;
    }
    CHECK(ok == 8 * 15 * 2, "%d of %d concurrent requests succeeded", ok, 8 * 15 * 2);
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

/* valid requests of every kind, as the seeds of the mutations */
static size_t fuzz_seed(int k, char *out, size_t cap) {
    static const char *const bodies[][3] = {
        {"POST", "/v1/models", "{\"name\":\"fz-a\",\"args\":[\"2\",\"4\",\"1\"],\"overwrite\":true}"},
        {"POST", "/v1/models",
         "{\"name\":\"fz-b\",\"input\":\"2\",\"layers\":[\"4:tanh\",\"1:sigmoid\"],\"loss\":\"mse\","
         "\"options\":{\"lr\":0.5,\"batch\":4},\"save\":\"client\",\"overwrite\":true}"},
        {"POST", "/v1/models", "{\"name\":\"fz-t\",\"args\":[\"text\",\"embed:4\",\"gru:8\",\"vocab\",\"--data\",\"fz-txt\"]}"},
        {"POST", "/v1/jobs",
         "{\"type\":\"train\",\"model\":\"it-xor\",\"dataset\":\"it-xor\",\"save\":\"client\","
         "\"options\":{\"epochs\":3,\"lr\":0.5}}"},
        {"POST", "/v1/jobs", "{\"type\":\"train\",\"model\":\"it-xor\",\"dataset\":\"it-xor\",\"args\":[\"--epochs\",\"2\"]}"},
        {"POST", "/v1/models/it-xor/predict", "{\"inputs\":[[1,0],[0,1]]}"},
        {"POST", "/v1/models/it-xor/predict", "{\"dataset\":\"it-xor\",\"sample\":2}"},
        {"POST", "/v1/models/it-xor/test", "{\"dataset\":\"it-xor\",\"limit\":0}"},
        {"POST", "/v1/models/it-xor/trace", "{\"inputs\":[1,0],\"target\":[1]}"},
        {"POST", "/v1/models/fz-t/generate", "{\"count\":2,\"length\":8,\"seed\":3,\"temperature\":0.8}"},
        {"POST", "/v1/datasets", "{\"name\":\"fz-p\",\"path\":\"../../etc/passwd\",\"format\":\"text\"}"},
        {"PUT", "/v1/datasets/fz-d?format=csv&overwrite=true", "0,0,0\n0,1,1\n1,0,1\n1,1,0\n"},
        {"PUT", "/v1/datasets/fz-txt?format=text&overwrite=true", "anna\nbob\ncarla\ndavid\n"},
        {"PUT", "/v1/models/fz-m/file?overwrite=true", "\x89NMZ\r\n\x1a\n\x02\x00\x00\x00garbage"},
        {"GET", "/v1/jobs?state=running&access_token=it-admin-token-0123456789abcdef", NULL},
        {"GET", "/v1/jobs/j1/events", NULL},
        {"DELETE", "/v1/models/fz-a", NULL},
        {"OPTIONS", "/v1/models", NULL},
    };
    const int nb = (int)(sizeof bodies / sizeof bodies[0]);
    const char *m = bodies[k % nb][0], *path = bodies[k % nb][1], *body = bodies[k % nb][2];
    int w;
    if (k % (nb + 1) == nb) { /* a chunked body */
        const char *js = "{\"name\":\"fz-c\",\"args\":[\"2\",\"3\",\"1\"],\"overwrite\":true}";
        w = snprintf(out, cap,
                     "POST /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Type: "
                     "application/json\r\nTransfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\n\r\n",
                     g_admin, (unsigned)strlen(js), js);
    } else if (body) {
        w = snprintf(out, cap,
                     "%s %s HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nContent-Type: %s\r\n"
                     "Content-Length: %u\r\n\r\n%s",
                     m, path, g_admin, m[0] == 'P' && m[1] == 'U' ? "application/octet-stream" : "application/json",
                     (unsigned)strlen(body), body);
    } else {
        w = snprintf(out, cap, "%s %s HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\nOrigin: http://x\r\n\r\n", m,
                     path, g_admin);
    }
    return w > 0 && (size_t)w < cap ? (size_t)w : 0;
}

static void t_fuzz(void) {
    static const char k_ins[] = "\r\n:{}[]\",\\0x;%-9e.";
    char buf[1400];
    const char *env = getenv("NMZS_FUZZ");
    int iters = env && atoi(env) > 0 ? atoi(env) : 300, i;
    for (i = 0; i < iters; i++) {
        size_t n = fuzz_seed((int)(rnd() % 1000), buf, sizeof buf - 64);
        int m, muts = (int)(rnd() % 6);
        for (m = 0; m < muts && n; m++) {
            unsigned op = rnd() % 4;
            size_t at = rnd() % n;
            if (op == 0) buf[at] = (char)rnd(); /* flip a byte */
            else if (op == 1) memmove(buf + at, buf + at + 1, n - at - 1), n--; /* delete */
            else if (op == 2 && n + 1 < sizeof buf) { /* insert */
                memmove(buf + at + 1, buf + at, n - at);
                buf[at] = k_ins[rnd() % (sizeof k_ins - 1)];
                n++;
            } else {
                n = at; /* truncate */
            }
        }
        /* read the answer (or give up quickly), or hang up at once */
        raw_quick(buf, n, rnd() % 3 ? 400 : 0);
    }
    CHECK(server_alive(), "the server survived %d mutated requests", iters);
    printf("fuzz: %d mutated requests, the server still answers\n", iters);
}

static void make_xor(const char *name) {
    char body[200];
    snprintf(body, sizeof body, "{\"name\": \"%s\", \"args\": [\"2\", \"4\", \"1\"], \"overwrite\": true}", name);
    CHECK(status_of(g_admin, "POST", "/v1/models", body) / 100 == 2, "create %s", name);
}

static int count_state(const char *state) {
    char path[64];
    nmzp_json *j;
    int n;
    snprintf(path, sizeof path, "/v1/jobs?state=%s", state);
    j = get_json(path);
    n = j && nmzp_json_get(j, "items") ? (int)nmzp_json_get(j, "items")->n : -1;
    nmzp_json_free(j);
    return n;
}

static void t_concurrent_jobs(void) {
    char ids[4][24], path[64], *mid;
    int i, max_running = 0, done = 0, k;
    size_t w = 0;
    nmzp_response r;
    /* jobs long enough to be seen running (XOR's 4 rows finish between two polls):
     * 400 rows at batch 1, 300 epochs — a fraction of a second each, seconds under ASan */
    mid = malloc(4000);
    for (i = 0; i < 400; i++) w += (size_t)snprintf(mid + w, 4000 - w, "%d,%d,%d\n", i & 1, (i >> 1) & 1, (i ^ (i >> 1)) & 1);
    CHECK(req(g_admin, "PUT", "/v1/datasets/it-mid?format=csv&overwrite=1", "text/csv", mid, w, &r) / 100 == 2, "upload it-mid");
    nmzp_response_free(&r);
    free(mid);
    for (i = 0; i < 4; i++) {
        char name[32], body[300];
        nmzp_json *j;
        snprintf(name, sizeof name, "it-par%d", i);
        make_xor(name);
        snprintf(body, sizeof body,
                 "{\"model\": \"%s\", \"dataset\": \"it-mid\", \"options\": {\"epochs\": 300, \"batch\": 1, \"target_loss\": 0}}",
                 name);
        ids[i][0] = '\0';
        CHECK(req(g_admin, "POST", "/v1/jobs", NULL, body, 0, &r) == 202, "submit a job for %s: %d", name, r.status);
        j = nmzp_json_parse(r.body.data, r.body.len, 64, NULL, 0);
        if (nmzp_json_get_str(j, "id")) snprintf(ids[i], sizeof ids[i], "%.23s", nmzp_json_get_str(j, "id"));
        nmzp_json_free(j);
        nmzp_response_free(&r);
    }
    for (k = 0; k < 600 && done < 4; k++) { /* 60 s */
        int running = count_state("running");
        if (running > max_running) max_running = running;
        done = 0;
        for (i = 0; i < 4; i++) {
            nmzp_json *j;
            snprintf(path, sizeof path, "/v1/jobs/%.23s", ids[i]);
            j = get_json(path);
            done += nmzp_json_get_str(j, "state") && !strcmp(nmzp_json_get_str(j, "state"), "succeeded");
            nmzp_json_free(j);
        }
        nmzp_sleep_ms(100);
    }
    CHECK(done == 4, "%d of 4 jobs succeeded", done);
    CHECK(max_running >= 1 && max_running <= 2, "%d jobs ran at once (max_concurrent = 2)", max_running);
}

static void submit_big(const char *model, char *id, size_t n) {
    nmzp_response r;
    char body[300];
    nmzp_json *j;
    snprintf(body, sizeof body,
             "{\"model\": \"%s\", \"dataset\": \"it-big\", \"options\": {\"epochs\": 10000, \"batch\": 1, \"target_loss\": 0}}",
             model);
    id[0] = '\0';
    CHECK(req(g_admin, "POST", "/v1/jobs", NULL, body, 0, &r) == 202, "submit a long job: %d", r.status);
    j = nmzp_json_parse(r.body.data, r.body.len, 64, NULL, 0);
    if (nmzp_json_get_str(j, "id")) snprintf(id, n, "%s", nmzp_json_get_str(j, "id"));
    nmzp_json_free(j);
    nmzp_response_free(&r);
}

static void t_cancel_queued(void) {
    char a[24], b[24], c[24], path[64], *big;
    size_t w = 0;
    int i;
    nmzp_json *j;
    nmzp_response r;
    big = malloc(20000); /* 2000 rows: a job of 10000 epochs at batch 1 runs for minutes */
    for (i = 0; i < 2000; i++) w += (size_t)snprintf(big + w, 20000 - w, "%d,%d,%d\n", i & 1, (i >> 1) & 1, (i ^ (i >> 1)) & 1);
    CHECK(req(g_admin, "PUT", "/v1/datasets/it-big?format=csv&overwrite=1", "text/csv", big, w, &r) / 100 == 2, "upload it-big");
    nmzp_response_free(&r);
    free(big);
    make_xor("it-long1");
    make_xor("it-long2");
    make_xor("it-long3");
    submit_big("it-long1", a, sizeof a);
    submit_big("it-long2", b, sizeof b);
    submit_big("it-long3", c, sizeof c); /* the third waits: two workers */
    nmzp_sleep_ms(300);
    snprintf(path, sizeof path, "/v1/jobs/%s/cancel", c);
    CHECK(status_of(g_admin, "POST", path, "") == 202, "cancel the queued job");
    snprintf(path, sizeof path, "/v1/jobs/%s", c);
    j = get_json(path);
    CHECK(j && !strcmp(nmzp_json_get_str(j, "state"), "cancelled"), "a queued job is cancelled at once");
    nmzp_json_free(j);
    snprintf(path, sizeof path, "/v1/jobs/%s/cancel", a);
    status_of(g_admin, "POST", path, "");
    snprintf(path, sizeof path, "/v1/jobs/%s/cancel", b);
    status_of(g_admin, "POST", path, "");
    snprintf(path, sizeof path, "/v1/jobs/%s/cancel", c);
    CHECK(status_of(g_reader, "POST", path, "") == 403, "a read-only token cannot cancel");
}

static int model_storage(const char *name, char *storage, size_t n) {
    char path[96];
    nmzp_json *j;
    snprintf(path, sizeof path, "/v1/models/%s", name);
    j = get_json(path);
    if (!j) return -1;
    snprintf(storage, n, "%s", nmzp_json_get_str(j, "storage") ? nmzp_json_get_str(j, "storage") : "?");
    nmzp_json_free(j);
    return 0;
}

static void t_restart(void) {
    char st[16];
    double v1 = 0, v2 = 0;
    nmzp_json *j;
    CHECK(status_of(g_admin, "POST", "/v1/models", "{\"name\": \"it-client\", \"args\": [\"2\", \"3\", \"1\"], \"save\": \"client\"}") == 201,
          "a client model");
    j = get_json("/v1/models/it-xor");
    nmzp_json_get_num(j, "version", &v1);
    nmzp_json_free(j);
    proc_stop(&g_proc);
    CHECK(start_server("storage.max_model_mb", "1") == 0, "the server starts again (with max_model_mb = 1)");
    CHECK(model_storage("it-xor", st, sizeof st) == 0 && !strcmp(st, "server"), "a server model survives a restart");
    j = get_json("/v1/models/it-xor");
    nmzp_json_get_num(j, "version", &v2);
    nmzp_json_free(j);
    CHECK(v1 >= 1 && v1 == v2, "with its version (%g, then %g)", v1, v2);
    CHECK(model_storage("it-client", st, sizeof st) != 0, "a client model does not survive a restart");
    CHECK(status_of(g_admin, "GET", "/v1/datasets/it-xor", NULL) == 200, "datasets survive a restart");
    CHECK(status_of(g_reader, "GET", "/v1/models", NULL) == 200, "the tokens still work");
    { /* 361 k parameters = 1.4 MiB of weights: refused once built, before it is stored */
        nmzp_response r;
        int code = req(g_admin, "POST", "/v1/models", NULL, "{\"name\":\"it-big\",\"args\":[\"600\",\"600\",\"1\"]}", 0, &r);
        CHECK(code == 413 && r.body.data && strstr(r.body.data, "max_model_mb"), "a model over max_model_mb: %d", code);
        nmzp_response_free(&r);
        CHECK(status_of(g_admin, "GET", "/v1/models/it-big", NULL) == 404, "and it is not stored");
    }
}

static void t_log(void) {
    size_t n;
    char *text = plat_read_file(g_log, (size_t)64 << 20, &n);
    CHECK(text && strstr(text, "event=request") && strstr(text, "status=200"), "request lines in the log");
    CHECK(text && strstr(text, "event=job") && strstr(text, "state=succeeded"), "job lines in the log");
    CHECK(text && !strstr(text, g_admin) && !strstr(text, g_reader), "no token in the log");
    free(text);
}

static int t_gpu(void) {
    nmzp_json *caps = get_json("/v1/capabilities"), *j;
    const nmzp_json *b;
    size_t i;
    int cuda = 0, k;
    char ida[24], idb[24], path[64], names[4096];
    nmzp_response r;
    b = nmzp_json_get(caps, "backends");
    for (i = 0; b && i < b->n; i++) {
        int av = 0;
        if (nmzp_json_get_str(b->items[i], "name") && !strcmp(nmzp_json_get_str(b->items[i], "name"), "cuda") &&
            nmzp_json_get_bool(b->items[i], "available", &av) && av)
            cuda = 1;
    }
    nmzp_json_free(caps);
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
        CHECK(req(g_admin, "PUT", "/v1/datasets/it-names?format=text&overwrite=1", "text/plain", names, w, &r) / 100 == 2,
              "upload names");
        nmzp_response_free(&r);
    }
    CHECK(status_of(g_admin, "POST", "/v1/models",
                    "{\"name\": \"it-gpu\", \"preset\": \"names-gpt\", \"dataset\": \"it-names\", \"overwrite\": true}") / 100 == 2,
          "a Transformer for the GPU");
    CHECK(status_of(g_admin, "POST", "/v1/models",
                    "{\"name\": \"it-cpu\", \"preset\": \"names-lstm\", \"dataset\": \"it-names\", \"overwrite\": true}") / 100 == 2,
          "an LSTM for the CPU");
    {
        nmzp_json *jj;
        CHECK(req(g_admin, "POST", "/v1/jobs", NULL,
                  "{\"model\": \"it-gpu\", \"dataset\": \"it-names\", \"device\": \"cuda\", \"options\": {\"epochs\": 3, \"patience\": 0}}", 0, &r) == 202,
              "a GPU job");
        jj = nmzp_json_parse(r.body.data, r.body.len, 64, NULL, 0);
        snprintf(ida, sizeof ida, "%s", nmzp_json_get_str(jj, "id") ? nmzp_json_get_str(jj, "id") : "");
        nmzp_json_free(jj);
        nmzp_response_free(&r);
        CHECK(req(g_admin, "POST", "/v1/jobs", NULL,
                  "{\"model\": \"it-cpu\", \"dataset\": \"it-names\", \"device\": \"cpu\", \"options\": {\"epochs\": 3, \"patience\": 0}}", 0, &r) == 202,
              "a CPU job beside it");
        jj = nmzp_json_parse(r.body.data, r.body.len, 64, NULL, 0);
        snprintf(idb, sizeof idb, "%s", nmzp_json_get_str(jj, "id") ? nmzp_json_get_str(jj, "id") : "");
        nmzp_json_free(jj);
        nmzp_response_free(&r);
    }
    for (k = 0; k < 1200; k++) { /* 120 s */
        int done = 0;
        snprintf(path, sizeof path, "/v1/jobs/%s", ida);
        j = get_json(path);
        done += j && strcmp(nmzp_json_get_str(j, "state"), "queued") && strcmp(nmzp_json_get_str(j, "state"), "running");
        nmzp_json_free(j);
        snprintf(path, sizeof path, "/v1/jobs/%s", idb);
        j = get_json(path);
        done += j && strcmp(nmzp_json_get_str(j, "state"), "queued") && strcmp(nmzp_json_get_str(j, "state"), "running");
        nmzp_json_free(j);
        if (done == 2) break;
        nmzp_sleep_ms(100);
    }
    snprintf(path, sizeof path, "/v1/jobs/%s", ida);
    j = get_json(path);
    {
        double peak = 0;
        CHECK(j && !strcmp(nmzp_json_get_str(j, "state"), "succeeded"), "the GPU job succeeded: %s",
              j && nmzp_json_get(j, "error") && nmzp_json_get_str(nmzp_json_get(j, "error"), "message")
                  ? nmzp_json_get_str(nmzp_json_get(j, "error"), "message")
                  : "");
        CHECK(j && nmzp_json_get_str(j, "device") && !strcmp(nmzp_json_get_str(j, "device"), "cuda"), "it ran on cuda");
        CHECK(j && nmzp_json_get_num(j, "gpu_memory_peak_mb", &peak) && peak > 0, "it reports its GPU memory");
    }
    nmzp_json_free(j);
    snprintf(path, sizeof path, "/v1/jobs/%s", idb);
    j = get_json(path);
    CHECK(j && !strcmp(nmzp_json_get_str(j, "state"), "succeeded") && !strcmp(nmzp_json_get_str(j, "device"), "cpu"),
          "the CPU job beside it succeeded");
    nmzp_json_free(j);
    CHECK(status_of(g_admin, "POST", "/v1/models/it-gpu/generate", "{\"count\": 3, \"device\": \"cuda\"}") == 200,
          "generate on the GPU");
    return 0;
}

/* ------------------------------------------------------------- main */

int main(int argc, char **argv) {
    int i, gpu = 0, rc = 0;
    char tokens[1100];
    nmzp_response r;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--server") && i + 1 < argc) snprintf(g_server, sizeof g_server, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--conformance") && i + 1 < argc) snprintf(g_conf, sizeof g_conf, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) snprintf(g_dir, sizeof g_dir, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--gpu")) gpu = 1;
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
        char text[600], h1[65], h2[65];
        char models[1100], sets[1100];
        nmzp_sha256_hex(g_admin, strlen(g_admin), h1);
        nmzp_sha256_hex(g_reader, strlen(g_reader), h2);
        snprintf(text, sizeof text, "# the integration test's tokens\nadmin admin sha256:%s\nreader read %s\n", h1, g_reader);
        plat_write_file(tokens, text, strlen(text));
        (void)h2;
        /* a fresh start: no models or datasets from an earlier run */
        path_in(models, sizeof models, "models");
        path_in(sets, sizeof sets, "datasets");
        {
            static char dirs[2][1100];
            int d;
            snprintf(dirs[0], sizeof dirs[0], "%s", models);
            snprintf(dirs[1], sizeof dirs[1], "%s", sets);
            for (d = 0; d < 2; d++) {
                plat_mkdirs(dirs[d]);
                plat_list_dir(dirs[d], "", remove_in, dirs[d]); /* a failed run must not leave models behind */
            }
        }
    }
    plat_remove(g_log);
    if (start_server(NULL, NULL)) {
        fprintf(stderr, "FAIL: the server did not start (see %s/server.out)\n", g_dir);
        return 1;
    }
    printf("server on port %d\n", g_port);
    if (gpu) {
        rc = t_gpu();
        proc_stop(&g_proc);
        if (rc == 77) return 77;
        printf("%d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
    if (g_conf[0]) {
        proc cp;
        char url[64], out[1100];
        const char *cargv[10];
        int code = -1;
        snprintf(url, sizeof url, "http://127.0.0.1:%d", g_port);
        path_in(out, sizeof out, "conformance.log");
        plat_remove(out);
        cargv[0] = g_conf;
        cargv[1] = "--url";
        cargv[2] = url;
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
    CHECK(req(g_admin, "PUT", "/v1/datasets/it-xor?format=csv&overwrite=1", "text/csv", k_xor, 0, &r) / 100 == 2, "upload xor");
    nmzp_response_free(&r);
    make_xor("it-xor");
    CHECK(status_of(g_admin, "POST", "/v1/jobs", "{\"model\": \"it-xor\", \"dataset\": \"it-xor\"}") == 202, "train it-xor");
    t_malformed();
    t_concurrent_clients();
    t_concurrent_jobs();
    t_cancel_queued();
    t_restart();
    t_log();
    t_fuzz();
    CHECK(server_alive(), "the server is still up");
    proc_stop(&g_proc);
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
