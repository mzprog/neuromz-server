/* accounts_it.c — users, projects, settings and the persistent queue, with
 * the server as a separate process on a random port:
 *
 *   server_accounts_it --server PATH --dir DIR [--jobs N]
 *
 *   1. a store made in tokens mode (a model, a dataset, the tokens "laptop"
 *      and "boss"); users mode refuses to start without an admin;
 *      --create-admin from standard input; then users mode: the tokens
 *      file is imported, "laptop" still works and sees its model in the
 *      project "default"
 *   2. password logins: right, wrong, an unknown name (the same answer,
 *      and the same fake salt every time), the lockout and its end
 *   3. users and isolation: alice and bob in their own projects; bob cannot
 *      see or touch alice's project until she grants him a role; a reader
 *      reads, a trainer trains, neither deletes her model
 *   4. settings: inherited and tightened (quota, max_epochs), refused
 *      when they would exceed the level above; quotas enforced
 *   5. API tokens with a scope; a password change; the audit log
 *   6. jobs: a batch and its progress; thousands of jobs listed in pages
 *      that the client library reads (its jobs.list paging); a
 *      restart in the middle of the queue (a crash, then a clean stop): the
 *      running job resumes, the queued ones stay queued; jobs.retry
 *   7. the heartbeat: a server that stops answering is noticed in seconds
 *   8. fuzz: mutated password handshakes and requests of the new
 *      operations; the server still answers
 *   9. (2.3.0) no fixed limits: an admin of a 64-character name and a
 *      700-byte password from standard input logs in (the password was
 *      cut at 511 bytes); [auth] max_lockout_s caps the doubling lockout */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "plat.h"
#include "proc.h"

static int g_fails, g_checks;
static char g_dir[1024], g_server[1024], g_conf[1024], g_port_file[1100], g_log[1100];
static int g_port, g_njobs = 2000;
static proc g_proc;
static const char *k_laptop = "it-laptop-token-0123456789abcdef";
static const char *k_boss = "it-boss-token-0123456789abcdef00";
static const char *k_root_pw = "root password, long enough";
static char g_long_name[65], g_long_pw[701]; /* (2.3.0) a name of 64 characters, a password of 700 bytes */
#define ITER 4096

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

/* ------------------------------------------------------------ the server */

static int server_argv(const char **argv, int a, char store[][1300], int *ns, const char *mode) {
    static char models[1100], sets[1100], tokens[1100], accounts[1100], jobs[1100], audit[1100];
    path_in(models, sizeof models, "models");
    path_in(sets, sizeof sets, "datasets");
    path_in(tokens, sizeof tokens, "tokens.conf");
    path_in(accounts, sizeof accounts, "accounts.json");
    path_in(jobs, sizeof jobs, "jobs");
    path_in(audit, sizeof audit, "audit.log");
    argv[a++] = "--models-dir";
    argv[a++] = models;
    argv[a++] = "--datasets-dir";
    argv[a++] = sets;
    argv[a++] = "--tokens-file";
    argv[a++] = tokens;
#define SET(kv)                                                                                                        \
    do {                                                                                                               \
        argv[a++] = "--set";                                                                                           \
        argv[a++] = (kv);                                                                                              \
    } while (0)
    snprintf(store[(*ns)], 1300, "auth.accounts_file=%s", accounts);
    SET(store[(*ns)++]);
    snprintf(store[(*ns)], 1300, "jobs.dir=%s", jobs);
    SET(store[(*ns)++]);
    snprintf(store[(*ns)], 1300, "logging.audit_file=%s", audit);
    SET(store[(*ns)++]);
    snprintf(store[(*ns)], 1300, "auth.mode=%s", mode);
    SET(store[(*ns)++]);
    SET("auth.password_iterations=4096");
    SET("auth.max_failures=3");
    SET("auth.lockout_s=2");
    SET("auth.ip_max_failures=100000");
    SET("jobs.queue_size=100000");
    SET("storage.quota_per_user_mb=50");
    SET("limits.max_epochs=100000000");
    SET("network.idle_timeout_s=60");
#undef SET
    return a;
}

static int start(const char *mode, const char *extra) {
    const char *argv[64];
    char store[8][1300];
    int a = 0, ns = 0, i;
    plat_remove(g_port_file);
    argv[a++] = g_server;
    argv[a++] = "--port";
    argv[a++] = "0";
    argv[a++] = "--port-file";
    argv[a++] = g_port_file;
    argv[a++] = "--log-file";
    argv[a++] = g_log;
    a = server_argv(argv, a, store, &ns, mode);
    argv[a++] = "--set";
    argv[a++] = extra ? extra : "jobs.max_concurrent=2";
    argv[a] = NULL;
    {
        char out[1100];
        path_in(out, sizeof out, "server.out");
        if (proc_start(&g_proc, argv, out)) return -1;
    }
    for (i = 0; i < 400; i++) {
        size_t n;
        char *t = plat_read_file(g_port_file, 64, &n);
        if (t) {
            g_port = atoi(t);
            free(t);
            if (g_port > 0) return 0;
        }
        if (proc_wait(&g_proc, 50, NULL) == 0) return -1;
    }
    return -1;
}

/* the server run once with argv's extra, its exit code (and output in out.txt) */
static int run_once(const char *mode, const char *a1, const char *a2, const char *stdin_file) {
    const char *argv[64];
    char store[8][1300], out[1100];
    int a = 0, ns = 0, code = -1;
    proc p;
    argv[a++] = g_server;
    a = server_argv(argv, a, store, &ns, mode);
    if (a1) argv[a++] = a1;
    if (a2) argv[a++] = a2;
    argv[a] = NULL;
    path_in(out, sizeof out, "once.out");
    plat_remove(out);
    if (proc_start_in(&p, argv, out, stdin_file)) return -1;
    if (proc_wait(&p, 120000, &code) != 0) proc_kill(&p);
    return code;
}

static int file_has(const char *name, const char *needle) {
    char path[1100], *t;
    size_t n;
    int r;
    path_in(path, sizeof path, name);
    if (!(t = plat_read_file(path, 64u << 20, &n))) return 0;
    r = strstr(t, needle) != NULL;
    free(t);
    return r;
}

/* ------------------------------------------------------------ clients */

typedef struct who {
    const char *token, *user, *password;
} who;

static void client_for(nmzp_client *c, const who *w) {
    nmzp_client_init(c, "127.0.0.1", g_port, w->token);
    if (w->user) nmzp_client_login(c, w->user, w->password);
    nmzp_client_program(c, "server_accounts_it", NULL);
    c->timeout_ms = 120000;
}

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

/* one call on c: "ok" (*v, unless NULL), the error's name, or "connection" */
static const char *call_on(nmzp_client *c, req *r, nmzp_val **v, nmzp_error *eo) {
    static char out[8][48];
    static int k;
    nmzp_error e = {0};
    nmzp_val *got = NULL;
    int rc;
    nmzp_mw_end_map(&r->w);
    rc = nmzp_call(c, &r->b, &got, &e);
    nmzp_buf_free(&r->b);
    k = (k + 1) % 8;
    if (rc == 0) {
        if (v) *v = got;
        else nmzp_val_free(got);
        nmzp_error_clear(&e);
        return "ok";
    }
    if (v) *v = NULL;
    snprintf(out[k], sizeof out[k], "%s", rc == 1 ? e.name : "connection");
    if (eo) { /* the caller's now (what it held freed) */
        nmzp_error_clear(eo);
        *eo = e;
    } else {
        nmzp_error_clear(&e);
    }
    return out[k];
}

/* one call on a connection of its own */
static const char *call_as(const who *w, req *r, nmzp_val **v) {
    nmzp_client c;
    const char *res;
    client_for(&c, w);
    res = call_on(&c, r, v, NULL);
    nmzp_client_free(&c);
    return res;
}

/* connect only: "ok", or the error's name */
static const char *login(const who *w, nmzp_client *keep, nmzp_error *eo) {
    nmzp_client c;
    nmzp_error e = {0};
    static char out[48];
    client_for(&c, w);
    if (nmzp_client_connect(&c, &e) == 0) {
        if (keep) *keep = c;
        else nmzp_client_free(&c);
        nmzp_error_clear(&e);
        return "ok";
    }
    nmzp_client_free(&c);
    snprintf(out, sizeof out, "%s", e.code > 0 ? e.name : "connection");
    if (eo) { /* the caller's now (what it held freed) */
        nmzp_error_clear(eo);
        *eo = e;
    } else {
        nmzp_error_clear(&e);
    }
    return out;
}

static void upload(const who *w, const char *project, const char *name, const char *data, size_t n, const char **res) {
    nmzp_client c;
    req r;
    nmzp_error e = {0};
    nmzp_val *v = NULL;
    begin(&r, "datasets.upload");
    if (project) nmzp_mw_kstr(&r.w, "project", project);
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kstr(&r.w, "format", "csv");
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kint(&r.w, "size", (long long)n);
    nmzp_mw_end_map(&r.w);
    client_for(&c, w);
    {
        int rc = nmzp_call_upload_mem(&c, &r.b, data, n, &v, &e);
        static char out[48];
        snprintf(out, sizeof out, "%s", rc == 0 ? "ok" : rc == 1 ? e.name : "connection");
        *res = out;
    }
    nmzp_val_free(v);
    nmzp_buf_free(&r.b);
    nmzp_client_free(&c);
    nmzp_error_clear(&e);
}

static const char *k_xor = "0,0,0\n0,1,1\n1,0,1\n1,1,0\n";

static const char *create_model(const who *w, const char *project, const char *name, const char *layers) {
    req r;
    begin(&r, "models.create");
    if (project) nmzp_mw_kstr(&r.w, "project", project);
    nmzp_mw_kstr(&r.w, "name", name);
    nmzp_mw_kbool(&r.w, "overwrite", 1);
    nmzp_mw_kstr(&r.w, "save", "server");
    nmzp_mw_key(&r.w, "args");
    nmzp_mw_arr(&r.w);
    { /* the words of layers */
        const char *p = layers;
        while (*p) {
            const char *sp = strchr(p, ' ');
            size_t l = sp ? (size_t)(sp - p) : strlen(p);
            if (l) nmzp_mw_strn(&r.w, p, l);
            p += l;
            while (*p == ' ') p++;
        }
    }
    nmzp_mw_end_arr(&r.w);
    return call_as(w, &r, NULL);
}

/* a verifier for users.create / users.passwd: salt, iterations, stored_key, server_key */
static void verifier(nmzp_mw *w, const char *password) {
    unsigned char salt[16];
    nmzp_pw_key k;
    nmzp_random(salt, sizeof salt);
    nmzp_pw_keys(password, strlen(password), salt, 16, ITER, &k);
    nmzp_mw_kbin(w, "salt", salt, 16);
    nmzp_mw_kint(w, "iterations", ITER);
    nmzp_mw_kbin(w, "stored_key", k.stored_key, 32);
    nmzp_mw_kbin(w, "server_key", k.server_key, 32);
}

/* save=server claims the model (one writer per model): a job beside another on the same model uses save=client */
static const char *train_save(const who *w, const char *project, const char *model, const char *dataset, int epochs,
                              const char *batch, char *id_out, size_t idn, const char *save) {
    req r;
    nmzp_val *v = NULL;
    const char *res;
    begin(&r, "jobs.train");
    if (project) nmzp_mw_kstr(&r.w, "project", project);
    nmzp_mw_kstr(&r.w, "model", model);
    nmzp_mw_kstr(&r.w, "dataset", dataset);
    nmzp_mw_kstr(&r.w, "device", "cpu");
    nmzp_mw_kstr(&r.w, "save", save);
    if (batch) nmzp_mw_kstr(&r.w, "batch", batch);
    nmzp_mw_key(&r.w, "options");
    nmzp_mw_map(&r.w);
    nmzp_mw_kint(&r.w, "epochs", epochs);
    if (epochs > 1000) nmzp_mw_kfloat(&r.w, "target_loss", 0); /* runs until stopped */
    nmzp_mw_end_map(&r.w);
    res = call_as(w, &r, &v);
    if (id_out) snprintf(id_out, idn, "%s", v && nmzp_get_str(v, "id") ? nmzp_get_str(v, "id") : "");
    nmzp_val_free(v);
    return res;
}

static const char *train(const who *w, const char *project, const char *model, const char *dataset, int epochs,
                         const char *batch, char *id_out, size_t idn) {
    return train_save(w, project, model, dataset, epochs, batch, id_out, idn, "server");
}

static nmzp_val *job_status(const who *w, const char *id) {
    req r;
    nmzp_val *v = NULL;
    begin(&r, "jobs.status");
    nmzp_mw_kstr(&r.w, "id", id);
    call_as(w, &r, &v);
    return v;
}

static int wait_state(const who *w, const char *id, const char *state, int seconds) {
    int i;
    for (i = 0; i < seconds * 10; i++) {
        nmzp_val *v = job_status(w, id);
        int ok = v && nmzp_get_str(v, "state") && !strcmp(nmzp_get_str(v, "state"), state);
        nmzp_val_free(v);
        if (ok) return 1;
        nmzp_sleep_ms(100);
    }
    return 0;
}

/* ------------------------------------------------------- raw handshake */

/* GREETING, then a password HELLO for name: the CHALLENGE's salt and iterations; 0 = ok */
static int raw_challenge(const char *name, unsigned char salt[16], long long *iterations) {
    char err[200];
    nmzp_socket s = nmzp_connect("127.0.0.1", g_port, 5000, err, sizeof err);
    nmzp_buf rx, hello;
    nmzp_mw w;
    unsigned char nc[32], pre[NMZP_PREFIX];
    int got = 0, r = -1;
    double t0 = nmzp_clock();
    if (s == NMZP_NO_SOCKET) return -1;
    nmzp_buf_init(&rx);
    nmzp_buf_init(&hello);
    nmzp_random(nc, sizeof nc);
    while (nmzp_clock() - t0 < 10) {
        char tmp[65536];
        nmzp_frame_head h;
        const unsigned char *p;
        size_t used;
        int code;
        long k;
        int fr = nmzp_frame_next(rx.data ? rx.data : "", rx.len, 65536, &h, &p, &used, &code);
        if (fr < 0) break;
        if (fr == 1) {
            if (got == 0 && h.type == NMZP_GREETING) {
                nmzp_prefix_put(pre, 1, 0);
                nmzp_buf_add(&hello, pre, sizeof pre);
                nmzp_mw_init(&w, &hello);
                nmzp_mw_map(&w);
                nmzp_mw_kstr(&w, "client", "raw");
                nmzp_mw_kstr(&w, "version", "0");
                nmzp_mw_kstr(&w, "auth", "password");
                nmzp_mw_kbin(&w, "nonce", nc, 32);
                nmzp_mw_kstr(&w, "user", name);
                nmzp_mw_end_map(&w);
                nmzp_frame_send(s, NMZP_HELLO, 0, 0, hello.data, hello.len);
                got = 1;
            } else if (got == 1 && h.type == NMZP_CHALLENGE) {
                nmzp_val *v = nmzp_decode(p, h.length, NULL, 0);
                size_t sn = 0;
                const unsigned char *sp = nmzp_bin(nmzp_get(v, "salt"), &sn);
                if (sp && sn == 16 && nmzp_get_int(v, "iterations", iterations)) {
                    memcpy(salt, sp, 16);
                    r = 0;
                }
                nmzp_val_free(v);
                break;
            } else {
                break;
            }
            nmzp_buf_consume(&rx, used);
            continue;
        }
        k = nmzp_recv(s, tmp, sizeof tmp, 1000);
        if (k == -2) continue;
        if (k <= 0) break;
        nmzp_buf_add(&rx, tmp, (size_t)k);
    }
    nmzp_close(s);
    nmzp_buf_free(&rx);
    nmzp_buf_free(&hello);
    return r;
}

/* ------------------------------------------------- a silent fake server */

typedef struct fake {
    nmzp_socket ls;
    int port;
    volatile int stop;
} fake;

/* greets (auth none), welcomes, then reads and answers nothing: not even PING */
static void fake_server(void *arg) {
    fake *f = (fake *)arg;
    int timed_out;
    char peer[64];
    nmzp_socket s = nmzp_accept(f->ls, 10000, &timed_out, peer, sizeof peer);
    nmzp_buf b;
    nmzp_mw w;
    unsigned char pre[NMZP_PREFIX], nonce[32] = {0};
    if (s == NMZP_NO_SOCKET) return;
    nmzp_buf_init(&b);
    nmzp_prefix_put(pre, 1, 0);
    nmzp_buf_add(&b, pre, sizeof pre);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "server", "fake");
    nmzp_mw_kstr(&w, "version", "0");
    nmzp_mw_kint(&w, "min_major", 1);
    nmzp_mw_kstr(&w, "auth", "none");
    nmzp_mw_kbin(&w, "nonce", nonce, 32);
    nmzp_mw_kint(&w, "max_frame", 65536);
    nmzp_mw_end_map(&w);
    nmzp_frame_send(s, NMZP_GREETING, 0, 0, b.data, b.len);
    {
        char tmp[4096];
        long k = nmzp_recv(s, tmp, sizeof tmp, 5000); /* the HELLO */
        (void)k;
    }
    nmzp_buf_clear(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "protocol", "1.0");
    nmzp_mw_kstr(&w, "user", "anonymous");
    nmzp_mw_kint(&w, "max_frame", 65536);
    nmzp_mw_kint(&w, "max_inflight", 8);
    nmzp_mw_kint(&w, "heartbeat_s", 1);
    nmzp_mw_end_map(&w);
    nmzp_frame_send(s, NMZP_WELCOME, 0, 0, b.data, b.len);
    while (!f->stop) { /* swallow everything */
        char tmp[4096];
        if (nmzp_recv(s, tmp, sizeof tmp, 200) == 0) break;
    }
    nmzp_buf_free(&b);
    nmzp_close(s);
}

static void t_heartbeat(void) {
    fake f;
    plat_thread t;
    char err[200];
    nmzp_client c;
    req r;
    nmzp_error e = {0};
    double t0;
    const char *res;
    memset(&f, 0, sizeof f);
    f.ls = nmzp_listen("127.0.0.1", 0, 4, &f.port, err, sizeof err);
    CHECK(f.ls != NMZP_NO_SOCKET, "a listening socket for the silent server");
    if (f.ls == NMZP_NO_SOCKET) { nmzp_error_clear(&e); return; }
    plat_thread_start(&t, fake_server, &f);
    nmzp_client_init(&c, "127.0.0.1", f.port, "");
    c.ping_ms = 500;
    c.lost_ms = 2500;
    c.timeout_ms = 600000; /* a slow server would be waited for: ten minutes */
    t0 = nmzp_clock();
    begin(&r, "health");
    res = call_on(&c, &r, NULL, &e);
    CHECK(!strcmp(res, "connection") && strstr(nmzp_error_message(&e), "lost") && nmzp_clock() - t0 < 6,
          "a server that answers nothing, not even PING, is reported lost in seconds (%.1f s: %s)", nmzp_clock() - t0,
          nmzp_error_message(&e));
    nmzp_client_free(&c);
    f.stop = 1;
    plat_thread_join(&t);
    nmzp_close(f.ls);
    nmzp_error_clear(&e);
}

/* ------------------------------------------------------------ the parts */

static who g_root, g_laptop, g_boss, g_alice, g_bob;

/* an idle spell longer than lost_ms is not a lost connection: the next call works */
static void t_heartbeat_idle(void) {
    nmzp_client c;
    req r;
    nmzp_error e = {0};
    const char *res;
    client_for(&c, &g_root);
    c.ping_ms = 500;
    c.lost_ms = 2000;
    CHECK(nmzp_client_connect(&c, &e) == 0, "connect: %s", c.err);
    nmzp_sleep_ms(3000);
    begin(&r, "health");
    res = call_on(&c, &r, NULL, &e);
    CHECK(!strcmp(res, "ok"), "after 3 s idle (lost_ms 2 s) the next call still works (%s: %s)", res, nmzp_error_message(&e));
    nmzp_client_free(&c);
    nmzp_error_clear(&e);
}

static void t_migration(void) {
    char path[1100], tokens[400], pwfile[1100];
    const char *res;
    req r;
    nmzp_val *v = NULL;
    int code;
    /* 1. a tokens-mode store */
    path_in(path, sizeof path, "tokens.conf");
    snprintf(tokens, sizeof tokens, "laptop train %s\nboss admin %s\n", k_laptop, k_boss);
    plat_write_file(path, tokens, strlen(tokens));
    CHECK(start("tokens", NULL) == 0, "the server starts in tokens mode");
    upload(&g_laptop, NULL, "xor", k_xor, strlen(k_xor), &res);
    CHECK(!strcmp(res, "ok"), "laptop uploads a dataset in tokens mode (%s)", res);
    res = create_model(&g_laptop, NULL, "lm", "2 4 1");
    CHECK(!strcmp(res, "ok"), "laptop creates a model in tokens mode (%s)", res);
    begin(&r, "projects.list");
    res = call_as(&g_laptop, &r, &v);
    CHECK(!strcmp(res, "ok") && nmzp_get(v, "items") && nmzp_get(v, "items")->n == 1, "tokens mode has one project, default");
    nmzp_val_free(v);
    begin(&r, "projects.create");
    nmzp_mw_kstr(&r.w, "name", "nope");
    CHECK(!strcmp(call_as(&g_boss, &r, NULL), "forbidden"), "tokens mode creates no projects");
    proc_stop(&g_proc);
    /* 2. users mode without an admin does not start; --create-admin makes one */
    code = run_once("users", NULL, NULL, NULL);
    CHECK(code == 2 && file_has("once.out", "--create-admin"), "users mode without an admin refuses to start (exit %d)", code);
    path_in(pwfile, sizeof pwfile, "pw.txt");
    plat_write_file(pwfile, "root password, long enough\n", strlen(k_root_pw) + 1);
    code = run_once("users", "--create-admin", "root", pwfile);
    CHECK(code == 0, "--create-admin root reads the password from standard input (exit %d)", code);
    plat_remove(pwfile);
    CHECK(!file_has("accounts.json", k_root_pw), "the accounts file does not hold the password");
    { /* (2.3.0) a password of 700 bytes from standard input, whole; an admin's name of 64 characters */
        char *line = malloc(sizeof g_long_pw + 1);
        if (line) {
            memcpy(line, g_long_pw, 700);
            line[700] = '\n';
            plat_write_file(pwfile, line, 701);
            free(line);
        }
        code = run_once("users", "--create-admin", g_long_name, pwfile);
        CHECK(code == 0, "--create-admin of a 64-character name, with a 700-byte password (exit %d)", code);
        plat_remove(pwfile);
    }
    /* 3. users mode: the tokens are imported */
    CHECK(start("users", NULL) == 0, "the server starts in users mode");
    begin(&r, "models.list");
    res = call_as(&g_laptop, &r, &v);
    CHECK(!strcmp(res, "ok") && nmzp_get(v, "items") && nmzp_get(v, "items")->n == 1,
          "laptop's token still works after the switch, and it sees its model in default (%s)", res);
    nmzp_val_free(v);
    begin(&r, "server.info");
    res = call_as(&g_laptop, &r, &v);
    CHECK(v && !strcmp(nmzp_get_str(nmzp_get(v, "user"), "name"), "laptop") &&
              !strcmp(nmzp_get_str(nmzp_get(v, "user"), "project"), "default") && !strcmp(nmzp_get_str(v, "mode"), "users"),
          "laptop is a user of the project default now");
    nmzp_val_free(v);
    begin(&r, "projects.describe");
    nmzp_mw_kstr(&r.w, "name", "default");
    res = call_as(&g_root, &r, &v);
    CHECK(!strcmp(res, "ok") && v && !strcmp(nmzp_get_str(v, "owner"), "root"), "the admin owns the project default (%s)", res);
    nmzp_val_free(v);
}

static void t_logins(void) {
    who wrong = {NULL, "root", "not the password"}, ghost = {NULL, "ghost", "whatever it is"};
    nmzp_error e = {0};
    unsigned char s1[16], s2[16], s3[16];
    long long it1 = 0, it2 = 0;
    int i;
    CHECK(!strcmp(login(&g_root, NULL, NULL), "ok"), "root logs in with the password (the server proves itself too)");
    CHECK(!strcmp(login(&wrong, NULL, &e), "unauthorized"), "a wrong password: unauthorized");
    {
        size_t n1 = strlen(nmzp_error_message(&e)) + 1;
        char *m1 = malloc(n1);
        if (m1) memcpy(m1, nmzp_error_message(&e), n1);
        CHECK(m1 && !strcmp(login(&ghost, NULL, &e), "unauthorized") && !strcmp(nmzp_error_message(&e), m1),
              "an unknown user gets the same answer as a wrong password");
        free(m1);
    }
    CHECK(raw_challenge("ghost-user", s1, &it1) == 0 && raw_challenge("ghost-user", s2, &it2) == 0 && !memcmp(s1, s2, 16) &&
              it1 == it2 && it1 == ITER,
          "an unknown name's salt is the same every time, with the server's iterations");
    CHECK(raw_challenge("ghost-other", s3, &it1) == 0 && memcmp(s1, s3, 16), "and another unknown name has another one");
    /* the lockout: 3 failures for a name (existing or not) */
    for (i = 0; i < 3; i++) login(&ghost, NULL, &e);
    {
        const char *res = login(&ghost, NULL, &e);
        CHECK(!strcmp(res, "too_many_failures"), "after 3 failures the name is locked (%s: %s)", res, nmzp_error_message(&e));
    }
    nmzp_sleep_ms(2600);
    CHECK(!strcmp(login(&ghost, NULL, &e), "unauthorized"), "and unlocked after lockout_s");
    CHECK(!strcmp(login(&g_root, NULL, NULL), "ok"), "the other names were never locked");
    nmzp_error_clear(&e);
}

/* one predict (inputs [0, 1]) as w: the result's name; *cache = where its net came from, *outs = its outputs */
static const char *predict_as(const who *w, const char *project, const char *model, char *cache, size_t cn, int *outs) {
    req r;
    nmzp_val *v = NULL;
    const char *res;
    begin(&r, "models.predict");
    if (project) nmzp_mw_kstr(&r.w, "project", project);
    nmzp_mw_kstr(&r.w, "name", model);
    nmzp_mw_key(&r.w, "inputs");
    nmzp_mw_arr(&r.w);
    nmzp_mw_arr(&r.w);
    nmzp_mw_int(&r.w, 0);
    nmzp_mw_int(&r.w, 1);
    nmzp_mw_end_arr(&r.w);
    nmzp_mw_end_arr(&r.w);
    res = call_as(w, &r, &v);
    snprintf(cache, cn, "%s", nmzp_get_str(v, "model_cache") ? nmzp_get_str(v, "model_cache") : "");
    {
        const nmzp_val *sh = nmzp_get(v, "shape"); /* [rows, outputs] */
        long long n = -1;
        *outs = sh && sh->n == 2 && nmzp_int(nmzp_at(sh, 1), &n) ? (int)n : -1;
    }
    nmzp_val_free(v);
    return res;
}

static void t_users_projects(void) {
    req r;
    nmzp_val *v = NULL;
    const char *res;
    /* root makes alice and bob (the passwords never travel: their verifiers do) */
    begin(&r, "users.create");
    nmzp_mw_kstr(&r.w, "name", "alice");
    verifier(&r.w, "alice's password");
    res = call_as(&g_root, &r, &v);
    CHECK(!strcmp(res, "ok") && v && !strcmp(nmzp_get_str(v, "default_project"), "alice"), "root creates alice (%s)", res);
    nmzp_val_free(v);
    begin(&r, "users.create");
    nmzp_mw_kstr(&r.w, "name", "bob");
    verifier(&r.w, "bob's password!");
    CHECK(!strcmp(call_as(&g_root, &r, NULL), "ok"), "and bob");
    begin(&r, "users.create");
    nmzp_mw_kstr(&r.w, "name", "eve");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "forbidden"), "alice may not create users");
    begin(&r, "users.list");
    res = call_as(&g_root, &r, &v);
    CHECK(v && nmzp_get(v, "items") && nmzp_get(v, "items")->n == 6,
          "users: root, the 64-character admin, laptop, boss, alice, bob (%s)", res);
    nmzp_val_free(v);
    { /* (2.3.0, no-fixed-limits) a user's name of 200 characters, with its project; one of 300 refused with why */
        char nm[301];
        nmzp_error e = {0};
        nmzp_client c;
        memset(nm, 'u', 300);
        nm[300] = '\0';
        nm[200] = '\0';
        begin(&r, "users.create");
        nmzp_mw_kstr(&r.w, "name", nm);
        verifier(&r.w, "a long name's password");
        res = call_as(&g_root, &r, &v);
        CHECK(!strcmp(res, "ok") && v && nmzp_get_str(v, "default_project") &&
                  !strcmp(nmzp_get_str(v, "default_project"), nm),
              "root creates a user of 200 characters, with a project of that name (%s)", res);
        nmzp_val_free(v);
        begin(&r, "users.delete");
        nmzp_mw_kstr(&r.w, "name", nm);
        CHECK(!strcmp(res = call_as(&g_root, &r, NULL), "ok"), "and deletes it (%s)", res);
        begin(&r, "projects.delete"); /* (its project passed to root) */
        nmzp_mw_kstr(&r.w, "name", nm);
        CHECK(!strcmp(res = call_as(&g_root, &r, NULL), "ok"), "and its project of 200 characters (%s)", res);
        nm[200] = 'u';
        begin(&r, "users.create");
        nmzp_mw_kstr(&r.w, "name", nm);
        verifier(&r.w, "a long name's password");
        client_for(&c, &g_root);
        res = call_on(&c, &r, NULL, &e);
        nmzp_client_free(&c);
        CHECK(!strcmp(res, "invalid_name") && strstr(nmzp_error_message(&e), "300 characters") &&
                  strstr(nmzp_error_message(&e), "file system"),
              "a user of 300 characters: %s (%s)", res, nmzp_error_message(&e));
        nmzp_error_clear(&e);
    }
    /* alice works in her project */
    upload(&g_alice, NULL, "d", k_xor, strlen(k_xor), &res);
    CHECK(!strcmp(res, "ok"), "alice uploads into her project (%s)", res);
    CHECK(!strcmp(create_model(&g_alice, NULL, "am", "2 4 1"), "ok"), "alice creates a model in her project");
    begin(&r, "models.list");
    res = call_as(&g_alice, &r, &v);
    CHECK(v && nmzp_get(v, "items")->n == 1 && !strcmp(nmzp_get_str(nmzp_at(nmzp_get(v, "items"), 0), "project"), "alice"),
          "alice's listing is her project's");
    nmzp_val_free(v);
    /* bob sees nothing of it */
    begin(&r, "models.list");
    nmzp_mw_kstr(&r.w, "project", "alice");
    CHECK(!strcmp(call_as(&g_bob, &r, NULL), "not_found"), "bob cannot list alice's project (it does not exist for him)");
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "project", "alice");
    nmzp_mw_kstr(&r.w, "name", "am");
    CHECK(!strcmp(call_as(&g_bob, &r, NULL), "not_found"), "nor delete her model");
    begin(&r, "models.describe");
    nmzp_mw_kstr(&r.w, "name", "am");
    CHECK(!strcmp(call_as(&g_bob, &r, NULL), "not_found"), "his own project has no 'am'");
    begin(&r, "projects.list");
    res = call_as(&g_bob, &r, &v);
    CHECK(v && nmzp_get(v, "items")->n == 1, "bob lists one project, his");
    nmzp_val_free(v);
    begin(&r, "models.list");
    nmzp_mw_kstr(&r.w, "project", "default");
    CHECK(!strcmp(call_as(&g_bob, &r, NULL), "not_found"), "nor the project default, which he is no member of");
    {
        char id[24];
        CHECK(!strcmp(train(&g_alice, NULL, "am", "d", 3, NULL, id, sizeof id), "ok"), "alice trains her model");
        CHECK(wait_state(&g_alice, id, "succeeded", 60), "her job succeeds");
        begin(&r, "jobs.status");
        nmzp_mw_kstr(&r.w, "id", id);
        CHECK(!strcmp(call_as(&g_bob, &r, NULL), "not_found"), "bob cannot see her job");
        begin(&r, "jobs.list");
        nmzp_mw_kbool(&r.w, "all_projects", 1);
        res = call_as(&g_bob, &r, &v);
        CHECK(v && nmzp_get(v, "items")->n == 0, "nor list it");
        nmzp_val_free(v);
    }
    { /* the model cache: alice's model, cached, is never served to bob; his own 'am' is his */
        char src[16];
        int outs = 0;
        CHECK(!strcmp(predict_as(&g_alice, NULL, "am", src, sizeof src, &outs), "ok") && outs == 1, "alice predicts");
        CHECK(!strcmp(predict_as(&g_alice, NULL, "am", src, sizeof src, &outs), "ok") && !strcmp(src, "hit"),
              "her model is cached (%s)", src);
        CHECK(!strcmp(predict_as(&g_bob, "alice", "am", src, sizeof src, &outs), "not_found"),
              "bob cannot predict with her cached model");
        CHECK(!strcmp(predict_as(&g_bob, NULL, "am", src, sizeof src, &outs), "not_found"), "nor by its name in his project");
        CHECK(!strcmp(create_model(&g_bob, NULL, "am", "2 4 2"), "ok"), "bob makes an 'am' of his own (2 outputs)");
        CHECK(!strcmp(predict_as(&g_bob, NULL, "am", src, sizeof src, &outs), "ok") && !strcmp(src, "miss") && outs == 2,
              "his 'am' is his own model, read from its file (%s, %d outputs)", src, outs);
        CHECK(!strcmp(predict_as(&g_alice, NULL, "am", src, sizeof src, &outs), "ok") && !strcmp(src, "hit") && outs == 1,
              "and alice's is still hers (%s, %d output)", src, outs);
    }
    /* a reader reads */
    begin(&r, "projects.grant");
    nmzp_mw_kstr(&r.w, "name", "alice");
    nmzp_mw_kstr(&r.w, "user", "bob");
    nmzp_mw_kstr(&r.w, "role", "reader");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "alice grants bob reader");
    begin(&r, "models.list");
    nmzp_mw_kstr(&r.w, "project", "alice");
    CHECK(!strcmp(call_as(&g_bob, &r, NULL), "ok"), "the reader lists her project");
    {
        char src[16];
        int outs = 0;
        CHECK(!strcmp(predict_as(&g_bob, "alice", "am", src, sizeof src, &outs), "ok") && !strcmp(src, "hit") && outs == 1,
              "and, a reader now, predicts with her model (from the cache: %s)", src);
    }
    CHECK(!strcmp(train(&g_bob, "alice", "am", "d", 1, NULL, NULL, 0), "forbidden"), "the reader does not train");
    begin(&r, "projects.grant");
    nmzp_mw_kstr(&r.w, "name", "alice");
    nmzp_mw_kstr(&r.w, "user", "bob");
    nmzp_mw_kstr(&r.w, "role", "trainer");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "then trainer");
    CHECK(!strcmp(train(&g_bob, "alice", "am", "d", 1, NULL, NULL, 0), "ok"), "the trainer trains");
    { /* (round 6a: project-info) a description, by the project's owner (not a trainer); its use by kind, its last use */
        const char *d = "alice's experiments: small models of the xor data, kept for the report";
        begin(&r, "projects.set");
        nmzp_mw_kstr(&r.w, "name", "alice");
        nmzp_mw_kstr(&r.w, "description", d);
        CHECK(!strcmp(call_as(&g_bob, &r, NULL), "not_found"), "a trainer does not describe alice's project");
        begin(&r, "projects.set");
        nmzp_mw_kstr(&r.w, "name", "alice");
        nmzp_mw_kstr(&r.w, "description", d);
        res = call_as(&g_alice, &r, &v);
        CHECK(!strcmp(res, "ok") && v && nmzp_get_str(v, "description") && !strcmp(nmzp_get_str(v, "description"), d),
              "her project's description, set by her (%s)", res);
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "projects.describe");
        nmzp_mw_kstr(&r.w, "name", "alice");
        res = call_as(&g_bob, &r, &v);
        {
            long long lu = 0, models = -1, sum = 0, usage = -1, x;
            const nmzp_val *ud = nmzp_get(v, "usage_detail");
            size_t k;
            nmzp_get_int(v, "last_used", &lu);
            nmzp_get_int(ud, "models", &models);
            nmzp_get_int(v, "usage", &usage);
            for (k = 0; ud && k < ud->n; k++)
                if (nmzp_int(ud->items[k], &x)) sum += x;
            CHECK(!strcmp(res, "ok") && nmzp_get_str(v, "description") && !strcmp(nmzp_get_str(v, "description"), d) &&
                      models > 0 && sum == usage && lu > 0,
                  "a member reads it, with its use by kind (%lld bytes of models, adding up to %lld) and its last use",
                  models, usage);
        }
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "projects.set");
        nmzp_mw_kstr(&r.w, "name", "alice");
        nmzp_mw_kstr(&r.w, "description", "");
        res = call_as(&g_alice, &r, &v);
        CHECK(!strcmp(res, "ok") && v && nmzp_get(v, "description") && nmzp_is_nil(nmzp_get(v, "description")),
              "an empty description clears it (%s)", res);
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "projects.set");
        nmzp_mw_kstr(&r.w, "name", "alice");
        nmzp_mw_kstr(&r.w, "description", d);
        CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "described again (kept over the restarts that follow)");
    }
    begin(&r, "models.delete");
    nmzp_mw_kstr(&r.w, "project", "alice");
    nmzp_mw_kstr(&r.w, "name", "am");
    res = call_as(&g_bob, &r, NULL);
    CHECK(!strcmp(res, "forbidden") || !strcmp(res, "conflict"), "but deletes nothing of alice's (%s)", res);
    begin(&r, "projects.grant");
    nmzp_mw_kstr(&r.w, "name", "bob");
    nmzp_mw_kstr(&r.w, "user", "alice");
    nmzp_mw_kstr(&r.w, "role", "owner");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "not_found"), "alice grants nothing in bob's project");
}

static void t_settings(void) {
    req r;
    nmzp_val *v = NULL;
    const char *res;
    static char big[2u << 20]; /* 2 MiB: off the stack (1 MiB on Windows) */
    size_t i;
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "quota_mb");
    nmzp_mw_kint(&r.w, "value", 1);
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "alice tightens her project's quota to 1 MiB");
    begin(&r, "settings.show");
    res = call_as(&g_alice, &r, &v);
    {
        const nmzp_val *q = nmzp_get(nmzp_get(v, "settings"), "quota_mb");
        long long val = 0;
        CHECK(q && nmzp_get_int(q, "value", &val) && val == 1 && !strcmp(nmzp_get_str(q, "source"), "project:alice"),
              "settings.show: 1, from project:alice (%s)", res);
        q = nmzp_get(nmzp_get(v, "settings"), "max_epochs");
        CHECK(q && !strcmp(nmzp_get_str(q, "source"), "system"), "and the rest from the system");
    }
    nmzp_val_free(v);
    for (i = 0; i + 6 < sizeof big; i += 6) memcpy(big + i, "0,1,1\n", 6);
    upload(&g_alice, NULL, "big", big, i, &res);
    CHECK(!strcmp(res, "quota_exceeded"), "an upload over the project's quota is refused (%s)", res);
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "quota_mb");
    nmzp_mw_kint(&r.w, "value", 0);
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "invalid_argument"), "unlimited under the system's 50 MiB is refused");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "quota_mb");
    nmzp_mw_kint(&r.w, "value", 60);
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "invalid_argument"), "and so is more than it");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "user", "alice");
    nmzp_mw_kstr(&r.w, "key", "max_epochs");
    nmzp_mw_kint(&r.w, "value", 5);
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "forbidden"), "a user's own settings are an admin's");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "user", "alice");
    nmzp_mw_kstr(&r.w, "key", "max_epochs");
    nmzp_mw_kint(&r.w, "value", 5);
    CHECK(!strcmp(call_as(&g_root, &r, NULL), "ok"), "root sets alice's max_epochs to 5");
    CHECK(!strcmp(train(&g_alice, NULL, "am", "d", 10, NULL, NULL, 0), "invalid_argument"), "alice's 10 epochs are refused");
    CHECK(!strcmp(train(&g_alice, NULL, "am", "d", 5, NULL, NULL, 0), "ok"), "5 are fine");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "max_epochs");
    nmzp_mw_kint(&r.w, "value", 7);
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "invalid_argument"), "her project cannot go above her own 5");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "user", "alice");
    nmzp_mw_kstr(&r.w, "key", "max_epochs");
    nmzp_mw_knil(&r.w, "value");
    CHECK(!strcmp(call_as(&g_root, &r, NULL), "ok"), "nil inherits again");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "dataset_retention");
    nmzp_mw_kstr(&r.w, "value", "downloaded");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "invalid_argument"), "datasets are not downloaded: refused");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "client_model_retention");
    nmzp_mw_kstr(&r.w, "value", "downloaded,ttl:12");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "client models: downloaded, or 12 hours");
    begin(&r, "settings.set");
    nmzp_mw_kstr(&r.w, "key", "quota_mb");
    nmzp_mw_knil(&r.w, "value");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "the quota inherited again");
}

static void t_tokens_password(void) {
    req r;
    nmzp_val *v = NULL;
    unsigned char key[32];
    const char *tok = "nmz_alices_ci_token_0123456789abcdef0123456789ab";
    who ci = {NULL, NULL, NULL}, newpw = {NULL, "alice", "alice's NEW password"};
    const char *res;
    nmzp_client c;
    ci.token = tok;
    nmzp_auth_key(tok, strlen(tok), key);
    begin(&r, "tokens.create");
    nmzp_mw_kstr(&r.w, "name", "ci");
    nmzp_mw_kstr(&r.w, "scope", "read");
    nmzp_mw_kbin(&r.w, "key", key, 32);
    res = call_as(&g_alice, &r, &v);
    CHECK(!strcmp(res, "ok") && v && !nmzp_get(v, "secret"), "alice makes a read token; only its hash traveled (%s)", res);
    nmzp_val_free(v);
    begin(&r, "models.list");
    CHECK(!strcmp(call_as(&ci, &r, NULL), "ok"), "the read token reads her project");
    CHECK(!strcmp(train(&ci, NULL, "am", "d", 1, NULL, NULL, 0), "forbidden"), "and does not train");
    begin(&r, "tokens.create");
    nmzp_mw_kstr(&r.w, "name", "adm");
    nmzp_mw_kstr(&r.w, "scope", "admin");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "forbidden"), "admin tokens are for admins");
    /* a new password, from a password session */
    CHECK(!strcmp(login(&g_alice, &c, NULL), "ok"), "alice logs in");
    begin(&r, "users.passwd");
    verifier(&r.w, "alice's NEW password");
    CHECK(!strcmp(call_on(&c, &r, NULL, NULL), "ok"), "and changes her password");
    nmzp_client_free(&c);
    CHECK(!strcmp(login(&g_alice, NULL, NULL), "unauthorized"), "the old password stops working");
    CHECK(!strcmp(login(&newpw, NULL, NULL), "ok"), "the new one works");
    g_alice.password = "alice's NEW password";
    begin(&r, "users.passwd");
    verifier(&r.w, "x is not long");
    CHECK(!strcmp(call_as(&ci, &r, NULL), "forbidden"), "a token session does not change the password");
    begin(&r, "tokens.delete");
    nmzp_mw_kstr(&r.w, "name", "ci");
    CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "the token is deleted");
    CHECK(!strcmp(login(&ci, NULL, NULL), "unauthorized"), "and no longer works");
    CHECK(file_has("audit.log", "action=login method=password user=alice") && file_has("audit.log", "action=login_failed") &&
              file_has("audit.log", "action=user_created by=root user=alice") && file_has("audit.log", "action=granted") &&
              file_has("audit.log", "action=setting") && file_has("audit.log", "action=token_created") &&
              file_has("audit.log", "action=token_imported") && file_has("audit.log", "action=locked"),
          "the audit log has the logins, the failures, the lock and every admin action");
}

static void t_jobs(void) {
    req r;
    nmzp_val *v = NULL;
    const char *res;
    char bid[24] = "", id[24];
    int i, ok = 1;
    long long n;
    double t0;
    /* a batch of 5 */
    begin(&r, "batches.create");
    nmzp_mw_kstr(&r.w, "label", "five");
    res = call_as(&g_alice, &r, &v);
    if (v && nmzp_get(v, "batch")) snprintf(bid, sizeof bid, "%s", nmzp_get_str(nmzp_get(v, "batch"), "id"));
    nmzp_val_free(v);
    CHECK(!strcmp(res, "ok") && bid[0] == 'b', "a batch (%s)", res);
    for (i = 0; i < 5; i++) ok &= !strcmp(train_save(&g_alice, NULL, "am", "d", 20, bid, NULL, 0, "client"), "ok");
    CHECK(ok, "5 jobs in it");
    for (i = 0; i < 600; i++) {
        begin(&r, "batches.status");
        nmzp_mw_kstr(&r.w, "id", bid);
        call_as(&g_alice, &r, &v);
        ok = v && !strcmp(nmzp_get_str(v, "state"), "succeeded");
        if (ok) break;
        nmzp_val_free(v);
        v = NULL;
        nmzp_sleep_ms(100);
    }
    {
        long long done = 0, total = 0, nj = 0, s = 0;
        nmzp_get_int(v, "done", &done);
        nmzp_get_int(v, "total", &total);
        nmzp_get_int(v, "jobs", &nj);
        nmzp_get_int(nmzp_get(v, "counts"), "succeeded", &s);
        CHECK(ok && nj == 5 && s == 5 && done == total && total > 0,
              "the batch succeeds: 5 of 5, %lld of %lld batches", done, total);
    }
    nmzp_val_free(v);
    /* thousands of jobs, read in pages */
    {
        nmzp_client c;
        client_for(&c, &g_alice);
        t0 = nmzp_clock();
        for (i = 0, ok = 1; i < g_njobs && ok; i++) {
            begin(&r, "jobs.train");
            nmzp_mw_kstr(&r.w, "model", "am");
            nmzp_mw_kstr(&r.w, "dataset", "d");
            nmzp_mw_kstr(&r.w, "device", "cpu");
            nmzp_mw_kstr(&r.w, "save", "client"); /* beside each other: no claim on the model */
            nmzp_mw_key(&r.w, "options");
            nmzp_mw_map(&r.w);
            nmzp_mw_kint(&r.w, "epochs", 1);
            nmzp_mw_end_map(&r.w);
            ok = !strcmp(call_on(&c, &r, NULL, NULL), "ok");
        }
        CHECK(ok, "%d jobs submitted (%.1f s; stopped at %d)", g_njobs, nmzp_clock() - t0, i);
        {
            char cursor[24] = "";
            long long total = 0, seen = 0;
            int pages = 0, dup = 0;
            char *ids = calloc((size_t)g_njobs + 64, 24);
            do {
                const nmzp_val *items;
                size_t k;
                begin(&r, "jobs.list");
                nmzp_mw_kint(&r.w, "limit", 1000);
                if (cursor[0]) nmzp_mw_kstr(&r.w, "cursor", cursor);
                res = call_on(&c, &r, &v, NULL);
                if (strcmp(res, "ok")) break;
                pages++;
                nmzp_get_int(v, "total", &total);
                items = nmzp_get(v, "items");
                for (k = 0; items && k < items->n; k++) {
                    const char *jid = nmzp_get_str(items->items[k], "id");
                    long long m;
                    for (m = 0; m < seen && ids; m++)
                        if (!strcmp(ids + m * 24, jid)) dup++;
                    if (ids && seen < g_njobs + 63) snprintf(ids + seen * 24, 24, "%s", jid);
                    seen++;
                }
                snprintf(cursor, sizeof cursor, "%s", nmzp_get_str(v, "next") ? nmzp_get_str(v, "next") : "");
                nmzp_val_free(v);
                v = NULL;
            } while (cursor[0] && pages < 100);
            free(ids);
            CHECK(!strcmp(res, "ok") && seen == total && total >= g_njobs && !dup && pages == (int)((total + 999) / 1000),
                  "jobs.list in pages of 1000: %lld jobs in %d pages, each once (total %lld; %s)", seen, pages, total, res);
        }
        begin(&r, "jobs.list");
        res = call_on(&c, &r, &v, NULL);
        CHECK(!strcmp(res, "ok") && nmzp_get(v, "items")->n == 100 && nmzp_get_str(v, "next"),
              "without a limit: 100 and a cursor");
        nmzp_val_free(v);
        begin(&r, "jobs.list");
        nmzp_mw_kstr(&r.w, "batch", bid);
        res = call_on(&c, &r, &v, NULL);
        CHECK(!strcmp(res, "ok") && nmzp_get(v, "items")->n == 5, "filtered by batch: its 5");
        nmzp_val_free(v);
        nmzp_client_free(&c);
    }
    /* wait for the queue to drain (2 workers) */
    for (i = 0; i < 1200; i++) {
        begin(&r, "jobs.list");
        nmzp_mw_kstr(&r.w, "state", "queued");
        nmzp_mw_kint(&r.w, "limit", 1);
        call_as(&g_alice, &r, &v);
        n = -1;
        nmzp_get_int(v, "total", &n);
        nmzp_val_free(v);
        if (n == 0) break;
        nmzp_sleep_ms(250);
    }
    CHECK(n == 0, "the queue drains");
    { /* (2.3.0) the page's limit is [limits] max_page (it was 1000, fixed); (round 5e) a larger limit gets a page of
       * max_page, with "next" (it was refused); then a page of 3000 */
        long long total = 0;
        const nmzp_val *items;
        nmzp_error e = {0};
        nmzp_client c;
        begin(&r, "jobs.list");
        nmzp_mw_kint(&r.w, "limit", 1001);
        client_for(&c, &g_alice);
        res = call_on(&c, &r, &v, &e);
        items = nmzp_get(v, "items");
        nmzp_get_int(v, "total", &total);
        CHECK(!strcmp(res, "ok") && items && (long long)items->n == (total < 1000 ? total : 1000) &&
                  !nmzp_get_str(v, "next") == (total <= 1000),
              "a limit of 1001 by default: a page of 1000 at most (%s, %zu of %lld) %s", res, items ? items->n : 0, total,
              nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        nmzp_client_free(&c);
        proc_stop(&g_proc);
        { /* (round 5e) a server set below 1000 starts: its page is that for a client of now (wide_sizes in its
           * HELLO), and 1000 for a round-4a client or older (none: it asks for 1000 in one request) */
            long long total2 = 0;
            const nmzp_val *it2;
            CHECK(start("users", "limits.max_page=3") == 0, "the server starts with max_page 3");
            client_for(&c, &g_alice);
            begin(&r, "jobs.list");
            res = call_on(&c, &r, &v, NULL);
            it2 = nmzp_get(v, "items");
            nmzp_get_int(v, "total", &total2);
            CHECK(!strcmp(res, "ok") && it2 && it2->n == 3 && total2 > 3 && nmzp_get_str(v, "next"),
                  "max_page 3: a page of 3 without a limit, and \"next\" (%s, %zu of %lld)", res, it2 ? it2->n : 0, total2);
            nmzp_val_free(v);
            v = NULL;
            { /* a limit of 1000 (as every client before round 5e asks): pages of 3, "next" after "next", every job */
                char cur[64] = "";
                long long seen = 0, pages = 0;
                int all_ok = 1;
                do {
                    begin(&r, "jobs.list");
                    nmzp_mw_kint(&r.w, "limit", 1000);
                    if (cur[0]) nmzp_mw_kstr(&r.w, "cursor", cur);
                    res = call_on(&c, &r, &v, NULL);
                    it2 = nmzp_get(v, "items");
                    all_ok = all_ok && !strcmp(res, "ok") && it2 && it2->n <= 3;
                    seen += it2 ? (long long)it2->n : 0;
                    pages++;
                    snprintf(cur, sizeof cur, "%s", nmzp_get_str(v, "next") ? nmzp_get_str(v, "next") : "");
                    nmzp_val_free(v);
                    v = NULL;
                } while (all_ok && cur[0]);
                CHECK(all_ok && seen == total2, "max_page 3: a limit of 1000 gets pages of 3, and every job by \"next\" "
                      "(%lld of %lld, %lld pages)", seen, total2, pages);
            }
            begin(&r, "server.info");
            res = call_on(&c, &r, &v, NULL);
            {
                long long mp = 0;
                nmzp_get_int(nmzp_get(v, "limits"), "max_page", &mp);
                CHECK(mp == 3, "server.info says the page: limits.max_page %lld (%s)", mp, res);
            }
            nmzp_val_free(v);
            v = NULL;
            begin(&r, "jobs.list");
            nmzp_mw_kint(&r.w, "limit", 0);
            res = call_on(&c, &r, NULL, &e);
            CHECK(!strcmp(res, "bad_request") && strstr(nmzp_error_message(&e), "limit is 1 or more"),
                  "max_page 3: a limit of 0 refused (%s: %s)", res, nmzp_error_message(&e));
            nmzp_error_clear(&e);
            nmzp_client_free(&c);
            client_for(&c, &g_alice); /* as a round-4a client: its HELLO without wide_sizes */
            c.wide_sizes_in = 0;
            begin(&r, "jobs.list");
            nmzp_mw_kint(&r.w, "limit", 1000);
            res = call_on(&c, &r, &v, NULL);
            it2 = nmzp_get(v, "items");
            CHECK(!strcmp(res, "ok") && it2 && (long long)it2->n == (total2 < 1000 ? total2 : 1000),
                  "max_page 3: a client without wide_sizes still gets its page of 1000 (%s, %zu)", res, it2 ? it2->n : 0);
            nmzp_val_free(v);
            v = NULL;
            begin(&r, "server.info");
            res = call_on(&c, &r, &v, NULL);
            {
                long long mp = 0;
                nmzp_get_int(nmzp_get(v, "limits"), "max_page", &mp);
                CHECK(mp == 1000, "... and server.info says 1000 to it (%lld, %s)", mp, res);
            }
            nmzp_val_free(v);
            v = NULL;
            begin(&r, "jobs.list");
            res = call_on(&c, &r, &v, NULL);
            it2 = nmzp_get(v, "items");
            CHECK(!strcmp(res, "ok") && it2 && (long long)it2->n == (total2 < 100 ? total2 : 100),
                  "... and the default page of 100 without a limit (%s, %zu)", res, it2 ? it2->n : 0);
            nmzp_val_free(v);
            v = NULL;
            nmzp_client_free(&c);
            proc_stop(&g_proc);
        }
        CHECK(start("users", "limits.max_page=1000") == 0, "the server starts with max_page 1000");
        client_for(&c, &g_alice);
        begin(&r, "jobs.list");
        nmzp_mw_kint(&r.w, "limit", 1000);
        res = call_on(&c, &r, NULL, NULL);
        CHECK(!strcmp(res, "ok"), "a limit of 1000 with max_page 1000 (%s)", res);
        begin(&r, "jobs.list");
        nmzp_mw_kint(&r.w, "limit", 0);
        res = call_on(&c, &r, NULL, &e);
        CHECK(!strcmp(res, "bad_request") && strstr(nmzp_error_message(&e), "limit is 1 or more (a page holds up to 1000 here)"),
              "a limit of 0: %s (%s)", res, nmzp_error_message(&e));
        nmzp_error_clear(&e);
        nmzp_client_free(&c);
        proc_stop(&g_proc);
        CHECK(start("users", "limits.max_page=3000") == 0, "the server starts with max_page 3000");
        client_for(&c, &g_alice);
        begin(&r, "jobs.list");
        nmzp_mw_kint(&r.w, "limit", 3000);
        res = call_on(&c, &r, &v, NULL);
        nmzp_get_int(v, "total", &total);
        items = nmzp_get(v, "items");
        CHECK(!strcmp(res, "ok") && items && total >= g_njobs &&
                  (long long)items->n == (total < 3000 ? total : 3000) && !nmzp_get_str(v, "next") == (total <= 3000),
              "jobs.list with a limit of 3000: %zu of %lld jobs in one page", items ? items->n : 0, total);
        nmzp_val_free(v);
        v = NULL;
        begin(&r, "jobs.list");
        nmzp_mw_kint(&r.w, "limit", 3001);
        res = call_on(&c, &r, &v, &e);
        items = nmzp_get(v, "items");
        CHECK(!strcmp(res, "ok") && items && (long long)items->n == (total < 3000 ? total : 3000),
              "a limit of 3001: a page of 3000 at most (%s, %zu) %s", res, items ? items->n : 0, nmzp_error_message(&e));
        nmzp_val_free(v);
        v = NULL;
        nmzp_error_clear(&e);
        nmzp_client_free(&c);
        begin(&r, "users.list");
        nmzp_mw_kint(&r.w, "limit", 2000);
        res = call_as(&g_root, &r, NULL);
        CHECK(!strcmp(res, "ok"), "users.list takes a limit of 2000 (%s)", res);
    }
    /* a restart in the middle of the queue: a long job running, two waiting */
    proc_stop(&g_proc);
    CHECK(start("users", "jobs.max_concurrent=1") == 0, "the server starts again with one worker");
    CHECK(!strcmp(train(&g_alice, NULL, "am", "d", 50000000, NULL, id, sizeof id), "ok"), "a long job (%s)", id);
    CHECK(wait_state(&g_alice, id, "running", 30), "it runs");
    {
        char q1[24], q2[24];
        train_save(&g_alice, NULL, "am", "d", 1, NULL, q1, sizeof q1, "client");
        train_save(&g_alice, NULL, "am", "d", 1, NULL, q2, sizeof q2, "client");
        nmzp_sleep_ms(300);
        proc_kill(&g_proc); /* a crash */
        CHECK(start("users", "jobs.max_concurrent=1") == 0, "the server starts after a crash");
        v = job_status(&g_alice, id);
        {
            long long att = 0;
            nmzp_get_int(v, "attempt", &att);
            CHECK(v && (!strcmp(nmzp_get_str(v, "state"), "queued") || !strcmp(nmzp_get_str(v, "state"), "preparing") ||
                        !strcmp(nmzp_get_str(v, "state"), "running")) && att == 2, /* (2.3.0: preparing too, a race) */
                  "the job that ran resumes by itself (model and data unchanged): %s, attempt %lld",
                  v ? nmzp_get_str(v, "state") : "?", att);
        }
        nmzp_val_free(v);
        v = job_status(&g_alice, q1);
        CHECK(v && !strcmp(nmzp_get_str(v, "state"), "queued"), "the waiting jobs still wait");
        nmzp_val_free(v);
        CHECK(wait_state(&g_alice, id, "running", 30), "the long job runs again");
        proc_stop(&g_proc); /* a clean stop: it is interrupted, nothing written */
        CHECK(start("users", "jobs.max_concurrent=1") == 0, "the server starts after a clean stop");
        v = job_status(&g_alice, id);
        {
            long long att = 0;
            nmzp_get_int(v, "attempt", &att);
            CHECK(v && att == 3, "after a clean stop it resumes too (attempt %lld)", att);
        }
        nmzp_val_free(v);
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", id);
        CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "it is cancelled");
        CHECK(wait_state(&g_alice, id, "cancelled", 30), "and stops");
        /* the jobs behind it on the same model counted on it: they are cancelled, naming it */
        CHECK(wait_state(&g_alice, q1, "cancelled", 30) && wait_state(&g_alice, q2, "cancelled", 30),
              "the jobs that waited on the model are cancelled with it");
        v = job_status(&g_alice, q1);
        CHECK(v && strstr(nmzp_get_str(nmzp_get(v, "error"), "message") ? nmzp_get_str(nmzp_get(v, "error"), "message") : "", id),
              "their error names the job ahead of them");
        nmzp_val_free(v);
        begin(&r, "jobs.retry"); /* retried, one runs to the end */
        nmzp_mw_kstr(&r.w, "id", q1);
        CHECK(!strcmp(call_as(&g_alice, &r, NULL), "ok"), "a job cancelled that way is retried");
        CHECK(wait_state(&g_alice, q1, "succeeded", 60), "and runs to the end");
        begin(&r, "jobs.retry");
        nmzp_mw_kstr(&r.w, "id", q1);
        CHECK(!strcmp(call_as(&g_alice, &r, NULL), "conflict"), "a job that succeeded is not retried");
        begin(&r, "jobs.retry");
        nmzp_mw_kstr(&r.w, "id", id);
        res = call_as(&g_alice, &r, &v);
        {
            long long att = 0;
            nmzp_get_int(v, "attempt", &att);
            CHECK(!strcmp(res, "ok") && att == 4, "a cancelled one is (attempt %lld)", att);
        }
        nmzp_val_free(v);
        begin(&r, "jobs.cancel");
        nmzp_mw_kstr(&r.w, "id", id);
        call_as(&g_alice, &r, NULL);
        { /* a cancel reaches only what the one who cancels may cancel (round 4a, item 15): bob, a trainer of
           * alice's project, cancels his job; his own job after it on the model goes with it, alice's (which he may
           * not cancel) stays and runs on the model as it is */
            char lb[24], b2[24], aj[24];
            CHECK(!strcmp(train(&g_bob, "alice", "am", "d", 50000000, NULL, lb, sizeof lb), "ok"), "bob's long job (%s)", lb);
            CHECK(wait_state(&g_bob, lb, "running", 30), "it runs");
            CHECK(!strcmp(train_save(&g_bob, "alice", "am", "d", 1, NULL, b2, sizeof b2, "client"), "ok"), "bob's next job");
            CHECK(!strcmp(train_save(&g_alice, NULL, "am", "d", 1, NULL, aj, sizeof aj, "client"), "ok"), "alice's job after them");
            begin(&r, "jobs.cancel");
            nmzp_mw_kstr(&r.w, "id", aj);
            CHECK(!strcmp(call_as(&g_bob, &r, NULL), "forbidden"), "bob may not cancel alice's job");
            begin(&r, "jobs.cancel");
            nmzp_mw_kstr(&r.w, "id", lb);
            CHECK(!strcmp(call_as(&g_bob, &r, NULL), "ok"), "bob cancels his long job");
            CHECK(wait_state(&g_bob, lb, "cancelled", 30) && wait_state(&g_bob, b2, "cancelled", 30),
                  "it and his job after it are cancelled");
            CHECK(wait_state(&g_alice, aj, "succeeded", 60), "alice's job is not: it runs to the end");
        }
        begin(&r, "jobs.status");
        nmzp_mw_kstr(&r.w, "id", "j999999");
        {
            nmzp_client c;
            nmzp_error e = {0};
            client_for(&c, &g_alice);
            res = call_on(&c, &r, NULL, &e);
            nmzp_client_free(&c);
            CHECK(!strcmp(res, "not_found") && strstr(nmzp_error_message(&e), "j999999"), "an error names the job (%s)", nmzp_error_message(&e));
            nmzp_error_clear(&e);
        }
    }
}

/* the protocol's conformance suite against this users-mode server: an
 * imported admin token, and root's password login checked whole */
static void t_conformance(void) {
    char hostport[64], out[1100];
    const char *argv[16];
    int a = 0, code = -1;
    proc p;
    if (!g_conf[0]) return;
    snprintf(hostport, sizeof hostport, "127.0.0.1:%d", g_port);
    plat_setenv("NMZP_PASSWORD", k_root_pw);
    argv[a++] = g_conf;
    argv[a++] = "--host";
    argv[a++] = hostport;
    argv[a++] = "--token";
    argv[a++] = k_boss;
    argv[a++] = "--user";
    argv[a++] = "root";
    argv[a++] = "--password";
    argv[a++] = "-";
    argv[a] = NULL;
    path_in(out, sizeof out, "conformance.log");
    CHECK(proc_start(&p, argv, out) == 0 && proc_wait(&p, 600000, &code) == 0 && code == 0,
          "the conformance suite passes against a users-mode server (exit %d, see %s)", code, out);
    /* the line ends there (not "# SKIP"): with \n, or \r\n from a Windows program's stdout */
    /* by name, not number: the suite's numbers move when a check is added (the exit code says none failed) */
    CHECK(file_has("conformance.log", " - password login\n") || file_has("conformance.log", " - password login\r\n"),
          "with the password login checked, not skipped");
}

/* --------------------------------------------------------------- fuzz */

static void t_fuzz(int n) {
    unsigned long long st = 0x9e3779b97f4a7c15ull;
    int i, alive = 1;
    static const char *const ops[] = {"users.create", "users.passwd", "users.delete", "users.list", "tokens.create",
                                      "tokens.delete", "projects.create", "projects.grant", "projects.revoke",
                                      "projects.delete", "settings.set", "settings.show", "batches.create",
                                      "batches.status", "jobs.retry", "jobs.list"};
    for (i = 0; i < n; i++) {
        nmzp_buf b;
        nmzp_mw w;
        unsigned char pre[NMZP_PREFIX];
        char err[200];
        nmzp_socket s;
        size_t k;
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        nmzp_buf_init(&b);
        if (i % 2 == 0) { /* a password hello, mutated */
            unsigned char nc[32];
            nmzp_random(nc, sizeof nc);
            nmzp_prefix_put(pre, 1, 0);
            nmzp_buf_add(&b, pre, sizeof pre);
            nmzp_mw_init(&w, &b);
            nmzp_mw_map(&w);
            nmzp_mw_kstr(&w, "auth", "password");
            nmzp_mw_kbin(&w, "nonce", nc, (st >> 7) % 3 ? 32 : 31);
            nmzp_mw_kstr(&w, "user", (st >> 9) % 2 ? "root" : "../x");
            nmzp_mw_end_map(&w);
        } else { /* a request of a new operation, with mutated arguments */
            nmzp_mw_init(&w, &b);
            nmzp_mw_map(&w);
            nmzp_mw_kstr(&w, "op", ops[(st >> 11) % (sizeof ops / sizeof ops[0])]);
            nmzp_mw_kstr(&w, "name", (st >> 13) % 2 ? "zz" : "");
            nmzp_mw_kint(&w, "value", (long long)(st >> 20) - 1000000);
            {
                unsigned char salt[16];
                memcpy(salt, &st, sizeof st);
                memcpy(salt + sizeof st, &st, sizeof salt - sizeof st);
                nmzp_mw_kbin(&w, "salt", salt, (st >> 17) % 2 ? 16 : 3);
            }
            nmzp_mw_kstr(&w, "role", "owner");
            nmzp_mw_kstr(&w, "key", "quota_mb");
            nmzp_mw_end_map(&w);
        }
        for (k = 0; k < 3 && b.len; k++) b.data[(st >> (20 + 8 * k)) % b.len] ^= (char)(1u << ((st >> (5 + k)) % 8));
        s = nmzp_connect("127.0.0.1", g_port, 3000, err, sizeof err);
        if (s != NMZP_NO_SOCKET) {
            char tmp[4096];
            nmzp_recv(s, tmp, sizeof tmp, 2000); /* the greeting */
            nmzp_frame_send(s, i % 2 == 0 ? NMZP_HELLO : NMZP_REQUEST, 0, i % 2 == 0 ? 0 : 1, b.data, b.len);
            if ((st >> 30) % 2) nmzp_frame_send(s, NMZP_PROOF, 0, 0, b.data, b.len < 40 ? b.len : 40);
            nmzp_recv(s, tmp, sizeof tmp, 500);
            nmzp_close(s);
        }
        nmzp_buf_free(&b);
    }
    { /* the fuzz's failed logins as root may lock root out for a moment (retry_after_s): ask again until it is over */
        req r;
        const char *got = "";
        int tries;
        for (tries = 0; tries < 40 && !alive; tries++) {
            if (tries) nmzp_sleep_ms(250);
            begin(&r, "health");
            got = call_as(&g_root, &r, NULL);
            alive = !strcmp(got, "ok");
        }
        if (!alive) printf("  fuzz: the health request got %s\n", got);
    }
    CHECK(alive, "fuzz: %d mutated password handshakes and requests of the new operations, the server still answers", n);
}

/* how many times needle is in the test directory's file name */
static int count_in(const char *name, const char *needle) {
    char path[1100], *t, *p;
    size_t n;
    int k = 0;
    path_in(path, sizeof path, name);
    if (!(t = plat_read_file(path, (size_t)-1, &n))) return 0;
    for (p = t; (p = strstr(p, needle)) != NULL; p += strlen(needle)) k++;
    free(t);
    return k;
}

/* 2.3.0: no fixed limits. The admin t_migration made, of a 64-character name and a 700-byte password, logs in
 * with it, not with its first 511 bytes (the line was cut there); [auth] max_lockout_s caps the doubling of a
 * lockout in a row (it was a day, fixed): with lockout_s = max_lockout_s = 2, the second lockout lasts 2 s, not 4 */
static void t_limits(void) {
    char cut[512];
    who lw = {NULL, g_long_name, g_long_pw}, lc = {NULL, g_long_name, cut};
    who ghost = {NULL, "lockcap-ghost", "not a password at all"};
    nmzp_error e = {0};
    const char *res;
    int i;
    memcpy(cut, g_long_pw, 511);
    cut[511] = '\0';
    CHECK(!strcmp(res = login(&lw, NULL, &e), "ok"), "the 64-character admin logs in with the 700-byte password (%s: %s)",
          res, nmzp_error_message(&e));
    CHECK(!strcmp(res = login(&lc, NULL, &e), "unauthorized"), "and not with its first 511 bytes (%s)", res);
    proc_stop(&g_proc);
    CHECK(start("users", "auth.max_lockout_s=2") == 0, "the server starts with [auth] max_lockout_s = 2");
    for (i = 0; i < 3; i++) login(&ghost, NULL, &e);
    CHECK(!strcmp(res = login(&ghost, NULL, &e), "too_many_failures"), "3 failures lock the name (%s)", res);
    nmzp_sleep_ms(2600);
    for (i = 0; i < 3; i++) login(&ghost, NULL, &e); /* a lockout in a row: it would double to 4 s */
    CHECK(!strcmp(res = login(&ghost, NULL, &e), "too_many_failures") && e.retry_after_s <= 2,
          "the second lockout in a row is locked again, for at most max_lockout_s (%s, retry after %ld s)", res,
          e.retry_after_s);
    nmzp_sleep_ms(300); /* (the audit line is written) */
    CHECK(count_in("audit.log", "what=u:lockcap-ghost seconds=2") == 2 && !count_in("audit.log", "what=u:lockcap-ghost seconds=4"),
          "the audit log has two lockouts of 2 s, none of 4 (%d)", count_in("audit.log", "what=u:lockcap-ghost seconds=2"));
    nmzp_sleep_ms(2300);
    CHECK(!strcmp(res = login(&ghost, NULL, &e), "unauthorized"), "unlocked after 2 s (%s)", res);
    nmzp_error_clear(&e);
}

int main(int argc, char **argv) {
    int i;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--server") && i + 1 < argc) snprintf(g_server, sizeof g_server, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) snprintf(g_dir, sizeof g_dir, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--jobs") && i + 1 < argc) g_njobs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--conformance") && i + 1 < argc) snprintf(g_conf, sizeof g_conf, "%s", argv[++i]);
    }
    if (!g_server[0] || !g_dir[0]) {
        fprintf(stderr, "usage: server_accounts_it --server PATH --dir DIR [--jobs N]\n");
        return 2;
    }
    if (plat_getenv("NMZS_IT_JOBS")) g_njobs = atoi(plat_getenv("NMZS_IT_JOBS"));
    nmzp_net_init();
    { /* a directory of this run's own: nothing of an earlier run in it */
        unsigned char rnd[4];
        char hex[9], sub[32], base[900];
        nmzp_random(rnd, sizeof rnd);
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(sub, sizeof sub, "run-%s", hex);
        snprintf(base, sizeof base, "%.899s", g_dir);
        plat_join(g_dir, sizeof g_dir, base, sub);
        plat_mkdirs(g_dir);
    }
    path_in(g_port_file, sizeof g_port_file, "port");
    path_in(g_log, sizeof g_log, "server.log");
    g_root.user = "root", g_root.password = k_root_pw;
    for (i = 0; i < 64; i++) g_long_name[i] = (char)('a' + i % 26);
    for (i = 0; i < 700; i++) g_long_pw[i] = (char)('A' + i % 26); /* (letters: a password's bytes, no line end) */
    g_laptop.token = k_laptop;
    g_boss.token = k_boss;
    g_alice.user = "alice", g_alice.password = "alice's password";
    g_bob.user = "bob", g_bob.password = "bob's password!";
    t_heartbeat();
    t_migration();
    t_logins();
    t_heartbeat_idle();
    t_users_projects();
    t_settings();
    t_tokens_password();
    t_jobs();
    t_conformance();
    t_fuzz(plat_getenv("NMZS_FUZZ") ? atoi(plat_getenv("NMZS_FUZZ")) : 300);
    t_limits();
    proc_stop(&g_proc);
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
