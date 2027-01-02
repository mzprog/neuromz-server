/* test_unit.c — the server's parts on their own: the configuration parser
 * and its precedence, the tokens file and permissions, names and paths. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"

server g_srv;

/* a dataset from bytes, as an upload gives it: its file in the partial folder, then stored (a refused one's file goes) */
static int put_mem(const char *project, const char *name, const user *u, const char *format, const char *labels,
                   const void *data, size_t n, int overwrite, int *created, nmzp_mw *w, api_error *e) {
    char path[CFG_PATH];
    int r;
    if (upload_temp_path(project, u->name, path, sizeof path) || plat_write_file(path, data, n)) return -1;
    r = store_put_dataset(project, name, u, format, labels, path, overwrite, created, w, e);
    plat_remove(path);
    return r;
}

static int g_checks, g_fails;

#define CHECK(c)                                                                                                       \
    do {                                                                                                               \
        g_checks++;                                                                                                    \
        if (!(c)) {                                                                                                    \
            g_fails++;                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                               \
        }                                                                                                              \
    } while (0)

static void test_config(void) {
    server_config c = {0};
    char err[600];
    config_flag flags[2];
    FILE *f;
    char path[CFG_PATH], *text;
    size_t n;
    /* defaults */
    CHECK(config_load(&c, NULL, NULL, 0, err, sizeof err) == 0 || err[0]); /* the system file may exist */
    config_free(&c);
    CHECK(config_parse_text(&c, "[network]\nport = 9001 # a comment\nbind=\"0.0.0.0\"\n\n; another\n[jobs]\nmax_concurrent=4\n",
                            "t.conf", err, sizeof err) == 0);
    CHECK(c.port == 9001 && !strcmp(c.bind, "0.0.0.0") && c.max_concurrent == 4);
    CHECK(config_parse_text(&c, "[storage]\nallowed_save = client\ndefault_save = client\n", "t.conf", err, sizeof err) == 0);
    CHECK(!c.allow_server && c.allow_client);
    /* errors name the line */
    CHECK(config_parse_text(&c, "[network]\nport = 70000\n", "t.conf", err, sizeof err) != 0 && strstr(err, "t.conf:2"));
    CHECK(config_parse_text(&c, "[nope]\n", "t.conf", err, sizeof err) != 0 && strstr(err, "unknown section"));
    { /* nothing goes by itself: the defaults keep everything; a retention policy that cannot be read stops the
       * server (it would act as keep) */
        config_flag rf = {"storage.client_model_retention", "ttl:soon", "--set"};
        FILE *ef = fopen("t_empty.conf", "w");
        if (ef) fclose(ef);
        CHECK(config_load(&c, "t_empty.conf", NULL, 0, err, sizeof err) == 0);
        CHECK(!strcmp(c.client_model_retention, "keep") && !strcmp(c.model_retention, "keep") &&
              !strcmp(c.dataset_retention, "keep") && c.keep_finished_hours == 0);
        CHECK(config_load(&c, "t_empty.conf", &rf, 1, err, sizeof err) != 0 &&
              strstr(err, "[storage] client_model_retention: 'ttl:soon' is not a retention condition"));
        remove("t_empty.conf");
    }
    CHECK(config_parse_text(&c, "[network]\nprot = 1\n", "t.conf", err, sizeof err) != 0 && strstr(err, "unknown key"));
    CHECK(config_parse_text(&c, "port = 1\n", "t.conf", err, sizeof err) != 0 && strstr(err, "before any [section]"));
    CHECK(config_parse_text(&c, "[compute]\nbackend = tpu\n", "t.conf", err, sizeof err) != 0 && strstr(err, "auto|cpu|cuda"));
    CHECK(config_parse_text(&c, "[auth]\nenabled = maybe\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_parse_text(&c, "[network]\nbind = \"open\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_parse_text(&c, "\xEF\xBB\xBF[network]\nport=1\n", "t.conf", err, sizeof err) == 0 && c.port == 1);
    /* precedence: default < file < environment < flag */
    snprintf(path, sizeof path, "test_unit.conf");
    f = plat_fopen(path, "wb");
    fputs("[network]\nport = 9100\nmax_connections = 7\n[jobs]\nqueue_size = 3\n", f);
    fclose(f);
    plat_setenv("NEUROMZ_SERVER_NETWORK_MAX_CONNECTIONS", "8");
    plat_setenv("NEUROMZ_SERVER_JOBS_QUEUE_SIZE", "5");
    flags[0].key = "jobs.queue_size";
    flags[0].value = "6";
    flags[0].flag = "--set";
    CHECK(config_load(&c, path, flags, 1, err, sizeof err) == 0);
    CHECK(c.port == 9100 && c.max_connections == 8 && c.queue_size == 6 && c.max_epochs == 10000);
    {
        FILE *o = plat_fopen("test_unit.out", "wb");
        config_print(&c, o);
        fclose(o);
        text = plat_read_file("test_unit.out", 1 << 20, &n);
        CHECK(text && strstr(text, "test_unit.conf:2") && strstr(text, "env NEUROMZ_SERVER_NETWORK_MAX_CONNECTIONS") &&
              strstr(text, "flag --set") && strstr(text, "# default"));
        free(text);
    }
    flags[0].key = "jobs.nope";
    CHECK(config_load(&c, path, flags, 1, err, sizeof err) != 0 && strstr(err, "unknown key"));
    plat_setenv("NEUROMZ_SERVER_NETWORK_MAX_CONNECTIONS", "zero");
    CHECK(config_load(&c, path, NULL, 0, err, sizeof err) != 0 && strstr(err, "NEUROMZ_SERVER_NETWORK_MAX_CONNECTIONS"));
    plat_setenv("NEUROMZ_SERVER_NETWORK_MAX_CONNECTIONS", "64");
    plat_setenv("NEUROMZ_SERVER_JOBS_QUEUE_SIZE", "16");
    CHECK(config_load(&c, "no-such-file.conf", NULL, 0, err, sizeof err) != 0);
    /* a file of the HTTP stage: renamed keys still work, HTTP-only ones are ignored, both are reported */
    CHECK(config_parse_text(&c, "[network]\nmax_clients = 9\ncors_origins = *\nkeep_alive_s = 5\n[limits]\nmax_json_kb = 1\n",
                            "old.conf", err, sizeof err) == 0);
    CHECK(c.max_connections == 9);
    CHECK(strstr(config_warnings(), "old.conf:2: [network] max_clients is now [network] max_connections") &&
          strstr(config_warnings(), "cors_origins is gone") && strstr(config_warnings(), "max_json_kb is gone"));
    /* the size limits that went: the quota is the only one; a file that sets them starts, told why */
    CHECK(config_parse_text(&c, "[storage]\nmax_model_mb = 512\nclient_model_hours = 24\n[limits]\nmax_upload_mb = 64\n"
                                "max_import_mb = 0\n",
                            "lim.conf", err, sizeof err) == 0);
    CHECK(strstr(config_warnings(), "lim.conf:2: [storage] max_model_mb is gone (the storage quota is the only limit") &&
          strstr(config_warnings(), "lim.conf:5: [limits] max_upload_mb is gone (the storage quota") &&
          strstr(config_warnings(), "lim.conf:6: [limits] max_import_mb is gone") &&
          strstr(config_warnings(), "lim.conf:3: [storage] client_model_hours is gone (client_model_retention = ttl:HOURS"));
    CHECK(config_parse_text(&c, "[limits]\nmax_layer_size = 16384\nmax_dataset_memory_mb = 4096\n", "mem.conf", err,
                            sizeof err) == 0 &&
          strstr(config_warnings(), "mem.conf:2: [limits] max_layer_size is gone (a model and a dataset are measured") &&
          strstr(config_warnings(), "mem.conf:3: [limits] max_dataset_memory_mb is gone"));
    /* (2.3.0) a frame's length is 32 bits: 4095 MiB at most (it was 64) */
    CHECK(config_parse_text(&c, "[limits]\nmax_frame_mb = 4096\n", "t.conf", err, sizeof err) != 0 && strstr(err, "1..4095"));
    CHECK(config_parse_text(&c, "[limits]\nmax_frame_mb = 65\n", "t.conf", err, sizeof err) == 0 && c.max_frame_mb == 65);
    CHECK(config_parse_text(&c, "[limits]\nmax_frame_mb = 2\nmax_inflight_per_connection = 3\n[network]\nidle_timeout_s = 60\n",
                            "t.conf", err, sizeof err) == 0 &&
          c.max_frame_mb == 2 && c.max_inflight == 3 && c.idle_timeout_s == 60);
    /* the example file parses and gives the defaults */
    {
        FILE *o = plat_fopen("test_unit.example", "wb");
        config_example(o);
        fclose(o);
        CHECK(config_load(&c, "test_unit.example", NULL, 0, err, sizeof err) == 0);
        CHECK(c.port == 6769 && c.auth_enabled && c.allow_server && c.allow_client);
    }
    plat_remove(path);
    plat_remove("test_unit.out");
    plat_remove("test_unit.example");
    config_free(&c);
}

/* a client's HELLO proof for token over the nonces (PROTOCOL.md §6.1) */
static void prove(const char *token, const unsigned char ns[32], const unsigned char nc[32], unsigned char kid[8],
                  unsigned char proof[32]) {
    unsigned char key[32];
    nmzp_auth_key(token, strlen(token), key);
    nmzp_auth_key_id(key, kid);
    nmzp_auth_proof(key, 0, ns, nc, proof);
}

static int verify(const char *token, user *u) {
    unsigned char ns[32], nc[32], kid[8], proof[32], key[32];
    nmzp_random(ns, 32);
    nmzp_random(nc, 32);
    prove(token ? token : "", ns, nc, kid, proof);
    return auth_verify(kid, ns, nc, proof, u, key);
}

static void test_auth(void) {
    char err[300], token[80], line[256], h[65];
    user u;
    unsigned p;
    nmzp_sha256_hex("alice-secret-token-1", 20, h);
    {
        char text[600];
        snprintf(text, sizeof text,
                 "# tokens\n\nalice read,train sha256:%s\nbob read bob-plain-token-123456  # a comment\nroot admin "
                 "root-token-0000000000\n",
                 h);
        CHECK(auth_load_text(text, "tokens", err, sizeof err) == 0);
    }
    CHECK(auth_count() == 3);
    CHECK(verify("alice-secret-token-1", &u) && !strcmp(u.name, "alice") && (u.perms & PERM_TRAIN) && !(u.perms & PERM_ADMIN));
    CHECK(verify("bob-plain-token-123456", &u) && u.perms == PERM_READ);
    CHECK(verify("root-token-0000000000", &u) && (u.perms & PERM_ADMIN) && (u.perms & PERM_READ));
    CHECK(!verify("alice-secret-token-2", &u) && !verify("", &u));
    { /* the right key id with a proof over other nonces; the key K for the server's proof */
        unsigned char ns[32], nc[32], kid[8], proof[32], key[32], expect[32];
        memset(ns, 1, 32);
        memset(nc, 2, 32);
        prove("alice-secret-token-1", ns, nc, kid, proof);
        nc[0] = 3;
        CHECK(!auth_verify(kid, ns, nc, proof, &u, key));
        nc[0] = 2;
        CHECK(auth_verify(kid, ns, nc, proof, &u, key));
        nmzp_auth_key("alice-secret-token-1", 20, expect);
        CHECK(!memcmp(key, expect, 32)); /* K = the tokens file's sha256 */
    }
    CHECK(auth_load_text("alice read\n", "t", err, sizeof err) != 0 && strstr(err, "t:1"));
    CHECK(auth_load_text("alice write sometoken-1234567890\n", "t", err, sizeof err) != 0 && strstr(err, "permissions"));
    CHECK(auth_load_text("alice read short\n", "t", err, sizeof err) != 0 && strstr(err, "16 characters"));
    CHECK(auth_load_text("alice read sha256:abc\n", "t", err, sizeof err) != 0);
    CHECK(auth_parse_perms("read,train", &p) == 0 && p == (PERM_READ | PERM_TRAIN));
    CHECK(auth_parse_perms("", &p) != 0 && auth_parse_perms("read,,", &p) != 0);
    CHECK(auth_new_token("carol", "read", token, sizeof token, line, sizeof line) == 0 && !strncmp(token, "nmz_", 4));
    CHECK(strstr(line, "carol") && strstr(line, "sha256:") && !strstr(line, token));
    CHECK(auth_load_text(line, "new", err, sizeof err) == 0 && verify(token, &u) && !strcmp(u.name, "carol"));
    CHECK(auth_new_token("a b", "read", token, sizeof token, line, sizeof line) != 0);
    auth_free();
}

static void test_paths(void) {
    char base[CFG_PATH], root[CFG_PATH], sub[CFG_PATH], file[CFG_PATH], err[300];
    user u;
    api_error e;
    nmzp_buf b;
    nmzp_mw w;
    /* a store in a scratch directory, with one allowed root */
    snprintf(base, sizeof base, "test_unit_store");
    config_free(&g_srv.cfg);
    memset(&g_srv, 0, sizeof g_srv);
    CHECK(config_load(&g_srv.cfg, "no-such-file", NULL, 0, err, sizeof err) != 0); /* explicit file missing */
    {
        config_flag f[1];
        f[0].key = "logging.level";
        f[0].value = "error";
        f[0].flag = "test";
        config_load(&g_srv.cfg, NULL, f, 1, err, sizeof err);
    }
    plat_join(g_srv.cfg.models_dir, sizeof g_srv.cfg.models_dir, base, "models");
    plat_join(g_srv.cfg.datasets_dir, sizeof g_srv.cfg.datasets_dir, base, "datasets");
    plat_join(root, sizeof root, base, "root");
    plat_join(sub, sizeof sub, root, "mnist");
    plat_mkdirs(sub);
    plat_join(file, sizeof file, sub, "a.csv");
    plat_write_file(file, "1,2,3\n", 6);
    plat_write_file("test_unit_outside.csv", "1,2,3\n", 6);
    {
        char rr[CFG_PATH];
        plat_realpath(root, rr, sizeof rr);
        CHECK(config_set(&g_srv.cfg, "storage.dataset_roots", rr, err, sizeof err) == 0);
    }
    plat_join(g_srv.cfg.accounts_file, sizeof g_srv.cfg.accounts_file, base, "accounts.json");
    plat_join(g_srv.cfg.jobs_dir, sizeof g_srv.cfg.jobs_dir, base, "jobs");
    g_srv.cfg.audit_file[0] = '\0';
    plat_remove(g_srv.cfg.accounts_file);
    log_open("", LOG_ERROR);
    CHECK(settings_init(err, sizeof err) == 0);
    CHECK(accounts_init(err, sizeof err) == 0);
    CHECK(store_init(err, sizeof err) == 0);
    memset(&u, 0, sizeof u);
    snprintf(u.name, sizeof u.name, "tester");
    u.perms = PERM_READ | PERM_TRAIN;
    u.legacy = 1;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "ok", &u, "mnist/a.csv", "csv", NULL, 0, NULL, &w, &e) == 0);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "up", &u, "../test_unit_outside.csv", "csv", NULL, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_FORBIDDEN);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "up2", &u, "mnist/../../test_unit_outside.csv", "csv", NULL, 0, NULL, &w, &e) != 0);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "abs", &u, "/etc/passwd", "csv", NULL, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_FORBIDDEN);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "drive", &u, "C:/Windows/win.ini", "csv", NULL, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_FORBIDDEN);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "back", &u, "mnist\\a.csv", "csv", NULL, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_FORBIDDEN);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "none", &u, "mnist/nope.csv", "csv", NULL, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_NOT_FOUND);
    CHECK(store_register_dataset(DEFAULT_PROJECT, "../x", &u, "mnist/a.csv", "csv", NULL, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_INVALID_NAME);
    CHECK(put_mem(DEFAULT_PROJECT, "..", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_INVALID_NAME);
    CHECK(put_mem(DEFAULT_PROJECT, "nul", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_INVALID_NAME);
    CHECK(put_mem(DEFAULT_PROJECT, "data1", &u, "xml", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_BAD_REQUEST);
    CHECK(put_mem(DEFAULT_PROJECT, "data1", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) == 0);
    CHECK(put_mem(DEFAULT_PROJECT, "data1", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_CONFLICT);
    {
        user other;
        memset(&other, 0, sizeof other);
        snprintf(other.name, sizeof other.name, "mallory");
        other.perms = PERM_READ | PERM_TRAIN;
        other.legacy = 1;
        CHECK(store_delete_dataset(DEFAULT_PROJECT, "data1", &other, &e) != 0 && e.code == NMZP_E_FORBIDDEN);
    }
    CHECK(store_delete_dataset(DEFAULT_PROJECT, "data1", &u, &e) == 0);
    CHECK(store_delete_dataset(DEFAULT_PROJECT, "ok", &u, &e) == 0 && plat_exists(file)); /* a registered file stays */
    api_error_clear(&e);
    nmzp_buf_free(&b);
    store_shutdown();
    accounts_shutdown();
    plat_remove("test_unit_outside.csv");
    CHECK(plat_remove_tree(base) == 0 && !plat_is_dir(base)); /* the test leaves nothing behind */
}

/* files deeper than Windows' MAX_PATH (260 characters): directories made, a file written (a temporary name and
 * a replace), read, listed, renamed and removed. The partial file of a resumable upload has a name of 100 characters
 * and more, so a server or a test run in a deep directory met the limit ("cannot write the upload's bytes"). */
static void count_part(const char *name, void *ud) {
    (void)name;
    (*(int *)ud)++;
}

static void test_long_paths(void) {
    char dir[1024], file[1100], moved[1100], cwd_dir[600];
    size_t n = 0;
    int found = 0;
    char *text;
    snprintf(cwd_dir, sizeof cwd_dir, "test_unit_long");
    snprintf(dir, sizeof dir, "%s", cwd_dir);
    while (strlen(dir) < 300) {
        size_t k = strlen(dir);
        snprintf(dir + k, sizeof dir - k, "%cdirectory-of-forty-characters-0123456789", PLAT_SEP);
    }
    CHECK(plat_mkdirs(dir) == 0 && plat_is_dir(dir));
    plat_join(file, sizeof file, dir, "project+user+a-dataset-name+0123456789abcdef0123456789abcdef.part");
    CHECK(plat_write_file(file, "1,2,3\n", 6) == 0 && plat_exists(file) && plat_file_size(file) == 6);
    text = plat_read_file(file, 100, &n);
    CHECK(text && n == 6 && !strcmp(text, "1,2,3\n"));
    free(text);
    plat_list_dir(dir, ".part", count_part, &found);
    CHECK(found == 1);
    plat_join(moved, sizeof moved, dir, "moved.csv");
    CHECK(plat_rename_replace(file, moved) == 0 && plat_exists(moved) && !plat_exists(file));
    CHECK(plat_remove(moved) == 0 && !plat_exists(moved));
    printf("  long paths: a %zu-character directory\n", strlen(dir));
    while (strlen(dir) > strlen(cwd_dir)) { /* the directories go too */
        CHECK(plat_rmdir(dir) == 0);
        plat_dirname(dir);
    }
    CHECK(plat_rmdir(cwd_dir) == 0 && !plat_is_dir(cwd_dir));
}

/* private files: what the server writes is its own, a rewrite or an atomic replace keeps it so, and a
 * file or directory left readable by others is made private and reported once. POSIX: the modes; Windows:
 * plat_private's protected DACL (the second call finds nothing open). */
#if !defined(_WIN32)
#include <sys/stat.h>
static int mode_of(const char *path) {
    struct stat st;
    return stat(path, &st) ? -1 : (int)(st.st_mode & 0777);
}
#endif

static void test_private_files(void) {
    char dir[600], sub[700], file[700], f2[700], f3[700];
    int was = -1, opened = 0;
    FILE *f;
    (void)opened; /* POSIX only (MSVC C4189) */
    snprintf(dir, sizeof dir, "test_unit_private");
    plat_join(sub, sizeof sub, dir, "sub");
    plat_join(file, sizeof file, dir, "tokens.conf");
    plat_join(f2, sizeof f2, sub, "job.events");
    plat_join(f3, sizeof f3, dir, "audit.log");
    CHECK(plat_mkdirs(sub) == 0);
    CHECK(plat_write_file(file, "admin admin x\n", 14) == 0);
    f = plat_fopen(f2, "ab");
    CHECK(f != NULL);
    if (f) fclose(f);
#if !defined(_WIN32)
    CHECK(mode_of(dir) == 0700 && mode_of(sub) == 0700);   /* plat_mkdirs */
    CHECK(mode_of(file) == 0600);                          /* plat_write_file: a temporary file, then a replace */
    CHECK(mode_of(f2) == 0600);                            /* plat_fopen for writing */
    CHECK(chmod(file, 0644) == 0 && plat_write_file(file, "admin admin y\n", 14) == 0 && mode_of(file) == 0600);
    CHECK(chmod(f2, 0640) == 0);                           /* an existing file opened to append becomes private */
    f = plat_fopen(f2, "ab");
    if (f) fclose(f);
    CHECK(mode_of(f2) == 0600);
    /* left open by someone else: made private, reported once */
    f = fopen(f3, "wb");
    if (f) fclose(f);
    CHECK(chmod(f3, 0644) == 0 && chmod(sub, 0755) == 0 && chmod(f2, 0604) == 0);
    CHECK(plat_private(f3, 0, &was) == 0 && was == 1 && mode_of(f3) == 0600);
    CHECK(plat_private(f3, 0, &was) == 0 && was == 0);
    CHECK(plat_private_tree(dir, &opened) == 0 && opened == 2 && mode_of(sub) == 0700 && mode_of(f2) == 0600);
    opened = 0;
    CHECK(plat_private_tree(dir, &opened) == 0 && opened == 0);
#endif
    /* every platform: made private once, then nothing open; an absent path is no error */
    CHECK(plat_private(file, 0, &was) == 0 && plat_private(file, 0, &was) == 0 && was == 0);
    CHECK(plat_private(dir, 1, &was) == 0 && plat_private(dir, 1, &was) == 0 && was == 0);
    CHECK(plat_private("test_unit_private_absent", 0, &was) == 0 && was == 0);
    plat_remove(f2);
    plat_remove(f3);
    plat_remove(file);
    plat_rmdir(sub);
    plat_rmdir(dir);
    printf("  private files: created 0600/0700, kept across a replace, fixed once\n");
}

/* ------------------------------------------- settings, retention, quotas, the queue */

/* a request as conn.c makes one: op and arguments from an encoded map */
static void fake_request(request *rq, const user *u, nmzp_buf *args) {
    memset(rq, 0, sizeof *rq);
    rq->args = nmzp_decode(args->data, args->len, NULL, 0);
    rq->u = *u;
}

/* settings.set through the operation: 0 = ok, else the error code */
static int set_setting(const user *u, const char *level, const char *target, const char *key, const char *str, long long num) {
    nmzp_buf a, out;
    nmzp_mw w;
    request rq;
    api_error e;
    int r;
    nmzp_buf_init(&a);
    nmzp_mw_init(&w, &a);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "op", "settings.set");
    if (level) nmzp_mw_kstr(&w, level, target);
    nmzp_mw_kstr(&w, "key", key);
    if (str) nmzp_mw_kstr(&w, "value", str);
    else if (num >= 0) nmzp_mw_kint(&w, "value", num);
    else nmzp_mw_knil(&w, "value");
    nmzp_mw_end_map(&w);
    fake_request(&rq, u, &a);
    nmzp_buf_init(&out);
    nmzp_mw_init(&w, &out);
    memset(&e, 0, sizeof e);
    r = op_settings_set(&rq, &w, &e) ? e.code : 0;
    api_error_clear(&e);
    nmzp_val_free(rq.args);
    nmzp_buf_free(&a);
    nmzp_buf_free(&out);
    return r;
}

static int wait_job(const char *id, const char *state, int seconds) {
    int i;
    user all;
    memset(&all, 0, sizeof all);
    all.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN;
    for (i = 0; i < seconds * 20; i++) {
        nmzp_buf b;
        nmzp_mw w;
        api_error e;
        nmzp_val *v;
        int ok;
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        memset(&e, 0, sizeof e);
        jobs_json(id, 0, &all, &w, &e);
        v = nmzp_decode(b.data, b.len, NULL, 0);
        ok = v && nmzp_get_str(v, "state") && !strcmp(nmzp_get_str(v, "state"), state);
        nmzp_val_free(v);
        nmzp_buf_free(&b);
        if (ok) return 1;
        nmzp_sleep_ms(50);
    }
    return 0;
}

static long long job_int(const char *id, const char *key) {
    nmzp_buf b;
    nmzp_mw w;
    api_error e;
    nmzp_val *v;
    long long x = -1;
    user all;
    memset(&all, 0, sizeof all);
    all.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    memset(&e, 0, sizeof e);
    jobs_json(id, 0, &all, &w, &e);
    v = nmzp_decode(b.data, b.len, NULL, 0);
    nmzp_get_int(v, key, &x);
    nmzp_val_free(v);
    nmzp_buf_free(&b);
    return x;
}

static void test_settings_queue(void) {
    char base[CFG_PATH], err[300], id[24] = "";
    user admin, u;
    api_error e;
    retention r;
    setting_value sv;
    nmzp_buf b;
    nmzp_mw w;
    static char big[3u << 20];
    size_t i;
    {
        unsigned char rnd[4];
        char hex[9];
        nmzp_random(rnd, sizeof rnd);
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(base, sizeof base, "test_unit_settings-%s", hex); /* a store of this run's own */
    }
    config_free(&g_srv.cfg);
    memset(&g_srv, 0, sizeof g_srv);
    {
        config_flag f[1];
        f[0].key = "logging.level";
        f[0].value = "error";
        f[0].flag = "test";
        config_load(&g_srv.cfg, NULL, f, 1, err, sizeof err);
    }
    plat_join(g_srv.cfg.models_dir, sizeof g_srv.cfg.models_dir, base, "models");
    plat_join(g_srv.cfg.datasets_dir, sizeof g_srv.cfg.datasets_dir, base, "datasets");
    plat_join(g_srv.cfg.accounts_file, sizeof g_srv.cfg.accounts_file, base, "accounts.json");
    {
        unsigned char rnd[4];
        char hex[9], sub[24];
        nmzp_random(rnd, sizeof rnd);
        nmzp_hex(rnd, sizeof rnd, hex);
        snprintf(sub, sizeof sub, "jobs-%s", hex); /* a queue of this run's own */
        plat_join(g_srv.cfg.jobs_dir, sizeof g_srv.cfg.jobs_dir, base, sub);
    }
    g_srv.cfg.audit_file[0] = '\0';
    plat_remove(g_srv.cfg.accounts_file);
    g_srv.cfg.quota_per_user_mb = 50;
    CHECK(config_set(&g_srv.cfg, "storage.dataset_retention", "ttl:48", err, sizeof err) == 0);
    g_srv.cfg.max_concurrent = 1;
    g_srv.cfg.max_epochs = 100000000;
    log_open("", LOG_ERROR);
    /* the retention grammar */
    CHECK(retention_parse("keep", &r, err, sizeof err) == 0 && r.conds == 0);
    CHECK(retention_parse("ttl:5,downloaded", &r, err, sizeof err) == 0 && r.conds == (RET_TTL | RET_DOWNLOADED) && r.ttl_hours == 5);
    CHECK(retention_parse("ttl:0", &r, err, sizeof err) != 0 && retention_parse("forever", &r, err, sizeof err) != 0);
    CHECK(retention_parse("", &r, err, sizeof err) != 0);
    CHECK(settings_check(settings_key("dataset_retention"), "downloaded", err, sizeof err) != 0); /* not for datasets */
    CHECK(settings_check(settings_key("model_retention"), "delete_after_training", err, sizeof err) != 0);
    CHECK(settings_check(settings_key("max_epochs"), "0", err, sizeof err) != 0);
    CHECK(settings_check(settings_key("quota_mb"), "0", err, sizeof err) == 0);
    CHECK(settings_init(err, sizeof err) == 0);
    CHECK(accounts_init(err, sizeof err) == 0 && store_init(err, sizeof err) == 0);
    memset(&admin, 0, sizeof admin);
    snprintf(admin.name, sizeof admin.name, "boss");
    admin.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN;
    admin.legacy = 1;
    memset(&u, 0, sizeof u);
    snprintf(u.name, sizeof u.name, "tester");
    u.perms = PERM_READ | PERM_TRAIN;
    u.legacy = 1;
    /* inheritance: system 50 -> user tester 20 -> project default 10 */
    CHECK(set_setting(&admin, "user", "tester", "quota_mb", NULL, 20) == 0);
    CHECK(set_setting(&u, "user", "tester", "quota_mb", NULL, 10) == NMZP_E_FORBIDDEN); /* a user's are an admin's */
    CHECK(set_setting(&admin, "user", "tester", "quota_mb", NULL, 60) == NMZP_E_INVALID_ARGUMENT); /* above the system */
    CHECK(set_setting(&admin, "user", "tester", "quota_mb", NULL, 0) == NMZP_E_INVALID_ARGUMENT);  /* unlimited under 50 */
    CHECK(set_setting(&u, "project", DEFAULT_PROJECT, "quota_mb", NULL, 10) == NMZP_E_FORBIDDEN);  /* a trainer is no owner */
    CHECK(set_setting(&admin, "project", DEFAULT_PROJECT, "quota_mb", NULL, 10) == 0);
    settings_of_user("tester", SET_QUOTA_MB, &sv);
    CHECK(!strcmp(sv.value, "20") && !strcmp(sv.source, "user:tester") && !strcmp(sv.here, "20"));
    settings_of_project(DEFAULT_PROJECT, SET_QUOTA_MB, &sv);
    CHECK(!strcmp(sv.value, "10") && !strcmp(sv.source, "project:default"));
    settings_of_user("other", SET_QUOTA_MB, &sv);
    CHECK(!strcmp(sv.value, "50") && !strcmp(sv.source, "system") && !sv.here[0]);
    CHECK(settings_int(DEFAULT_PROJECT, "tester", SET_QUOTA_MB) == 10);
    CHECK(set_setting(&admin, "project", DEFAULT_PROJECT, "dataset_retention", "ttl:72", -1) == NMZP_E_INVALID_ARGUMENT);
    CHECK(set_setting(&admin, "project", DEFAULT_PROJECT, "dataset_retention", "keep", -1) == NMZP_E_INVALID_ARGUMENT);
    CHECK(set_setting(&admin, "project", DEFAULT_PROJECT, "dataset_retention", "delete_after_training,ttl:24", -1) == 0);
    settings_retention(DEFAULT_PROJECT, SET_DATASET_RETENTION, &r);
    CHECK(r.conds == (RET_TTL | RET_AFTER_TRAINING) && r.ttl_hours == 24);
    /* the quota: 10 MiB for the project */
    for (i = 0; i + 6 <= sizeof big; i += 6) memcpy(big + i, "0,1,1\n", 6);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    memset(&e, 0, sizeof e);
    CHECK(put_mem(DEFAULT_PROJECT, "d3", &u, "csv", NULL, big, i, 0, NULL, NULL, &e) == 0); /* 3 MiB */
    CHECK(put_mem(DEFAULT_PROJECT, "d3b", &u, "csv", NULL, big, i, 0, NULL, NULL, &e) == 0);
    CHECK(put_mem(DEFAULT_PROJECT, "d3c", &u, "csv", NULL, big, i, 0, NULL, NULL, &e) == 0);
    CHECK(put_mem(DEFAULT_PROJECT, "d3d", &u, "csv", NULL, big, i, 0, NULL, NULL, &e) != 0 &&
          e.code == NMZP_E_QUOTA_EXCEEDED && strstr(e.message, "project default"));
    CHECK(store_project_usage(DEFAULT_PROJECT) == 3 * (long long)i && store_owner_usage("tester") == 3 * (long long)i);
    /* retention: delete_after_training once no job uses it, ttl:24 after its last use */
    store_dataset_use(DEFAULT_PROJECT, "d3", 1, 0);
    store_dataset_use(DEFAULT_PROJECT, "d3", -1, 1); /* a job trained on it */
    store_sweep(nmzp_now());
    CHECK(store_dataset_json(DEFAULT_PROJECT, "d3", &w, &e) != 0 && store_dataset_json(DEFAULT_PROJECT, "d3b", &w, &e) == 0);
    store_dataset_use(DEFAULT_PROJECT, "d3b", 1, 0);
    store_sweep(nmzp_now() + 30 * 3600); /* in use: kept, however old */
    CHECK(store_dataset_json(DEFAULT_PROJECT, "d3b", &w, &e) == 0);
    store_dataset_use(DEFAULT_PROJECT, "d3b", -1, 0);
    store_sweep(nmzp_now() + 30 * 3600);
    CHECK(store_dataset_json(DEFAULT_PROJECT, "d3b", &w, &e) != 0 && store_dataset_json(DEFAULT_PROJECT, "d3c", &w, &e) != 0);
    /* a client model: downloaded, or 12 hours */
    CHECK(set_setting(&admin, "project", DEFAULT_PROJECT, "client_model_retention", "downloaded,ttl:12", -1) == 0);
    {
        char *av[] = {"2", "3", "1"};
        nmz_net *net = NULL;
        long ver = 0;
        char path[CFG_PATH];
        CHECK(work_build(av, 3, &u, &net, NULL, &e) == 0);
        CHECK(store_put_model(DEFAULT_PROJECT, "cm", &u, "client", net, 0, NULL, NULL, NULL, &e) == 0);
        CHECK(store_put_model(DEFAULT_PROJECT, "sm", &u, "server", net, 0, NULL, NULL, NULL, &e) == 0);
        { /* an uploaded file's SHA-256 stays with its version; any other write clears it */
            static const char sha[] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
            int k;
            for (k = 0; k < 2; k++) {
                nmzp_buf ub;
                nmzp_mw w2;
                nmzp_val *v;
                CHECK(store_put_model(DEFAULT_PROJECT, "up", &u, "server", net, k, NULL, k ? NULL : sha, NULL, &e) == 0);
                nmzp_buf_init(&ub);
                nmzp_mw_init(&w2, &ub);
                CHECK(store_model_json(DEFAULT_PROJECT, "up", 1, &w2, &e) == 0);
                v = nmzp_decode(ub.data, ub.len, NULL, 0);
                CHECK(v != NULL);
                if (k == 0) CHECK(nmzp_get_str(v, "upload_sha256") && !strcmp(nmzp_get_str(v, "upload_sha256"), sha));
                else CHECK(nmzp_get(v, "upload_sha256") == NULL);
                nmzp_val_free(v);
                nmzp_buf_free(&ub);
            }
            CHECK(store_delete_model(DEFAULT_PROJECT, "up", &u, 1, NULL, &e) == 0);
        }
        CHECK(put_mem(DEFAULT_PROJECT, "xor", &u, "csv", NULL, "0,0,0\n0,1,1\n1,0,1\n1,1,0\n", 24, 0, NULL, NULL, &e) == 0);
        nmz_net_free(net);
        store_sweep(nmzp_now() + 3600);
        CHECK(store_model_file(DEFAULT_PROJECT, "cm", path, sizeof path, &ver, NULL, &e) == 0); /* neither yet */
        store_model_downloaded(DEFAULT_PROJECT, "cm", ver);
        store_sweep(nmzp_now());
        CHECK(store_model_exists(DEFAULT_PROJECT, "cm") == 0 && store_model_exists(DEFAULT_PROJECT, "sm") == 1);
    }
    /* the queue: a job interrupted by a stop resumes; after its model changed it does not */
    CHECK(jobs_start(err, sizeof err) == 0);
    {
        nmzp_buf rb;
        nmzp_mw rw;
        nmzp_val *req;
        nmzp_buf_init(&rb);
        nmzp_mw_init(&rw, &rb);
        nmzp_mw_map(&rw);
        nmzp_mw_kstr(&rw, "op", "jobs.train");
        nmzp_mw_kstr(&rw, "model", "sm");
        nmzp_mw_kstr(&rw, "dataset", "xor");
        nmzp_mw_kstr(&rw, "device", "cpu");
        nmzp_mw_kstr(&rw, "save", "server");
        nmzp_mw_key(&rw, "options");
        nmzp_mw_map(&rw);
        nmzp_mw_kint(&rw, "epochs", 50000000);
        nmzp_mw_kfloat(&rw, "target_loss", 0);
        nmzp_mw_end_map(&rw);
        nmzp_mw_end_map(&rw);
        req = nmzp_decode(rb.data, rb.len, NULL, 0);
        nmzp_buf_clear(&b);
        nmzp_mw_init(&w, &b);
        CHECK(jobs_submit(DEFAULT_PROJECT, req, &u, &w, &e) == 0);
        {
            nmzp_val *jv = nmzp_decode(b.data, b.len, NULL, 0);
            snprintf(id, sizeof id, "%s", nmzp_get_str(jv, "id") ? nmzp_get_str(jv, "id") : "");
            nmzp_val_free(jv);
        }
        nmzp_val_free(req);
        nmzp_buf_free(&rb);
    }
    CHECK(wait_job(id, "running", 30));
    jobs_stop(); /* a clean stop: interrupted, written to disk */
    CHECK(jobs_start(err, sizeof err) == 0);
    CHECK(job_int(id, "attempt") == 2 && (wait_job(id, "running", 30)));
    jobs_stop();
    { /* the model changes while the server is down: the job cannot resume as it was */
        char *av[] = {"2", "5", "1"};
        nmz_net *net = NULL;
        user boss = admin;
        CHECK(work_build(av, 3, &u, &net, NULL, &e) == 0);
        store_model_unclaim(DEFAULT_PROJECT, "sm", id);
        CHECK(store_put_model(DEFAULT_PROJECT, "sm", &boss, "server", net, 1, NULL, NULL, NULL, &e) == 0);
        nmz_net_free(net);
    }
    CHECK(jobs_start(err, sizeof err) == 0);
    CHECK(wait_job(id, "interrupted", 5) && job_int(id, "attempt") == 2);
    nmzp_buf_clear(&b);
    nmzp_mw_init(&w, &b);
    CHECK(jobs_retry(id, &u, &w, &e) == 0 && job_int(id, "attempt") == 3);
    CHECK(wait_job(id, "running", 30));
    nmzp_buf_clear(&b);
    nmzp_mw_init(&w, &b);
    CHECK(jobs_cancel(id, &u, &w, &e) == 0 && wait_job(id, "cancelled", 30));
    nmzp_buf_clear(&b);
    nmzp_mw_init(&w, &b);
    CHECK(jobs_cancel(id, &u, &w, &e) != 0 && e.code == NMZP_E_CONFLICT && !strcmp(e.job, id)); /* the error names the job */
    api_error_clear(&e);
    jobs_stop();
    nmzp_buf_free(&b);
    store_shutdown();
    accounts_shutdown();
    CHECK(plat_remove_tree(base) == 0 && !plat_is_dir(base)); /* the test leaves nothing behind */
}

/* a text model for the chat sessions */
static nmz_net *chat_net(void) {
    char *a[] = {"text", "8", "4:embed", "4", "96:out", "--seed", "1"};
    nmz_net *net = NULL;
    return nmz_model_new(7, a, NULL, &net) == NMZ_OK ? net : NULL;
}

/* chat sessions: the per-user limit, the connection that owns one, one turn at a time, and the three ends
 * (chat.close, the connection's end, idle_minutes unused) */
static void test_chat_sessions(void) {
    char id1[40], id2[40], id3[40];
    nmz_net *net, *n2;
    nmz_gen_session *gen;
    chat_session *s;
    api_error e;
    g_srv.cfg.chat_sessions_per_user = 2;
    g_srv.cfg.chat_idle_minutes = 15;
    memset(&e, 0, sizeof e);
    CHECK(chat_open("c1", "ann", chat_net(), "cpu", -1, id1, sizeof id1, &e) == 0 && strlen(id1) == 32);
    CHECK(chat_open("c1", "ann", chat_net(), "cpu", -1, id2, sizeof id2, &e) == 0 && strcmp(id1, id2));
    net = chat_net();
    CHECK(chat_open("c1", "ann", net, "cpu", -1, id3, sizeof id3, &e) != 0 && e.code == NMZP_E_QUOTA_EXCEEDED &&
          strstr(e.message, "sessions_per_user = 2")); /* the third of one user */
    nmz_net_free(net);                                  /* still the caller's */
    CHECK(chat_open("c2", "bob", chat_net(), "cpu", -1, id3, sizeof id3, &e) == 0); /* another user */
    { /* (2.3.0) names of 64 characters, alike in their first 63, are two users (the name was cut at 63) */
        char u1[65], u2[65], x[40];
        memset(u1, 'u', 64);
        u1[64] = '\0';
        memcpy(u2, u1, sizeof u2);
        u2[63] = 'v';
        CHECK(chat_open("c3", u1, chat_net(), "cpu", -1, x, sizeof x, &e) == 0);
        CHECK(chat_open("c3", u1, chat_net(), "cpu", -1, x, sizeof x, &e) == 0);
        CHECK(chat_open("c3", u2, chat_net(), "cpu", -1, x, sizeof x, &e) == 0); /* not the first's third */
        chat_conn_closed("c3");
    }
    { /* (round 5d) a connection's 70 sessions all end with it (they were freed 64 at a time) */
        char x[40], first[40] = "";
        int k, ok = 1;
        g_srv.cfg.chat_sessions_per_user = 100;
        for (k = 0; k < 70; k++) ok &= chat_open("c4", "cat", chat_net(), "cpu", -1, k ? x : first, sizeof x, &e) == 0;
        CHECK(ok);
        chat_conn_closed("c4");
        CHECK(!chat_take(first, "c4", &n2, &gen, &e) && e.code == NMZP_E_NOT_FOUND);
        CHECK(!chat_take(x, "c4", &n2, &gen, &e) && e.code == NMZP_E_NOT_FOUND);
        for (k = 0; k < 2; k++) ok &= chat_open("c5", "cat", chat_net(), "cpu", -1, x, sizeof x, &e) == 0;
        CHECK(ok); /* none of the 70 is counted any more */
        chat_conn_closed("c5");
        g_srv.cfg.chat_sessions_per_user = 2;
    }
    CHECK(!chat_take(id1, "c2", &n2, &gen, &e) && e.code == NMZP_E_NOT_FOUND); /* not from another connection */
    s = chat_take(id1, "c1", &n2, &gen, &e);
    CHECK(s && n2 && gen && !strcmp(chat_device(s), "cpu") && chat_driver(s) == -1);
    CHECK(!chat_take(id1, "c1", &n2, &gen, &e) && e.code == NMZP_E_CONFLICT); /* one turn at a time */
    CHECK(chat_close(id1, "c1", &e) == 0);  /* closed during its turn: freed when the turn ends */
    if (s) chat_give_back(s);
    CHECK(!chat_take(id1, "c1", &n2, &gen, &e) && e.code == NMZP_E_NOT_FOUND);
    CHECK(chat_close(id1, "c1", &e) != 0 && e.code == NMZP_E_NOT_FOUND);
    chat_conn_closed("c2"); /* bob's connection ends: his session with it */
    CHECK(!chat_take(id3, "c2", &n2, &gen, &e));
    chat_sweep(nmzp_clock() + 14 * 60.0); /* used less than 15 minutes ago: kept */
    s = chat_take(id2, "c1", &n2, &gen, &e);
    CHECK(s != NULL);
    if (s) chat_give_back(s);
    chat_sweep(nmzp_clock() + 16 * 60.0); /* unused for 16 minutes: ended */
    CHECK(!chat_take(id2, "c1", &n2, &gen, &e) && e.code == NMZP_E_NOT_FOUND);
    api_error_clear(&e);
}


/* 2.3.0: no fixed limits. The keys that were fixed numbers, the upper bounds that went, and text that was cut at a
 * buffer's size: each past its old limit, whole */
static void test_limits(void) {
    server_config c = {0};
    char err[300], *big, *t;
    size_t i, n;
    FILE *f;
    /* the new keys: their defaults (the old fixed values), read from a file */
    CHECK(config_load(&c, "test_unit_limits_absent.conf", NULL, 0, err, sizeof err) != 0);
    {
        FILE *ef = fopen("t_limits.conf", "w");
        if (ef) {
            fputs("[jobs]\nmax_concurrent = 1\n", ef);
            fclose(ef);
        }
    }
    CHECK(config_load(&c, "t_limits.conf", NULL, 0, err, sizeof err) == 0);
    CHECK(c.listen_backlog == 128 && c.shutdown_wait_s == 15 && c.idle_check_s == 10 && c.sweep_s == 60 &&
          c.partial_upload_hours == 24 && c.stop_wait_s == 10 && c.max_lockout_s == 86400 && c.failure_records == 1024);
    /* (round 5d) the page limit, the sample texts kept, a batch's room, a names model's tries: the old fixed values */
    CHECK(c.max_page == 1000 && c.kept_samples == 10 && c.batch_reserve_s == 600 && c.generate_attempts == 50);
    CHECK(config_parse_text(&c, "[limits]\nmax_page = 5000000000\ngenerate_attempts = 1\n[jobs]\nkept_samples = 0\n"
                                "batch_reserve_s = 0\n",
                            "t.conf", err, sizeof err) == 0 &&
          c.max_page == 5000000000LL && c.generate_attempts == 1 && c.kept_samples == 0 && c.batch_reserve_s == 0);
    /* (round 5e) any from 1: only a round-4a client keeps a page of 1000 (api.c); 0 refused */
    CHECK(config_parse_text(&c, "[limits]\nmax_page = 999\n", "t.conf", err, sizeof err) == 0 && c.max_page == 999);
    CHECK(config_parse_text(&c, "[limits]\nmax_page = 1\n", "t.conf", err, sizeof err) == 0 && c.max_page == 1);
    CHECK(config_parse_text(&c, "[limits]\nmax_page = 0\n", "t.conf", err, sizeof err) != 0 &&
          strstr(err, "max_page"));
    CHECK(config_parse_text(&c, "[limits]\nmax_page = 1000\n", "t.conf", err, sizeof err) == 0 && c.max_page == 1000);
    /* (round 5e) a payload's values and depth: 262144 and 32 by default, any from 1; the optimizer state of versions */
    CHECK(config_load(&c, "t_limits.conf", NULL, 0, err, sizeof err) == 0 && c.max_payload_values == 262144 &&
          c.max_payload_depth == 32 && !strcmp(c.version_optimizer_state, "newest"));
    CHECK(config_parse_text(&c, "[limits]\nmax_payload_values = 10000000\nmax_payload_depth = 100\n[storage]\n"
                                "version_optimizer_state = every\n", "t.conf", err, sizeof err) == 0 &&
          c.max_payload_values == 10000000 && c.max_payload_depth == 100 && !strcmp(c.version_optimizer_state, "every"));
    CHECK(config_parse_text(&c, "[limits]\nmax_payload_depth = 0\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_parse_text(&c, "[storage]\nversion_optimizer_state = some\n", "t.conf", err, sizeof err) != 0 &&
          strstr(err, "newest|every"));
    CHECK(config_parse_text(&c, "[limits]\ngenerate_attempts = 0\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_parse_text(&c, "[network]\nlisten_backlog = 4\nshutdown_wait_s = 0\n[auth]\nmax_lockout_s = 7\n"
                                "failure_records = 3\n[compute]\nidle_check_s = 2\n[storage]\nsweep_s = 5\n"
                                "partial_upload_hours = 1\n[jobs]\nstop_wait_s = 0\n",
                            "t.conf", err, sizeof err) == 0);
    CHECK(c.listen_backlog == 4 && c.shutdown_wait_s == 0 && c.max_lockout_s == 7 && c.failure_records == 3 &&
          c.idle_check_s == 2 && c.sweep_s == 5 && c.partial_upload_hours == 1 && c.stop_wait_s == 0);
    CHECK(config_parse_text(&c, "[storage]\nsweep_s = 0\n", "t.conf", err, sizeof err) != 0 &&
          strstr(err, "[storage] sweep_s: must be an integer of at least 1"));
    /* upper bounds that went: an int's range (past it: refused, not wrapped) */
    CHECK(config_parse_text(&c, "[network]\nmax_connections = 200000\n[compute]\ncuda_device = 64\ncpu_threads = 4096\n"
                                "[jobs]\nmax_concurrent = 300\ncheckpoint_minutes = 1000000\n[limits]\nmax_epochs = 2000000000\n",
                            "t.conf", err, sizeof err) == 0);
    CHECK(c.max_connections == 200000 && c.cuda_device == 64 && c.cpu_threads == 4096 && c.max_concurrent == 300 &&
          c.checkpoint_minutes == 1000000 && c.max_epochs == 2000000000);
    CHECK(config_parse_text(&c, "[limits]\nmax_epochs = 2147483648\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_parse_text(&c, "[limits]\nmax_epochs = 99999999999999999999\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_parse_text(&c, "[limits]\nupload_zstd_window_mb = 2049\n", "t.conf", err, sizeof err) != 0); /* zstd */
    CHECK(config_parse_text(&c, "[auth]\npassword_iterations = 10000001\n", "t.conf", err, sizeof err) != 0); /* spec */
    /* a line of 20 000 bytes (it was refused past 4095): dataset_roots whole; the error of a longer one whole */
    n = 20000;
    big = malloc(n + 64);
    if (big) {
        memcpy(big, "[storage]\ndataset_roots = ", 26);
        for (i = 26; i < n; i++) big[i] = (char)('a' + i % 26);
        big[n] = '\0';
        CHECK(config_parse_text(&c, big, "t.conf", err, sizeof err) == 0 && strlen(CFG_TEXT(c.dataset_roots)) == n - 26 &&
              !memcmp(c.dataset_roots, big + 26, n - 26));
        memcpy(big, "[storage]\nmodels_dir =    ", 26); /* a path longer than the system's: refused, never cut */
        CHECK(config_parse_text(&c, big, "t.conf", err, sizeof err) != 0 && strstr(config_error(), "too long"));
        memcpy(big, "[network]\nport = 1\nbind= x", 26); /* bind: any length */
        CHECK(config_parse_text(&c, big, "t.conf", err, sizeof err) == 0 && strlen(CFG_TEXT(c.bind)) == n - 25);
        memcpy(big, "[jobs]\nmax_concurrent = 1x", 26); /* the message names the value whole */
        CHECK(config_parse_text(&c, big, "t.conf", err, sizeof err) != 0 && strlen(config_error()) > n - 26 &&
              strstr(config_error(), big + 24));
        free(big);
    }
    /* the warnings past 4 KiB: every line kept (later ones were dropped) */
    {
        nmzp_buf b;
        int k;
        nmzp_buf_init(&b);
        nmzp_buf_add(&b, "[network]\n", 10);
        for (k = 0; k < 200; k++) nmzp_buf_add(&b, "cors_origins = *\n", 17);
        nmzp_buf_add(&b, "", 1);
        CHECK(config_parse_text(&c, (const char *)b.data, "many.conf", err, sizeof err) == 0 &&
              strstr(config_warnings(), "many.conf:201: [network] cors_origins is gone"));
        nmzp_buf_free(&b);
    }
    /* the example prints a key with no upper bound as "N or more" */
    f = plat_fopen("t_limits.example", "wb");
    if (f) {
        config_example(f);
        fclose(f);
    }
    t = plat_read_file("t_limits.example", SIZE_MAX, &n);
    CHECK(t && strstr(t, "# 1 or more\nlisten_backlog = 128") && strstr(t, "# 1..4095\nmax_frame_mb = 4") &&
          strstr(t, "# 1 or more\nfailure_records = 1024"));
    free(t);
    plat_remove("t_limits.example");
    plat_remove("t_limits.conf");
    config_free(&c);
    CHECK(config_mib(4095) == (size_t)4095 << 20 && config_mib(0) == 0);
    /* a line of 100 000 bytes, read whole (plat_read_line) */
    f = plat_fopen("t_limits.lines", "wb");
    if (f) {
        for (i = 0; i < 100000; i++) fputc('x', f);
        fputs("\r\nshort\n", f);
        fclose(f);
    }
    if ((f = plat_fopen("t_limits.lines", "rb")) != NULL) {
        char *line = NULL;
        size_t cap = 0;
        CHECK(plat_read_line(f, &line, &cap) == 100000 && strlen(line) == 100000);
        CHECK(plat_read_line(f, &line, &cap) == 5 && !strcmp(line, "short"));
        CHECK(plat_read_line(f, &line, &cap) == -1);
        free(line);
        fclose(f);
    }
    plat_remove("t_limits.lines");
    /* an error's message of 5000 bytes: whole (api_error.message was 700 bytes) */
    {
        api_error e = {0};
        char *name = malloc(5001);
        if (name) {
            memset(name, 'n', 5000);
            name[5000] = '\0';
            CHECK(api_fail(&e, NMZP_E_INVALID_NAME, "'%s' is not a valid name", name) == -1 &&
                  strlen(api_error_text(&e)) == 5000 + 22 && strstr(api_error_text(&e), name));
            api_fail(&e, NMZP_E_NOT_FOUND, "a second: %s", api_error_text(&e)); /* its own text as an argument */
            CHECK(e.code == NMZP_E_NOT_FOUND && strlen(api_error_text(&e)) == 5000 + 22 + 10);
            /* the log's quoting, whole (its ring was 8 x 512 bytes) */
            CHECK(strlen(log_quote(name)) >= 5000);
            free(name);
        }
        api_error_clear(&e);
        CHECK(!e.message && !api_error_text(&e)[0]);
    }
    /* datasets.derive: 5000 columns (at most 4096 before) with names alike in their first 300 bytes */
    {
        nmzp_buf base, cols, out, wb;
        nmzp_mw w;
        api_error e = {0};
        long long rows = 0;
        int k;
        nmzp_buf_init(&base);
        nmzp_buf_init(&cols);
        nmzp_buf_init(&out);
        nmzp_buf_init(&wb);
        for (k = 0; k < 5000; k++) {
            char h[16];
            snprintf(h, sizeof h, "%sc%d", k ? "," : "", k);
            nmzp_buf_add(&base, h, strlen(h));
        }
        nmzp_buf_add(&base, "\n", 1);
        for (k = 0; k < 5000; k++) nmzp_buf_add(&base, k ? ",1" : "1", k ? 2 : 1);
        nmzp_buf_add(&base, "\n", 1);
        for (k = 0; k < 2; k++) { /* two names of 301 bytes, the same but for their last */
            for (i = 0; i < 300; i++) nmzp_buf_add(&cols, "L", 1);
            nmzp_buf_add(&cols, k ? "b\n" : "a,", 2);
        }
        nmzp_buf_add(&cols, "7,8\n", 4);
        nmzp_mw_init(&w, &wb);
        nmzp_mw_map(&w);
        CHECK(derive_csv((const char *)base.data, base.len, (const char *)cols.data, cols.len, &out, &w, &rows, &e) == 0 &&
              rows == 1);
        nmzp_mw_end_map(&w);
        CHECK(out.len == base.len + 2 * 302 + 4 && !memcmp(out.data + out.len - 6, "1,7,8\n", 6));
        CHECK(wb.len > 600); /* "added": both names, whole */
        api_error_clear(&e);
        nmzp_buf_free(&base);
        nmzp_buf_free(&cols);
        nmzp_buf_free(&out);
        nmzp_buf_free(&wb);
    }
    /* training options: a value of 271 bytes (a value was at most 62 bytes) and more than 100 of them */
    {
        char steps[1000] = "", *line; /* (round 5d: 40 steps, past the library's old 16) */
        nmzp_buf b;
        nmzp_mw w;
        nmzp_val *req;
        nmz_train_opts o = nmz_train_defaults();
        api_error e = {0};
        int k;
        g_srv.cfg.max_epochs = 10000; /* (the server's bound on epochs, checked last) */
        for (k = 0; k < 40; k++) snprintf(steps + strlen(steps), sizeof steps - strlen(steps), "%s0.0%07dx%d", k ? "," : "", 1234567 + k, 10 + k);
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        nmzp_mw_key(&w, "options");
        nmzp_mw_map(&w);
        nmzp_mw_kstr(&w, "schedule", "steps");
        nmzp_mw_kstr(&w, "lr_steps", steps);
        nmzp_mw_end_map(&w);
        nmzp_mw_end_map(&w);
        req = nmzp_decode(b.data, b.len, err, sizeof err);
        CHECK(strlen(steps) > 200 && req && work_options(req, &o, &e) == 0 && o.n_lr_steps == 40);
        line = work_train_describe(&o);
        CHECK(line && strstr(line, " x10") && strstr(line, " x49")); /* the first step and the last, in the whole line */
        free(line);
        nmz_train_opts_free(&o); /* (the library's lists of the steps: since round 5d the options own them) */
        nmzp_val_free(req);
        nmzp_buf_free(&b);
        /* "args" of 300 entries (they were at most 256) */
        nmzp_buf_init(&b);
        nmzp_mw_init(&w, &b);
        nmzp_mw_map(&w);
        nmzp_mw_key(&w, "args");
        nmzp_mw_arr(&w);
        for (k = 0; k < 150; k++) {
            nmzp_mw_str(&w, "--batch");
            nmzp_mw_str(&w, k == 149 ? "7" : "3");
        }
        nmzp_mw_end_arr(&w);
        nmzp_mw_end_map(&w);
        req = nmzp_decode(b.data, b.len, err, sizeof err);
        o = nmz_train_defaults();
        CHECK(req && work_options(req, &o, &e) == 0 && o.batch_size == 7);
        nmzp_val_free(req);
        nmzp_buf_free(&b);
        api_error_clear(&e);
    }
}

/* (2.3.0) sizes past 2^31-1: the configuration's sizes are 64-bit, an answer's sizes are noted (PROTOCOL §4.5) */
static void test_sizes(void) {
    server_config c = {0};
    char err[300];
    size_note n;
    nmzp_buf b;
    nmzp_mw w;
    api_error e = {0};
    static const char *const skip[] = {"created", "seeds", NULL};
    /* max_message_mb: any size (a stream's length is 64-bit; it was at most 4096), the sizes of rows and MiB past
     * 2^31 and 2^32 kept whole */
    CHECK(config_parse_text(&c, "[limits]\nmax_message_mb = 8192\n", "t.conf", err, sizeof err) == 0 &&
          c.max_message_mb == 8192);
    CHECK(config_parse_text(&c, "[limits]\nmax_message_mb = 1099511627776\n", "t.conf", err, sizeof err) == 0 &&
          c.max_message_mb == 1099511627776LL && config_mib(c.max_message_mb) > ((size_t)1 << 40));
    CHECK(config_parse_text(&c, "[limits]\nmax_message_mb = -1\n", "t.conf", err, sizeof err) != 0 &&
          strstr(err, "max_message_mb: must be an integer of at least 0"));
    CHECK(config_parse_text(&c, "[jobs]\nsplit_rows = 5000000000\nsplit_mb = 3000000000\ncheckpoint_batches = 4294967297\n"
                                "[storage]\nquota_per_user_mb = 2147483648\n[compute]\nmax_ram_mb = 4294967296\n"
                                "[trace]\nmax_events = 2147483648\n",
                            "t.conf", err, sizeof err) == 0 &&
          c.split_rows == 5000000000LL && c.split_mb == 3000000000LL && c.checkpoint_batches == 4294967297LL &&
          c.quota_per_user_mb == 2147483648LL && c.max_ram_mb == 4294967296LL && c.trace_max_events == 2147483648LL);
    /* past an int64: refused, not wrapped */
    CHECK(config_parse_text(&c, "[jobs]\nsplit_rows = 9223372036854775808\n", "t.conf", err, sizeof err) != 0);
    CHECK(config_mib(9223372036854775807LL) == SIZE_MAX && config_mib(0) == 0 && config_mib(-5) == 0 &&
          config_mib(3) == ((size_t)3 << 20));
    /* the first size past 2^31-1 (or below -2^31) written on the thread since the last take */
    api_size_take(NULL);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    api_size(&w, "rows", 2147483647LL);
    api_size(&w, "cols", -2147483648LL);
    api_size_take(&n);
    CHECK(!n.key); /* 2^31-1 and -2^31 fit */
    api_size(&w, "rows", 2147483648LL);
    api_size(&w, "cols", 4294967298LL);
    api_size_take(&n);
    CHECK(n.key && !strcmp(n.key, "rows") && n.v == 2147483648LL);
    api_size_note_free(&n);
    api_size_take(&n);
    CHECK(!n.key); /* (taken) */
    nmzp_mw_key(&w, "shape");
    nmzp_mw_arr(&w);
    api_size_item(&w, "shape", 1);
    api_size_item(&w, "shape", -2147483649LL);
    nmzp_mw_end_arr(&w);
    api_size_take(&n);
    CHECK(n.key && !strcmp(n.key, "shape") && n.v == -2147483649LL);
    api_size_again(&n);
    api_size_note_free(&n);
    api_size_take(&n);
    CHECK(n.key && !strcmp(n.key, "shape") && n.v == -2147483649LL);
    api_size_note_free(&n);
    nmzp_mw_end_map(&w);
    nmzp_buf_free(&b);
    /* a stored map: its ints are sizes, but for the members skipped (times, seeds) and what they hold */
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    nmzp_mw_kint(&w, "created", 5000000000LL);
    nmzp_mw_key(&w, "seeds");
    nmzp_mw_arr(&w);
    nmzp_mw_int(&w, 9000000000000LL);
    nmzp_mw_end_arr(&w);
    nmzp_mw_kint(&w, "rows", 7);
    nmzp_mw_end_map(&w);
    api_size_scan(b.data, b.len, skip);
    api_size_take(&n);
    CHECK(!n.key); /* times and seeds are no sizes */
    api_size_scan(b.data, b.len, NULL);
    api_size_take(&n);
    CHECK(n.key && !strcmp(n.key, "created") && n.v == 5000000000LL);
    api_size_note_free(&n);
    nmzp_buf_free(&b);
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    nmzp_mw_key(&w, "groups");
    nmzp_mw_arr(&w);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "name", "a");
    nmzp_mw_kint(&w, "inputs", 4294967296LL);
    nmzp_mw_end_map(&w);
    nmzp_mw_end_arr(&w);
    nmzp_mw_end_map(&w);
    api_size_scan(b.data, b.len, skip);
    api_size_take(&n);
    CHECK(n.key && !strcmp(n.key, "inputs") && n.v == 4294967296LL); /* a size inside a list of maps */
    nmzp_buf_free(&b);
    /* the refusal: payload_too_large, which size, and what the client needs */
    CHECK(api_size_refuse(&n, &e) != 0 && e.code == NMZP_E_PAYLOAD_TOO_LARGE && e.message &&
          strstr(e.message, "\"inputs\" is 4294967296") &&
          strstr(e.message, "the largest number this program reads") && !strstr(e.message, "2.3"));
    api_error_clear(&e);
    api_size_note_free(&n);
    { /* (2.3.0) the size's key whole in the message, however long (it was cut at 39 bytes) */
        char key[301];
        memset(key, 'k', 300);
        key[300] = '\0';
        api_size_seen(key, 3000000000LL);
        api_size_take(&n);
        CHECK(n.key && strlen(n.key) == 300 && api_size_refuse(&n, &e) != 0 && e.message && strstr(e.message, key));
        api_error_clear(&e);
        api_size_note_free(&n);
    }
    {
        /* models.parameters: a tensor's head, today's u32 layout when it fits and u64 rank, shape and columns kept
         * when wide (PROTOCOL §12.2) */
        static const unsigned char narrow[] = {2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0xff, 0xff, 0xff, 0xff,
                                               5, 0, 0, 0};
        static const unsigned char wide[] = {2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
                                             0, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0};
        int64_t s1[2] = {3, 4294967295LL}, s2[2] = {3, 4294967296LL}, k1[3] = {1, 2147483647, 3},
                k2[2] = {-1, 2147483648LL};
        unsigned char *kb;
        int wd = -1;
        nmzp_buf_init(&b);
        api_param_head(&b, 0, 2, 1, 2, s1, 5);
        CHECK(b.len == sizeof narrow && !memcmp(b.data, narrow, sizeof narrow));
        nmzp_buf_clear(&b);
        api_param_head(&b, 1, 2, 1, 2, s2, 5);
        CHECK(b.len == sizeof wide && !memcmp(b.data, wide, sizeof wide));
        nmzp_buf_free(&b);
        /* models.survival's n_keep: int32 while every number fits, int64 ("wide") once one does not */
        api_size_take(NULL);
        kb = api_keep_bin(k1, 3, &wd);
        api_size_take(&n);
        CHECK(kb && wd == 0 && kb[4] == 0xff && kb[7] == 0x7f && kb[8] == 3 && !n.key);
        free(kb);
        kb = api_keep_bin(k2, 2, &wd);
        CHECK(kb && wd == 1 && kb[0] == 0xff && kb[7] == 0xff && kb[8] == 0 && kb[11] == 0x80 && kb[12] == 0);
        api_size_take(&n);
        CHECK(n.key && !strcmp(n.key, "n_keep") && n.v == 2147483648LL);
        api_size_note_free(&n);
        free(kb);
    }
}

/* (round 6d) collections: their names and their [collections] settings */
static void test_collections(void) {
    server_config c = {0};
    char err[600];
    api_error e = {0};
    {
        FILE *ef = fopen("t_colls.conf", "w");
        if (ef) fclose(ef);
        CHECK(config_load(&c, "t_colls.conf", NULL, 0, err, sizeof err) == 0); /* the defaults */
        remove("t_colls.conf");
    }
    CHECK(c.coll_hnsw_min_items == 20000 && c.coll_hnsw_m == 16 && c.coll_hnsw_efc == 200 && c.coll_hnsw_efs == 100 &&
          c.coll_rebuild_removed == 20 && c.coll_compact_removed == 30 && c.coll_chunk_tokens == 256 &&
          c.coll_chunk_overlap == 32 && c.coll_search_k == 10 && c.coll_batch_tokens == 1024 && c.coll_idle_minutes == 10 && !c.collections_dir[0]);
    CHECK(config_parse_text(&c, "[collections]\nhnsw_min_items = 0\nchunk_tokens = 1000000\nidle_minutes = 0\n", "t.conf",
                            err, sizeof err) == 0 &&
          c.coll_hnsw_min_items == 0 && c.coll_chunk_tokens == 1000000 && c.coll_idle_minutes == 0);
    CHECK(config_parse_text(&c, "[collections]\nhnsw_rebuild_removed = 0\n", "t.conf", err, sizeof err) != 0 &&
          strstr(err, "hnsw_rebuild_removed"));
    CHECK(config_parse_text(&c, "[collections]\nhnsw_m = 1\n", "t.conf", err, sizeof err) != 0);
    config_free(&c);
    CHECK(colls_name_check("docs", &e) == 0);
    CHECK(colls_name_check("manuals-2027.v1", &e) == 0);
    CHECK(colls_name_check("12", &e) != 0 && e.code == NMZP_E_INVALID_NAME && strstr(api_error_text(&e), "plain number"));
    api_error_clear(&e);
    CHECK(colls_name_check("a/b", &e) != 0 && e.code == NMZP_E_INVALID_NAME);
    api_error_clear(&e);
    CHECK(colls_name_check("", &e) != 0);
    api_error_clear(&e);
}

int main(void) {
    test_chat_sessions();
    test_limits();
    test_sizes();
    test_config();
    test_auth();
    test_paths();
    test_long_paths();
    test_private_files();
    test_settings_queue();
    test_collections();
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
