/* test_unit.c — the server's parts on their own: the configuration parser
 * and its precedence, the tokens file and permissions, names and paths. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"

server g_srv;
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
    server_config c;
    char err[600];
    config_flag flags[2];
    FILE *f;
    char path[CFG_PATH], *text;
    size_t n;
    /* defaults */
    CHECK(config_load(&c, NULL, NULL, 0, err, sizeof err) == 0 || err[0]); /* the system file may exist */
    memset(&c, 0, sizeof c);
    CHECK(config_parse_text(&c, "[network]\nport = 9001 # a comment\nbind=\"0.0.0.0\"\n\n; another\n[jobs]\nmax_concurrent=4\n",
                            "t.conf", err, sizeof err) == 0);
    CHECK(c.port == 9001 && !strcmp(c.bind, "0.0.0.0") && c.max_concurrent == 4);
    CHECK(config_parse_text(&c, "[storage]\nallowed_save = client\ndefault_save = client\n", "t.conf", err, sizeof err) == 0);
    CHECK(!c.allow_server && c.allow_client);
    /* errors name the line */
    CHECK(config_parse_text(&c, "[network]\nport = 70000\n", "t.conf", err, sizeof err) != 0 && strstr(err, "t.conf:2"));
    CHECK(config_parse_text(&c, "[nope]\n", "t.conf", err, sizeof err) != 0 && strstr(err, "unknown section"));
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
    CHECK(config_parse_text(&c, "[limits]\nmax_frame_mb = 65\n", "t.conf", err, sizeof err) != 0); /* 1..64 */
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
    plat_realpath(root, g_srv.cfg.dataset_roots, sizeof g_srv.cfg.dataset_roots);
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
    CHECK(store_put_dataset(DEFAULT_PROJECT, "..", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_INVALID_NAME);
    CHECK(store_put_dataset(DEFAULT_PROJECT, "nul", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_INVALID_NAME);
    CHECK(store_put_dataset(DEFAULT_PROJECT, "data1", &u, "xml", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_BAD_REQUEST);
    CHECK(store_put_dataset(DEFAULT_PROJECT, "data1", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) == 0);
    CHECK(store_put_dataset(DEFAULT_PROJECT, "data1", &u, "csv", NULL, "1,2\n", 4, 0, NULL, &w, &e) != 0 && e.code == NMZP_E_CONFLICT);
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
    nmzp_buf_free(&b);
    store_shutdown();
    accounts_shutdown();
    plat_remove(file);
    plat_remove("test_unit_outside.csv");
}

int main(void) {
    test_config();
    test_auth();
    test_paths();
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
