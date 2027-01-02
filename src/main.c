/* main.c — neuromz-server: flags, configuration, start-up and shutdown.
 *
 *   neuromz-server [--config PATH] [--port N] [--bind ADDR] ...   run in the foreground
 *   neuromz-server --print-config | --example-config | --new-token NAME PERMS
 *   neuromz-server --install-service | --uninstall-service          (Windows)
 */
#include <stdlib.h>
#include <string.h>

#include "server.h"
#include "service.h"

server g_srv;

static void usage(FILE *f) {
    fprintf(f,
            "neuromz-server %s — hosts NeuroMZ models and runs training and inference jobs (NeuroMZ protocol %d)\n\n"
            "usage: neuromz-server [options]\n"
            "  --config PATH            the configuration file (default: see --print-config)\n"
            "  --port N  --bind ADDR    where to listen (default 127.0.0.1:%d)\n"
            "  --backend auto|cpu|cuda  the default device\n"
            "  --models-dir D  --datasets-dir D  --tokens-file F  --log-file F  --log-level L\n"
            "  --no-auth                no tokens (only for a server nobody else can reach)\n"
            "  --set SECTION.KEY=VALUE  any configuration key (see --example-config)\n"
            "  --port-file PATH         write the port actually bound (with --port 0) to PATH\n"
            "  --print-config           the effective configuration and where each value came from\n"
            "  --example-config         a complete, commented server.conf\n"
            "  --new-token NAME PERMS   a new token (PERMS: read, train, admin) and its line for the tokens file\n"
            "  --create-admin NAME      an admin account (or a new password for one), for [auth] mode users or\n"
            "                           both; the password is read from the terminal (twice) or one line of\n"
            "                           standard input, never from the command line\n"
            "  --foreground             run in this console until Ctrl+C or SIGTERM (the default)\n"
            "%s"
            "  --version  --help\n",
            SERVER_VERSION, NMZP_PROTOCOL_MAJOR, NMZP_DEFAULT_PORT, plat_service_usage());
}

typedef struct options {
    const char *config, *port_file;
    config_flag *flags; /* (2.3.0) as many as given: there were at most 64, and more exited 2 without a word */
    int n_flags, cap_flags;
    int print_config, example, service, install, uninstall;
    const char *new_token_name, *new_token_perms, *create_admin;
} options;

static options g_opt;

static int add_flag(options *o, const char *key, const char *value, const char *flag) {
    if (o->n_flags == o->cap_flags) {
        int nc = o->cap_flags ? o->cap_flags * 2 : 16;
        config_flag *nf = nc > o->cap_flags ? realloc(o->flags, (size_t)nc * sizeof *nf) : NULL;
        if (!nf) return fprintf(stderr, "error: out of memory\n"), -1;
        o->flags = nf;
        o->cap_flags = nc;
    }
    o->flags[o->n_flags].key = key;
    o->flags[o->n_flags].value = value;
    o->flags[o->n_flags].flag = flag;
    o->n_flags++;
    return 0;
}

static int parse_args(int argc, char **argv, options *o) {
    static const struct {
        const char *flag, *key;
    } shortcuts[] = {{"--port", "network.port"},          {"--bind", "network.bind"},
                     {"--backend", "compute.backend"},    {"--models-dir", "storage.models_dir"},
                     {"--datasets-dir", "storage.datasets_dir"}, {"--tokens-file", "auth.tokens_file"},
                     {"--log-file", "logging.file"},      {"--log-level", "logging.level"},
                     {NULL, NULL}};
    int i, k;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        int matched = 0;
        for (k = 0; shortcuts[k].flag; k++)
            if (!strcmp(a, shortcuts[k].flag)) {
                if (i + 1 >= argc) return fprintf(stderr, "error: %s needs a value\n", a), -1;
                if (add_flag(o, shortcuts[k].key, argv[++i], shortcuts[k].flag)) return -1;
                matched = 1;
            }
        if (matched) continue;
        if (!strcmp(a, "--config") && i + 1 < argc) o->config = argv[++i];
        else if (!strcmp(a, "--port-file") && i + 1 < argc) o->port_file = argv[++i];
        else if (!strcmp(a, "--set") && i + 1 < argc) {
            const char *kv = argv[++i], *eq = strchr(kv, '=');
            size_t kl = eq ? (size_t)(eq - kv) : 0;
            char *key;
            if (!eq || !kl) return fprintf(stderr, "error: --set SECTION.KEY=VALUE\n"), -1;
            if (!(key = malloc(kl + 1))) return fprintf(stderr, "error: out of memory\n"), -1; /* (kept: the flag's) */
            memcpy(key, kv, kl);
            key[kl] = '\0';
            if (add_flag(o, key, eq + 1, "--set")) return free(key), -1;
        } else if (!strcmp(a, "--no-auth")) {
            if (add_flag(o, "auth.enabled", "false", "--no-auth")) return -1;
        } else if (!strcmp(a, "--print-config")) o->print_config = 1;
        else if (!strcmp(a, "--example-config")) o->example = 1;
        else if (!strcmp(a, "--foreground")) {
        } else if (!strcmp(a, "--service")) o->service = 1;
        else if (!strcmp(a, "--install-service")) o->install = 1;
        else if (!strcmp(a, "--uninstall-service")) o->uninstall = 1;
        else if (!strcmp(a, "--create-admin") && i + 1 < argc) o->create_admin = argv[++i];
        else if (!strcmp(a, "--new-token") && i + 2 < argc) {
            o->new_token_name = argv[++i];
            o->new_token_perms = argv[++i];
        } else if (!strcmp(a, "--version")) {
            printf("neuromz-server %s (build %s; library %s, build %s; protocol %s, build %s)\n", SERVER_VERSION,
                   server_build_id(), NMZ_VERSION_STRING, nmz_build_id(), NMZP_VERSION, nmzp_build_id());
            exit(0);
        } else if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            usage(stdout);
            exit(0);
        } else {
            fprintf(stderr, "error: unknown or incomplete option '%s'\n", a);
            usage(stderr);
            return -1;
        }
    }
    return 0;
}

/* GPU and threads, before the library starts CUDA or OpenMP */
static void compute_setup(void) {
    char v[16];
    if (g_srv.cfg.cuda_device > 0 && !plat_getenv("CUDA_VISIBLE_DEVICES")) {
        snprintf(v, sizeof v, "%d", g_srv.cfg.cuda_device);
        plat_setenv("CUDA_VISIBLE_DEVICES", v);
    }
    /* the threads of a CPU job's products: the library's own count, since OMP_NUM_THREADS set here would
     * come after the OpenMP runtime read it (at load, before main); 0 leaves OpenMP's default */
    if (g_srv.cfg.cpu_threads > 0) nmz_threads_set(g_srv.cfg.cpu_threads);
    { /* the CPU kernels of every job and request: fast by default, reference by choice */
        nmz_cpu_kernels k = NMZ_CPU_FAST;
        if (nmz_cpu_kernels_parse(g_srv.cfg.cpu_kernels, &k) == NMZ_OK) nmz_cpu_kernels_set(k);
    }
    { /* the GPU driver of jobs and requests that do not ask for one, and where cuDNN is */
        nmz_gpu_driver d = NMZ_GPU_NATIVE;
        if (nmz_gpu_driver_parse(g_srv.cfg.gpu_driver, &d) == NMZ_OK) nmz_gpu_driver_set(d);
        if (g_srv.cfg.cudnn_path[0]) nmz_cudnn_path_set(g_srv.cfg.cudnn_path);
    }
    if (g_srv.cfg.cuda_module[0]) nmz_cuda_module_set(g_srv.cfg.cuda_module); /* before "cuda" is first used */
}

int server_run(int service_mode) {
    char err[2 * CFG_PATH + 1200]; /* a start-up message names at most two paths: whole */
    nmz_device_info di;
    int rc = 0;
    if (config_load(&g_srv.cfg, g_opt.config, g_opt.flags, g_opt.n_flags, err, sizeof err)) {
        fprintf(stderr, "error: %s\n", config_error());
        return 2;
    }
    plat_set_sync(g_srv.cfg.sync_writes); /* (2.3.0) before anything is written */
    if (service_mode && !g_srv.cfg.log_file[0]) { /* a service has no console: log next to the state */
        char st[CFG_PATH];
        config_state_dir(st, sizeof st);
        plat_mkdirs(st);
        plat_join(g_srv.cfg.log_file, sizeof g_srv.cfg.log_file, st, "server.log");
    }
    if (log_open(g_srv.cfg.log_file, log_level_parse(g_srv.cfg.log_level))) {
        fprintf(stderr, "error: cannot open the log file %s\n", g_srv.cfg.log_file);
        return 2;
    }
    if (config_warnings()[0]) { /* keys of the HTTP stage's configuration */
        fprintf(stderr, "neuromz-server: %s", config_warnings());
        log_line(LOG_WARN, "start", "message=%s", log_quote(config_warnings()));
    }
    private_files_fix(); /* files left readable by others: private again, with a warning */
    compute_setup();
    if (nmzp_net_init()) {
        log_line(LOG_ERROR, "start", "message=%s", log_quote("the socket library did not start"));
        return 1;
    }
    g_srv.started = nmzp_now();
    /* the devices: CUDA is probed once; "auto" means it if usable */
    memset(&di, 0, sizeof di);
    g_srv.cuda_usable = nmz_backend_query("cuda", &di) == NMZ_OK;
    /* (the library keeps its texts to the end; a query that failed early may leave none) */
    g_srv.cuda_reason = g_srv.cuda_usable ? "" : di.note ? di.note : "not available";
    if (!strcmp(g_srv.cfg.backend, "cuda") && !g_srv.cuda_usable) {
        log_line(LOG_ERROR, "start", "message=%s reason=%s", log_quote("[compute] backend = cuda, but CUDA is not usable"),
                 log_quote(g_srv.cuda_reason));
        fprintf(stderr, "error: [compute] backend = cuda, but CUDA is not usable: %s\n", g_srv.cuda_reason);
        return 1;
    }
    snprintf(g_srv.default_device, sizeof g_srv.default_device, "%s",
             !strcmp(g_srv.cfg.backend, "auto") ? (g_srv.cuda_usable ? "cuda" : "cpu") : g_srv.cfg.backend);
    if (g_srv.cfg.max_ram_mb > 0) nmz_memory_limit(config_mib(g_srv.cfg.max_ram_mb));
    nmz_backend_memory_uncounted(config_mib(g_srv.cfg.gpu_uncounted_mb)); /* (2.3.0) */
    if (g_srv.cuda_usable && nmz_backend_select_thread("cuda") == NMZ_OK) {
        if (g_srv.cfg.max_vram_mb > 0) nmz_backend_memory_limit(config_mib(g_srv.cfg.max_vram_mb));
        nmz_backend_memory_reserve(config_mib(g_srv.cfg.gpu_reserve_mb)); /* (0: the library's default) */
        nmz_backend_select_thread(NULL);
    }
    work_memory_reclaim_init(); /* before a refusal for memory, what the server keeps idle there goes */
    /* a new admin token is shown once, on a terminal: a service, systemd's journal or a
     * redirected stderr would keep it in a log, so there the tokens file must exist. In
     * users mode the tokens file is only read (and imported) when it exists. */
    if (g_srv.cfg.auth_enabled && (accounts_tokens_mode() || plat_exists(g_srv.cfg.tokens_file)) &&
        auth_load(g_srv.cfg.tokens_file, accounts_tokens_mode() && !service_mode && plat_stderr_is_terminal(), err, sizeof err)) {
        log_line(LOG_ERROR, "start", "message=%s", log_quote(err));
        fprintf(stderr, "error: %s\n", err);
        return 2;
    }
    if (settings_init(err, sizeof err) || accounts_init(err, sizeof err)) { /* the configuration's: exit 2 */
        log_line(LOG_ERROR, "start", "message=%s", log_quote(err));
        fprintf(stderr, "error: %s\n", err);
        return 2;
    }
    if (store_init(err, sizeof err) || colls_init(err, sizeof err) || jobs_start(err, sizeof err)) {
        log_line(LOG_ERROR, "start", "message=%s", log_quote(err));
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    if (!service_mode) plat_on_stop(&g_srv.stop);
    log_line(LOG_INFO, "start",
             "version=%s build=%s protocol=%s library=%s library_build=%s device=%s cuda=%s auth=%s tokens=%d "
             "max_concurrent=%d config=%s",
             SERVER_VERSION, log_quote(server_build_id()), NMZP_PROTOCOL, NMZ_VERSION_STRING, log_quote(nmz_build_id()),
             g_srv.default_device,
             g_srv.cuda_usable ? log_quote(di.device ? di.device : "") : log_quote(g_srv.cuda_reason),
             g_srv.cfg.auth_enabled ? g_srv.cfg.mode : "off",
             auth_count(), g_srv.cfg.max_concurrent,
             log_quote(g_srv.cfg.n_files ? g_srv.cfg.files[g_srv.cfg.n_files - 1] : "(defaults)"));
    if (!g_srv.cfg.auth_enabled && strcmp(CFG_TEXT(g_srv.cfg.bind), "127.0.0.1") && strcmp(CFG_TEXT(g_srv.cfg.bind), "::1"))
        log_line(LOG_WARN, "start", "message=%s", log_quote("authentication is off on an address other machines can reach"));
    if (g_opt.port_file) service_write_port_later(g_opt.port_file);
    if (conn_run(err, sizeof err)) {
        log_line(LOG_ERROR, "start", "message=%s", log_quote(err));
        fprintf(stderr, "error: %s\n", err);
        rc = 1;
    }
    log_line(LOG_INFO, "stop", "message=%s", log_quote("stopping: running jobs are interrupted and resume after the restart"));
    jobs_stop();
    colls_shutdown(); /* (round 6d) the open collections closed, their counts written */
    store_shutdown();
    dcache_shutdown();
    mcache_shutdown();
    accounts_shutdown();
    auth_free();
    log_line(LOG_INFO, "stop", "message=%s", log_quote("stopped"));
    log_close();
    return rc;
}

int main(int argc, char **argv) {
    plat_private_init(); /* what the server creates is its own: tokens, accounts, models */
    argv = plat_utf8_args(argc, argv); /* paths on the command line in UTF-8, as in the config file */
    if (parse_args(argc, argv, &g_opt)) return 2;
    if (g_opt.example) {
        config_example(stdout);
        return 0;
    }
    if (g_opt.new_token_name) {
        char token[80], line[NAME_N + 128];
        if (auth_new_token(g_opt.new_token_name, g_opt.new_token_perms, token, sizeof token, line, sizeof line)) {
            fprintf(stderr, "error: --new-token NAME PERMISSIONS (read, train, admin; NAME without spaces)\n");
            return 2;
        }
        printf("token (give it to the user; it is not stored): %s\nline for the tokens file:\n%s\n", token, line);
        return 0;
    }
    if (g_opt.create_admin) {
        size_t en = strlen(g_opt.create_admin) + 2 * CFG_PATH + 1200; /* its messages, whole */
        char *err = malloc(en), *pw, *again = NULL;
        if (!err) {
            fprintf(stderr, "error: out of memory\n");
            return 2;
        }
        if (config_load(&g_srv.cfg, g_opt.config, g_opt.flags, g_opt.n_flags, err, en)) {
            fprintf(stderr, "error: %s\n", config_error());
            free(err);
            return 2;
        }
        if (!(pw = plat_read_password("password: "))) { /* (2.3.0) the whole line: it was cut at 511 bytes */
            fprintf(stderr, "error: no password on standard input\n");
            free(err);
            return 2;
        }
        if (plat_stdin_is_terminal() && (!(again = plat_read_password("again: ")) || strcmp(pw, again))) {
            memset(pw, 0, strlen(pw));
            free(pw);
            if (again) memset(again, 0, strlen(again));
            free(again);
            fprintf(stderr, "error: the two passwords differ\n");
            free(err);
            return 2;
        }
        if (again) memset(again, 0, strlen(again));
        free(again);
        {
            char dir[CFG_PATH];
            snprintf(dir, sizeof dir, "%s", g_srv.cfg.accounts_file);
            plat_dirname(dir);
            plat_mkdirs(dir);
        }
        if (accounts_create_admin(g_opt.create_admin, pw, err, en)) {
            memset(pw, 0, strlen(pw));
            free(pw);
            fprintf(stderr, "error: %s\n", err);
            free(err);
            return 2;
        }
        memset(pw, 0, strlen(pw));
        free(pw);
        free(err);
        printf("admin %s is ready in %s (PBKDF2, %d iterations); the server takes passwords with [auth] mode = users or both\n",
               g_opt.create_admin, g_srv.cfg.accounts_file, g_srv.cfg.password_iterations);
        return 0;
    }
    if (g_opt.print_config) {
        char err[2 * CFG_PATH + 1200];
        if (config_load(&g_srv.cfg, g_opt.config, g_opt.flags, g_opt.n_flags, err, sizeof err)) {
            fprintf(stderr, "error: %s\n", config_error());
            return 2;
        }
        config_print(&g_srv.cfg, stdout);
        if (config_warnings()[0]) fprintf(stderr, "%s", config_warnings());
        return 0;
    }
    if (g_opt.install) return service_install(g_opt.config);
    if (g_opt.uninstall) return service_uninstall();
    if (g_opt.service) return service_dispatch();
    return server_run(0);
}
