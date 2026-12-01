/* private.c — the server's files are its own (DESIGN S60). Tokens, accounts
 * (password hashes), the audit log, the log, job files, models and datasets
 * are secrets or users' data: the server creates them private (plat.c: the
 * umask 077, files 0600 and directories 0700 on POSIX; on Windows a
 * protected DACL for the server's account, SYSTEM and Administrators), and at
 * start-up it makes private what an older server, a copy or an editor left
 * readable by others, with a warning in the log for each. */
#include "server.h"

static int fix_file(const char *what, const char *path) {
    int was = 0;
    if (!path[0]) return 0;
    if (plat_private(path, 0, &was)) {
        log_line(LOG_WARN, "start", "message=%s file=%s path=%s", log_quote("cannot make a private file private"), what,
                 log_quote(path));
        return 0;
    }
    if (was)
        log_line(LOG_WARN, "start", "message=%s file=%s path=%s",
                 log_quote("a private file was readable by others: it is the server's only now"), what, log_quote(path));
    return was;
}

static int fix_tree(const char *what, const char *dir) {
    int n = 0;
    if (!dir[0] || !plat_is_dir(dir)) return 0;
    if (plat_private_tree(dir, &n))
        log_line(LOG_WARN, "start", "message=%s dir=%s path=%s", log_quote("cannot make every file in a private directory private"),
                 what, log_quote(dir));
    if (n)
        log_line(LOG_WARN, "start", "message=%s dir=%s path=%s count=%d",
                 log_quote("files or directories were readable by others: they are the server's only now"), what,
                 log_quote(dir), n);
    return n;
}

int private_files_fix(void) {
    const server_config *c = &g_srv.cfg;
    int n = 0;
    /* what the configuration names (the state directory itself is not walked: a test or a second server with
     * every path elsewhere must not touch it) */
    n += fix_tree("models", c->models_dir);
    n += fix_tree("datasets", c->datasets_dir);
    n += fix_tree("cache", c->cache_dir);
    n += fix_tree("jobs", c->jobs_dir);
    n += fix_file("tokens", c->tokens_file);
    n += fix_file("accounts", c->accounts_file);
    n += fix_file("audit", c->audit_file);
    n += fix_file("log", c->log_file);
    return n;
}
