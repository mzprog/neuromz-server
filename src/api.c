/* api.c — the endpoints of PROTOCOL.md 1.0.0. Every request is
 * authenticated, routed, checked (permissions, content type, sizes, names)
 * and answered with JSON; errors have the protocol's one shape. Input is
 * validated here before anything reaches the library (decision S10). */
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"

int api_fail(api_error *e, int status, const char *code, const char *fmt, ...) {
    va_list ap;
    e->status = status;
    snprintf(e->code, sizeof e->code, "%s", code);
    va_start(ap, fmt);
    vsnprintf(e->message, sizeof e->message, fmt, ap);
    va_end(ap);
    return -1;
}

static void error_body(response *rs, const api_error *e) {
    nmzp_jw w;
    nmzp_buf_clear(&rs->body);
    nmzp_jw_init(&w, &rs->body);
    nmzp_jw_obj(&w);
    nmzp_jw_key(&w, "error");
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "code", e->code);
    nmzp_jw_kstr(&w, "message", e->message);
    nmzp_jw_end_obj(&w);
    nmzp_jw_end_obj(&w);
    rs->status = e->status;
    snprintf(rs->content_type, sizeof rs->content_type, "application/json");
}

static int ieq(const char *a, const char *b) {
    while (*a && *b) {
        char x = *a >= 'A' && *a <= 'Z' ? (char)(*a + 32) : *a, y = *b >= 'A' && *b <= 'Z' ? (char)(*b + 32) : *b;
        if (x != y) return 0;
        a++, b++;
    }
    return !*a && !*b;
}

static int starts_ieq(const char *s, const char *prefix) {
    for (; *prefix; s++, prefix++) {
        char x = *s >= 'A' && *s <= 'Z' ? (char)(*s + 32) : *s;
        if (!*s || x != *prefix) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------- CORS */

void api_cors(const nmzp_http_head *h, nmzp_buf *headers) {
    const char *origin = nmzp_http_header(h, "Origin"), *p = g_srv.cfg.cors_origins;
    int ok = 0;
    if (!origin || !*p) return;
    if (!strcmp(p, "*")) ok = 1;
    while (!ok && *p) {
        const char *comma = strchr(p, ',');
        size_t l = comma ? (size_t)(comma - p) : strlen(p);
        while (l && *p == ' ') p++, l--;
        while (l && p[l - 1] == ' ') l--;
        if (l == strlen(origin) && !strncmp(p, origin, l)) ok = 1;
        if (!comma) break;
        p = comma + 1;
    }
    if (!ok) return;
    nmzp_buf_printf(headers,
                    "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\nAccess-Control-Allow-Headers: Authorization, "
                    "Content-Type, Last-Event-ID\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
                    "Access-Control-Expose-Headers: X-Request-Id, X-NeuroMZ-Protocol, X-Trace-Events, X-Trace-Truncated, "
                    "ETag\r\nAccess-Control-Max-Age: 600\r\n",
                    origin);
}

/* ------------------------------------------------------- the helpers */

static int need(const request *rq, unsigned perm, api_error *e) {
    if ((rq->u.perms & perm) == perm) return 0;
    return api_fail(e, 403, "forbidden", "%s may not do this (needs %s)", rq->u.name,
                    perm & PERM_ADMIN ? "admin" : perm & PERM_TRAIN ? "train" : "read");
}

/* the JSON body of a request: content type, size, syntax */
static nmzp_json *json_body(const request *rq, api_error *e) {
    const char *ct = nmzp_http_header(rq->head, "Content-Type");
    char err[160];
    nmzp_json *j;
    if (rq->body_len > (size_t)g_srv.cfg.max_json_kb * 1024) {
        api_fail(e, 413, "payload_too_large", "the JSON body is over %d KiB", g_srv.cfg.max_json_kb);
        return NULL;
    }
    if (rq->body_len && (!ct || (strncmp(ct, "application/json", 16) || (ct[16] && ct[16] != ';' && ct[16] != ' ')))) {
        api_fail(e, 415, "unsupported_media_type", "send JSON with Content-Type: application/json");
        return NULL;
    }
    if (!rq->body_len) { /* an empty body is an empty object */
        j = nmzp_json_parse("{}", 2, 4, NULL, 0);
        return j;
    }
    j = nmzp_json_parse(rq->body, rq->body_len, 64, err, sizeof err);
    if (!j) {
        api_fail(e, 400, "bad_request", "malformed JSON: %s", err);
        return NULL;
    }
    if (j->type != NMZP_JSON_OBJECT) {
        nmzp_json_free(j);
        api_fail(e, 400, "bad_request", "the body must be a JSON object");
        return NULL;
    }
    return j;
}

static int query_flag(const request *rq, const char *key) {
    char v[16];
    if (!nmzp_query_get(rq->head->query, key, v, sizeof v)) return 0;
    return !strcmp(v, "") || !strcmp(v, "1") || !strcmp(v, "true") || !strcmp(v, "yes");
}

static int save_choice(const char *save, char *out, api_error *e) {
    if (!save || !*save) save = g_srv.cfg.default_save;
    if (strcmp(save, "server") && strcmp(save, "client"))
        return api_fail(e, 400, "bad_request", "save must be server or client, got '%s'", save);
    if (!strcmp(save, "server") ? !g_srv.cfg.allow_server : !g_srv.cfg.allow_client)
        return api_fail(e, 403, "save_not_allowed", "this server does not allow save=%s", save);
    strcpy(out, save);
    return 0;
}

static void reply_json(response *rs, int status) {
    rs->status = status;
    snprintf(rs->content_type, sizeof rs->content_type, "application/json");
}

/* -------------------------------------------------------- the server */

static void h_health(response *rs) {
    nmzp_jw w;
    nmzp_jw_init(&w, &rs->body);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "status", "ok");
    nmzp_jw_kstr(&w, "protocol", NMZP_PROTOCOL);
    nmzp_jw_end_obj(&w);
    reply_json(rs, 200);
}

static void perms_json(nmzp_jw *w, unsigned p) {
    nmzp_jw_arr(w);
    if (p & PERM_READ) nmzp_jw_str(w, "read");
    if (p & PERM_TRAIN) nmzp_jw_str(w, "train");
    if (p & PERM_ADMIN) nmzp_jw_str(w, "admin");
    nmzp_jw_end_arr(w);
}

static void h_server(const request *rq, response *rs) {
    nmzp_jw w;
    char t[32];
    nmzp_jw_init(&w, &rs->body);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "name", SERVER_NAME);
    nmzp_jw_kstr(&w, "version", SERVER_VERSION);
    nmzp_jw_kstr(&w, "protocol", NMZP_PROTOCOL);
    nmzp_jw_kstr(&w, "library", NMZ_VERSION_STRING);
    nmzp_time_rfc3339(g_srv.started, t);
    nmzp_jw_kstr(&w, "started", t);
    nmzp_jw_kint(&w, "uptime_s", nmzp_now() - g_srv.started);
    nmzp_jw_key(&w, "user");
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "name", rq->u.name);
    nmzp_jw_key(&w, "permissions");
    perms_json(&w, rq->u.perms);
    nmzp_jw_end_obj(&w);
    nmzp_jw_end_obj(&w);
    reply_json(rs, 200);
}

static void backend_json(nmzp_jw *w, const char *name) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    nmzp_jw_obj(w);
    nmzp_jw_kstr(w, "name", name);
    if (nmz_backend_query(name, &di) != NMZ_OK) {
        nmzp_jw_kbool(w, "available", 0);
        nmzp_jw_kstr(w, "reason", di.note);
    } else {
        nmzp_jw_kbool(w, "available", 1);
        nmzp_jw_kstr(w, "device", di.device);
        if (di.mem_total) {
            char cc[16];
            snprintf(cc, sizeof cc, "%d.%d", di.cc_major, di.cc_minor);
            nmzp_jw_kstr(w, "compute_capability", cc);
            nmzp_jw_knum(w, "memory_total_mb", (double)(di.mem_total >> 20));
            nmzp_jw_knum(w, "memory_free_mb", (double)(di.mem_free >> 20));
            nmzp_jw_knum(w, "memory_limit_mb", (double)(di.mem_limit >> 20));
            nmzp_jw_knum(w, "memory_used_mb", (double)di.mem_used / 1048576.0);
            nmzp_jw_knum(w, "memory_peak_mb", (double)di.mem_peak / 1048576.0);
            nmzp_jw_kint(w, "jobs_running", jobs_running_on_gpu());
        } else {
            nmzp_jw_kint(w, "threads", di.threads);
        }
    }
    nmzp_jw_end_obj(w);
}

static void h_capabilities(response *rs) {
    nmzp_jw w;
    int i;
    nmzp_jw_init(&w, &rs->body);
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "protocol", NMZP_PROTOCOL);
    nmzp_jw_kbool(&w, "auth", g_srv.cfg.auth_enabled);
    nmzp_jw_key(&w, "backends");
    nmzp_jw_arr(&w);
    backend_json(&w, "cpu");
    backend_json(&w, "cuda");
    nmzp_jw_end_arr(&w);
    nmzp_jw_kstr(&w, "default_device", g_srv.default_device);
    nmzp_jw_key(&w, "presets");
    nmzp_jw_arr(&w);
    for (i = 0; i < nmz_preset_count(); i++) {
        nmzp_jw_obj(&w);
        nmzp_jw_kstr(&w, "name", nmz_preset_name(i));
        nmzp_jw_kstr(&w, "summary", nmz_preset_summary(i));
        nmzp_jw_kstr(&w, "input", nmz_preset_input(i));
        nmzp_jw_end_obj(&w);
    }
    nmzp_jw_end_arr(&w);
    nmzp_jw_key(&w, "save");
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "default", g_srv.cfg.default_save);
    nmzp_jw_key(&w, "allowed");
    nmzp_jw_arr(&w);
    if (g_srv.cfg.allow_server) nmzp_jw_str(&w, "server");
    if (g_srv.cfg.allow_client) nmzp_jw_str(&w, "client");
    nmzp_jw_end_arr(&w);
    nmzp_jw_end_obj(&w);
    nmzp_jw_key(&w, "limits");
    nmzp_jw_obj(&w);
    nmzp_jw_kint(&w, "max_upload_mb", g_srv.cfg.max_upload_mb);
    nmzp_jw_kint(&w, "max_json_kb", g_srv.cfg.max_json_kb);
    nmzp_jw_kint(&w, "max_layer_size", g_srv.cfg.max_layer_size);
    nmzp_jw_kint(&w, "max_model_mb", g_srv.cfg.max_model_mb);
    nmzp_jw_kint(&w, "max_epochs", g_srv.cfg.max_epochs);
    nmzp_jw_kint(&w, "max_concurrent_jobs", g_srv.cfg.max_concurrent);
    nmzp_jw_kint(&w, "queue_size", g_srv.cfg.queue_size);
    nmzp_jw_kint(&w, "quota_per_user_mb", g_srv.cfg.quota_per_user_mb);
    nmzp_jw_kint(&w, "client_model_hours", g_srv.cfg.client_model_hours);
    nmzp_jw_kint(&w, "keep_finished_hours", g_srv.cfg.keep_finished_hours);
    nmzp_jw_end_obj(&w);
    nmzp_jw_key(&w, "trace");
    nmzp_jw_obj(&w);
    nmzp_jw_kbool(&w, "enabled", g_srv.cfg.trace_enabled);
    nmzp_jw_kint(&w, "max_events", g_srv.cfg.trace_max_events);
    nmzp_jw_end_obj(&w);
    nmzp_jw_key(&w, "dataset_formats");
    nmzp_jw_arr(&w);
    nmzp_jw_str(&w, "csv");
    nmzp_jw_str(&w, "text");
    nmzp_jw_str(&w, "idx-images");
    nmzp_jw_str(&w, "idx-labels");
    nmzp_jw_end_arr(&w);
    nmzp_jw_key(&w, "features");
    nmzp_jw_arr(&w);
    nmzp_jw_str(&w, "sse");
    nmzp_jw_str(&w, "generate");
    if (g_srv.cfg.trace_enabled) nmzp_jw_str(&w, "trace");
    if (g_srv.cfg.dataset_roots[0]) nmzp_jw_str(&w, "server-paths");
    nmzp_jw_end_arr(&w);
    nmzp_jw_end_obj(&w);
    reply_json(rs, 200);
}

/* ------------------------------------------------------------ models */

#define MAX_ARGS 512

static int push_arg(char **av, int *ac, const char *s, api_error *e) {
    size_t n = strlen(s) + 1;
    if (*ac >= MAX_ARGS) return api_fail(e, 400, "bad_request", "too many arguments");
    if (n > 1024) return api_fail(e, 400, "bad_request", "an argument is longer than 1023 characters");
    if (!(av[*ac] = malloc(n))) return api_fail(e, 500, "internal", "out of memory");
    memcpy(av[*ac], s, n);
    (*ac)++;
    return 0;
}

/* the arguments of `new` from a create request */
static int create_args(const nmzp_json *j, char **av, int *ac, api_error *e) {
    const nmzp_json *args = nmzp_json_get(j, "args"), *layers = nmzp_json_get(j, "layers");
    const char *keys[] = {"preset", "input", "layers", "dataset", "loss", "normalize", "seed", "items",
                          "strip_diacritics", "unify_alef", "options", NULL};
    size_t i;
    int k, structured = 0, bv;
    double d;
    for (k = 0; keys[k]; k++) structured |= nmzp_json_get(j, keys[k]) != NULL;
    if (args && structured) return api_fail(e, 400, "bad_request", "send \"args\" or the fields (preset, input, layers, ...), not both");
    if (args) {
        if (args->type != NMZP_JSON_ARRAY) return api_fail(e, 400, "bad_request", "\"args\" is an array of strings");
        for (i = 0; i < args->n; i++) {
            const char *s = nmzp_json_str(args->items[i]);
            if (!s) return api_fail(e, 400, "bad_request", "\"args\" is an array of strings");
            if (push_arg(av, ac, s, e)) return -1;
        }
        return 0;
    }
    if (nmzp_json_get_str(j, "input") && push_arg(av, ac, nmzp_json_get_str(j, "input"), e)) return -1;
    if (layers) {
        if (layers->type != NMZP_JSON_ARRAY) return api_fail(e, 400, "bad_request", "\"layers\" is an array of strings");
        for (i = 0; i < layers->n; i++) {
            const char *s = nmzp_json_str(layers->items[i]);
            if (!s) return api_fail(e, 400, "bad_request", "\"layers\" is an array of strings");
            if (push_arg(av, ac, s, e)) return -1;
        }
    }
    if (nmzp_json_get_str(j, "preset") &&
        (push_arg(av, ac, "--preset", e) || push_arg(av, ac, nmzp_json_get_str(j, "preset"), e)))
        return -1;
    if (nmzp_json_get_str(j, "dataset") &&
        (push_arg(av, ac, "--data", e) || push_arg(av, ac, nmzp_json_get_str(j, "dataset"), e)))
        return -1;
    if (nmzp_json_get_str(j, "loss") && (push_arg(av, ac, "--loss", e) || push_arg(av, ac, nmzp_json_get_str(j, "loss"), e)))
        return -1;
    if (nmzp_json_get_str(j, "normalize") &&
        (push_arg(av, ac, "--normalize", e) || push_arg(av, ac, nmzp_json_get_str(j, "normalize"), e)))
        return -1;
    if (nmzp_json_get_num(j, "seed", &d)) {
        char s[32];
        if (d < 0 || d != (double)(unsigned long long)d) return api_fail(e, 400, "bad_request", "seed is a non-negative integer");
        snprintf(s, sizeof s, "%.0f", d);
        if (push_arg(av, ac, "--seed", e) || push_arg(av, ac, s, e)) return -1;
    }
    if (nmzp_json_get_bool(j, "items", &bv) && push_arg(av, ac, bv ? "--items" : "--no-items", e)) return -1;
    if (nmzp_json_get_bool(j, "strip_diacritics", &bv) && bv && push_arg(av, ac, "--strip-diacritics", e)) return -1;
    if (nmzp_json_get_bool(j, "unify_alef", &bv) && bv && push_arg(av, ac, "--unify-alef", e)) return -1;
    if (nmzp_json_get(j, "options")) {
        char *tav[256], store[256][64];
        int tac = 0;
        if (work_option_tokens(nmzp_json_get(j, "options"), tav, store, 256, &tac, e)) return -1;
        for (k = 0; k < tac; k++)
            if (push_arg(av, ac, tav[k], e)) return -1;
    }
    return 0;
}

static void h_create_model(const request *rq, response *rs, api_error *e) {
    nmzp_json *j = json_body(rq, e);
    char *av[MAX_ARGS], save[8];
    int ac = 0, i, overwrite = 0, created = 0;
    nmz_net *net = NULL;
    nmzp_buf lines;
    nmzp_jw lw, w;
    const char *name;
    nmzp_buf_init(&lines);
    if (!j) return;
    name = nmzp_json_get_str(j, "name");
    nmzp_json_get_bool(j, "overwrite", &overwrite);
    if (!name) {
        api_fail(e, 400, "bad_request", "\"name\" is required");
    } else if (!nmzp_name_valid(name)) {
        api_fail(e, 400, "invalid_name", "'%s' is not a valid model name (PROTOCOL.md §1)", name);
    } else if (!save_choice(nmzp_json_get_str(j, "save"), save, e) && !create_args(j, av, &ac, e)) {
        nmzp_jw_init(&lw, &lines);
        nmzp_jw_arr(&lw);
        if (!work_build(av, ac, &rq->u, &net, &lw, e) &&
            !store_put_model(name, &rq->u, save, net, overwrite ? 1 : 0, NULL, &created, e)) {
            nmzp_jw_end_arr(&lw);
            nmzp_jw_init(&w, &rs->body);
            nmzp_jw_obj(&w);
            nmzp_jw_key(&w, "model");
            store_model_json(name, 1, &w, e);
            nmzp_jw_key(&w, "explanation");
            nmzp_jw_raw(&w, lines.data ? lines.data : "[]");
            nmzp_jw_end_obj(&w);
            reply_json(rs, created ? 201 : 200);
        }
    }
    for (i = 0; i < ac; i++) free(av[i]);
    nmz_net_free(net);
    nmzp_buf_free(&lines);
    nmzp_json_free(j);
}

static void h_put_model_file(const request *rq, const char *name, response *rs, api_error *e) {
    char save[8], qsave[16] = "", tmp[CFG_PATH], tname[80], hex[13];
    unsigned char rnd[6];
    nmz_net *net = NULL;
    int created = 0;
    FILE *f;
    nmzp_jw w;
    if (!nmzp_name_valid(name)) {
        api_fail(e, 400, "invalid_name", "'%s' is not a valid model name", name);
        return;
    }
    nmzp_query_get(rq->head->query, "save", qsave, sizeof qsave);
    if (save_choice(qsave, save, e)) return;
    if (!rq->body_len) {
        api_fail(e, 400, "bad_request", "the body is the model file (.nmz)");
        return;
    }
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(tname, sizeof tname, ".upload.%s.tmp", hex);
    if (plat_join(tmp, sizeof tmp, g_srv.cfg.datasets_dir, tname) || !(f = plat_fopen(tmp, "wb"))) {
        api_fail(e, 500, "internal", "cannot write the upload");
        return;
    }
    if (fwrite(rq->body, 1, rq->body_len, f) != rq->body_len) {
        fclose(f);
        plat_remove(tmp);
        api_fail(e, 500, "internal", "cannot write the upload");
        return;
    }
    fclose(f);
    if (!work_load(tmp, &net, e) &&
        !store_put_model(name, &rq->u, save, net, query_flag(rq, "overwrite") ? 1 : 0, NULL, &created, e)) {
        nmzp_jw_init(&w, &rs->body);
        store_model_json(name, 1, &w, e);
        reply_json(rs, created ? 201 : 200);
    }
    plat_remove(tmp);
    nmz_net_free(net);
}

static void send_file(const char *path, long version, const char *name, response *rs, api_error *e) {
    size_t n;
    char *data = plat_read_file(path, (size_t)g_srv.cfg.max_model_mb << 20 | 0xFFFFF, &n);
    if (!data) {
        api_fail(e, 500, "internal", "cannot read the model file");
        return;
    }
    nmzp_buf_add(&rs->body, data, n);
    free(data);
    if (version > 0) nmzp_buf_printf(&rs->headers, "ETag: \"%ld\"\r\n", version);
    nmzp_buf_printf(&rs->headers, "Content-Disposition: attachment; filename=\"%s.nmz\"\r\n", name);
    rs->status = 200;
    snprintf(rs->content_type, sizeof rs->content_type, "application/octet-stream");
}

/* load a model for inference on the requested device, run fn, answer */
typedef int (*infer_fn)(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e);

static void h_infer(const request *rq, const char *name, infer_fn fn, response *rs, api_error *e) {
    nmzp_json *j = json_body(rq, e);
    char path[CFG_PATH], used[8];
    nmz_net *net = NULL;
    nmzp_jw w;
    if (!j) return;
    if (!store_model_file(name, path, sizeof path, NULL, NULL, e) &&
        !work_device(nmzp_json_get_str(j, "device"), used, sizeof used, e)) {
        if (!work_load(path, &net, e)) {
            nmzp_jw_init(&w, &rs->body);
            if (!fn(net, j, &w, e)) {
                reply_json(rs, 200);
                nmzp_buf_printf(&rs->headers, "X-NeuroMZ-Device: %s\r\n", used);
            }
        }
        work_device_done();
    }
    nmz_net_free(net);
    nmzp_json_free(j);
}

static void h_trace(const request *rq, const char *name, response *rs, api_error *e) {
    nmzp_json *j;
    char path[CFG_PATH], used[8];
    nmz_net *net = NULL;
    int events = 0, truncated = 0;
    if (!g_srv.cfg.trace_enabled) {
        api_fail(e, 403, "forbidden", "traces are disabled on this server ([trace] enabled = false)");
        return;
    }
    if (!(j = json_body(rq, e))) return;
    if (!store_model_file(name, path, sizeof path, NULL, NULL, e) &&
        !work_device(nmzp_json_get_str(j, "device"), used, sizeof used, e)) {
        if (!work_load(path, &net, e) && !work_trace(net, j, &rs->body, &events, &truncated, e)) {
            rs->status = 200;
            snprintf(rs->content_type, sizeof rs->content_type, "application/x-ndjson");
            nmzp_buf_printf(&rs->headers, "X-Trace-Events: %d\r\nX-Trace-Truncated: %d\r\nX-NeuroMZ-Device: %s\r\n",
                            events, truncated, used);
        }
        work_device_done();
    }
    nmz_net_free(net);
    nmzp_json_free(j);
}

/* ---------------------------------------------------------- datasets */

static void h_put_dataset(const request *rq, const char *name, response *rs, api_error *e) {
    char format[24] = "", labels[80] = "";
    int created = 0;
    nmzp_jw w;
    if (!nmzp_query_get(rq->head->query, "format", format, sizeof format) || !format[0]) {
        api_fail(e, 400, "bad_request", "the query needs format=csv|text|idx-images|idx-labels");
        return;
    }
    nmzp_query_get(rq->head->query, "labels", labels, sizeof labels);
    nmzp_jw_init(&w, &rs->body);
    if (!store_put_dataset(name, &rq->u, format, labels, rq->body, rq->body_len, query_flag(rq, "overwrite"), &created,
                           &w, e))
        reply_json(rs, created ? 201 : 200);
}

static void h_register_dataset(const request *rq, response *rs, api_error *e) {
    nmzp_json *j = json_body(rq, e);
    nmzp_jw w;
    int overwrite = 0;
    const char *name, *path, *format;
    if (!j) return;
    name = nmzp_json_get_str(j, "name");
    path = nmzp_json_get_str(j, "path");
    format = nmzp_json_get_str(j, "format");
    nmzp_json_get_bool(j, "overwrite", &overwrite);
    if (!name || !path || !format) {
        api_fail(e, 400, "bad_request", "\"name\", \"path\" and \"format\" are required");
    } else {
        nmzp_jw_init(&w, &rs->body);
        if (!store_register_dataset(name, &rq->u, path, format, nmzp_json_get_str(j, "labels"), overwrite, &w, e))
            reply_json(rs, 201);
    }
    nmzp_json_free(j);
}

/* -------------------------------------------------------------- jobs */

static void h_submit(const request *rq, response *rs, api_error *e) {
    nmzp_json *j = json_body(rq, e);
    nmzp_jw w;
    if (!j) return;
    nmzp_jw_init(&w, &rs->body);
    if (!jobs_submit(j, &rq->u, &w, e)) reply_json(rs, 202);
    nmzp_json_free(j);
}

/* ------------------------------------------------------------ routing */

/* the path split at '/': v1, models, NAME, file ... (at most 6 parts) */
static int split(const char *path, char parts[6][160]) {
    int n = 0;
    const char *p = path;
    while (*p == '/') p++;
    while (*p) {
        const char *s = strchr(p, '/');
        size_t l = s ? (size_t)(s - p) : strlen(p);
        if (n == 6 || l >= 160) return -1;
        memcpy(parts[n], p, l);
        parts[n][l] = '\0';
        n++;
        if (!s) break;
        p = s + 1;
        if (!*p) break; /* a trailing slash */
    }
    return n;
}

static void not_allowed(response *rs, api_error *e, const char *allow) {
    api_fail(e, 405, "method_not_allowed", "use %s on this path", allow);
    nmzp_buf_printf(&rs->headers, "Allow: %s\r\n", allow);
}

static int is(const request *rq, const char *m) { return !strcmp(rq->head->method, m); }

/* the user of a request (or why not) */
static int authenticate(request *rq, api_error *e) {
    const char *h = nmzp_http_header(rq->head, "Authorization");
    char token[600] = "";
    if (!g_srv.cfg.auth_enabled) {
        snprintf(rq->u.name, sizeof rq->u.name, "anonymous");
        rq->u.perms = PERM_READ | PERM_TRAIN | PERM_ADMIN;
        rq->authed = 1;
        return 0;
    }
    if (h) {
        if (starts_ieq(h, "bearer ")) {
            const char *t = h + 7;
            while (*t == ' ') t++;
            snprintf(token, sizeof token, "%s", t);
        }
    } else if (is(rq, "GET")) {
        nmzp_query_get(rq->head->query, "access_token", token, sizeof token);
    }
    if (!token[0]) return api_fail(e, 401, "unauthorized", "send Authorization: Bearer TOKEN");
    if (!auth_check(token, &rq->u)) return api_fail(e, 401, "unauthorized", "the token is not valid");
    rq->authed = 1;
    return 0;
}

void api_handle(request *rq, response *rs) {
    char p[6][160];
    int n = split(rq->head->path, p);
    api_error e;
    memset(&e, 0, sizeof e);
    snprintf(rq->u.name, sizeof rq->u.name, "-");
    rs->status = 0;
    if (is(rq, "OPTIONS")) { /* a CORS preflight */
        rs->status = 204;
        return;
    }
    if (n < 1 || strcmp(p[0], "v1")) {
        api_fail(&e, 404, "not_found", "no endpoint %s (the API is under /v1)", rq->head->path);
        goto done;
    }
    if (n == 2 && !strcmp(p[1], "health")) {
        if (is(rq, "GET") || is(rq, "HEAD")) h_health(rs);
        else not_allowed(rs, &e, "GET");
        goto done;
    }
    if (authenticate(rq, &e)) {
        nmzp_buf_str(&rs->headers, "WWW-Authenticate: Bearer realm=\"neuromz\"\r\n");
        goto done;
    }
    if (n == 2 && !strcmp(p[1], "server")) {
        if (is(rq, "GET")) h_server(rq, rs);
        else not_allowed(rs, &e, "GET");
    } else if (n == 2 && !strcmp(p[1], "capabilities")) {
        if (is(rq, "GET")) h_capabilities(rs);
        else not_allowed(rs, &e, "GET");
    } else if (n == 2 && !strcmp(p[1], "models")) {
        if (is(rq, "GET")) {
            nmzp_jw w;
            nmzp_jw_init(&w, &rs->body);
            store_models_json(&w);
            reply_json(rs, 200);
        } else if (is(rq, "POST")) {
            if (!need(rq, PERM_TRAIN, &e)) h_create_model(rq, rs, &e);
        } else {
            not_allowed(rs, &e, "GET, POST");
        }
    } else if (n >= 3 && !strcmp(p[1], "models")) {
        const char *name = p[2];
        if (!nmzp_name_valid(name)) {
            api_fail(&e, 400, "invalid_name", "'%s' is not a valid model name", name);
        } else if (n == 3) {
            if (is(rq, "GET")) {
                nmzp_jw w;
                nmzp_jw_init(&w, &rs->body);
                if (!store_model_json(name, 1, &w, &e)) reply_json(rs, 200);
            } else if (is(rq, "DELETE")) {
                if (!need(rq, PERM_TRAIN, &e) && !store_delete_model(name, &rq->u, &e)) rs->status = 204;
            } else {
                not_allowed(rs, &e, "GET, DELETE");
            }
        } else if (n == 4 && !strcmp(p[3], "file")) {
            if (is(rq, "GET")) {
                char path[CFG_PATH];
                long version = 0;
                if (!store_model_file(name, path, sizeof path, &version, NULL, &e)) send_file(path, version, name, rs, &e);
            } else if (is(rq, "PUT")) {
                if (!need(rq, PERM_TRAIN, &e)) h_put_model_file(rq, name, rs, &e);
            } else {
                not_allowed(rs, &e, "GET, PUT");
            }
        } else if (n == 4 && (!strcmp(p[3], "predict") || !strcmp(p[3], "test") || !strcmp(p[3], "generate") ||
                              !strcmp(p[3], "trace"))) {
            if (!is(rq, "POST")) not_allowed(rs, &e, "POST");
            else if (!strcmp(p[3], "predict")) h_infer(rq, name, work_predict, rs, &e);
            else if (!strcmp(p[3], "test")) h_infer(rq, name, work_test, rs, &e);
            else if (!strcmp(p[3], "generate")) h_infer(rq, name, work_generate, rs, &e);
            else h_trace(rq, name, rs, &e);
        } else {
            api_fail(&e, 404, "not_found", "no endpoint %s", rq->head->path);
        }
    } else if (n == 2 && !strcmp(p[1], "datasets")) {
        if (is(rq, "GET")) {
            nmzp_jw w;
            nmzp_jw_init(&w, &rs->body);
            store_datasets_json(&w);
            reply_json(rs, 200);
        } else if (is(rq, "POST")) {
            if (!need(rq, PERM_TRAIN, &e)) h_register_dataset(rq, rs, &e);
        } else {
            not_allowed(rs, &e, "GET, POST");
        }
    } else if (n == 3 && !strcmp(p[1], "datasets")) {
        const char *name = p[2];
        if (!nmzp_name_valid(name)) {
            api_fail(&e, 400, "invalid_name", "'%s' is not a valid dataset name", name);
        } else if (is(rq, "GET")) {
            nmzp_jw w;
            nmzp_jw_init(&w, &rs->body);
            if (!store_dataset_json(name, &w, &e)) reply_json(rs, 200);
        } else if (is(rq, "PUT")) {
            if (!need(rq, PERM_TRAIN, &e)) h_put_dataset(rq, name, rs, &e);
        } else if (is(rq, "DELETE")) {
            if (!need(rq, PERM_TRAIN, &e) && !store_delete_dataset(name, &rq->u, &e)) rs->status = 204;
        } else {
            not_allowed(rs, &e, "GET, PUT, DELETE");
        }
    } else if (n == 2 && !strcmp(p[1], "jobs")) {
        if (is(rq, "GET")) {
            char state[24] = "";
            nmzp_jw w;
            nmzp_query_get(rq->head->query, "state", state, sizeof state);
            nmzp_jw_init(&w, &rs->body);
            jobs_list_json(state, &w);
            reply_json(rs, 200);
        } else if (is(rq, "POST")) {
            if (!need(rq, PERM_TRAIN, &e)) h_submit(rq, rs, &e);
        } else {
            not_allowed(rs, &e, "GET, POST");
        }
    } else if (n >= 3 && !strcmp(p[1], "jobs")) {
        const char *id = p[2];
        if (n == 3) {
            nmzp_jw w;
            if (!is(rq, "GET")) {
                not_allowed(rs, &e, "GET");
            } else {
                nmzp_jw_init(&w, &rs->body);
                if (!jobs_json(id, &w, &e)) reply_json(rs, 200);
            }
        } else if (n == 4 && !strcmp(p[3], "cancel")) {
            nmzp_jw w;
            if (!is(rq, "POST")) {
                not_allowed(rs, &e, "POST");
            } else if (!need(rq, PERM_TRAIN, &e)) {
                nmzp_jw_init(&w, &rs->body);
                if (!jobs_cancel(id, &rq->u, &w, &e)) reply_json(rs, 202);
            }
        } else if (n == 4 && !strcmp(p[3], "events")) {
            if (!is(rq, "GET")) {
                not_allowed(rs, &e, "GET");
            } else {
                const char *le = nmzp_http_header(rq->head, "Last-Event-ID");
                char hdr[1024];
                nmzp_buf cors;
                nmzp_buf_init(&cors);
                api_cors(rq->head, &cors);
                snprintf(hdr, sizeof hdr, "X-Request-Id: %s\r\n%s", rq->id, cors.data ? cors.data : "");
                nmzp_buf_free(&cors);
                if (!jobs_stream(id, le ? atol(le) : 0, rq->sock, hdr, &e)) {
                    rq->streamed = 1;
                    rs->status = 200;
                }
            }
        } else if (n == 4 && !strcmp(p[3], "model")) {
            char path[CFG_PATH];
            if (!is(rq, "GET")) not_allowed(rs, &e, "GET");
            else if (!jobs_model_file(id, path, sizeof path, &e)) send_file(path, 0, id, rs, &e);
        } else {
            api_fail(&e, 404, "not_found", "no endpoint %s", rq->head->path);
        }
    } else {
        api_fail(&e, 404, "not_found", "no endpoint %s", rq->head->path);
    }
done:
    if (e.status) error_body(rs, &e);
    if (!rs->status) {
        api_fail(&e, 500, "internal", "the request was not answered");
        error_body(rs, &e);
    }
}
