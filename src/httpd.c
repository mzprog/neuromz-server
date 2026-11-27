/* httpd.c — the embedded HTTP/1.1 server (decision S2: our own, on the
 * protocol library's parser; no third-party code). One listener; one
 * thread per connection, at most max_clients; requests on a connection are
 * read one after another (keep-alive, pipelining). Every limit is checked
 * before memory is committed: the head size and line count, the body size
 * (Content-Length against the limit before reading, chunked bodies while
 * decoding), and the time a head or body may take to arrive. */
#include <stdlib.h>
#include <string.h>

#include "server.h"

static int g_port;
static int g_active;
static long g_seq;
static plat_mutex g_mu = PLAT_MUTEX_INIT;

int httpd_port(void) { return g_port; }

typedef struct conn {
    nmzp_socket s;
    char peer[64];
} conn;

/* a bare error answer from the transport layer (before the API) */
static void raw_error(nmzp_socket s, int status, const char *code, const char *msg) {
    nmzp_buf b, body;
    nmzp_jw w;
    nmzp_buf_init(&b);
    nmzp_buf_init(&body);
    nmzp_jw_init(&w, &body);
    nmzp_jw_obj(&w);
    nmzp_jw_key(&w, "error");
    nmzp_jw_obj(&w);
    nmzp_jw_kstr(&w, "code", code);
    nmzp_jw_kstr(&w, "message", msg);
    nmzp_jw_end_obj(&w);
    nmzp_jw_end_obj(&w);
    nmzp_buf_printf(&b,
                    "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %lu\r\nConnection: close\r\n"
                    "X-NeuroMZ-Protocol: %s\r\n\r\n",
                    status, nmzp_http_reason(status), (unsigned long)body.len, NMZP_PROTOCOL);
    nmzp_buf_add(&b, body.data, body.len);
    if (!b.oom) nmzp_send_all(s, b.data, b.len);
    nmzp_buf_free(&b);
    nmzp_buf_free(&body);
}

static const char *code_of(int status) {
    switch (status) {
    case 408: return "request_timeout";
    case 411: return "length_required";
    case 413: return "payload_too_large";
    case 414: return "bad_request";
    case 431: return "headers_too_large";
    case 501: return "bad_request";
    case 503: return "unavailable";
    case 505: return "http_version_not_supported";
    default: return "bad_request";
    }
}

/* read more bytes into in; 1 = got some, 0 = closed, -1 = error, -2 = deadline passed */
static int fill(nmzp_socket s, nmzp_buf *in, double deadline) {
    char tmp[16384];
    for (;;) {
        double left = deadline - nmzp_clock();
        long k;
        if (left <= 0) return -2;
        if (g_srv.stop) return 0;
        k = nmzp_recv(s, tmp, sizeof tmp, left > 1 ? 1000 : (int)(left * 1000) + 1);
        if (k == -2) continue; /* check the stop flag every second */
        if (k <= 0) return k == 0 ? 0 : -1;
        if (nmzp_buf_add(in, tmp, (size_t)k)) return -1;
        return 1;
    }
}

static void respond(conn *c, request *rq, response *rs, int keep, double t0, const char *method) {
    nmzp_buf out;
    int with_body = strcmp(method, "HEAD") && rs->status != 204 && rs->status != 304;
    nmzp_buf_init(&out);
    nmzp_buf_printf(&out, "HTTP/1.1 %d %s\r\n", rs->status, nmzp_http_reason(rs->status));
    if (rs->content_type[0] && with_body) nmzp_buf_printf(&out, "Content-Type: %s\r\n", rs->content_type);
    if (rs->status != 204) nmzp_buf_printf(&out, "Content-Length: %lu\r\n", (unsigned long)rs->body.len);
    nmzp_buf_printf(&out, "X-Request-Id: %s\r\nX-NeuroMZ-Protocol: %s\r\nCache-Control: no-store\r\nConnection: %s\r\n",
                    rq->id, NMZP_PROTOCOL, keep ? "keep-alive" : "close");
    if (rs->headers.len) nmzp_buf_add(&out, rs->headers.data, rs->headers.len);
    api_cors(rq->head, &out);
    nmzp_buf_str(&out, "\r\n");
    if (with_body && rs->body.len) nmzp_buf_add(&out, rs->body.data, rs->body.len);
    if (!out.oom) nmzp_send_all(c->s, out.data, out.len);
    nmzp_buf_free(&out);
    log_line(rs->status >= 500 ? LOG_ERROR : LOG_INFO, "request", "id=%s ip=%s user=%s method=%s path=%s status=%d bytes=%lu ms=%.1f",
             rq->id, c->peer, log_quote(rq->u.name), method, log_quote(rq->head->path), rs->status,
             (unsigned long)rs->body.len, (nmzp_clock() - t0) * 1000);
}

static void serve(void *arg) {
    conn *c = (conn *)arg;
    nmzp_buf in, body;
    int first = 1;
    size_t max_body = (size_t)g_srv.cfg.max_upload_mb << 20;
    nmzp_buf_init(&in);
    nmzp_buf_init(&body);
    while (!g_srv.stop) {
        nmzp_http_head h;
        request rq;
        response rs;
        size_t end;
        double t0, deadline = nmzp_clock() + (first ? g_srv.cfg.header_timeout_s : g_srv.cfg.keep_alive_s);
        char err[200];
        int st, keep;
        first = 0;
        /* the head: within the timeout (an idle kept-alive connection just closes) */
        while (!(end = nmzp_http_head_end(in.data ? in.data : "", in.len))) {
            int r;
            if (in.len > NMZP_MAX_HEAD) {
                raw_error(c->s, 431, "headers_too_large", "the request head is over 16 KiB");
                goto out;
            }
            r = fill(c->s, &in, deadline);
            if (r == -2 && in.len) raw_error(c->s, 408, "request_timeout", "the request head did not arrive in time");
            if (r <= 0) goto out;
            if (in.len && deadline - nmzp_clock() > g_srv.cfg.header_timeout_s)
                deadline = nmzp_clock() + g_srv.cfg.header_timeout_s; /* a request started: the header timeout applies */
        }
        t0 = nmzp_clock();
        st = nmzp_http_parse_request(in.data, end, &h, err, sizeof err);
        if (st) {
            raw_error(c->s, st, code_of(st), err);
            nmzp_http_head_free(&h);
            goto out;
        }
        nmzp_buf_consume(&in, end);
        nmzp_buf_clear(&body);
        /* the body */
        if (h.content_length > 0 || h.chunked) {
            const char *expect = nmzp_http_header(&h, "Expect");
            if (h.content_length > 0 && (unsigned long long)h.content_length > (unsigned long long)max_body) {
                char msg[120];
                snprintf(msg, sizeof msg, "the body is over the limit of %d MiB", g_srv.cfg.max_upload_mb);
                raw_error(c->s, 413, "payload_too_large", msg);
                nmzp_http_head_free(&h);
                goto out;
            }
            if (expect && !strcmp(expect, "100-continue")) {
                static const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
                nmzp_send_all(c->s, cont, sizeof cont - 1);
            }
            deadline = nmzp_clock() + g_srv.cfg.body_timeout_s;
            if (h.chunked) {
                nmzp_chunked ch;
                nmzp_chunked_init(&ch);
                for (;;) {
                    if (in.len) {
                        long k = nmzp_chunked_feed(&ch, in.data, in.len, &body, max_body);
                        if (k < 0) {
                            raw_error(c->s, k == -2 ? 413 : 400, k == -2 ? "payload_too_large" : "bad_request",
                                      k == -2 ? "the body is over the limit" : "a malformed chunked body");
                            nmzp_http_head_free(&h);
                            goto out;
                        }
                        nmzp_buf_consume(&in, (size_t)k);
                        if (ch.done) break;
                    }
                    {
                        int r = fill(c->s, &in, deadline);
                        if (r == -2) raw_error(c->s, 408, "request_timeout", "the request body did not arrive in time");
                        if (r <= 0) {
                            nmzp_http_head_free(&h);
                            goto out;
                        }
                    }
                }
            } else {
                while (in.len < (size_t)h.content_length) {
                    int r = fill(c->s, &in, deadline);
                    if (r == -2) raw_error(c->s, 408, "request_timeout", "the request body did not arrive in time");
                    if (r <= 0) {
                        nmzp_http_head_free(&h);
                        goto out;
                    }
                }
                nmzp_buf_add(&body, in.data, (size_t)h.content_length);
                nmzp_buf_consume(&in, (size_t)h.content_length);
            }
            if (body.oom) {
                raw_error(c->s, 503, "unavailable", "out of memory");
                nmzp_http_head_free(&h);
                goto out;
            }
        }
        /* answer */
        memset(&rq, 0, sizeof rq);
        memset(&rs, 0, sizeof rs);
        nmzp_buf_init(&rs.body);
        nmzp_buf_init(&rs.headers);
        rq.head = &h;
        rq.body = body.data ? body.data : "";
        rq.body_len = body.len;
        rq.sock = c->s;
        snprintf(rq.peer, sizeof rq.peer, "%s", c->peer);
        plat_lock(&g_mu);
        snprintf(rq.id, sizeof rq.id, "r%ld", ++g_seq);
        plat_unlock(&g_mu);
        api_handle(&rq, &rs);
        if (rq.streamed) { /* an event stream wrote its own response and ends the connection */
            log_line(LOG_INFO, "request", "id=%s ip=%s user=%s method=%s path=%s status=200 stream=sse ms=%.1f", rq.id,
                     c->peer, log_quote(rq.u.name), h.method, log_quote(h.path), (nmzp_clock() - t0) * 1000);
            nmzp_buf_free(&rs.body);
            nmzp_buf_free(&rs.headers);
            nmzp_http_head_free(&h);
            break;
        }
        keep = h.keep_alive && !g_srv.stop && rs.status < 500;
        respond(c, &rq, &rs, keep, t0, h.method);
        nmzp_buf_free(&rs.body);
        nmzp_buf_free(&rs.headers);
        nmzp_http_head_free(&h);
        if (!keep) break;
    }
out:
    nmzp_close_graceful(c->s, 1000); /* the client reads the answer before the connection goes */
    nmzp_buf_free(&in);
    nmzp_buf_free(&body);
    free(c);
    plat_lock(&g_mu);
    g_active--;
    plat_unlock(&g_mu);
}

int httpd_run(char *err, size_t errn) {
    nmzp_socket ls = nmzp_listen(g_srv.cfg.bind, g_srv.cfg.port, 128, &g_port, err, errn);
    double last_sweep = nmzp_clock();
    int i;
    if (ls == NMZP_NO_SOCKET) return -1;
    log_line(LOG_INFO, "listen", "address=%s port=%d", g_srv.cfg.bind, g_port);
    while (!g_srv.stop) {
        char peer[64];
        int timed_out = 0, busy;
        nmzp_socket s = nmzp_accept(ls, 500, &timed_out, peer, sizeof peer);
        if (nmzp_clock() - last_sweep > 60) {
            store_sweep(nmzp_now());
            jobs_sweep(nmzp_now());
            last_sweep = nmzp_clock();
        }
        if (s == NMZP_NO_SOCKET) continue;
        plat_lock(&g_mu);
        busy = g_active >= g_srv.cfg.max_clients;
        if (!busy) g_active++;
        plat_unlock(&g_mu);
        if (busy) {
            raw_error(s, 503, "unavailable", "too many connections; try again later");
            nmzp_close_graceful(s, 200);
            log_line(LOG_WARN, "request", "ip=%s status=503 message=%s", peer, log_quote("max_clients reached"));
            continue;
        }
        {
            conn *c = malloc(sizeof *c);
            if (!c || (c->s = s, snprintf(c->peer, sizeof c->peer, "%s", peer), plat_thread_detached(serve, c))) {
                free(c);
                nmzp_close(s);
                plat_lock(&g_mu);
                g_active--;
                plat_unlock(&g_mu);
            }
        }
    }
    nmzp_close(ls);
    for (i = 0; i < 100; i++) { /* let the connections finish (10 s at most) */
        int n;
        plat_lock(&g_mu);
        n = g_active;
        plat_unlock(&g_mu);
        if (!n) break;
        nmzp_sleep_ms(100);
    }
    return 0;
}
