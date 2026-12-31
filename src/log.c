/* log.c — logfmt lines, serialised by a lock, flushed at once. */
#include "log.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp.h"
#include "plat.h"

static plat_mutex g_mu = PLAT_MUTEX_INIT;
static FILE *g_file;
static int g_level = LOG_INFO;

int log_open(const char *file, int level) {
    g_level = level;
    if (file && *file) {
        FILE *f = plat_fopen(file, "ab");
        if (!f) return -1;
        g_file = f;
    }
    return 0;
}

void log_close(void) {
    plat_lock(&g_mu);
    if (g_file) fclose(g_file);
    g_file = NULL;
    plat_unlock(&g_mu);
}

int log_level_parse(const char *s) {
    if (!strcmp(s, "debug")) return LOG_DEBUG;
    if (!strcmp(s, "info")) return LOG_INFO;
    if (!strcmp(s, "warn") || !strcmp(s, "warning")) return LOG_WARN;
    if (!strcmp(s, "error")) return LOG_ERROR;
    return -1;
}

/* log_quote's ring: 8 values of this thread, each in memory that grows to fit (a value is never cut), freed
 * when the thread ends */
typedef struct quote_ring {
    char *buf[8];
    size_t cap[8];
    int k;
} quote_ring;

#if defined(_WIN32)
static DWORD g_ring_key = FLS_OUT_OF_INDEXES;
static INIT_ONCE g_ring_once = INIT_ONCE_STATIC_INIT;
static void WINAPI ring_free(void *p) {
#else
static pthread_key_t g_ring_key;
static pthread_once_t g_ring_once = PTHREAD_ONCE_INIT;
static void ring_free(void *p) {
#endif
    quote_ring *r = p;
    int i;
    if (!r) return;
    for (i = 0; i < 8; i++) free(r->buf[i]);
    free(r);
}
#if defined(_WIN32)
static BOOL CALLBACK ring_init(PINIT_ONCE o, PVOID a, PVOID *c) {
    (void)o, (void)a, (void)c;
    g_ring_key = FlsAlloc(ring_free);
    return TRUE;
}
#else
static void ring_init(void) { (void)pthread_key_create(&g_ring_key, ring_free); }
#endif

static quote_ring *ring_get(void) {
    quote_ring *r;
#if defined(_WIN32)
    InitOnceExecuteOnce(&g_ring_once, ring_init, NULL, NULL);
    if (g_ring_key == FLS_OUT_OF_INDEXES) return NULL;
    if ((r = FlsGetValue(g_ring_key)) == NULL && (r = calloc(1, sizeof *r)) != NULL && !FlsSetValue(g_ring_key, r)) {
#else
    pthread_once(&g_ring_once, ring_init);
    if ((r = pthread_getspecific(g_ring_key)) == NULL && (r = calloc(1, sizeof *r)) != NULL &&
        pthread_setspecific(g_ring_key, r)) {
#endif
        free(r);
        r = NULL;
    }
    return r;
}

static const char *log_quote_valid(const char *s);

/* (round 6a) a value of a log line is valid UTF-8: text a model made or a file held (a BPE sample cut inside a
 * character, a dataset's name) with each bad sequence as U+FFFD, as on the wire */
const char *log_quote(const char *s) {
    nmzp_buf fixed;
    const char *q;
    if (!s || nmzp_utf8_valid(s, strlen(s))) return log_quote_valid(s);
    nmzp_buf_init(&fixed);
    nmzp_utf8_fix(&fixed, s, strlen(s));
    nmzp_buf_add(&fixed, "", 1); /* (its NUL) */
    q = log_quote_valid(fixed.oom ? "(out of memory)" : fixed.data);
    if (q == fixed.data) q = "(out of memory)"; /* (a plain value returned as it was: never the buffer freed here) */
    nmzp_buf_free(&fixed);
    return q;
}

static const char *log_quote_valid(const char *s) {
    quote_ring *r = ring_get();
    char *o;
    size_t i, w = 0, need = 3;
    int plain = s && *s, k;
    if (!s) s = "";
    for (i = 0; s[i]; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c <= ' ' || c == '"' || c == '=' || c == '\\') plain = 0;
        need += c == '"' || c == '\\' || c == '\n' ? 2 : 1;
    }
    if (!r) return plain ? s : "\"(out of memory)\"";
    k = r->k = (r->k + 1) % 8;
    if (r->cap[k] < need) {
        char *nb = realloc(r->buf[k], need);
        if (!nb) return plain ? s : "\"(out of memory)\"";
        r->buf[k] = nb;
        r->cap[k] = need;
    }
    o = r->buf[k];
    if (plain) {
        memcpy(o, s, i + 1);
        return o;
    }
    o[w++] = '"';
    for (i = 0; s[i]; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') o[w++] = '\\', o[w++] = (char)c;
        else if (c == '\n') o[w++] = '\\', o[w++] = 'n';
        else if (c < ' ') o[w++] = '?';
        else o[w++] = (char)c;
    }
    o[w++] = '"';
    o[w] = '\0';
    return o;
}

void log_line(int level, const char *event, const char *fmt, ...) {
    static const char *const names[] = {"debug", "info", "warn", "error"};
    char ts[32], small[2048], *body = small;
    va_list ap;
    FILE *f;
    int len;
    if (level < g_level) return;
    nmzp_time_rfc3339(nmzp_now(), ts);
    va_start(ap, fmt);
    len = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (len >= (int)sizeof small) { /* a longer line: whole, in memory of its own */
        if ((body = malloc((size_t)len + 1)) != NULL) {
            va_start(ap, fmt);
            vsnprintf(body, (size_t)len + 1, fmt, ap);
            va_end(ap);
        } else {
            body = small; /* out of memory: the line as far as it fits */
        }
    }
    plat_lock(&g_mu);
    f = g_file ? g_file : stderr;
    fprintf(f, "ts=%s level=%s event=%s%s%s\n", ts, names[level], event, body[0] ? " " : "", body);
    fflush(f);
    plat_unlock(&g_mu);
    if (body != small) free(body);
}
