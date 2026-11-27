/* log.c — logfmt lines, serialised by a lock, flushed at once. */
#include "log.h"

#include <stdarg.h>
#include <stdio.h>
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

const char *log_quote(const char *s) {
    static NMZS_TLS char ring[8][512];
    static NMZS_TLS int k;
    char *o;
    size_t i, w = 0;
    int plain = s && *s;
    if (!s) s = "";
    for (i = 0; s[i] && plain; i++)
        if ((unsigned char)s[i] <= ' ' || s[i] == '"' || s[i] == '=' || s[i] == '\\') plain = 0;
    k = (k + 1) % 8;
    o = ring[k];
    if (plain) {
        snprintf(o, sizeof ring[k], "%s", s);
        return o;
    }
    o[w++] = '"';
    for (i = 0; s[i] && w < sizeof ring[k] - 4; i++) {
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
    char ts[32], body[2048];
    va_list ap;
    FILE *f;
    if (level < g_level) return;
    nmzp_time_rfc3339(nmzp_now(), ts);
    va_start(ap, fmt);
    vsnprintf(body, sizeof body, fmt, ap);
    va_end(ap);
    plat_lock(&g_mu);
    f = g_file ? g_file : stderr;
    fprintf(f, "ts=%s level=%s event=%s%s%s\n", ts, names[level], event, body[0] ? " " : "", body);
    fflush(f);
    plat_unlock(&g_mu);
}
