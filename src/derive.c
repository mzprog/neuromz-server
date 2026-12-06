/* derive.c — datasets.derive: a NEW dataset made on the server from an existing CSV
 * dataset and a column file sent with the request. Both have a header line;
 * each column of the file replaces the dataset's column of the same name, or
 * is added after the last one. Row counts must match. The old dataset is not
 * touched: the new one is its own file, with its own SHA-256.
 *
 * The join is textual: every field is written as it was read (quotes and
 * all), so numbers keep their digits; a field is split on commas outside
 * double quotes ("" inside quotes is a quote). */
#include <stdlib.h>
#include <string.h>

#include "server.h"

typedef struct csv_line {
    const char *p;
    size_t n;
} csv_line;

/* the lines of text (\n or \r\n; a last empty line ignored) */
static csv_line *lines_of(const char *s, size_t n, size_t *count) {
    size_t cap = 1024, k = 0, i = 0;
    csv_line *L = malloc(cap * sizeof *L);
    if (!L) return NULL;
    while (i < n) {
        const char *nl = memchr(s + i, '\n', n - i);
        size_t end = nl ? (size_t)(nl - s) : n, len = end - i;
        if (len && s[i + len - 1] == '\r') len--;
        if (k == cap) {
            csv_line *t = realloc(L, (cap *= 2) * sizeof *L);
            if (!t) {
                free(L);
                return NULL;
            }
            L = t;
        }
        L[k].p = s + i;
        L[k].n = len;
        k++;
        i = nl ? end + 1 : n;
    }
    while (k && L[k - 1].n == 0) k--;
    *count = k;
    return L;
}

/* the fields of a line: start and length of each, at most max; the count, or -1 for more than max */
static int fields_of(const csv_line *l, csv_line *f, int max) {
    size_t i = 0;
    int k = 0;
    for (;;) {
        size_t start = i;
        int q = 0;
        while (i < l->n && (q || l->p[i] != ',')) {
            if (l->p[i] == '"') q = !q;
            i++;
        }
        if (k == max) return -1;
        f[k].p = l->p + start;
        f[k].n = i - start;
        k++;
        if (i >= l->n) break;
        i++; /* the comma */
    }
    return k;
}

/* a header field's name: without spaces around it and without its quotes */
static void name_of(const csv_line *f, char *out, size_t n) {
    size_t a = 0, b = f->n;
    while (a < b && (f->p[a] == ' ' || f->p[a] == '\t')) a++;
    while (b > a && (f->p[b - 1] == ' ' || f->p[b - 1] == '\t')) b--;
    if (b - a >= 2 && f->p[a] == '"' && f->p[b - 1] == '"') a++, b--;
    snprintf(out, n, "%.*s", (int)(b - a < n - 1 ? b - a : n - 1), f->p + a);
}

/* 1 when every field of the line reads as a number: a data row, not a header */
static int numeric_line(const csv_line *f, int n) {
    int k;
    for (k = 0; k < n; k++) {
        char b[64], *end;
        name_of(&f[k], b, sizeof b);
        if (!b[0]) continue;
        strtod(b, &end);
        if (*end) return 0;
    }
    return 1;
}

#define MAX_COLS 4096

static int put(nmzp_buf *o, const void *p, size_t n) { return nmzp_buf_add(o, p, n) == 0; }

int derive_csv(const char *base, size_t bn, const char *cols, size_t cn, nmzp_buf *out, nmzp_mw *w, long long *rows,
               api_error *e) {
    size_t nb = 0, nc = 0, r;
    csv_line *B = lines_of(base, bn, &nb), *C = lines_of(cols, cn, &nc);
    csv_line *bf = malloc(MAX_COLS * sizeof *bf), *cf = malloc(MAX_COLS * sizeof *cf);
    int nbh, nch, k, *where = NULL, n_out, rc = -1;
    char name[256], other[256];
    if (!B || !C || !bf || !cf) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    if (nb < 1 || nc < 1) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s is empty", nb < 1 ? "the dataset" : "the column file");
        goto out;
    }
    nbh = fields_of(&B[0], bf, MAX_COLS);
    nch = fields_of(&C[0], cf, MAX_COLS);
    if (nbh < 0 || nch < 0) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "more than %d columns", MAX_COLS);
        goto out;
    }
    if (numeric_line(bf, nbh) || numeric_line(cf, nch)) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s has no header line: columns are added or replaced by name",
                 numeric_line(bf, nbh) ? "the dataset" : "the column file");
        goto out;
    }
    if (nb != nc) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "the column file has %lu row(s), the dataset %lu: they must match",
                 (unsigned long)(nc - 1), (unsigned long)(nb - 1));
        goto out;
    }
    /* where each column of the file goes: a column of the dataset (replaced) or a new one at the end */
    if (!(where = malloc((size_t)nch * sizeof *where))) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    n_out = nbh;
    nmzp_mw_key(w, "replaced");
    nmzp_mw_arr(w);
    for (k = 0; k < nch; k++) {
        int j, dup;
        name_of(&cf[k], name, sizeof name);
        for (dup = 0; dup < k; dup++) {
            name_of(&cf[dup], other, sizeof other);
            if (!strcmp(name, other)) break;
        }
        if (!name[0] || dup < k) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "column %d of the column file has %s name", k + 1, name[0] ? "a repeated" : "no");
            goto out;
        }
        where[k] = -1;
        for (j = 0; j < nbh; j++) {
            name_of(&bf[j], other, sizeof other);
            if (!strcmp(name, other)) where[k] = j;
        }
        if (where[k] >= 0) nmzp_mw_str(w, name);
        else where[k] = n_out++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "added");
    nmzp_mw_arr(w);
    for (k = 0; k < nch; k++)
        if (where[k] >= nbh) {
            name_of(&cf[k], name, sizeof name);
            nmzp_mw_str(w, name);
        }
    nmzp_mw_end_arr(w);
    if (n_out > MAX_COLS) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "more than %d columns", MAX_COLS);
        goto out;
    }
    for (r = 0; r < nb; r++) {
        int fb = fields_of(&B[r], bf, MAX_COLS), fc = fields_of(&C[r], cf, MAX_COLS), j;
        if (fb != nbh || fc != nch) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "line %lu of %s has %d field(s), its header %d", (unsigned long)r + 1,
                     fb != nbh ? "the dataset" : "the column file", fb != nbh ? fb : fc, fb != nbh ? nbh : nch);
            goto out;
        }
        for (j = 0; j < n_out; j++) {
            const csv_line *f = j < nbh ? &bf[j] : NULL;
            for (k = 0; k < nch; k++)
                if (where[k] == j) f = &cf[k];
            if ((j && !put(out, ",", 1)) || (f && f->n && !put(out, f->p, f->n))) {
                api_fail(e, NMZP_E_INTERNAL, "out of memory");
                goto out;
            }
        }
        if (!put(out, "\n", 1)) {
            api_fail(e, NMZP_E_INTERNAL, "out of memory");
            goto out;
        }
    }
    *rows = (long long)nb - 1;
    rc = 0;
out:
    free(B);
    free(C);
    free(bf);
    free(cf);
    free(where);
    return rc;
}
