/* derive.c — datasets.derive: a NEW dataset made on the server from an existing CSV
 * dataset and a column file sent with the request. Both have a header line;
 * each column of the file replaces the dataset's column of the same name, or
 * is added after the last one. Row counts must match. The old dataset is not
 * touched: the new one is its own file, with its own SHA-256.
 *
 * The join is textual: every field is written as it was read (quotes and
 * all), so numbers keep their digits; a field is split on commas outside
 * double quotes ("" inside quotes is a quote). */
#include <limits.h>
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

/* the fields of a line: start and length of each (f NULL: only counted), at most max; the count, or -1 for more
 * than max */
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
        if (f) {
            f[k].p = l->p + start;
            f[k].n = i - start;
        }
        k++;
        if (i >= l->n) break;
        i++; /* the comma */
    }
    return k;
}

/* a header field's name: without spaces around it and without its quotes (2.3.0: in place, whole; it was copied
 * into 255 bytes, so two long names alike in their first 255 were one) */
static csv_line name_of(const csv_line *f) {
    size_t a = 0, b = f->n;
    csv_line r;
    while (a < b && (f->p[a] == ' ' || f->p[a] == '\t')) a++;
    while (b > a && (f->p[b - 1] == ' ' || f->p[b - 1] == '\t')) b--;
    if (b - a >= 2 && f->p[a] == '"' && f->p[b - 1] == '"') a++, b--;
    r.p = f->p + a;
    r.n = b - a;
    return r;
}

static int same_name(csv_line x, csv_line y) { return x.n == y.n && !memcmp(x.p, y.p, x.n); }

/* 1 when every field of the line reads as a number: a data row, not a header (-1: out of memory) */
static int numeric_line(const csv_line *f, int n) {
    int k;
    for (k = 0; k < n; k++) {
        csv_line v = name_of(&f[k]);
        char small[64], *b = v.n < sizeof small ? small : malloc(v.n + 1), *end;
        int num;
        if (!v.n) continue;
        if (!b) return -1;
        memcpy(b, v.p, v.n);
        b[v.n] = '\0'; /* (2.3.0) the field whole: a long one was judged by its first 63 bytes */
        strtod(b, &end);
        num = !*end && !memchr(v.p, '\0', v.n);
        if (b != small) free(b);
        if (!num) return 0;
    }
    return 1;
}

static int put(nmzp_buf *o, const void *p, size_t n) { return nmzp_buf_add(o, p, n) == 0; }

int derive_csv(const char *base, size_t bn, const char *cols, size_t cn, nmzp_buf *out, nmzp_mw *w, long long *rows,
               api_error *e) {
    size_t nb = 0, nc = 0, r;
    csv_line *B = lines_of(base, bn, &nb), *C = lines_of(cols, cn, &nc);
    csv_line *bf = NULL, *cf = NULL; /* (2.3.0) as many columns as the headers have: there were at most 4096 */
    int nbh = 0, nch = 0, k, *where = NULL, n_out, rc = -1, nb_num, nc_num;
    csv_line name, other;
    if (!B || !C) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    if (nb < 1 || nc < 1) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s is empty", nb < 1 ? "the dataset" : "the column file");
        goto out;
    }
    nbh = fields_of(&B[0], NULL, INT_MAX);
    nch = fields_of(&C[0], NULL, INT_MAX);
    if (nbh < 0 || nch < 0 || nbh > INT_MAX - nch) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "more than %d columns", INT_MAX);
        goto out;
    }
    if (!(bf = malloc((size_t)nbh * sizeof *bf)) || !(cf = malloc((size_t)nch * sizeof *cf))) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    fields_of(&B[0], bf, nbh);
    fields_of(&C[0], cf, nch);
    nb_num = numeric_line(bf, nbh);
    nc_num = numeric_line(cf, nch);
    if (nb_num < 0 || nc_num < 0) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    if (nb_num || nc_num) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s has no header line: columns are added or replaced by name",
                 nb_num ? "the dataset" : "the column file");
        goto out;
    }
    if (nb != nc) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "the column file has %llu row(s), the dataset %llu: they must match",
                 (unsigned long long)(nc - 1), (unsigned long long)(nb - 1));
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
        name = name_of(&cf[k]);
        for (dup = 0; dup < k; dup++) {
            other = name_of(&cf[dup]);
            if (same_name(name, other)) break;
        }
        if (!name.n || dup < k) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "column %d of the column file has %s name", k + 1, name.n ? "a repeated" : "no");
            goto out;
        }
        where[k] = -1;
        for (j = 0; j < nbh; j++) {
            other = name_of(&bf[j]);
            if (same_name(name, other)) where[k] = j;
        }
        if (where[k] >= 0) nmzp_mw_strn(w, name.p, name.n);
        else where[k] = n_out++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "added");
    nmzp_mw_arr(w);
    for (k = 0; k < nch; k++)
        if (where[k] >= nbh) {
            name = name_of(&cf[k]);
            nmzp_mw_strn(w, name.p, name.n);
        }
    nmzp_mw_end_arr(w);
    for (r = 0; r < nb; r++) {
        int fb = fields_of(&B[r], bf, nbh), fc = fields_of(&C[r], cf, nch), j;
        if (fb < 0) fb = fields_of(&B[r], NULL, INT_MAX); /* more than its header: counted for the message */
        if (fc < 0) fc = fields_of(&C[r], NULL, INT_MAX);
        if (fb != nbh || fc != nch) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "line %llu of %s has %d field(s), its header %d", (unsigned long long)r + 1,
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
