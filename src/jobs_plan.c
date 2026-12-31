/*
 * Training plans (jobs.train "stages", "split"; capability train-plans).
 *
 * A plan trains one model on its data in stages: each stage a training job on the model, queued behind the one
 * before, so that it starts from that one's weights; together they are a batch. "stages": a stage for each dataset;
 * "split": the datasets are cut into parts within [jobs] split_mb and split_rows (text at line ends, CSV by rows with
 * its header in every part), and a stage takes as many parts in a row as fit within those limits (with "stages" too:
 * never two datasets in one). Data that fits in one stage is one job, as without a plan.
 *
 * (2.3.0's round 5e: split-on-demand) The plan only finds the cut points: each stage's part (one a dataset, the parts
 * it takes in a row made one) is cut from its dataset just before the stage reads it, and deleted once it is read, so
 * that a dataset takes its own size and one part on the disk. A plan made before keeps its parts, datasets NAME.p01
 * ..., as they are.
 *
 * The stages share one learning-rate schedule: the warmup at the start of the plan, the decay over all of its
 * updates to the end of the last stage. Each stage has its share of it (nmz_train_opts schedule_from and
 * schedule_span), by the size of its data. Each stage saves its result as MODEL@stageN, N counting on from the
 * model's last stage (a second plan goes on at 61 after 60), or under the request's "labels"; "as" names the last
 * stage's (the plan's result), as it names a job's.
 */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jobs_internal.h"

static plat_mutex g_plan_mu = PLAT_MUTEX_INIT; /* one plan at a time: its stage numbers */

typedef struct piece {
    char name[NAME_N];   /* the dataset it trains on: a part, or the dataset itself */
    long long bytes; /* its size */
    long long rows;  /* CSV: its rows (the header not counted); text: 0 */
    int source;      /* its dataset in the request's list */
    /* (round 5e: split-on-demand) a part: cut from its dataset when its stage runs, its header's bytes (the file's
     * first) then seg bytes from offset; its content's SHA-256 */
    int cut;
    long long offset, seg, header;
    char sha[65];
} piece;

typedef struct source {
    char name[NAME_N];
    char format[16];
    long long bytes, rows;
    int parts; /* 1: trained whole */
    char sha[65]; /* (round 5e) its content, when it is cut */
} source;

typedef struct plan {
    piece *p;
    int n, cap;
    source *s;
    int n_s;
} plan;

static int add_piece(plan *pl, const char *name, long long bytes, long long rows, int src, api_error *e);

/* (round 5e) a part found by its cut points: from offset, seg bytes, after the file's header bytes */
static int add_cut(plan *pl, long long offset, long long seg, long long header, long long rows, int src, api_error *e) {
    if (add_piece(pl, "", header + seg, rows, src, e)) return -1;
    pl->p[pl->n - 1].cut = 1;
    pl->p[pl->n - 1].offset = offset;
    pl->p[pl->n - 1].seg = seg;
    pl->p[pl->n - 1].header = header;
    return 0;
}

static int add_piece(plan *pl, const char *name, long long bytes, long long rows, int src, api_error *e) {
    if (pl->n == pl->cap) {
        int cap = pl->cap ? pl->cap * 2 : 16;
        piece *np = realloc(pl->p, (size_t)cap * sizeof *np);
        if (!np) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        pl->p = np;
        pl->cap = cap;
    }
    if (strlen(name) >= sizeof pl->p[pl->n].name) return api_fail(e, NMZP_E_INVALID_NAME, "'%s' is not a valid dataset name", name);
    memset(&pl->p[pl->n], 0, sizeof pl->p[pl->n]);
    strcpy(pl->p[pl->n].name, name); /* (checked: it fits) */
    pl->p[pl->n].bytes = bytes;
    pl->p[pl->n].rows = rows;
    pl->p[pl->n].source = src;
    pl->n++;
    return 0;
}

/* a CSV field is a number (the library's rule: what strtod reads whole, spaces around it allowed) */
static int field_number(const char *p, size_t n) {
    char small[64], *buf, *end;
    int r;
    while (n && (*p == ' ' || *p == '\t')) p++, n--;
    while (n && (p[n - 1] == ' ' || p[n - 1] == '\t' || p[n - 1] == '\r')) n--;
    if (!n) return 0;
    /* (2.3.0's round 5d: a field of any length; one of 64 bytes or more was never a number) */
    if (!(buf = n < sizeof small ? small : malloc(n + 1))) return 0;
    memcpy(buf, p, n);
    buf[n] = '\0';
    errno = 0;
    strtod(buf, &end);
    r = *end == '\0';
    if (buf != small) free(buf);
    return r;
}

/* is a CSV's first line a header, by the library's auto rule: a first row of no numbers at all, or a field that is
 * no number above one that is (a numeric column's name) */
static int csv_header(const char *l1, size_t n1, const char *l2, size_t n2) {
    int all = 1, any = 0;
    size_t a = 0, b = 0;
    for (;;) {
        size_t ea = a, eb = b;
        int num1;
        while (ea < n1 && l1[ea] != ',') ea++;
        while (eb < n2 && l2[eb] != ',') eb++;
        num1 = field_number(l1 + a, ea - a);
        all &= !num1;
        if (!num1 && b < n2 && field_number(l2 + b, eb - b)) any = 1;
        if (ea >= n1) break;
        a = ea + 1;
        b = eb < n2 ? eb + 1 : n2;
    }
    return all || any;
}

/* a growing text: bytes added at its end, NUL-terminated (2.3.0: the plan's lines and header, whole) */
typedef struct gtext {
    char *p;
    size_t n, cap;
} gtext;

static int gtext_add(gtext *t, const void *p, size_t n) {
    if (n >= SIZE_MAX - t->n) return -1;
    if (t->n + n + 1 > t->cap) {
        size_t nc = t->cap ? t->cap : 256;
        char *np;
        while (nc < t->n + n + 1) nc = nc > SIZE_MAX / 2 ? t->n + n + 1 : nc * 2;
        if (!(np = realloc(t->p, nc))) return -1;
        t->p = np;
        t->cap = nc;
    }
    memcpy(t->p + t->n, p, n);
    t->n += n;
    t->p[t->n] = '\0';
    return 0;
}

/* the lines of a file: its rows (CSV), and the first two, whole (for the header rule): -1 unread, -2 out of memory */
static int count_lines(const char *path, long long *lines, gtext *l1, gtext *l2) {
    FILE *f = plat_fopen(path, "rb");
    char buf[65536];
    size_t got, i;
    long long n = 0;
    int last = '\n';
    if (!f) return -1;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) {
        for (i = 0; n < 2 && i < got; i++) { /* the first two lines */
            if (buf[i] == '\n') n++;
            else if (gtext_add(n == 0 ? l1 : l2, buf + i, 1)) {
                fclose(f);
                return -2;
            }
        }
        for (; i < got; i++) n += buf[i] == '\n';
        last = (unsigned char)buf[got - 1];
    }
    fclose(f);
    *lines = n + (last != '\n'); /* a last line without its end counts */
    return 0;
}

/* (round 5e: split-on-demand) the dataset's cut points for k parts of about equal size (and rows): text at line
 * ends (with no line end in reach, at a character's start), CSV by rows with its header in every part. Nothing is
 * written: each part is cut from the dataset when its stage runs (store_parts_cut). It was cut into datasets
 * NAME.p01 ... at once, every part kept beside the dataset */
static int cut(plan *pl, int si, const char *path, int k, int header, api_error *e) {
    source *s = &pl->s[si];
    int csv = !strcmp(s->format, "csv"), part = 0;
    long long want_b = (s->bytes + k - 1) / k, want_r = csv && s->rows > 0 ? (s->rows - header + k - 1) / k : 0;
    long long pb = 0, pr = 0, base = 0, start = 0;
    long long head = 0; /* the header's bytes (the file's first) */
    FILE *in = plat_fopen(path, "rb");
    unsigned char buf[65536];
    size_t got, i, from;
    int at_line_start = 1, in_header = csv && header, r = 0, open = 0;
    if (!in) return api_fail(e, NMZP_E_INTERNAL, "dataset %s: its file cannot be read", s->name);
#define OPEN_PART(at)                                                                                                  \
    do {                                                                                                               \
        open = 1;                                                                                                      \
        start = (at);                                                                                                  \
        pb = head;                                                                                                     \
        pr = 0;                                                                                                        \
    } while (0)
#define CLOSE_PART()                                                                                                   \
    do {                                                                                                               \
        open = 0;                                                                                                      \
        part++;                                                                                                        \
        if (add_cut(pl, start, pb - head, head, pr, si, e)) {                                                          \
            r = -1;                                                                                                    \
            goto done;                                                                                                 \
        }                                                                                                              \
    } while (0)
    while ((got = fread(buf, 1, sizeof buf, in)) > 0) {
        for (from = 0, i = 0; i < got; i++) {
            int nl = buf[i] == '\n';
            if (in_header) { /* the header: at the start of every part */
                head++;
                if (nl) {
                    in_header = 0;
                    from = i + 1;
                }
                continue;
            }
            /* a part ends at a line's end once it has its share; text with no line end in reach: at a character's
             * start, at the limit's size (a byte that does not continue UTF-8) */
            if (!open) {
                OPEN_PART(base + (long long)i);
                from = i;
            }
            if (!nl && !csv && pb + (long long)(i - from) >= want_b + want_b / 2 && (buf[i] & 0xC0) != 0x80 &&
                part + 1 < k) {
                pb += (long long)(i - from);
                CLOSE_PART();
                OPEN_PART(base + (long long)i);
                from = i;
            }
            at_line_start = nl;
            if (nl) {
                pr++;
                if (part + 1 < k && (pb + (long long)(i + 1 - from) >= want_b || (want_r > 0 && pr >= want_r))) {
                    pb += (long long)(i + 1 - from);
                    CLOSE_PART();
                    from = i + 1;
                }
            }
        }
        if (open && got > from) pb += (long long)(got - from);
        base += (long long)got;
    }
    if (ferror(in)) {
        r = api_fail(e, NMZP_E_INTERNAL, "dataset %s: its file cannot be read", s->name);
        goto done;
    }
    if (open) {
        if (!at_line_start) pr++; /* the last line, without its end */
        CLOSE_PART();
    }
    s->parts = part;
done:
#undef OPEN_PART
#undef CLOSE_PART
    fclose(in);
    return r;
}

/* (round 5e) a part's SHA-256: its header (the file's first bytes), then its bytes from offset */
static int part_sha(const char *path, const piece *p, char out[65]) {
    FILE *in = plat_fopen(path, "rb");
    unsigned char buf[65536], dig[32];
    nmzp_sha256 h;
    long long left;
    int bad = 0;
    if (!in) return -1;
    nmzp_sha256_init(&h);
    for (left = p->header; left > 0 && !bad;) {
        size_t got = fread(buf, 1, left < (long long)sizeof buf ? (size_t)left : sizeof buf, in);
        if (!got) bad = 1;
        nmzp_sha256_update(&h, buf, got);
        left -= (long long)got;
    }
    if (!bad && plat_fseek64(in, p->offset)) bad = 1;
    for (left = p->seg; left > 0 && !bad;) {
        size_t got = fread(buf, 1, left < (long long)sizeof buf ? (size_t)left : sizeof buf, in);
        if (!got) bad = 1;
        nmzp_sha256_update(&h, buf, got);
        left -= (long long)got;
    }
    fclose(in);
    if (bad) return -1;
    nmzp_sha256_final(&h, dig);
    nmzp_hex(dig, 32, out);
    return 0;
}

/* split_mb in bytes (2.3.0: any; past what a long long holds, as much as it holds) */
static long long split_bytes(void) {
    int64_t mb = g_srv.cfg.split_mb;
    return mb <= 0 ? 0 : mb > (LLONG_MAX >> 20) ? LLONG_MAX : (long long)mb << 20;
}

/* each dataset: whole, or (split) cut into the parts the limits ask for */
static int pieces(const char *project, char (*sets)[NAME_N], int n_sets, int split, int header, plan *pl,
                  api_error *e) {
    long long lb = split_bytes(), lr = g_srv.cfg.split_rows;
    int k;
    if (!(pl->s = calloc((size_t)n_sets, sizeof *pl->s))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    pl->n_s = n_sets;
    for (k = 0; k < n_sets; k++) {
        source *s = &pl->s[k];
        char path[CFG_PATH], labels[CFG_PATH];
        int csv, text, hdr = 0;
        long long parts = 1;
        snprintf(s->name, sizeof s->name, "%s", sets[k]);
        if (store_dataset_files(project, sets[k], path, sizeof path, s->format, sizeof s->format, labels, sizeof labels, e))
            return -1;
        s->bytes = plat_file_size(path);
        s->parts = 1;
        csv = !strcmp(s->format, "csv");
        text = !strcmp(s->format, "text");
        if (split && csv) { /* its rows, and whether its first line is a header (the request's, or the auto rule's) */
            gtext l1 = {NULL, 0, 0}, l2 = {NULL, 0, 0};
            int cr = count_lines(path, &s->rows, &l1, &l2);
            if (!cr) hdr = header >= 0 ? header : csv_header(l1.p ? l1.p : "", l1.n, l2.p ? l2.p : "", l2.n);
            free(l1.p);
            free(l2.p);
            if (cr == -2) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
            if (cr) return api_fail(e, NMZP_E_INTERNAL, "dataset %s: its file cannot be read", s->name);
            s->rows -= hdr;
        }
        if (split && (csv || text)) { /* (.nmzd and IDX images train whole) */
            if (lb > 0 && s->bytes > lb) parts = (s->bytes + lb - 1) / lb;
            if (csv && lr > 0 && s->rows > lr && (s->rows + lr - 1) / lr > parts) parts = (s->rows + lr - 1) / lr;
        }
        if (parts > INT_MAX) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "dataset %s: %lld parts is too many (split_mb, "
                                             "split_rows)", s->name, parts);
        if (parts > 1) { /* (round 5e: nothing written now; no room is taken but a part's, when its stage runs) */
            if (cut(pl, k, path, (int)parts, hdr, e)) return -1;
        } else if (add_piece(pl, s->name, s->bytes, s->rows, k, e)) {
            return -1;
        }
    }
    return 0;
}

/* the stages: a new one at each dataset (stages) and where the limits would be passed (split); each piece's stage */
static int stage_of(const plan *pl, int stages, int split, int *of) {
    long long lb = split_bytes(), lr = g_srv.cfg.split_rows, b = 0, r = 0;
    int k, n = 0;
    for (k = 0; k < pl->n; k++) {
        const piece *p = &pl->p[k];
        int fresh = k == 0 || (stages && p->source != pl->p[k - 1].source) ||
                    (split && ((lb > 0 && b + p->bytes > lb) || (lr > 0 && r + p->rows > lr)));
        if (fresh) {
            n++;
            b = r = 0;
        }
        b += p->bytes;
        r += p->rows;
        of[k] = n - 1;
    }
    return n;
}

/* (round 5e) the parts a stage takes in a row from one dataset made one part, a dataset trained by one stage whole
 * (not cut), each part named NAME.p01 ... and its content's SHA-256 found; of follows */
static int merge_cuts(const char *project, plan *pl, int *of, api_error *e) {
    int k, m = 0, si;
    for (k = 0; k < pl->n; k++) {
        piece *p = &pl->p[k], *q = m ? &pl->p[m - 1] : NULL;
        if (p->cut && q && q->cut && q->source == p->source && of[m - 1] == of[k] && q->offset + q->seg == p->offset) {
            q->seg += p->seg;
            q->bytes += p->seg;
            q->rows += p->rows;
            continue;
        }
        if (m != k) {
            pl->p[m] = *p;
            of[m] = of[k];
        }
        m++;
    }
    pl->n = m;
    for (si = 0; si < pl->n_s; si++) {
        source *s = &pl->s[si];
        int c = 0, digits = 2, part = 0;
        long long d10;
        char path[CFG_PATH], fmt[16], src_sha[65] = "";
        for (k = 0; k < pl->n; k++) c += pl->p[k].cut && pl->p[k].source == si;
        if (!c) continue;
        s->parts = c;
        if (c == 1) { /* one stage takes it all: trained whole */
            for (k = 0; k < pl->n; k++)
                if (pl->p[k].cut && pl->p[k].source == si) {
                    pl->p[k].cut = 0;
                    snprintf(pl->p[k].name, sizeof pl->p[k].name, "%s", s->name);
                    pl->p[k].bytes = s->bytes;
                }
            continue;
        }
        for (d10 = 100; d10 <= c; d10 *= 10) digits++; /* NAME.p01 .. NAME.p99, then .p001 ... */
        if (store_dataset_files(project, s->name, path, sizeof path, fmt, sizeof fmt, NULL, 0, e) ||
            store_dataset_sha(project, s->name, src_sha))
            return -1;
        for (k = 0; k < pl->n; k++) {
            piece *p = &pl->p[k];
            if (!p->cut || p->source != si) continue;
            if (snprintf(p->name, sizeof p->name, "%s.p%0*d", s->name, digits, ++part) >= (int)sizeof p->name)
                return api_fail(e, NMZP_E_INVALID_ARGUMENT, "dataset %s: its name is too long to name its parts", s->name);
            if (part_sha(path, p, p->sha))
                return api_fail(e, NMZP_E_INTERNAL, "dataset %s: its file cannot be read", s->name);
        }
        snprintf(s->sha, sizeof s->sha, "%s", src_sha);
    }
    return 0;
}

/* the number the plan's first stage has: after the model's last MODEL@stageN, and after that of any job still to come
 * on the model that will save one (lock held: g_mu) */
static int stage_base(const char *project, const char *model) {
    int base = store_model_stage_max(project, model);
    job *j;
    for (j = g_jobs; j; j = j->next) {
        const char *v = j->as + 5;
        char *end;
        int64_t k;
        if (strcmp(j->project, project) || strcmp(j->model, model) || (!WAITING(j) && !WORKING(j)) ||
            strncmp(j->as, "stage", 5) || !*v)
            continue;
        k = strtol(v, &end, 10);
        if (!*end && k > base && k <= INT_MAX) base = (int)k;
    }
    return base;
}

/* stage k's request: the plan's, its datasets, its version's label, the batch and its place in the plan */
static nmzp_val *stage_request(const nmzp_val *req, const plan *pl, const int *of, int k, int n, const char *model,
                               int first, const char *label, const char *bid, double from, double span) {
    static const char *const drop[] = {"stages", "split", "dataset", "datasets", "as", "labels", "batch", "stage",
                                       "model", "output_model", NULL};
    nmzp_buf b;
    nmzp_mw w;
    nmzp_val *v = NULL;
    size_t i;
    int d, p;
    nmzp_buf_init(&b);
    nmzp_mw_init(&w, &b);
    nmzp_mw_map(&w);
    for (i = 0; req->type == NMZP_MAP && i < req->n; i++) {
        const char *key = req->items[i]->key;
        int skip = 0;
        for (d = 0; drop[d]; d++) skip |= !strcmp(key, drop[d]);
        if (skip) continue;
        nmzp_mw_key(&w, key);
        nmzp_mw_val(&w, req->items[i]);
    }
    /* the first stage trains the copy (output_model) when asked for one; the others the copy then */
    nmzp_mw_kstr(&w, "model", first || !nmzp_get_str(req, "output_model") ? model : nmzp_get_str(req, "output_model"));
    if (first && nmzp_get_str(req, "output_model")) nmzp_mw_kstr(&w, "output_model", nmzp_get_str(req, "output_model"));
    nmzp_mw_key(&w, "datasets");
    nmzp_mw_arr(&w);
    for (p = 0; p < pl->n; p++)
        if (of[p] == k) nmzp_mw_str(&w, pl->p[p].name);
    nmzp_mw_end_arr(&w);
    if (label[0]) nmzp_mw_kstr(&w, "as", label);
    if (bid[0]) nmzp_mw_kstr(&w, "batch", bid);
    if (n > 1) {
        nmzp_mw_key(&w, "stage");
        nmzp_mw_map(&w);
        nmzp_mw_kint(&w, "k", k + 1);
        nmzp_mw_kint(&w, "n", n);
        nmzp_mw_kfloat(&w, "schedule_from", from);
        nmzp_mw_kfloat(&w, "schedule_span", span);
        for (p = 0, d = 0; p < pl->n; p++) d += of[p] == k && pl->p[p].cut;
        if (d) { /* (round 5e) the parts it cuts when it runs */
            nmzp_mw_key(&w, "parts");
            nmzp_mw_arr(&w);
            for (p = 0; p < pl->n; p++)
                if (of[p] == k && pl->p[p].cut) {
                    const piece *pc = &pl->p[p];
                    nmzp_mw_map(&w);
                    nmzp_mw_kstr(&w, "name", pc->name);
                    nmzp_mw_kstr(&w, "dataset", pl->s[pc->source].name);
                    nmzp_mw_kint(&w, "offset", pc->offset);
                    nmzp_mw_kint(&w, "bytes", pc->seg);
                    nmzp_mw_kint(&w, "header", pc->header);
                    nmzp_mw_kstr(&w, "sha256", pc->sha);
                    nmzp_mw_kstr(&w, "source_sha256", pl->s[pc->source].sha);
                    nmzp_mw_end_map(&w);
                }
            nmzp_mw_end_arr(&w);
        }
        nmzp_mw_end_map(&w);
    }
    nmzp_mw_end_map(&w);
    if (!nmzp_mw_done(&w)) v = nmzp_decode_ex(b.data, b.len, 0, 0, NULL, 0);
    nmzp_buf_free(&b);
    return v;
}

/* the id of the job (or batch) an answer describes */
static int answer_id(const nmzp_buf *b, char *out, size_t n) {
    nmzp_val *v = nmzp_decode_ex(b->data, b->len, 0, 0, NULL, 0);
    const char *id = v ? nmzp_get_str(v, "id") : NULL;
    snprintf(out, n, "%s", id ? id : "");
    nmzp_val_free(v);
    return out[0] ? 0 : -1;
}

int jobs_submit_plan(const char *project, const nmzp_val *req, const user *u, nmzp_mw *w, api_error *e) {
    int stages = 0, split = 0, header = -1, hb, n = 0, k, base = 0, made = 0, r = -1, n_sets = 0, own_batch = 1;
    const char *model = nmzp_get_str(req, "model"), *into = nmzp_get_str(req, "output_model");
    const char *as = nmzp_get_str(req, "as");
    const nmzp_val *labels = nmzp_get(req, "labels");
    char (*sets)[NAME_N] = NULL, bid[32] = "", (*ids)[32] = NULL, (*names)[NAME_N] = NULL;
    int *of = NULL;
    double *from = NULL, *span = NULL;
    long long total = 0;
    plan pl;
    memset(&pl, 0, sizeof pl);
    nmzp_get_bool(req, "stages", &stages);
    nmzp_get_bool(req, "split", &split);
    if (nmzp_get_bool(req, "header", &hb)) header = hb;
    if (!model) return api_fail(e, NMZP_E_BAD_REQUEST, "\"model\" and \"dataset\" are required");
    if (!nmzp_is_nil(nmzp_get(req, "stage")))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"stage\" is the server's, for the stages of a plan it makes");
    if (!nmzp_is_nil(nmzp_get(req, "batch"))) { /* the caller's batch: the stages go in it (else a batch of their own) */
        const char *ub = nmzp_get_str(req, "batch");
        if (!ub || !*ub || strlen(ub) >= sizeof bid) return api_fail(e, NMZP_E_BAD_REQUEST, "\"batch\" is a batch's id");
        snprintf(bid, sizeof bid, "%s", ub);
        own_batch = 0;
    }
    if (as && !nmzp_is_nil(labels))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"labels\" names every stage's version, \"as\" the last one's: not both");
    if (split && !nmzp_is_nil(nmzp_get(req, "limit")))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"limit\" trains on the first rows of the data: it is not split (leave "
                        "out \"split\" or \"limit\")");
    if (!nmzp_is_nil(labels) && (labels->type != NMZP_ARRAY || labels->n < 1))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"labels\" is an array: the version each stage saves, in order");
    if (request_sets(req, &sets, &n_sets, e)) return -1;
    plat_lock(&g_plan_mu);
    if (pieces(project, sets, n_sets, split, header, &pl, e)) goto out;
    if (!(of = calloc((size_t)(pl.n ? pl.n : 1), sizeof *of))) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    n = stage_of(&pl, stages, split, of);
    if (merge_cuts(project, &pl, of, e)) goto out; /* (round 5e) */
    if (!nmzp_is_nil(labels) && (int)labels->n != n) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"labels\": %d for a plan of %d stages", (int)labels->n, n);
        goto out;
    }
    if (!(ids = calloc((size_t)n, sizeof *ids)) || !(names = calloc((size_t)n, sizeof *names)) ||
        !(from = calloc((size_t)n, sizeof *from)) || !(span = calloc((size_t)n, sizeof *span))) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    for (k = 0; k < pl.n; k++) total += pl.p[k].bytes;
    { /* the shares of the schedule, by size: each stage from where the one before ended, the last to its end */
        long long before = 0;
        for (k = 0; k < pl.n; k++) span[of[k]] += total > 0 ? (double)pl.p[k].bytes / (double)total : 1.0 / pl.n;
        for (k = 0; k < n; k++) {
            from[k] = total > 0 ? (double)before / (double)total : (double)k / n;
            if (k == n - 1 || from[k] + span[k] > 1) span[k] = 1 - from[k];
            {
                int p;
                for (p = 0; p < pl.n; p++)
                    if (of[p] == k) before += pl.p[p].bytes;
            }
        }
    }
    { /* (2.3.0) the answer's rows, for a client without wide_sizes: checked before any job or batch is made */
        int p;
        api_size_seen("split_rows", split ? g_srv.cfg.split_rows : 0);
        for (k = 0; k < pl.n_s; k++)
            if (!strcmp(pl.s[k].format, "csv") && split) api_size_seen("rows", pl.s[k].rows);
        for (k = 0; k < n; k++) {
            long long rows = 0;
            for (p = 0; p < pl.n; p++)
                if (of[p] == k) rows += pl.p[p].rows;
            api_size_seen("rows", rows);
        }
        if (api_commit_check(NULL, e)) goto out;
    }
    if (n > 1) { /* its numbers (a label each), and the batch the stages are (unless the caller's) */
        char lab[NAME_N * 3 + 32]; /* (2.3.0) the model's name and two labels whole */
        nmzp_buf sb;
        nmzp_mw sw;
        plat_lock(&g_mu);
        base = into ? 0 : stage_base(project, model);
        plat_unlock(&g_mu);
        if (base > INT_MAX - n) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "model %s: its stages are numbered up to %d already: name them "
                     "(\"labels\")", model, base);
            goto out;
        }
        for (k = 0; k < n; k++) {
            const char *l = nmzp_is_nil(labels) ? NULL : nmzp_str(nmzp_at(labels, (size_t)k));
            /* (2.3.0) any length the file system takes for MODEL@LABEL (each stage's "as" says when it does not; it was
             * at most 24) */
            if (!nmzp_is_nil(labels) && (!l || !nmzp_name_valid(l))) {
                api_fail(e, NMZP_E_BAD_REQUEST, "labels[%d]: a version's label is a name", k);
                goto out;
            }
            if ((l || (as && k == n - 1)) && version_name_check(into ? into : model, l ? l : as, e)) goto out;
            if (l) snprintf(names[k], sizeof names[k], "%s", l);
            else if (as && k == n - 1) snprintf(names[k], sizeof names[k], "%s", as); /* the plan's result */
            else snprintf(names[k], sizeof names[k], "stage%d", base + k + 1);
        }
        snprintf(lab, sizeof lab, "plan: %s, %s ... %s", into ? into : model, names[0], names[n - 1]);
        nmzp_buf_init(&sb);
        nmzp_mw_init(&sw, &sb);
        k = own_batch ? jobs_batch_create(project, lab, n, u, &sw, e) : 0;
        if (!k && own_batch) k = answer_id(&sb, bid, sizeof bid);
        nmzp_buf_free(&sb);
        if (k) goto out;
    } else {
        if (!nmzp_is_nil(labels)) { /* one stage: its label, as a job's */
            const char *l = nmzp_str(nmzp_at(labels, 0));
            if (l && nmzp_name_valid(l) && version_name_check(into ? into : model, l, e)) goto out; /* (fits names) */
            snprintf(names[0], sizeof names[0], "%s", l ? l : "");
        } else {
            if (as && nmzp_name_valid(as) && version_name_check(into ? into : model, as, e)) goto out;
            snprintf(names[0], sizeof names[0], "%s", as ? as : "");
        }
    }
    jobs_plan_making(n > 1); /* (2.3.0) no stage starts before the plan is whole */
    for (k = 0; k < n; k++) {
        nmzp_val *sr = stage_request(req, &pl, of, k, n, model, k == 0, names[k], bid, from[k], span[k]);
        nmzp_buf sb;
        nmzp_mw sw;
        int s;
        if (!sr) {
            api_fail(e, NMZP_E_INTERNAL, "out of memory");
            break;
        }
        nmzp_buf_init(&sb);
        nmzp_mw_init(&sw, &sb);
        s = jobs_submit_type(project, "train", sr, u, &sw, e);
        if (!s) s = answer_id(&sb, ids[k], sizeof ids[k]);
        nmzp_buf_free(&sb);
        nmzp_val_free(sr);
        if (s) break;
        made++;
        plat_test_pause("plan_stage"); /* (tests: the stages made one at a time, as under load) */
    }
    jobs_plan_making(0);
    jobs_plan_made(ids, made); /* (also the stages cancelled below: they may end) */
    if (made < n) { /* the stages made so far are cancelled: the plan is whole or not at all */
        int c;
        for (c = 0; c < made; c++) {
            nmzp_buf sb;
            nmzp_mw sw;
            api_error ce;
            memset(&ce, 0, sizeof ce);
            nmzp_buf_init(&sb);
            nmzp_mw_init(&sw, &sb);
            jobs_cancel(ids[c], u, &sw, &ce);
            nmzp_buf_free(&sb);
            api_error_clear(&ce);
        }
        if (own_batch && bid[0]) { /* and its batch, with them when they ended at once (one started ends by itself) */
            nmzp_buf sb;
            nmzp_mw sw;
            api_error ce;
            memset(&ce, 0, sizeof ce);
            nmzp_buf_init(&sb);
            nmzp_mw_init(&sw, &sb);
            jobs_batch_delete(bid, u, &sw, &ce);
            nmzp_buf_free(&sb);
            api_error_clear(&ce);
        }
        goto out;
    }
    /* the answer: how the data was cut and staged, and the stages' jobs */
    nmzp_mw_map(w);
    nmzp_mw_key(w, "plan");
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "model", into ? into : model);
    nmzp_mw_kint(w, "stages", n);
    nmzp_mw_kstr(w, "batch", bid[0] ? bid : NULL);
    nmzp_mw_kint(w, "split_mb", split ? g_srv.cfg.split_mb : 0);
    api_size(w, "split_rows", split ? g_srv.cfg.split_rows : 0);
    if (split) nmzp_mw_kstr(w, "cut", "per_stage"); /* (round 5e: each part cut when its stage runs, deleted after) */
    nmzp_mw_key(w, "datasets");
    nmzp_mw_arr(w);
    for (k = 0; k < pl.n_s; k++) {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "dataset", pl.s[k].name);
        nmzp_mw_kint(w, "bytes", pl.s[k].bytes);
        if (!strcmp(pl.s[k].format, "csv") && split) api_size(w, "rows", pl.s[k].rows);
        nmzp_mw_kint(w, "parts", pl.s[k].parts);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    for (k = 0; k < n; k++) {
        int p;
        long long b = 0, rows = 0;
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "k", k + 1);
        nmzp_mw_kstr(w, "job", ids[k]);
        nmzp_mw_kstr(w, "label", names[k][0] ? names[k] : NULL);
        if (names[k][0]) { /* (round 6a) the version it saves, whole: MODEL@LABEL (the copy's, with output_model) */
            const char *mm = into ? into : model;
            size_t ml = strlen(mm), ll = strlen(names[k]);
            char *ver = malloc(ml + ll + 2);
            if (ver) {
                memcpy(ver, mm, ml);
                ver[ml] = '@';
                memcpy(ver + ml + 1, names[k], ll + 1);
                nmzp_mw_kstr(w, "version", ver);
                free(ver);
            }
        }
        nmzp_mw_key(w, "datasets");
        nmzp_mw_arr(w);
        for (p = 0; p < pl.n; p++)
            if (of[p] == k) {
                nmzp_mw_str(w, pl.p[p].name);
                b += pl.p[p].bytes;
                rows += pl.p[p].rows;
            }
        nmzp_mw_end_arr(w);
        for (p = 0; p < pl.n && !(of[p] == k && pl.p[p].cut); p++) {
        }
        if (p < pl.n) { /* (round 5e) the parts it cuts when it runs */
            nmzp_mw_key(w, "parts");
            nmzp_mw_arr(w);
            for (p = 0; p < pl.n; p++)
                if (of[p] == k && pl.p[p].cut) {
                    nmzp_mw_map(w);
                    nmzp_mw_kstr(w, "name", pl.p[p].name);
                    nmzp_mw_kstr(w, "dataset", pl.s[pl.p[p].source].name);
                    nmzp_mw_kint(w, "offset", pl.p[p].offset);
                    nmzp_mw_kint(w, "bytes", pl.p[p].bytes);
                    nmzp_mw_end_map(w);
                }
            nmzp_mw_end_arr(w);
        }
        nmzp_mw_kint(w, "bytes", b);
        if (rows) api_size(w, "rows", rows);
        nmzp_mw_kfloat(w, "schedule_from", n > 1 ? from[k] : 0);
        nmzp_mw_kfloat(w, "schedule_span", n > 1 ? span[k] : 1);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    nmzp_mw_key(w, "jobs");
    nmzp_mw_arr(w);
    for (k = 0; k < n; k++) {
        api_error je;
        memset(&je, 0, sizeof je);
        if (jobs_json(ids[k], 0, u, w, &je)) nmzp_mw_nil(w);
        api_error_clear(&je);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_end_map(w);
    log_line(LOG_INFO, "plan", "project=%s model=%s stages=%d batch=%s user=%s", project, into ? into : model, n,
             bid[0] ? bid : "-", log_quote(u->name));
    r = 0;
out:
    plat_unlock(&g_plan_mu);
    free(sets);
    free(pl.p);
    free(pl.s);
    free(of);
    free(ids);
    free(names);
    free(from);
    free(span);
    return r;
}
