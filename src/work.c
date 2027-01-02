/* work.c — every call into the NeuroMZ library: building models from
 * words (nmz_model_new), loading them and their data, describing them,
 * choosing the device for the calling thread, and the inference requests.
 * Each request works on its own nmz_net, loaded for it, so
 * threads never share a net. */
#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h"
#include "server.h"

int api_lib_fail(api_error *e, nmz_status s, const char *what) {
    /* the library refuses what does not fit in the memory available (or the GPU's) and says what it needs */
    if (s == NMZ_ERR_NOMEM) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s: %s", what, nmz_last_error());
    if (s == NMZ_ERR_NUMERIC) return api_fail(e, NMZP_E_NUMERIC, "%s: %s", what, nmz_last_error());
    if (s == NMZ_ERR_UNSUPPORTED) return api_fail(e, NMZP_E_UNAVAILABLE, "%s: %s", what, nmz_last_error());
    return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s: %s", what, nmz_last_error());
}

/* --------------------------------------------------------- building */

typedef struct build_ctx {
    nmzp_mw *lines;
} build_ctx;

static void collect_line(const char *line, void *ud) {
    build_ctx *b = (build_ctx *)ud;
    if (b->lines) nmzp_mw_str(b->lines, line);
}

/* the project datasets are looked up in: this thread's request or job */
static NMZS_TLS char t_project[NAME_N] = DEFAULT_PROJECT;

void work_project(const char *project) { snprintf(t_project, sizeof t_project, "%s", project ? project : DEFAULT_PROJECT); }

/* this thread's request's ABORT (or its connection closing): a generation stops at its next step */
static NMZS_TLS const volatile int *t_abort;

void work_abort(const volatile int *flag) { t_abort = flag; }

static int gen_aborted(void *arg) {
    (void)arg;
    return t_abort && *t_abort;
}

/* --data NAME: a text dataset on this server */
static int data_path(const char *name, char *path, size_t n, char *err, size_t errn, void *ud) {
    char format[16];
    api_error e = {0};
    (void)ud;
    if (!name_valid(name)) {
        snprintf(err, errn,
                 "'%s' is not a dataset on this server: upload the text as a dataset (format text) and "
                 "give its name",
                 name);
        return 1;
    }
    if (store_dataset_files(t_project, name, path, n, format, sizeof format, NULL, 0, &e)) {
        snprintf(err, errn, "%s", api_error_text(&e)); /* (the library's buffer, its size) */
        api_error_clear(&e);
        return 1;
    }
    if (strcmp(format, "text") && strcmp(format, "csv")) { /* csv: rows of input,output */
        snprintf(err, errn, "the dataset '%s' is %s, not text: a text model's vocabulary is built from a text or a csv "
                 "of input,output rows", name, format);
        return 1;
    }
    return 0;
}

/* (round 6a: vocab-review) the library's environment for a tokenizer learned again: dataset names to files */
void work_data_env(nmz_model_env *env) {
    memset(env, 0, sizeof *env);
    env->data_path = data_path;
}

int work_build(char *const *args, int n, const user *u, nmz_net **out, nmzp_mw *lines, api_error *e) {
    nmz_model_env env;
    build_ctx b;
    nmz_status s;
    (void)u;
    *out = NULL;
    memset(&env, 0, sizeof env);
    b.lines = lines;
    env.print = collect_line;
    env.user = &b;
    env.data_path = data_path;
    *out = NULL;
    s = nmz_model_new(n, args, &env, out);
    if (s != NMZ_OK) {
        if (s == NMZ_ERR_NOMEM) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
        if (s == NMZ_ERR_IO) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error()[0] ? nmz_last_error() : "the model was not built");
    }
    return 0;
}

int work_load_structure(const char *path, nmz_net **out, api_error *e) {
    nmz_status s = nmz_net_load_structure(out, path); /* every byte checked, no value held */
    if (s != NMZ_OK) {
        *out = NULL;
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "not a model file NeuroMZ can read: %s", nmz_last_error());
    }
    return 0;
}

int work_load(const char *path, nmz_net **out, api_error *e) {
    nmz_status s = nmz_net_load(out, path); /* measured first: refused before it is read when it does not fit */
    if (s != NMZ_OK) {
        *out = NULL;
        if (s == NMZ_ERR_NOMEM) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "not a model file NeuroMZ can read: %s", nmz_last_error());
    }
    return 0;
}

/* ------------------------------------------------------------- data */

int work_data(nmz_net *net, const char *dataset, int64_t limit, int header, int64_t seq_len, nmz_dataset **out,
              api_error *e) {
    return work_data_ex(net, dataset, limit, header, seq_len, NULL, 0, out, e);
}

/* the choice of columns and windows in a request (PROTOCOL §12.3): 1 = some, 0 = none, -1 = a bad value */
static int selection(const nmzp_val *req, nmz_select *sel, nmz_window_opts *w, int *windowed, api_error *e) {
    const nmzp_val *v, *win;
    static const char *const strs[] = {"inputs", "targets", NULL};
    int k, any = 0;
    *windowed = 0;
    if (!req) return 0;
    for (k = 0; strs[k]; k++) {
        v = nmzp_get(req, strs[k]);
        if (nmzp_is_nil(v)) continue;
        if (v->type != NMZP_STR) return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is a column list (str)", strs[k]), -1;
        if (!k) sel->inputs = nmzp_get_str(req, strs[k]);
        else sel->targets = nmzp_get_str(req, strs[k]);
        any = 1;
    }
    win = nmzp_get(req, "window");
    if (!nmzp_is_nil(win)) {
        long long n;
        const char *sc;
        if (win->type != NMZP_MAP) return api_fail(e, NMZP_E_BAD_REQUEST, "\"window\" is a map (size, stride, ...)"), -1;
        /* (2.3.0) whole, as PROTOCOL.md §12.3 sets no bound: they were at most 1 000 000, then an int's range */
        if (!nmzp_get_int(win, "size", &n) || n < 1)
            return api_fail(e, NMZP_E_BAD_REQUEST, "window.size is the rows per window, 1 or more"), -1;
        w->window = n;
        if (nmzp_get_int(win, "stride", &n)) {
            if (n < 1) return api_fail(e, NMZP_E_BAD_REQUEST, "window.stride is 1 or more"), -1;
            w->stride = n;
        }
        if (nmzp_get_int(win, "horizon", &n)) {
            if (n < 0) return api_fail(e, NMZP_E_BAD_REQUEST, "window.horizon is 0 or more"), -1;
            w->horizon = n;
        }
        if ((sc = nmzp_get_str(win, "scale")) && nmz_wscale_parse(sc, &w->scale) != NMZ_OK)
            return api_fail(e, NMZP_E_BAD_REQUEST, "window.scale: %s", nmz_last_error()), -1;
        w->scale_columns = nmzp_get_str(win, "scale_columns");
        w->scale_ref = nmzp_get_str(win, "scale_ref");
        w->series = nmzp_get_str(win, "series");
        if ((sc = nmzp_get_str(win, "scale_targets"))) {
            if (!strcmp(sc, "none")) w->scale_targets = 0;
            else if (!strcmp(sc, "same")) w->scale_targets = 1;
            else if (!strcmp(sc, "diff")) w->scale_targets = 2;
            else if (strchr(sc, ',')) w->target_modes = sc; /* a mode per target, checked by the library */
            else return api_fail(e, NMZP_E_BAD_REQUEST, "window.scale_targets is none, same or diff, or one per target"), -1;
        }
        { /* an output range for minmax, scale-only inputs, the rows that end a window */
            const nmzp_val *rg = nmzp_get(win, "scale_range");
            if (!nmzp_is_nil(rg)) {
                double lo, hi;
                if (rg->type != NMZP_ARRAY || rg->n != 2 || !nmzp_num(rg->items[0], &lo) || !nmzp_num(rg->items[1], &hi))
                    return api_fail(e, NMZP_E_BAD_REQUEST, "window.scale_range is [LO, HI] (numbers)"), -1;
                w->has_range = 1;
                w->range_lo = lo;
                w->range_hi = hi;
            }
            w->scale_only = nmzp_get_str(win, "scale_only");
            w->rows = nmzp_get_str(win, "rows");
        }
        *windowed = 1;
        any = 1;
    }
    return any;
}

/* the datasets the server's jobs and requests hold now: server.capabilities "datasets" */
typedef struct held_ds {
    const nmz_dataset *ds;
    size_t bytes;
    struct held_ds *next;
} held_ds;
static plat_mutex g_dsmu = PLAT_MUTEX_INIT;
static held_ds *g_held;
static size_t g_held_bytes, g_held_peak;
static int g_held_n;

void work_dataset_hold(const nmz_dataset *ds) {
    held_ds *h;
    if (!ds || !(h = calloc(1, sizeof *h))) return;
    h->ds = ds;
    h->bytes = nmz_dataset_bytes(ds);
    plat_lock(&g_dsmu);
    h->next = g_held;
    g_held = h;
    g_held_bytes += h->bytes;
    g_held_n++;
    if (g_held_bytes > g_held_peak) g_held_peak = g_held_bytes;
    plat_unlock(&g_dsmu);
}

void work_dataset_free(nmz_dataset *ds) {
    held_ds **pp, *h = NULL;
    if (!ds) return;
    plat_lock(&g_dsmu);
    for (pp = &g_held; *pp; pp = &(*pp)->next)
        if ((*pp)->ds == ds) {
            h = *pp;
            *pp = h->next;
            g_held_bytes -= h->bytes;
            g_held_n--;
            break;
        }
    plat_unlock(&g_dsmu);
    free(h);
    nmz_dataset_free(ds);
}

void work_datasets_json(nmzp_mw *w) {
    plat_lock(&g_dsmu);
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "held", g_held_n);
    nmzp_mw_kfloat(w, "mb", (double)g_held_bytes / 1048576.0);
    nmzp_mw_kfloat(w, "peak_mb", (double)g_held_peak / 1048576.0);
    nmzp_mw_kfloat(w, "available_mb", (double)nmz_memory_available() / 1048576.0); /* what a new one may take */
    nmzp_mw_kstr(w, "windows", "lazy"); /* a windowed dataset is its series, cut per batch */
    nmzp_mw_end_map(w);
    plat_unlock(&g_dsmu);
}

/* the request's columns and windows for a dataset (flags: work_data_ex's inputs_only): 1 = chosen, 0 = not, -1 = bad */
static int data_selection(const nmzp_val *req, int flags, nmz_select *sel, nmz_window_opts *win, int *windowed,
                          api_error *e) {
    int chosen = selection(req, sel, win, windowed, e);
    if (chosen >= 0 && (flags & WORK_DATA_VALIDATION) && *windowed) { /* the validation file's own column of window ends */
        const nmzp_val *wv = nmzp_get(req, "window");
        const char *vr = wv ? nmzp_get_str(wv, "val_rows") : NULL;
        if (vr) win->rows = vr;
    }
    return chosen;
}

/* a csv or nmzd dataset from its parsed table (kept in the dataset cache): the request's rows or windows, a lazy
 * dataset's series (one copy; each batch's windows cut when needed) */
static int table_data(const char *dataset, const char *path, int binary, const char *sha, int64_t n_inputs, int chosen,
                      nmz_select *sel, nmz_window_opts *win, int windowed, int64_t limit, int header, int inputs_only,
                      nmz_dataset **out, api_error *e) {
    const nmz_table *t = NULL;
    dcache_ref ref;
    nmz_status s;
    if (dcache_get(sha, path, dataset, binary, &t, &ref, e)) return -1;
    sel->header = header;
    sel->name = dataset; /* messages name the dataset, not the server's file */
    sel->inputs_only = inputs_only;
    if (!chosen) sel->n_inputs = n_inputs;
    win->lazy = 1;
    s = windowed ? nmz_table_windows(t, sel, win, out) : nmz_table_dataset(t, sel, out);
    dcache_release(&ref);
    if (s != NMZ_OK) return api_lib_fail(e, s, "reading the data");
    if (limit > 0 && limit < (*out)->n_samples) nmz_dataset_truncate(*out, limit);
    return 0;
}

/* ------------------------------------------------------ made ahead */

/* A job's table datasets made ahead (work_data_prepare): the worker that runs the job next has them
 * (work_prepared_use) and its work_data_ex takes each by what made it: the dataset, its file's content (sha), the
 * limit, the header and the flags (the request is the job's own). Those not taken go after the job's setup. */
struct work_prepared {
    char dataset[NAME_N], sha[65];
    int64_t limit;
    int header, flags;
    nmz_dataset *ds;
    struct work_prepared *next;
};
static NMZS_TLS work_prepared *t_prep;
static NMZS_TLS char t_prep_for[24];

int work_data_prepare(work_prepared **list, const char *project, int64_t n_inputs,
                      const char *dataset, int64_t limit, int header, const nmzp_val *req, int inputs_only) {
    char path[CFG_PATH], labels[CFG_PATH], format[16], sha[65] = "";
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts win = nmz_window_defaults();
    nmz_dataset *ds = NULL;
    work_prepared *p;
    api_error e;
    int windowed = 0, chosen;
    memset(&e, 0, sizeof e);
    if (!dataset || !*dataset || (chosen = data_selection(req, inputs_only, &sel, &win, &windowed, &e)) < 0 ||
        store_dataset_files(project, dataset, path, sizeof path, format, sizeof format, labels, sizeof labels, &e) ||
        (strcmp(format, "csv") && strcmp(format, "nmzd"))) {
        api_error_clear(&e);
        return -1; /* (the job says what is wrong) */
    }
    store_dataset_sha(project, dataset, sha);
    if (!sha[0] || table_data(dataset, path, !strcmp(format, "nmzd"), sha, n_inputs, chosen, &sel, &win, windowed, limit,
                              header, inputs_only & 1, &ds, &e)) {
        api_error_clear(&e);
        return -1;
    }
    api_error_clear(&e);
    if (nmz_dataset_window_scales(ds) != NMZ_OK || !(p = calloc(1, sizeof *p))) {
        nmz_dataset_free(ds);
        return -1;
    }
    snprintf(p->dataset, sizeof p->dataset, "%s", dataset);
    snprintf(p->sha, sizeof p->sha, "%s", sha);
    p->limit = limit;
    p->header = header;
    p->flags = inputs_only;
    p->ds = ds;
    p->next = *list;
    *list = p;
    work_dataset_hold(ds);
    return 0;
}

void work_prepared_free(work_prepared *list) {
    while (list) {
        work_prepared *n = list->next;
        work_dataset_free(list->ds);
        free(list);
        list = n;
    }
}

void work_prepared_use(work_prepared *list, const char *job_id) {
    work_prepared_free(t_prep);
    t_prep = list;
    snprintf(t_prep_for, sizeof t_prep_for, "%s", job_id);
}

int work_prepared_holds(const char *dataset) {
    const work_prepared *p;
    for (p = t_prep; p; p = p->next)
        if (!strcmp(p->dataset, dataset)) return 1;
    return 0;
}

void work_prepared_start(const char *job_id) {
    if (job_id && !strcmp(job_id, t_prep_for)) return;
    work_prepared_free(t_prep);
    t_prep = NULL;
    t_prep_for[0] = '\0';
}

/* the dataset made ahead for this, taken (and still held): 1; none: 0 */
static int prepared_take(const char *dataset, const char *sha, int64_t limit, int header, int flags, nmz_dataset **out) {
    work_prepared **pp;
    for (pp = &t_prep; *pp; pp = &(*pp)->next) {
        work_prepared *p = *pp;
        if (strcmp(p->dataset, dataset) || strcmp(p->sha, sha) || p->limit != limit || p->header != header ||
            p->flags != flags)
            continue;
        *out = p->ds;
        *pp = p->next;
        free(p);
        return 1;
    }
    return 0;
}

/* an image an image,text CSV names here: sha256:HEX, sent with the CSV (images.upload); never a path of this server */
static int image_file(const char *value, char *path, size_t n, char *err, size_t errn, void *ud) {
    (void)ud;
    if (strncmp(value, "sha256:", 7) || store_image_path(t_project, value + 7, path, n)) {
        snprintf(err, errn, "'%.80s': on a server the images come with their CSV (the program uploads them)", value);
        return 1;
    }
    if (!plat_exists(path)) {
        snprintf(err, errn, "the image %.20s... is not on the server: upload the CSV again", value);
        return 1;
    }
    return 0;
}

/* an image-output model's input C x H x W */
static void image_in(nmz_net *net, int64_t *shape) {
    const nmz_layer *l0 = nmz_net_layer(net, 0);
    shape[0] = l0->in_shape[0];
    shape[1] = l0->in_shape[1];
    shape[2] = l0->in_shape[2];
}

/* an image-output model's data: a csv with an image column, its images the inputs and the targets, the inputs with
 * Gaussian noise of sigma "noise" (on the 0..255 scale, any finite sigma above 0: 2.3.0's round 5d, at most 255 before) drawn from "noise_seed" (the validation dataset's its own draws) */
static int image_data(nmz_net *net, const char *dataset, const char *path, const char *format, int64_t limit,
                      const nmzp_val *req, int flags, int resize, nmz_dataset **out, api_error *e) {
    nmz_text_opts to = nmz_text_defaults();
    double noise = 0;
    long long seed = 0;
    int64_t c, h, w;
    nmz_status s;
    if (strcmp(format, "csv"))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "an image-output model reads a csv with an image column; '%s' is %s",
                        dataset, format);
    if (nmzp_get_str(req, "targets")) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "targets: an image-output model's targets are its images");
    if (!nmzp_is_nil(nmzp_get(req, "noise")) && (!nmzp_get_num(req, "noise", &noise) || !(noise > 0 && isfinite(noise))))
        return api_fail(e, NMZP_E_BAD_REQUEST, "noise is the noise's sigma on the 0..255 scale (a finite number above 0)");
    if (!(noise > 0))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, WORK_NOISE_NEEDED, flags & WORK_DATA_TRAIN ? "trains on" : "is tested on");
    if (!nmzp_is_nil(nmzp_get(req, "noise_seed")) && (!nmzp_get_int(req, "noise_seed", &seed) || seed < 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "noise_seed is a non-negative integer");
    image_in(net, to.image);
    nmz_net_image_output(net, &c, &h, &w);
    if (c != to.image[0] || h != to.image[1] || w != to.image[2])
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "noise needs a model whose output image has its input's shape");
    to.image_resize = resize;
    to.image_file = image_file;
    to.input_column = nmzp_get_str(req, "inputs");
    if ((s = nmz_dataset_load_images(out, path, &to)) != NMZ_OK) return api_lib_fail(e, s, "reading the images");
    if (limit > 0 && limit < (*out)->n_samples) nmz_dataset_truncate(*out, limit);
    if ((s = nmz_dataset_set_noise(*out, noise, (uint64_t)seed ^ (flags & WORK_DATA_VALIDATION ? 0x76616cULL : 0))) != NMZ_OK) {
        nmz_dataset_free(*out);
        *out = NULL;
        return api_lib_fail(e, s, "noise");
    }
    return 0;
}

/* a diffusion model's data: a csv with a text and an image column; each read of a row draws its timestep and noise
 * from "noise_seed" (the validation dataset's its own draws) */
static int diffusion_data(nmz_net *net, const char *dataset, const char *path, const char *format, int64_t limit,
                          const nmzp_val *req, int flags, int resize, nmz_dataset **out, api_error *e) {
    nmz_text_opts to = nmz_text_defaults();
    long long seed = 0;
    nmz_status s;
    if (strcmp(format, "csv"))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "a diffusion model reads a csv of text,image rows; '%s' is %s", dataset, format);
    if (!nmzp_is_nil(nmzp_get(req, "noise_seed")) && (!nmzp_get_int(req, "noise_seed", &seed) || seed < 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "noise_seed is a non-negative integer");
    to.image_resize = resize;
    to.image_file = image_file;
    if ((s = nmz_dataset_load_diffusion(out, path, net, &to, (uint64_t)seed ^ (flags & WORK_DATA_VALIDATION ? 0x76616cULL : 0))) != NMZ_OK)
        return api_lib_fail(e, s, "reading the data");
    if (limit > 0 && limit < (*out)->n_samples) nmz_dataset_truncate(*out, limit);
    return 0;
}

int work_data_ex(nmz_net *net, const char *dataset, int64_t limit, int header, int64_t seq_len, const nmzp_val *req,
                 int inputs_only, nmz_dataset **out, api_error *e) {
    char path[CFG_PATH], labels[CFG_PATH], format[16];
    nmz_status s;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts win = nmz_window_defaults();
    int windowed = 0, chosen, flags = inputs_only, held = 0, targets_ignored, resize = 0;
    *out = NULL;
    inputs_only &= 1;
    if ((chosen = data_selection(req, flags, &sel, &win, &windowed, e)) < 0) return -1;
    nmzp_get_bool(req, "resize", &resize); /* an image of another size fitted, not refused */
    if (resize && !nmz_net_image_input(net, NULL, NULL, NULL, NULL) && !nmz_net_image_output(net, NULL, NULL, NULL))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "resize is for an image model's images");
    if ((!nmz_net_image_output(net, NULL, NULL, NULL) || nmz_net_diffusion(net, NULL)) && !nmzp_is_nil(nmzp_get(req, "noise")))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, nmz_net_diffusion(net, NULL) ? "noise: a diffusion model draws its own (noise_seed picks it)"
                                                                                 : "noise is for an image-output model (C:out)");
    if (nmz_net_diffusion(net, NULL) && chosen)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "inputs, targets and window: a diffusion model reads a csv's text and image columns");
    if (!dataset || !*dataset) return api_fail(e, NMZP_E_BAD_REQUEST, "a dataset is needed");
    if (store_dataset_files(t_project, dataset, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) return -1;
    if (nmz_net_diffusion(net, NULL)) return diffusion_data(net, dataset, path, format, limit, req, flags, resize, out, e);
    if (nmz_net_image_output(net, NULL, NULL, NULL))
        return image_data(net, dataset, path, format, limit, req, flags, resize, out, e);
    if (nmz_net_is_sequence(net)) {
        nmz_text_opts to = nmz_text_defaults();
        const nmz_vocab *v = nmz_net_vocab(net);
        int rows = !strcmp(format, "csv"); /* rows of input,output, each a sequence of its own */
        if (strcmp(format, "text") && !rows)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "a text model reads text or csv rows; '%s' is %s", dataset, format);
        if (!v && !nmz_net_tokenizer(net)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "this sequence model has no vocabulary");
        if (windowed) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "window is for series of numbers, not a text model's data");
        if (!rows && chosen)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "inputs and targets name a csv dataset's columns; '%s' is text", dataset);
        to.vocab = v;
        to.bpe = nmz_net_tokenizer(net);
        to.items = v ? v->items : 0;
        to.seq_len = seq_len > 0 ? seq_len
                     : nmz_net_train_config(net)->seq_len > 0 ? nmz_net_train_config(net)->seq_len
                                                              : 64;
        to.max_len = nmz_net_context_length(net) > 0 ? nmz_net_context_length(net) : 0;
        to.input_column = sel.inputs;
        to.output_column = sel.targets;
        to.image_resize = resize;
        if (nmz_net_image_input(net, &to.image[0], &to.image[1], &to.image[2], &to.image_steps)) {
            if (!rows) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "an image model reads a csv of image,text rows; '%s' is %s", dataset, format);
            to.image_file = image_file;
        }
        if ((s = rows ? nmz_dataset_load_text_csv(out, path, &to) : nmz_dataset_load_text(out, path, &to)) != NMZ_OK)
            return api_lib_fail(e, s, "reading the text");
        if (limit > 0 && limit < (*out)->n_samples) nmz_dataset_truncate(*out, limit);
        return 0;
    }
    if (!strcmp(format, "text"))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' is text, but this model is not a text model", dataset);
    if (!strcmp(format, "idx-images")) {
        if (chosen) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "inputs, targets and window are for csv and nmzd datasets");
        s = nmz_dataset_load_idx(out, path, labels, limit);
        if (s != NMZ_OK) return api_lib_fail(e, s, "reading the data");
    } else { /* csv, nmzd: the parsed table, kept; the dataset is this job's (or made for it ahead) */
        char sha[65] = "";
        store_dataset_sha(t_project, dataset, sha);
        if (sha[0] && prepared_take(dataset, sha, limit, header, flags & ~WORK_DATA_TRAIN, out)) {
            held = 1;
            dcache_note_source("prepared");
        } else if (store_part_ensure(t_project, dataset, e)) { /* (round 5e) a part read ahead, then not taken */
            return -1;
        } else if (table_data(dataset, path, !strcmp(format, "nmzd"), sha, nmz_net_input_size(net), chosen, &sel, &win,
                              windowed, limit, header, inputs_only, out, e)) {
            return -1;
        }
    }
    targets_ignored = inputs_only && ((*out)->n_outputs == 0 || !sel.targets); /* a prediction reads inputs only */
    if (!targets_ignored && nmz_dataset_match_classes(*out, net, (flags & WORK_DATA_TRAIN) != 0) != NMZ_OK) { /* labels by name */
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s: %s", dataset, nmz_last_error());
        if (held) work_dataset_free(*out);
        else nmz_dataset_free(*out);
        *out = NULL;
        return -1;
    }
    if (!held) work_dataset_hold(*out);
    /* a prediction reads inputs only: the other columns are not targets to check, unless targets are named */
    if ((*out)->n_inputs != nmz_net_input_size(net) || (!targets_ignored && (*out)->n_outputs != nmz_net_target_size(net))) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT,
                 "%s has %" PRId64 " input(s) and %" PRId64 " target value(s) per sample%s, but the model has %" PRId64
                 " input(s) and %" PRId64 " output(s)%s",
                 dataset, (*out)->n_inputs, (*out)->n_outputs, (*out)->n_classes ? " (one-hot classes)" : "",
                 nmz_net_input_size(net), nmz_net_output_size(net),
                 nmz_net_target_size(net) != nmz_net_output_size(net) ? " (its loss reads fewer targets: see the model)" : "");
        work_dataset_free(*out);
        *out = NULL;
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------- describing */

void work_describe(nmz_net *net, int full, nmzp_mw *w) {
    int i, nl = nmz_net_layer_count(net), nc = nmz_net_class_count(net);
    const nmz_layer *l0 = nl ? nmz_net_layer(net, 0) : NULL;
    const nmz_vocab *v = nmz_net_vocab(net);
    const nmz_train_opts *o = nmz_net_train_config(net);
    api_size(w, "params", nmz_net_param_count(net));
    /* (round 6a: model-summary) its kind in a word, as the program's lists say it; a text model's context: the positions
     * it reads at once, 0 for a recurrent one, which reads any length (absent for others) */
    nmzp_mw_kstr(w, "kind", nmz_net_kind_name(net));
    if (nmz_net_unit_count(net) > 0 && nmz_net_is_sequence(net)) api_size(w, "context", nmz_net_context_length(net));
    nmzp_mw_kbool(w, "sequence", nmz_net_is_sequence(net));
    nmzp_mw_key(w, "input_shape");
    nmzp_mw_arr(w);
    for (i = 0; l0 && i < l0->in_rank; i++)
        api_size_item(w, "input_shape", l0->in_shape[i] == NMZ_ANY_LENGTH ? -1 : l0->in_shape[i]);
    nmzp_mw_end_arr(w);
    api_size(w, "outputs", nmz_net_output_size(net));
    { /* a join model's image, an image-output model's input and output: channels, height, width */
        int64_t s[3];
        if (nmz_net_image_input(net, &s[0], &s[1], &s[2], NULL) || nmz_net_image_output(net, NULL, NULL, NULL)) {
            if (!nmz_net_image_input(net, NULL, NULL, NULL, NULL)) image_in(net, s); /* (the join's, else the input) */
            nmzp_mw_key(w, "image");
            nmzp_mw_arr(w);
            for (i = 0; i < 3; i++) api_size_item(w, "image", s[i]);
            nmzp_mw_end_arr(w);
        }
        if (nmz_net_image_output(net, &s[0], &s[1], &s[2])) {
            nmzp_mw_key(w, "image_output");
            nmzp_mw_arr(w);
            for (i = 0; i < 3; i++) api_size_item(w, "image_output", s[i]);
            nmzp_mw_end_arr(w);
        }
    }
    { /* a diffusion model's settings */
        nmz_diffusion d;
        if (nmz_net_diffusion(net, &d)) {
            nmzp_mw_key(w, "diffusion");
            nmzp_mw_map(w);
            nmzp_mw_kint(w, "timesteps", d.timesteps);
            nmzp_mw_kstr(w, "schedule", "cosine");
            nmzp_mw_kstr(w, "predicts", "noise");
            nmzp_mw_kfloat(w, "text_drop", d.text_drop);
            nmzp_mw_end_map(w);
        }
    }
    nmzp_mw_kstr(w, "loss", nmz_loss_name(nmz_net_loss_kind(net)));
    nmzp_mw_kstr(w, "normalization", nmz_norm_name(nmz_net_normalization(net, NULL, NULL, NULL, NULL)));
    if (v) nmzp_mw_kint(w, "vocab_size", v->size);
    else nmzp_mw_knil(w, "vocab_size");
    api_size(w, "train_steps", nmz_net_step(net)); /* (mini-batches trained) */
    if (nc > 0) {
        nmzp_mw_key(w, "classes");
        nmzp_mw_arr(w);
        for (i = 0; i < nc; i++) nmzp_mw_str(w, nmz_net_class_name(net, i));
        nmzp_mw_end_arr(w);
    }
    if (!full) return;
    nmzp_mw_key(w, "layers");
    nmzp_mw_arr(w);
    for (i = 0; i < nl; i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        char d[200], *big = NULL; /* (2.3.0) the description whole: it was cut at 199 bytes */
        int64_t p = 0;
        int k, dn;
        for (k = 0; k < nmz_layer_param_count(l); k++) p += nmz_layer_param_value(l, k)->size;
        dn = nmz_layer_describe(l, d, sizeof d);
        if (dn >= (int)sizeof d && (big = malloc((size_t)dn + 1)) != NULL) nmz_layer_describe(l, big, (size_t)dn + 1);
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "index", i);
        nmzp_mw_kstr(w, "type", nmz_layer_type(l));
        nmzp_mw_kstr(w, "description", big ? big : d);
        api_size(w, "params", p);
        nmzp_mw_end_map(w);
        free(big);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "config");
    nmzp_mw_map(w);
    {
        char *line = work_train_describe(o);
        nmzp_mw_kstr(w, "summary", line ? line : "");
        free(line);
    }
    nmzp_mw_kstr(w, "optimizer", nmz_optimizer_name(o->optimizer));
    nmzp_mw_kfloat(w, "lr", o->learning_rate);
    nmzp_mw_kfloat(w, "momentum", o->momentum);
    api_size(w, "batch", o->batch_size);
    nmzp_mw_kint(w, "epochs", o->max_epochs);
    nmzp_mw_kfloat(w, "target_loss", o->target_loss);
    nmzp_mw_kstr(w, "schedule", nmz_schedule_name(o->schedule));
    nmzp_mw_kbool(w, "shuffle", o->shuffle);
    if (o->optimizer == NMZ_OPT_ADAMW) nmzp_mw_kfloat(w, "weight_decay", o->weight_decay);
    if (o->seq_len > 0) api_size(w, "seq_len", o->seq_len);
    if (o->val_fraction > 0) nmzp_mw_kfloat(w, "val", o->val_fraction);
    if (o->clip_norm > 0) nmzp_mw_kfloat(w, "clip", o->clip_norm);
    if (o->patience > 0) nmzp_mw_kint(w, "patience", o->patience);
    nmzp_mw_end_map(w);
}

/* ---------------------------------------------------------- devices */

/* ------------------------------------------- GPU idle release */

/* Like Ollama's keep_alive: after gpu_idle_release_minutes without a GPU
 * job or request, the server gives the GPU back (nmz_backend_release_idle:
 * every thread's CUDA and cuBLAS state, then the context). A request's
 * keep_alive keeps it for that long after the request ends; a chat session
 * on the GPU holds it until the session ends (the idle time starts when the
 * last one ends). Querying the device would start the context again, so
 * after a release `show device` gets the last snapshot. */
static plat_mutex g_gmu = PLAT_MUTEX_INIT;
/* the GPU's compute capability as last seen: it does not change, and after a release the device is not asked
 * again (that would start it) */
static int g_cc_major, g_cc_minor;
static int g_gpu_active, g_gpu_released, g_gpu_started, g_have_snap;
static int g_gpu_sessions; /* chat sessions whose model and cache are on the GPU (work_gpu_hold) */
static double g_gpu_last, g_keep_until, g_released_at;
static char g_released_why[16]; /* "idle" or "request" (server.release): holding.release_reason */
static long long g_freed_total;
static nmz_device_info g_snap;
static NMZS_TLS int t_on_gpu;
static NMZS_TLS int64_t t_keep_s;

/* keep_alive of a request: seconds (int), or "30s", "10m", "2h"; -1 = as long
 * as max_keep_alive_minutes allows. 0 = ok (*out seconds, -1 none given) */
int work_keep_alive(const nmzp_val *req, const char *project, const char *who, int64_t *out, api_error *e) {
    const nmzp_val *v = nmzp_get(req, "keep_alive");
    long long sec = -2, cap;
    *out = -1;
    if (nmzp_is_nil(v)) return 0;
    if (nmzp_int(v, &sec)) {
        if (sec < -1) return api_fail(e, NMZP_E_BAD_REQUEST, "keep_alive is seconds >= 0, -1 (the most allowed), or \"10m\"");
    } else if (v->type == NMZP_STR) {
        char *end;
        double d = strtod(v->s, &end);
        int64_t mul = !strcmp(end, "s") || !*end ? 1 : !strcmp(end, "m") ? 60 : !strcmp(end, "h") ? 3600 : 0;
        if (end == v->s || !mul || !(d >= 0) || !isfinite(d))
            return api_fail(e, NMZP_E_BAD_REQUEST, "keep_alive '%s' is not a duration (30s, 10m, 2h)", v->s);
        sec = d * mul >= (double)INT64_MAX ? INT64_MAX : (long long)(d * mul); /* (2.3.0: any; it was at most 1e8) */
    } else {
        return api_fail(e, NMZP_E_BAD_REQUEST, "keep_alive is seconds (int) or a duration (str)");
    }
    cap = settings_int(project, who, SET_KEEP_ALIVE) * 60LL; /* 0 = unlimited */
    /* -1 with no cap: until the server stops (2.3.0; it was 100 000 minutes) */
    if (sec == -1) sec = cap > 0 ? cap : INT64_MAX;
    if (cap > 0 && sec > cap)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "keep_alive %llds is more than max_keep_alive_minutes allows (%lld)",
                        sec, cap / 60);
    *out = sec; /* (2.3.0: 64-bit; it was a long, 32 bits on Windows) */
    return 0;
}

void work_device_keep(int64_t seconds) { t_keep_s = seconds; }

/* a request's or job's "gpu_driver" (native, cudnn): *driver, -1 without one (the server's [compute] gpu_driver) */
int work_gpu_driver_parse(const nmzp_val *req, int *driver, api_error *e) {
    const nmzp_val *v = nmzp_get(req, "gpu_driver");
    const char *s = nmzp_get_str(req, "gpu_driver");
    nmz_gpu_driver d;
    *driver = -1;
    if (!v || nmzp_is_nil(v)) return 0;
    if (!s || nmz_gpu_driver_parse(s, &d) != NMZ_OK)
        return api_fail(e, NMZP_E_BAD_REQUEST, "gpu_driver is native or cudnn, not '%s'", s ? s : "(not a str)");
    *driver = (int)d;
    return 0;
}

/* a request's or job's "gpu_driver", for this thread until work_device_done */
int work_gpu_driver(const nmzp_val *req, api_error *e) {
    int d;
    if (work_gpu_driver_parse(req, &d, e)) return -1;
    nmz_gpu_driver_set_thread(d);
    return 0;
}

int work_device_resolve(const char *requested, char *used, size_t n, api_error *e) {
    const char *dev = requested && *requested ? requested : g_srv.cfg.backend;
    if (strcmp(dev, "auto") && strcmp(dev, "cpu") && strcmp(dev, "cuda"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "device must be auto, cpu or cuda, got '%s'", dev);
    if (!strcmp(dev, "auto")) dev = g_srv.default_device;
    if (!strcmp(dev, "cuda") && !g_srv.cuda_usable)
        return api_fail(e, NMZP_E_UNAVAILABLE, "the cuda device is not available on this server: %s", g_srv.cuda_reason ? g_srv.cuda_reason : "");
    snprintf(used, n, "%s", dev);
    return 0;
}

int work_device(const char *requested, char *used, size_t n, api_error *e) {
    char dev[8];
    nmz_status s;
    if (work_device_resolve(requested, dev, sizeof dev, e)) return -1;
    if ((s = nmz_backend_select_thread(dev)) != NMZ_OK)
        return api_fail(e, NMZP_E_UNAVAILABLE, "device %s: %s", dev, nmz_last_error());
    snprintf(used, n, "%s", dev);
    if (!strcmp(dev, "cuda") && !t_on_gpu) {
        plat_lock(&g_gmu);
        g_gpu_active++;
        g_gpu_released = 0;
        g_gpu_started = 1;
        plat_unlock(&g_gmu);
        t_on_gpu = 1;
    }
    return 0;
}

/* what the GPU holds: the library's per-thread states (a stream, a
 * cuBLAS handle and buffers each) and its memory. Logged whenever the number
 * of states changes and after every GPU job (always = 1), so a leak shows in
 * the log long before the card fills: the states are as many as threads
 * compute at once, never one per request. */
static int g_states_logged = -1;

void work_gpu_note(const char *after, int always) {
    nmz_device_info di;
    int released;
    if (!g_srv.cuda_usable) return;
    plat_lock(&g_gmu);
    released = g_gpu_released;
    plat_unlock(&g_gmu);
    memset(&di, 0, sizeof di);
    if (released || nmz_backend_query("cuda", &di) != NMZ_OK) return; /* asking a released GPU would start it again */
    plat_lock(&g_gmu);
    if (!g_gpu_released && (always || di.thread_states != g_states_logged)) {
        g_states_logged = di.thread_states;
        log_line(LOG_INFO, "gpu",
                 "message=held after=%s thread_states=%d thread_states_busy=%d held_mb=%.1f thread_states_mb=%.1f "
                 "free_mb=%.0f",
                 after, di.thread_states, di.thread_states_busy, (double)di.mem_used / 1048576.0,
                 (double)di.mem_thread_states / 1048576.0, (double)di.mem_free / 1048576.0);
    }
    plat_unlock(&g_gmu);
}

void work_device_done(void) {
    int was_on_gpu = t_on_gpu;
    /* this thread's state on the device goes back to the pool (its memory too, when a check runs short): a worker
     * or a connection's thread lives on, and would otherwise hold its largest run's buffers until the release */
    nmz_backend_thread_release(0);
    nmz_backend_select_thread(NULL);
    nmz_gpu_driver_set_thread(-1); /* the server's GPU driver again */
    if (t_on_gpu) {
        double now = nmzp_clock();
        plat_lock(&g_gmu);
        g_gpu_active--;
        g_gpu_last = now;
        if (t_keep_s > 0 && now + (double)t_keep_s > g_keep_until) g_keep_until = now + (double)t_keep_s;
        plat_unlock(&g_gmu);
        t_on_gpu = 0;
    }
    t_keep_s = 0;
    if (was_on_gpu) work_gpu_note("request", 0);
}

/* release now (lock held by the caller: no new GPU work starts meanwhile) */
static int release_locked(const char *why, size_t *freed, size_t *held) {
    nmz_device_info di, after;
    nmz_status s;
    size_t nets, cached = 0;
    int looked = 0;
    memset(&di, 0, sizeof di);
    if (nmz_backend_query("cuda", &di) == NMZ_OK) { /* the last look, before the context goes */
        g_snap = di;
        g_have_snap = 1;
        looked = 1;
        if (di.cc_major > 0) { /* the compute capability, kept (the lock is held) */
            g_cc_major = di.cc_major;
            g_cc_minor = di.cc_minor;
        }
    }
    nets = mcache_release_device_begin(); /* the cached models' GPU copies first: their host copies stay */
    /* what they gave back counts as freed too: the library's release below sees only what is left */
    if (nets && looked && nmz_backend_query("cuda", &after) == NMZ_OK && di.mem_used > after.mem_used)
        cached = di.mem_used - after.mem_used;
    s = nmz_backend_release_idle("cuda", freed, held);
    mcache_release_device_end();
    if (s != NMZ_OK) {
        log_line(LOG_WARN, "gpu", "message=%s", log_quote(nmz_last_error()));
        return -1;
    }
    *freed += cached;
    g_gpu_released = 1;
    g_released_at = nmzp_clock();
    snprintf(g_released_why, sizeof g_released_why, "%s", strcmp(why, "idle") ? "request" : "idle");
    g_freed_total += (long long)*freed;
    g_states_logged = 0; /* the release took every per-thread state */
    log_line(LOG_INFO, "gpu",
             "message=released reason=%s freed_mb=%.1f held_mb=%.1f thread_states=0 cached_models=%zu cached_mb=%.1f", why,
             *freed / 1048576.0, *held / 1048576.0, nets, cached / 1048576.0);
    if (*held) /* the library keeps the CUDA context while any tensor holds device memory */
        log_line(LOG_WARN, "gpu", "message=%s held_mb=%.1f",
                 log_quote("released, but tensors still hold GPU memory: the CUDA context stays until they are freed"),
                 *held / 1048576.0);
    return 0;
}

void work_gpu_hold(int delta) {
    plat_lock(&g_gmu);
    g_gpu_sessions += delta;
    if (delta > 0) {
        g_gpu_released = 0; /* its turns start the device again */
        g_gpu_started = 1;
    } else if (g_gpu_sessions == 0) {
        g_gpu_last = nmzp_clock(); /* the idle time starts at the last session's end */
    }
    plat_unlock(&g_gmu);
}

/* the periodic check (the listener's loop): idle long enough, nothing kept alive, no chat session holding it */
void work_gpu_idle_check(void) {
    double now = nmzp_clock(), idle_s = (double)g_srv.cfg.gpu_idle_release_minutes * 60.0;
    size_t freed = 0, held = 0;
    if (!g_srv.cuda_usable || g_srv.cfg.gpu_idle_release_minutes <= 0) return;
    plat_lock(&g_gmu);
    if (g_gpu_started && !g_gpu_released && g_gpu_active == 0 && g_gpu_sessions == 0 && jobs_running_on_gpu() == 0 &&
        now - g_gpu_last >= idle_s && now >= g_keep_until)
        release_locked("idle", &freed, &held);
    plat_unlock(&g_gmu);
}

/* a pass about to be refused for memory (the library's checks, nmz_memory_set_reclaim, on the pass's thread; on
 * the GPU the library already gave back the states of requests that ended): what the model cache keeps idle goes,
 * on the GPU the device copies of the cached models no request uses, on the host those models, and the check looks
 * again. An open chat session's model and cache and a running job's net are their own, never the cache's: they
 * stay. */
static void memory_reclaim(int device, size_t need, size_t available, void *arg) {
    double freed = -1;
    size_t nets = device ? mcache_release_device_unused(&freed) : mcache_free_unused(&freed);
    (void)arg;
    log_line(LOG_INFO, "memory", "message=reclaimed memory=%s need_mb=%.1f available_mb=%.1f cached_models=%zu "
             "freed_mb=%.1f", device ? "gpu" : "host", need / 1048576.0, available / 1048576.0, nets, freed);
}

void work_memory_reclaim_init(void) { nmz_memory_set_reclaim(memory_reclaim, NULL); }

/* server.release (an admin): now, unless something computes on the GPU */
int work_gpu_release(size_t *freed, size_t *held, api_error *e) {
    int r;
    *freed = *held = 0;
    if (!g_srv.cuda_usable) return api_fail(e, NMZP_E_UNAVAILABLE, "this server has no usable GPU: nothing to release");
    plat_lock(&g_gmu);
    if (g_gpu_active > 0 || jobs_running_on_gpu() > 0) {
        plat_unlock(&g_gmu);
        return api_fail(e, NMZP_E_CONFLICT, "the GPU is in use (%d request(s) or job(s)): release it when they end",
                        g_gpu_active > jobs_running_on_gpu() ? g_gpu_active : jobs_running_on_gpu());
    }
    if (g_gpu_sessions > 0) {
        int n = g_gpu_sessions;
        plat_unlock(&g_gmu);
        return api_fail(e, NMZP_E_CONFLICT, "%d chat session(s) hold the GPU (their models and caches are there): "
                                            "release it when they end",
                        n);
    }
    g_keep_until = 0; /* an explicit release ends any keep_alive */
    r = release_locked("server.release", freed, held);
    plat_unlock(&g_gmu);
    return r ? api_fail(e, NMZP_E_INTERNAL, "the GPU could not be released: %s", nmz_last_error()) : 0;
}

/* what the server holds on the GPU, for server.info / server.capabilities:
 * 1 = released (*snap holds the last look), 0 = live (query it) */
void work_gpu_remember_cc(int major, int minor) {
    if (major <= 0) return;
    plat_lock(&g_gmu);
    g_cc_major = major;
    g_cc_minor = minor;
    plat_unlock(&g_gmu);
}

int work_gpu_state(nmzp_mw *w, nmz_device_info *snap) {
    double now = nmzp_clock();
    int released;
    plat_lock(&g_gmu);
    released = g_gpu_released;
    if (snap && g_have_snap) *snap = g_snap;
    if (snap && snap->cc_major <= 0 && g_cc_major > 0) { /* a snapshot without it: the last one seen */
        snap->cc_major = g_cc_major;
        snap->cc_minor = g_cc_minor;
    }
    nmzp_mw_kbool(w, "released", g_gpu_released);
    if (g_gpu_released && g_released_why[0]) { /* why and when: `release` was reported as an idle release */
        nmzp_mw_kstr(w, "release_reason", g_released_why);
        nmzp_mw_kfloat(w, "released_s", now - g_released_at);
    }
    nmzp_mw_kint(w, "idle_release_minutes", g_srv.cfg.gpu_idle_release_minutes);
    nmzp_mw_kint(w, "in_use", g_gpu_active > jobs_running_on_gpu() ? g_gpu_active : jobs_running_on_gpu());
    nmzp_mw_kint(w, "sessions", g_gpu_sessions);
    if (g_gpu_started && !g_gpu_released && g_gpu_active == 0 && g_gpu_sessions == 0) {
        double idle = now - g_gpu_last, left = (double)g_srv.cfg.gpu_idle_release_minutes * 60.0 - idle;
        if (g_keep_until - now > left) left = g_keep_until - now;
        nmzp_mw_kfloat(w, "idle_s", idle);
        if (g_srv.cfg.gpu_idle_release_minutes > 0) nmzp_mw_kfloat(w, "release_in_s", left > 0 ? left : 0);
        else nmzp_mw_knil(w, "release_in_s");
    } else {
        nmzp_mw_knil(w, "idle_s");
        nmzp_mw_knil(w, "release_in_s");
    }
    if (g_keep_until > now) nmzp_mw_kfloat(w, "keep_alive_s", g_keep_until - now);
    else nmzp_mw_knil(w, "keep_alive_s");
    nmzp_mw_kfloat(w, "released_mb_total", (double)g_freed_total / 1048576.0);
    plat_unlock(&g_gmu);
    return released;
}

/* -------------------------------------------------------- inference */

static int64_t argmax(const float *v, int64_t n) {
    int64_t i, b = 0;
    for (i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

/* an int argument, read whole (2.3.0: a size is an int64_t; hi INT64_MAX = no bound but its type's): 1 = given */
static int get_int(const nmzp_val *req, const char *key, int64_t lo, int64_t hi, int64_t *out, api_error *e, int *bad) {
    long long v;
    const nmzp_val *j = nmzp_get(req, key);
    if (nmzp_is_nil(j)) return 0;
    if (!nmzp_int(j, &v) || v < lo || v > hi) {
        if (hi == INT64_MAX) api_fail(e, NMZP_E_BAD_REQUEST, "%s must be an integer of at least %" PRId64, key, lo);
        else api_fail(e, NMZP_E_BAD_REQUEST, "%s must be an integer in %" PRId64 "..%" PRId64, key, lo, hi);
        *bad = 1;
        return 0;
    }
    *out = v;
    return 1;
}

/* a generate request's "count" (texts or images), at most the server's max_generate_count: refused before any work */
static int get_count(const nmzp_val *req, int64_t hi, int64_t *out, api_error *e, int *bad) {
    if (!get_int(req, "count", 1, hi, out, e, bad)) return 0;
    if (*out > g_srv.cfg.max_generate_count) {
        api_fail(e, NMZP_E_INVALID_ARGUMENT, "count %" PRId64 " is more than this server allows (max_generate_count %d): "
                                             "use a smaller --count", *out, g_srv.cfg.max_generate_count);
        *bad = 1;
        return 0;
    }
    return 1;
}

/* Numbers for a tensor: a bin (f32) of rows x width values (rows = 0: any
 * whole number of rows), an array of numbers (one row), or an array of
 * arrays (rows). *rows gets the count; the values go to out (allocated). */
static int numbers(const nmzp_val *v, const char *what, int64_t width, int64_t max_rows, float **out, int64_t *rows,
                   api_error *e) {
    size_t n;
    const unsigned char *bin = nmzp_bin(v, &n);
    *out = NULL;
    *rows = 0;
    if (width < 1) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"%s\": the model takes no input values", what);
    if (bin) { /* PROTOCOL §4.4: little-endian float32, as they are */
        size_t count = n / 4;
        if (n % 4 || !count || count % (size_t)width)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"%s\": %zu bytes are not whole samples of %" PRId64 " float32 value(s)",
                            what, n, width);
        if (count / (size_t)width > (size_t)max_rows)
            return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE, "\"%s\": at most %" PRId64 " samples per request", what, max_rows);
        if (!(*out = malloc(count * sizeof **out))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        nmzp_f32_read(bin, count, *out);
        *rows = (int64_t)(count / (size_t)width);
        return 0;
    }
    if (!v || v->type != NMZP_ARRAY || v->n == 0)
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\": numbers, arrays of numbers, or a bin of float32", what);
    {
        int many = v->items[0]->type == NMZP_ARRAY;
        int64_t r, k, nr = many ? (int64_t)v->n : 1;
        if (nr > max_rows)
            return api_fail(e, NMZP_E_PAYLOAD_TOO_LARGE, "\"%s\": at most %" PRId64 " samples per request", what, max_rows);
        if ((uint64_t)width > SIZE_MAX / sizeof **out / (size_t)nr ||
            !(*out = malloc((size_t)nr * (size_t)width * sizeof **out)))
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        for (r = 0; r < nr; r++) {
            const nmzp_val *row = many ? v->items[r] : v;
            if (row->type != NMZP_ARRAY || (int64_t)row->n != width) {
                free(*out);
                *out = NULL;
                return api_fail(e, NMZP_E_INVALID_ARGUMENT,
                                "sample %" PRId64 " has %" PRId64 " number(s); the model takes %" PRId64, r,
                                row->type == NMZP_ARRAY ? (int64_t)row->n : 1, width);
            }
            for (k = 0; k < width; k++) {
                double d;
                if (!nmzp_num(row->items[k], &d)) {
                    free(*out);
                    *out = NULL;
                    return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" must be numbers", what);
                }
                (*out)[(size_t)r * width + k] = (float)d;
            }
        }
        *rows = nr;
    }
    return 0;
}

/* the ids of a text in the model's units: its vocabulary's characters (read as a text file is, normalised as the
 * model does) or its tokenizer's tokens; `least` to `most` of them */
/* (round 6c) a text of len bytes (a 0x00 byte is one of them) */
static int encode_text_n(nmz_net *net, const char *text, size_t len, int64_t least, int64_t most, int **ids, int64_t *n,
                         api_error *e) {
    uint32_t bad = 0;
    nmz_status s;
    *ids = NULL;
    *n = 0;
    if (!nmz_net_unit_count(net))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "this model is not a text model (no vocabulary or tokenizer)");
    if ((s = nmz_net_encode(net, text, len, ids, n, &bad)) != NMZ_OK) {
        if (bad) {
            char u[8] = {0};
            nmz_utf8_encode(bad, u);
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "'%s' (U+%04X) is not in the model's vocabulary", u, (unsigned)bad);
        }
        return api_lib_fail(e, s, "reading the text");
    }
    if (*n < least || *n > most) {
        free(*ids);
        *ids = NULL;
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the text needs %" PRId64 " to %" PRId64 " %s", least, most,
                        nmz_net_unit_name(net, 1));
    }
    return 0;
}

static int encode_text(nmz_net *net, const char *text, int64_t least, int64_t most, int **ids, int64_t *n, api_error *e) {
    return encode_text_n(net, text, strlen(text), least, most, ids, n, e);
}

/* outputs as float32 (PROTOCOL §12.5), their shape, the predicted classes */
static void outputs_mp(nmzp_mw *w, nmz_net *net, const float *y, int64_t rows, int64_t nout) {
    int64_t r;
    int k, nc = nmz_net_class_count(net);
    nmzp_mw_key(w, "outputs");
    nmzp_mw_f32(w, y, (size_t)rows * (size_t)nout);
    nmzp_mw_key(w, "shape");
    nmzp_mw_arr(w);
    api_size_item(w, "shape", rows);
    api_size_item(w, "shape", nout);
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "predicted");
    nmzp_mw_arr(w);
    for (r = 0; r < rows; r++) api_size_item(w, "predicted", argmax(y + (size_t)r * (size_t)nout, nout));
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "classes");
    if (nc == nout) {
        nmzp_mw_arr(w);
        for (k = 0; k < nc; k++) nmzp_mw_str(w, nmz_net_class_name(net, k));
        nmzp_mw_end_arr(w);
    } else {
        nmzp_mw_nil(w);
    }
}

/* the next units of a text model after a sequence (the library's nmz_net_next_units, as the program's own models
 * give them): "text" (encoded once) or (round 6b, capability predict-ids) "ids", the sequence's unit ids; "top" of
 * them (10 by default; no bound but the vocabulary); "special": a special token's text in "text" is that token. An
 * empty text or sequence begins after the model's end of a text (nmz_net_end_unit), as generate and the program do */
/* (round 6b; round 6c: shared with models.stage_values) a text model's sequence: "text" (its bytes, a 0x00 one
 * among them; "special": a special token's text read as that token) or "ids" (a bin of int32); an empty one begins
 * after the model's end of a text, as generate begins from an empty prime. *ids malloc'd. */
static int sequence_ids(nmz_net *net, const nmzp_val *req, const nmzp_val *tv, const nmzp_val *idv, int **out,
                        int64_t *count, api_error *e) {
    const char *text = tv ? (const char *)tv->s : NULL;
    int *ids = NULL, special = 0;
    int64_t n = 0, i;
    nmz_status s;
    *out = NULL;
    *count = 0;
    if (!nmz_net_unit_count(net))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "this model is not a text model (no vocabulary or tokenizer)");
    nmzp_get_bool(req, "special", &special);
    if (text && special) { /* special tokens' text as those tokens, as a prime is read */
        nmz_unit_span *sp = NULL;
        if ((s = nmz_net_tokenize(net, text, tv->len, NMZ_TOKENIZE_SPECIAL, &sp, &n)) != NMZ_OK)
            return api_lib_fail(e, s, "reading the text");
        if (!(ids = malloc((size_t)(n ? n : 1) * sizeof *ids))) {
            free(sp);
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " ids", n);
        }
        for (i = 0; i < n; i++) ids[i] = sp[i].id;
        free(sp);
    } else if (text) {
        if (encode_text_n(net, text, tv->len, 0, INT64_MAX, &ids, &n, e)) return -1; /* (2.3.0: any length; it was 100 000) */
    } else {
        size_t nb = 0;
        const unsigned char *b = nmzp_bin(idv, &nb);
        if (!b) return api_fail(e, NMZP_E_BAD_REQUEST, "\"ids\" is the sequence's unit ids, a bin of int32");
        if (nb % 4)
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"ids\" has %zu bytes, which are not whole int32 ids", nb);
        n = (int64_t)(nb / 4);
        if (!(ids = malloc((n ? (size_t)n : 1) * sizeof *ids)))
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " ids", n);
        for (i = 0; i < n; i++) {
            int32_t v;
            nmzp_i32_read(b + 4 * i, 1, &v);
            ids[i] = (int)v;
        }
    }
    if (n < 1) { /* (round 6b) no unit: the text begins after the model's end of a text, as generate begins */
        int end = nmz_net_end_unit(net);
        free(ids);
        if (end < 0) {
            if (text)
                return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the text gives no %s, and this model has no end of a "
                                                            "text to begin from: give a text to begin with",
                                nmz_net_unit_name(net, 0));
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the sequence is empty, and this model has no end of a text to "
                                                        "begin from: give at least one %s", nmz_net_unit_name(net, 0));
        }
        if (!(ids = malloc(sizeof *ids))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        ids[0] = end;
        n = 1;
    }
    *out = ids;
    *count = n;
    return 0;
}

/* the sequence's ids as the answer's "ids" (a bin of int32) */
static int ids_mp(nmzp_mw *w, const int *ids, int64_t n, api_error *e) {
    int32_t *iv = malloc((size_t)(n ? n : 1) * sizeof *iv);
    int64_t i;
    if (!iv) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " ids", n);
    for (i = 0; i < n; i++) iv[i] = (int32_t)ids[i];
    nmzp_mw_key(w, "ids");
    nmzp_mw_i32(w, iv, (size_t)n);
    free(iv);
    return 0;
}

/* (round 6c: the one copy, for models.predict, models.tokenize, models.vocab and models.stage_values) a unit's label
 * as the views show it (nmz_net_unit_label, whole) and its raw bytes (a token's, a character's UTF-8; *len of them, a
 * 0x00 after them), malloc'd; NULL: out of memory */
char *work_unit_label(const nmz_net *net, int id) {
    size_t n = nmz_net_unit_label_size(net, id, 0);
    char *b = malloc(n ? n : 1);
    if (b) {
        b[0] = '\0';
        nmz_net_unit_label(net, id, 0, b, n ? n : 1);
    }
    return b;
}

unsigned char *work_unit_bytes(const nmz_net *net, int id, size_t *len) {
    size_t n = nmz_net_unit_bytes(net, id, NULL, 0);
    unsigned char *b = malloc(n + 1);
    *len = 0;
    if (b) {
        nmz_net_unit_bytes(net, id, b, n);
        b[n] = '\0';
        *len = n;
    }
    return b;
}

static int predict_next(nmz_net *net, const nmzp_val *req, const char *text, const nmzp_val *idv, nmzp_mw *w, api_error *e) {
    int *ids = NULL, bad = 0;
    int64_t n = 0, i, top = 10, m = 0;
    nmz_next_unit *nu = NULL;
    nmz_status s;
    if (!nmz_net_is_sequence(net))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"%s\" is for text models; this one takes \"inputs\"", text ? "text" : "ids");
    /* (round 6a: count-options) "top": how many of the most likely next units (it was 10, fixed) */
    get_int(req, "top", 1, INT64_MAX, &top, e, &bad);
    if (bad) return -1;
    if (sequence_ids(net, req, text ? nmzp_get(req, "text") : NULL, idv, &ids, &n, e)) return -1;
    s = nmz_net_next_units(net, ids, n, top, &nu, &m);
    if (s != NMZ_OK) {
        free(ids);
        if (s == NMZ_ERR_ARG || s == NMZ_ERR_STATE) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        return api_lib_fail(e, s, "predict");
    }
    if (text) nmzp_mw_kstr(w, "text", text);
    if (ids_mp(w, ids, n, e)) { /* (predict-ids) the sequence the units follow */
        free(ids);
        free(nu);
        return -1;
    }
    free(ids);
    nmzp_mw_key(w, "next");
    nmzp_mw_arr(w);
    for (i = 0; i < m; i++) {
        size_t bl = 0;
        unsigned char *b = work_unit_bytes(net, nu[i].id, &bl);
        char *l = work_unit_label(net, nu[i].id);
        if (!b || !l) {
            free(b);
            free(l);
            free(nu);
            nmzp_mw_end_arr(w);
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for a unit's label");
        }
        nmzp_mw_map(w);
        /* as before: a character model's character, a token model's token as the views show it */
        nmzp_mw_kstr(w, nmz_net_vocab(net) ? "char" : "token", nmz_net_vocab(net) ? (const char *)b : l);
        api_size(w, "id", nu[i].id);
        nmzp_mw_key(w, "bytes"); /* (predict-ids) the unit's raw bytes, and its label */
        nmzp_mw_bin(w, b, bl);
        nmzp_mw_kstr(w, "label", l);
        nmzp_mw_kfloat(w, "p", nu[i].p);
        nmzp_mw_end_map(w);
        free(b);
        free(l);
    }
    nmzp_mw_end_arr(w);
    free(nu);
    return 0;
}

int work_predict(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    const nmzp_val *in = nmzp_get(req, "inputs"), *idv = nmzp_get(req, "ids");
    const char *text = nmzp_get_str(req, "text"), *dataset = nmzp_get_str(req, "dataset");
    int64_t nin = nmz_net_input_size(net), nout = nmz_net_output_size(net);
    int bad = 0;
    nmz_status s;
    if (nmzp_is_nil(idv)) idv = NULL;
    if (text && idv) return api_fail(e, NMZP_E_BAD_REQUEST, "send \"text\" or \"ids\", not both");
    if (text || idv) return predict_next(net, req, text, idv, w, e); /* the next unit of a text (character or token) */
    if (nmz_net_is_sequence(net) && in)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "a text model takes \"text\" (the characters so far)");
    if (dataset) { /* one sample of a dataset */
        int64_t sample = 0;
        nmz_dataset *ds = NULL;
        float *y;
        get_int(req, "sample", 0, INT64_MAX - 1, &sample, e, &bad); /* (2.3.0: whole; it was an int) */
        if (bad) return -1;
        if (work_data(net, dataset, sample + 1, -1, 0, &ds, e)) return -1;
        if (sample >= ds->n_samples) {
            int64_t n = ds->n_samples;
            work_dataset_free(ds);
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "sample %" PRId64 " is out of range (0..%" PRId64 ")", sample, n - 1);
        }
        if (!(y = malloc((size_t)nout * sizeof *y))) {
            work_dataset_free(ds);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
        { /* the sample's inputs (cut now from a lazy series) */
            float *xs = malloc((size_t)ds->n_inputs * sizeof *xs + 1);
            s = xs ? nmz_dataset_inputs(ds, NULL, sample, 1, xs) : NMZ_ERR_NOMEM;
            if (s == NMZ_OK) s = nmz_net_predict(net, xs, y);
            free(xs);
        }
        if (s != NMZ_OK) {
            free(y);
            work_dataset_free(ds);
            return api_lib_fail(e, s, "predict");
        }
        outputs_mp(w, net, y, 1, nout);
        nmzp_mw_key(w, "targets");
        nmzp_mw_f32(w, ds->y + (size_t)sample * (size_t)ds->n_outputs, (size_t)ds->n_outputs);
        free(y);
        work_dataset_free(ds);
        return 0;
    }
    if (!in)
        return api_fail(e, NMZP_E_BAD_REQUEST,
                        "send \"inputs\" (numbers, arrays of numbers, or a bin of float32), \"dataset\" + \"sample\", or \"text\"");
    {
        int64_t rows = 0, shape[NMZ_MAX_RANK + 1];
        int k, rank = 1;
        const nmz_layer *l0 = nmz_net_layer(net, 0);
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y;
        float *vals;
        /* (2.3.0) any number of samples (the memory and the message's size bound them): there were at most 100 000 */
        if (numbers(in, "inputs", nin, INT64_MAX, &vals, &rows, e)) return -1;
        shape[0] = rows;
        for (k = 0; k < l0->in_rank; k++) shape[rank++] = l0->in_shape[k];
        if (nmz_tensor_init(&x, rank, shape) != NMZ_OK) {
            free(vals);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
        memcpy(x.data, vals, (size_t)rows * (size_t)nin * sizeof(float));
        free(vals);
        s = nmz_net_forward(net, &x, &y);
        nmz_tensor_free(&x);
        if (s != NMZ_OK) return api_lib_fail(e, s, "predict");
        outputs_mp(w, net, y->data, rows, nout);
        nmzp_mw_knil(w, "targets");
    }
    return 0;
}

/* (round 6c, capability explore) models.stage_values: one pass of the model over one input (a text model's "text"
 * or "ids", with "special"; any other model's "inputs", one sample), and for every ask of "asks" [{"stage", "from",
 * "count"}] those units' Input, Z and A at "pos" (-1: the last). Only the asked values are kept from the pass (the
 * library's nmz_net_stage_values, after its memory check). The answer: "ids" and "labels" (a text model's units read),
 * "pos", "values" [{"stage", "from", "count", "input", "z", "a"}] */
int work_stage_values(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    const nmzp_val *asks = nmzp_get(req, "asks"), *tv = nmzp_get(req, "text"), *idv = nmzp_get(req, "ids"),
                   *in = nmzp_get(req, "inputs");
    const nmz_layer *l0 = nmz_net_layer(net, 0);
    const int text_model = nmz_net_is_sequence(net) && l0 && strcmp(nmz_layer_type(l0), "join") != 0;
    nmz_stage_ask *ak = NULL;
    float *buf = NULL;
    int *ids = NULL, r = -1;
    int64_t n = 0, pos = -1, total = 0, i, k, na, *at = NULL; /* at: (round 6d) each ask's position read */
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    nmz_status s;
    size_t avail;
    if (nmzp_is_nil(tv)) tv = NULL;
    if (nmzp_is_nil(idv)) idv = NULL;
    if (nmzp_is_nil(in)) in = NULL;
    if (tv && tv->type != NMZP_STR) return api_fail(e, NMZP_E_BAD_REQUEST, "\"text\" is a str");
    if (tv && idv) return api_fail(e, NMZP_E_BAD_REQUEST, "send \"text\" or \"ids\", not both");
    if (in && (tv || idv)) return api_fail(e, NMZP_E_BAD_REQUEST, "send the model's \"inputs\" or a text, not both");
    if (in && text_model)
        return api_fail(e, NMZP_E_BAD_REQUEST, "a text model reads \"text\" or \"ids\", not \"inputs\"");
    if ((tv || idv) && !text_model)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"%s\" is for text models; this one takes \"inputs\"", tv ? "text" : "ids");
    if (!in && !tv && !idv)
        return api_fail(e, NMZP_E_BAD_REQUEST, text_model ? "send the \"text\" or the \"ids\" the values are of"
                                                          : "send the \"inputs\" (one sample) the values are of");
    if (!nmzp_is_nil(nmzp_get(req, "pos"))) {
        long long v;
        if (!nmzp_int(nmzp_get(req, "pos"), &v)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"pos\" is an int");
        pos = v;
    }
    if (nmzp_is_nil(asks) || (asks->type == NMZP_ARRAY && asks->n == 0))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "no \"asks\": say which units of which stages to give ([{\"stage\", "
                                                    "\"from\", \"count\"}])");
    if (asks->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "\"asks\" is an array of {\"stage\", \"from\", \"count\"}");
    na = (int64_t)asks->n;
    if (na > INT32_MAX) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%" PRId64 " asks are more than one pass takes", na);
    if (!(ak = calloc((size_t)na, sizeof *ak)) || !(at = calloc((size_t)na, sizeof *at))) {
        free(ak);
        return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " asks", na);
    }
    for (k = 0; k < na; k++) {
        const nmzp_val *a = asks->items[k];
        long long st = 0, f = 0, c = 0;
        if (!a || a->type != NMZP_MAP || !nmzp_get_int(a, "stage", &st) || !nmzp_get_int(a, "from", &f) ||
            !nmzp_get_int(a, "count", &c)) {
            api_fail(e, NMZP_E_BAD_REQUEST, "ask %" PRId64 " is not {\"stage\": int, \"from\": int, \"count\": int}", k);
            goto out;
        }
        if (st < INT32_MIN || st > INT32_MAX) st = -1; /* (no such stage: the library says so) */
        ak[k].stage = (int)st;
        ak[k].from = f;
        ak[k].count = c;
        if (c > 0 && total <= INT64_MAX / 4 - c) total += c;
    }
    /* what the answer holds: the asked values here, then in the message */
    avail = nmz_memory_available();
    if (avail && (uint64_t)total * 3 * sizeof(float) * 2 > avail) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "the values asked for (%" PRId64 " units, %.1f MiB with their message) do not fit "
                                          "in this server's memory (%.1f MiB available): ask for fewer units",
                 total, (double)total * 24.0 / 1048576.0, (double)avail / 1048576.0);
        goto out;
    }
    if (!(buf = malloc((size_t)(total > 0 ? total : 1) * 3 * sizeof *buf))) {
        api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for %" PRId64 " units' values", total);
        goto out;
    }
    for (k = 0, i = 0; k < na; k++) {
        const int64_t c = ak[k].count > 0 ? ak[k].count : 0;
        ak[k].input = buf + 3 * i;
        ak[k].z = buf + 3 * i + c;
        ak[k].a = buf + 3 * i + 2 * c;
        i += c;
    }
    if (text_model) {
        if (sequence_ids(net, req, tv, idv, &ids, &n, e)) goto out;
        if (pos < -1 || pos >= n) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "position %lld is outside the text, which has %" PRId64 " %s (0 to %" PRId64
                                                 ", or -1 for the last)",
                     (long long)pos, n, nmz_net_unit_name(net, n != 1), n - 1);
            goto out;
        }
        if (pos < 0) pos = n - 1;
        s = nmz_net_stage_values_at(net, ids, n, NULL, pos, ak, (int)na, at);
    } else {
        int64_t rows = 0, shape[NMZ_MAX_RANK + 1];
        int rank = 1, d;
        float *vals = NULL;
        if (numbers(in, "inputs", nmz_net_input_size(net), 1, &vals, &rows, e)) goto out;
        shape[0] = 1;
        for (d = 0; d < l0->in_rank; d++) shape[rank++] = l0->in_shape[d];
        if (nmz_tensor_init(&x, rank, shape) != NMZ_OK) {
            free(vals);
            api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory for the input");
            goto out;
        }
        memcpy(x.data, vals, (size_t)x.size * sizeof(float));
        free(vals);
        s = nmz_net_stage_values_at(net, NULL, 0, &x, pos, ak, (int)na, at);
        if (s == NMZ_OK && na > 0) pos = at[0]; /* (round 6d) the position read (-1 resolved), not -1 */
    }
    if (s != NMZ_OK) {
        if (s == NMZ_ERR_ARG || s == NMZ_ERR_STATE) api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
        else if (s == NMZ_ERR_NOMEM) api_fail(e, NMZP_E_OUT_OF_MEMORY, "%s", nmz_last_error());
        else api_lib_fail(e, s, "the values");
        goto out;
    }
    if (text_model) {
        if (ids_mp(w, ids, n, e)) goto out;
        nmzp_mw_key(w, "labels"); /* the units read, as the views show them */
        nmzp_mw_arr(w);
        for (i = 0; i < n; i++) {
            char *l = work_unit_label(net, ids[i]);
            nmzp_mw_str(w, l ? l : "");
            free(l);
        }
        nmzp_mw_end_arr(w);
    }
    api_size(w, "pos", pos);
    nmzp_mw_key(w, "values");
    nmzp_mw_arr(w);
    for (k = 0; k < na; k++) {
        nmzp_mw_map(w);
        nmzp_mw_kint(w, "stage", ak[k].stage);
        api_size(w, "pos", at[k]); /* (round 6d) the position this ask was read at */
        api_size(w, "from", ak[k].from);
        api_size(w, "count", ak[k].count);
        nmzp_mw_key(w, "input");
        nmzp_mw_f32(w, ak[k].input, (size_t)ak[k].count);
        nmzp_mw_key(w, "z");
        nmzp_mw_f32(w, ak[k].z, (size_t)ak[k].count);
        nmzp_mw_key(w, "a");
        nmzp_mw_f32(w, ak[k].a, (size_t)ak[k].count);
        nmzp_mw_end_map(w);
    }
    nmzp_mw_end_arr(w);
    r = 0;
out:
    nmz_tensor_free(&x);
    free(ids);
    free(buf);
    free(at);
    free(ak);
    return r;
}

int work_test(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    const char *dataset = nmzp_get_str(req, "dataset");
    int64_t limit = 0, batch = 0, nout = nmz_net_output_size(net), r, c, cmax = 100;
    int bad = 0, header = -1, hb;
    double loss = 0, acc = 0;
    nmz_dataset *ds = NULL;
    nmz_status s;
    get_int(req, "limit", 0, INT64_MAX, &limit, e, &bad); /* (2.3.0: whole; it was an int) */
    /* the rows (sequences) of a pass; 0 = the library's (2.3.0: any; it was at most 10^6) */
    get_int(req, "batch", 1, INT64_MAX, &batch, e, &bad);
    /* (round 6a: count-options) the most outputs a confusion matrix is made for (it was 100, fixed) */
    get_int(req, "confusion_max", 2, INT64_MAX, &cmax, e, &bad);
    if (bad) return -1;
    if (nmzp_get_bool(req, "header", &hb)) header = hb;
    if (!dataset) return api_fail(e, NMZP_E_BAD_REQUEST, "\"dataset\" is required");
    if (work_data_ex(net, dataset, limit, header, 0, req, 0, &ds, e)) return -1; /* columns, windows */
    if (nmz_net_image_output(net, NULL, NULL, NULL) && !nmz_net_diffusion(net, NULL)) { /* the noisy images in: L1 and PSNR, the noisy inputs' PSNR */
        double psnr, in_psnr;
        s = nmz_net_evaluate_image(net, ds, batch, &loss, &psnr, &in_psnr);
        if (s == NMZ_OK) {
            nmzp_mw_kstr(w, "dataset", dataset);
            api_size(w, "samples", ds->n_samples);
            nmzp_mw_kfloat(w, "loss", loss);
            nmzp_mw_knil(w, "accuracy");
            nmzp_mw_kfloat(w, "psnr", psnr);
            nmzp_mw_kfloat(w, "input_psnr", in_psnr);
        }
        work_dataset_free(ds);
        return s == NMZ_OK ? 0 : api_lib_fail(e, s, "test");
    }
    if ((s = nmz_net_evaluate_batch(net, ds, batch, &loss, &acc, NULL, NULL)) != NMZ_OK) {
        work_dataset_free(ds);
        return api_lib_fail(e, s, "test");
    }
    nmzp_mw_kstr(w, "dataset", dataset);
    api_size(w, "samples", ds->n_samples);
    nmzp_mw_kfloat(w, "loss", loss);
    nmzp_mw_kfloat(w, "accuracy", acc);
    if (ds->time_steps && nmz_net_loss_kind(net) == NMZ_LOSS_CROSS_ENTROPY) nmzp_mw_kfloat(w, "perplexity", exp(loss));
    else nmzp_mw_knil(w, "perplexity");
    { /* several bce outputs: each one's accuracy (p >= 0.5; accuracy is their mean) */
        /* (2.3.0) every output: past 256, they were left out */
        double *oa = nout > 0 ? malloc((size_t)nout * sizeof *oa) : NULL;
        int64_t no = oa ? nmz_net_output_accuracy(net, ds, oa, nout) : 0, k;
        if (no > 0) {
            nmzp_mw_key(w, "output_accuracy");
            nmzp_mw_arr(w);
            for (k = 0; k < no && k < nout; k++) nmzp_mw_float(w, oa[k]); /* another head's output: nil */
            nmzp_mw_end_arr(w);
        }
        free(oa);
    }
    /* a confusion matrix, in batches: for a classifier only (the library's accuracy is defined; regression: n/a);
     * not for heads (bce outputs decide one by one: output_accuracy) */
    if (!ds->time_steps && nout > 1 && nout <= cmax && isfinite(acc) && nmz_net_loss_kind(net) != NMZ_LOSS_HEADS) {
        /* (counts of rows: 64-bit, 2.3.0); none (nil) when the memory has no room for it */
        uint64_t avail = nmzp_memory_available();
        int64_t *cm = (uint64_t)nout > (uint64_t)SIZE_MAX / 8 / (uint64_t)nout ||
                              (avail && (uint64_t)nout * (uint64_t)nout * 8 > avail)
                          ? NULL
                          : calloc((size_t)nout * (size_t)nout, sizeof *cm);
        int nc = nmz_net_class_count(net);
        int64_t bsz = batch > 0 ? batch : nmz_net_fitting_rows(net, 256, 1), first; /* (as many as fit) */
        for (first = 0; cm && first < ds->n_samples; first += bsz) {
            int64_t rows = ds->n_samples - first < bsz ? ds->n_samples - first : bsz, shape[NMZ_MAX_RANK + 1];
            int k, rank = 1;
            const nmz_layer *l0 = nmz_net_layer(net, 0);
            nmz_tensor x = NMZ_TENSOR_EMPTY;
            const nmz_tensor *y = NULL; /* (MSVC C4701: set only by a forward pass that succeeded) */
            shape[0] = rows;
            for (k = 0; k < l0->in_rank; k++) shape[rank++] = l0->in_shape[k];
            if (nmz_tensor_init(&x, rank, shape) != NMZ_OK) break;
            s = nmz_dataset_inputs(ds, NULL, first, rows, x.data); /* cut now from a lazy series */
            if (s == NMZ_OK) s = nmz_net_forward(net, &x, &y);
            if (s == NMZ_OK)
                for (r = 0; r < rows; r++)
                    cm[argmax(ds->y + (size_t)(first + r) * (size_t)nout, nout) * nout +
                       argmax(y->data + (size_t)r * (size_t)nout, nout)]++;
            nmz_tensor_free(&x);
            if (s != NMZ_OK) break;
        }
        nmzp_mw_key(w, "classes");
        if (nc == nout) {
            nmzp_mw_arr(w);
            for (c = 0; c < nc; c++) nmzp_mw_str(w, nmz_net_class_name(net, (int)c)); /* (nc: an int) */
            nmzp_mw_end_arr(w);
        } else {
            nmzp_mw_nil(w);
        }
        nmzp_mw_key(w, "confusion");
        if (cm) {
            nmzp_mw_arr(w);
            for (r = 0; r < nout; r++) {
                nmzp_mw_arr(w);
                for (c = 0; c < nout; c++) api_size_item(w, "confusion", cm[r * nout + c]);
                nmzp_mw_end_arr(w);
            }
            nmzp_mw_end_arr(w);
        } else {
            nmzp_mw_nil(w);
        }
        free(cm);
    } else {
        nmzp_mw_knil(w, "classes");
        nmzp_mw_knil(w, "confusion");
    }
    work_dataset_free(ds);
    return 0;
}

/* is `full` (len bytes) a line of the text file at path (the known items of new_only); a line ends at LF (its CR
 * before it dropped). (2.3.0) read a piece at a time, the whole file: it was read whole, and a file over 256 MiB read
 * as empty; (round 6c) bytes compared with their length, a 0x00 among them (a line was cut at one) */
static int line_in_file(const char *path, const char *full, size_t len) {
    enum { PIECE = 1 << 16 };
    unsigned char *piece = malloc(PIECE), *line = malloc(len + 2);
    size_t n = 0, got, i;
    int found = 0, over = 0;
    FILE *f = piece && line ? plat_fopen_shared(path, "rb") : NULL;
    if (!f) {
        free(piece);
        free(line);
        return 0;
    }
    while (!found && (got = fread(piece, 1, PIECE, f)) > 0) {
        for (i = 0; i < got && !found;) {
            const unsigned char *q = memchr(piece + i, '\n', got - i);
            const size_t seg = q ? (size_t)(q - (piece + i)) : got - i;
            if (!over && n + seg <= len + 1) memcpy(line + n, piece + i, seg), n += seg;
            else over = 1; /* longer than full and its CR: not it */
            i += seg;
            if (q) { /* the line's end */
                if (!over && n && line[n - 1] == '\r') n--;
                found = !over && n == len && !memcmp(line, full, len);
                n = 0;
                over = 0;
                i++;
            }
        }
    }
    if (!found && (n || over)) { /* a last line without its end */
        if (!over && n && line[n - 1] == '\r') n--;
        found = !over && n == len && !memcmp(line, full, len);
    }
    fclose(f);
    free(piece);
    free(line);
    return found;
}

/* the options of models.generate and models.generate_stream (top_p, stop as a str or a list,
 * repetition_penalty, end); *stops: the stop texts, pointing into req, in memory the caller frees (2.3.0's round 5d:
 * any number, as the library takes; it was at most 16, NMZ_GEN_MAX_STOPS) */
static int gen_options(nmz_net *net, const nmzp_val *req, nmz_gen_opts *g, const char ***stops, int64_t *count,
                       uint64_t *seed, int *length_set, float **image, api_error *e) {
    int64_t n, c = 0, h = 0, wd = 0; /* c, h, wd: set when img (MSVC C4701 cannot see it) */
    double d;
    int bad = 0, b;
    size_t ib = 0;
    *image = NULL;
    const unsigned char *img = nmzp_bin(nmzp_get(req, "image"), &ib);
    const nmzp_val *sv = nmzp_get(req, "stop"), *ev = nmzp_get(req, "end");
    *g = nmz_net_gen_opts(net); /* the model's length, temperature (0.7) and end */
    g->on_step = gen_aborted;
    *count = 0;
    *seed = 1;
    *length_set = 0;
    if ((!nmz_net_vocab(net) && !nmz_net_tokenizer(net)) || !nmz_net_is_sequence(net))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "generate needs a text model (a vocabulary or a BPE tokenizer)");
    if (nmz_net_generate_check(net) != NMZ_OK) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
    { /* (round 6c) the prime's bytes whole: a 0x00 among them is one (the library's prime_n) */
        const nmzp_val *pv = nmzp_get(req, "prime");
        if (pv && pv->type == NMZP_STR) {
            g->prime = (const char *)pv->s;
            g->prime_n = pv->len;
        }
    }
    /* (2.3.0) whole, as PROTOCOL.md §12.6 sets no bound: length and top_k were at most 1 000 000, count 10 000
     * (max_generate_count is its limit) and context 100 000, then an int's range. top_k is the library's int (a
     * vocabulary's ids are ints) */
    if (get_int(req, "length", 1, INT64_MAX, &n, e, &bad)) g->length = n, *length_set = 1;
    if (get_int(req, "top_k", 0, INT_MAX, &n, e, &bad)) g->top_k = (int)n;
    if (get_count(req, INT64_MAX, &n, e, &bad)) *count = n;
    if (get_int(req, "context", 1, INT64_MAX, &n, e, &bad)) g->context = n;
    if (!nmzp_is_nil(nmzp_get(req, "seed"))) {
        long long s;
        if (!nmzp_get_int(req, "seed", &s) || s < 0) return api_fail(e, NMZP_E_BAD_REQUEST, "seed must be a non-negative integer");
        *seed = (uint64_t)s;
    }
    if (bad) return -1;
    if (nmzp_get_num(req, "temperature", &d)) {
        if (!(d > 0)) return api_fail(e, NMZP_E_BAD_REQUEST, "temperature must be > 0");
        g->temperature = (float)d;
    }
    if (nmzp_get_num(req, "top_p", &d)) {
        if (!(d >= 0 && d <= 1)) return api_fail(e, NMZP_E_BAD_REQUEST, "top_p must be in 0..1 (0 or 1: off)");
        g->top_p = (float)d;
    }
    if (nmzp_get_num(req, "repetition_penalty", &d)) {
        /* (2.3.0's round 5d: any finite value from 1, as the library takes; at most 100 before) */
        if (!(d >= 1 && d <= FLT_MAX)) return api_fail(e, NMZP_E_BAD_REQUEST, "repetition_penalty must be a finite number of 1 or more (1: off)");
        g->repetition_penalty = (float)d;
    }
    if (nmzp_get_str(req, "stop")) { /* one text, or a list of them */
        if (!(*stops = malloc(sizeof **stops))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        (*stops)[0] = nmzp_get_str(req, "stop");
        g->stops = *stops;
        g->n_stops = 1;
    } else if (sv && !nmzp_is_nil(sv)) {
        size_t k;
        if (sv->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "stop is a str or a list of str");
        /* (a list holds fewer than a payload's NMZP_MAX_VALUES: the library's int n_stops holds its count) */
        if (sv->n && !(*stops = malloc(sv->n * sizeof **stops))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        for (k = 0; k < sv->n; k++) {
            if (!nmzp_str(sv->items[k])) return api_fail(e, NMZP_E_BAD_REQUEST, "stop is a str or a list of str");
            (*stops)[k] = nmzp_str(sv->items[k]);
        }
        g->stops = *stops;
        g->n_stops = (int)sv->n;
    }
    if (!nmzp_is_nil(ev)) { /* this request's end text instead of the model's ("": none) */
        if (!nmzp_str(ev)) return api_fail(e, NMZP_E_BAD_REQUEST, "\"end\" is a str: the text that ends the output");
        g->stop = *nmzp_str(ev) ? nmzp_str(ev) : NULL;
    }
    if (nmzp_get_bool(req, "no_cache", &b)) g->no_cache = b;
    if (g->length <= 0) { /* no default length */
        *length_set = 0;
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "no output length: set length N, or generate ... --length N");
    }
    if (img && !nmz_net_image_input(net, &c, &h, &wd, NULL))
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"image\": this model reads no image");
    if (img) { /* a join model's: the file's bytes (PNG); "resize": of another size, fitted */
        int resize = 0;
        nmzp_get_bool(req, "resize", &resize);
        if (!(*image = malloc((size_t)c * (size_t)h * (size_t)wd * sizeof **image)))
            return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        if (nmz_image_decode(img, ib, c, h, wd, resize, *image) != NMZ_OK) {
            free(*image);
            *image = NULL;
            return api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"image\": %s", nmz_last_error());
        }
        g->image = *image;
    }
    *length_set = 1;
    return 0;
}

/* models.generate_stream: one running text, each piece to on_text as it is produced */
static int work_generate_stream_with(nmz_net *net, const nmzp_val *req, int (*on_text)(void *, const char *, size_t), void *arg,
                         int64_t *window, api_error *e, float **image, const char ***stops) {
    nmz_gen_opts g;
    const nmz_vocab *v = nmz_net_vocab(net);
    int64_t count;
    uint64_t seed;
    int length_set;
    char *out = NULL;
    nmz_status s;
    if (gen_options(net, req, &g, stops, &count, &seed, &length_set, image, e)) return -1;
    if (v && v->items) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "streaming is for running text, not a model of items");
    if (count > 1) return api_fail(e, NMZP_E_BAD_REQUEST, "streaming is for one text (count 1)");
    *window = nmz_gen_window(net, &g); /* the stream's head says so, before the text */
    g.seed = seed;
    g.on_text = on_text;
    g.user = arg;
    if ((s = nmz_net_generate(net, &g, &out, NULL)) != NMZ_OK) return api_lib_fail(e, s, "generate");
    free(out);
    return 0;
}

int work_generate_stream(nmz_net *net, const nmzp_val *req, int (*on_text)(void *, const char *, size_t), void *arg,
                         int64_t *window, api_error *e) {
    float *image = NULL; /* "image": a join model's, decoded */
    const char **stops = NULL;
    int r = work_generate_stream_with(net, req, on_text, arg, window, e, &image, &stops);
    free(image);
    free((void *)stops);
    return r;
}

/* chat.turn: the prime is the conversation so far (the program builds it); the session's cache keeps what it
 * shares with the last turn's, so only the new text is encoded. A chat ends at the end of a text too. */
static int work_chat_turn_with(nmz_net *net, nmz_gen_session *gen, const nmzp_val *req, int (*on_text)(void *, const char *, size_t),
                   void *arg, int64_t *reused, int64_t *cached, api_error *e, float **image, const char ***stops) {
    nmz_gen_opts g;
    int64_t count;
    uint64_t seed;
    int length_set;
    char *out = NULL;
    nmz_status s;
    char *bytes = NULL;
    size_t n = 0;
    const unsigned char *b = nmzp_bin(nmzp_get(req, "prime"), &n);
    if (gen_options(net, req, &g, stops, &count, &seed, &length_set, image, e)) return -1;
    if (count > 1) return api_fail(e, NMZP_E_BAD_REQUEST, "a chat turn is one answer (count 1)");
    if (b) { /* the conversation as bytes: a byte-level model's answers need not be valid UTF-8 (round 6c: a 0x00 byte
              * is one of them, read whole) */
        if (!(bytes = malloc(n + 1))) return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
        memcpy(bytes, b, n);
        bytes[n] = '\0';
        g.prime = bytes;
        g.prime_n = n;
    }
    if (!g.prime || !(g.prime_n ? g.prime_n : strlen(g.prime))) {
        free(bytes);
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"prime\" is required (a str, or bin): the conversation so far, ending "
                                               "with the agent prefix");
    }
    g.seed = seed;
    g.stop_at_end = 1;
    g.on_text = on_text;
    g.user = arg;
    s = nmz_gen_session_generate(gen, &g, &out, NULL);
    free(bytes);
    if (s != NMZ_OK) return api_lib_fail(e, s, "chat");
    free(out);
    *reused = nmz_gen_session_reused(gen);
    *cached = nmz_gen_session_cached(gen);
    return 0;
}

int work_chat_turn(nmz_net *net, nmz_gen_session *gen, const nmzp_val *req, int (*on_text)(void *, const char *, size_t),
                   void *arg, int64_t *reused, int64_t *cached, api_error *e) {
    float *image = NULL; /* "image": a join model's, decoded */
    const char **stops = NULL;
    int r = work_chat_turn_with(net, gen, req, on_text, arg, reused, cached, e, &image, &stops);
    free(image);
    free((void *)stops);
    return r;
}

static int work_generate_with(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e, float **image,
                              const char ***stops) {
    nmz_gen_opts g;
    const nmz_vocab *v = nmz_net_vocab(net);
    const char *dataset = nmzp_get_str(req, "dataset");
    char data_file[CFG_PATH] = "";
    int64_t count = 0, i;
    int length_set = 0, new_only = 0, b;
    uint64_t seed = 1;
    if (gen_options(net, req, &g, stops, &count, &seed, &length_set, image, e)) return -1;
    if (nmzp_get_bool(req, "new_only", &b)) new_only = b;
    if (nmz_gen_window(net, &g)) api_size(w, "window", nmz_gen_window(net, &g)); /* the text slides past it */
    if (dataset) {
        char format[16];
        if (store_dataset_files(t_project, dataset, data_file, sizeof data_file, format, sizeof format, NULL, 0, e)) return -1;
    }
    if (new_only && (!v || !v->items)) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "new_only is for models of items (names)");
    if (new_only && !data_file[0] && nmz_net_knows_item(net, "") < 0)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT,
                        "new_only: this model does not record its training items; give \"dataset\"");
    if (!v || !v->items) { /* running text (a BPE model too): one passage per seed */
        char **outs;
        size_t *lens;
        if (!count) count = 1;
        g.seed = seed;
        outs = calloc((size_t)count, sizeof *outs);
        lens = calloc((size_t)count, sizeof *lens);
        if (!outs || !lens) {
            free(outs);
            free(lens);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
        { /* (round 6b) each text's bytes: a byte-level model may write a 0x00 byte, where strlen would stop */
            nmz_status s = nmz_net_generate_batch_n(net, &g, (int)count, outs, NULL, lens);
            if (s != NMZ_OK) {
                free(outs);
                free(lens);
                return api_lib_fail(e, s, "generate");
            }
        }
        nmzp_mw_kstr(w, "kind", "text");
        nmzp_mw_key(w, "texts");
        nmzp_mw_arr(w);
        for (i = 0; i < count; i++) {
            nmzp_buf t;
            nmzp_buf_init(&t);
            if (g.prime) nmzp_buf_add(&t, g.prime, g.prime_n ? g.prime_n : strlen(g.prime));
            nmzp_buf_add(&t, outs[i], lens[i]);
            nmzp_mw_strn(w, t.data ? (const char *)t.data : "", t.data ? t.len : 0);
            nmzp_buf_free(&t);
            free(outs[i]);
        }
        nmzp_mw_end_arr(w);
        free(outs);
        free(lens);
    } else { /* items: distinct ones, judged in seed order (the program's generate) */
        char **seen;
        size_t *seen_len; /* (round 6b) each item's bytes */
        int64_t made = 0, attempts = 0, k;
        if (!count) count = 10;
        g.stop_at_end = 1;
        seen = calloc((size_t)count, sizeof *seen);
        seen_len = calloc((size_t)count, sizeof *seen_len);
        if (!seen || !seen_len) {
            free(seen);
            free(seen_len);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
        nmzp_mw_kstr(w, "kind", "items");
        nmzp_mw_key(w, "items");
        nmzp_mw_arr(w);
        int64_t most = count > INT64_MAX / g_srv.cfg.generate_attempts ? INT64_MAX : count * g_srv.cfg.generate_attempts;
        while (made < count && attempts < most) { /* ([limits] generate_attempts an item: 2.3.0, it was 50, fixed) */
            int64_t left = most - attempts;
            int rows = count - made < 1024 ? (int)(count - made) : 1024, r; /* (at most 1024 a pass) */
            char **outs;
            size_t *lens;
            nmz_status s;
            if (rows > left) rows = (int)left;
            g.seed = seed + (uint64_t)attempts;
            if (gen_aborted(NULL) || !(outs = calloc((size_t)rows, sizeof *outs))) break;
            if (!(lens = calloc((size_t)rows, sizeof *lens))) {
                free(outs);
                break;
            }
            if ((s = nmz_net_generate_batch_n(net, &g, rows, outs, NULL, lens)) != NMZ_OK) { /* (round 6b: bytes) */
                free(outs);
                free(lens);
                for (k = 0; k < made; k++) free(seen[k]);
                free(seen);
                free(seen_len);
                return api_lib_fail(e, s, "generate");
            }
            for (r = 0; r < rows; r++) {
                char *out = outs[r];
                size_t len;
                int dup = 0, known = 0;
                if (made >= count) {
                    free(out);
                    continue;
                }
                attempts++;
                len = lens[r];
                if (len && out[len - 1] == '\n') out[--len] = '\0';
                for (k = 0; k < made && !dup; k++) dup = seen_len[k] == len && !memcmp(seen[k], out, len);
                if (len) {
                    nmzp_buf full;
                    nmzp_buf_init(&full);
                    if (g.prime) nmzp_buf_add(&full, g.prime, g.prime_n ? g.prime_n : strlen(g.prime));
                    nmzp_buf_add(&full, out, len);
                    nmzp_buf_add(&full, "", 1); /* (a 0x00 after the text; the text is its bytes, full.len - 1) */
                    /* (round 6c) compared with its length: a text holding a 0x00 byte is not cut there */
                    known = data_file[0] ? line_in_file(data_file, (const char *)full.data, full.len - 1)
                                         : nmz_net_knows_item_n(net, full.data, full.len - 1) > 0;
                    if (!dup && !(new_only && known)) {
                        nmzp_mw_map(w);
                        nmzp_mw_key(w, "text");
                        nmzp_mw_strn(w, (const char *)full.data, full.len - 1);
                        nmzp_mw_kbool(w, "known", known);
                        nmzp_mw_end_map(w);
                    }
                    nmzp_buf_free(&full);
                }
                if (!len || dup || (new_only && known)) {
                    free(out);
                    continue;
                }
                seen_len[made] = len;
                seen[made++] = out;
            }
            free(outs);
            free(lens);
        }
        nmzp_mw_end_arr(w);
        api_size(w, "attempts", attempts);
        for (i = 0; i < made; i++) free(seen[i]);
        free(seen);
        free(seen_len);
    }
    return 0;
}

/* an image-output model's: "image" (PNG bytes, "resize": of another size, fitted) in, the image it gives out as PNG
 * bytes ("seed": nothing to draw) */
static int work_generate_image(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    size_t ib = 0, n = 0;
    const unsigned char *img = nmzp_bin(nmzp_get(req, "image"), &ib);
    int64_t in[3], c, h, wd;
    int resize = 0, rc;
    float *x = NULL, *y = NULL;
    unsigned char *png = NULL;
    nmz_status s;
    if (!img) return api_fail(e, NMZP_E_BAD_REQUEST, "\"image\" is required: an image-output model's input (PNG bytes)");
    image_in(net, in);
    nmz_net_image_output(net, &c, &h, &wd);
    nmzp_get_bool(req, "resize", &resize);
    if (!(x = malloc((size_t)in[0] * (size_t)in[1] * (size_t)in[2] * sizeof *x)) ||
        !(y = malloc((size_t)c * (size_t)h * (size_t)wd * sizeof *y))) {
        free(x);
        return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    }
    if (nmz_image_decode(img, ib, in[0], in[1], in[2], resize, x) != NMZ_OK)
        rc = api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"image\": %s", nmz_last_error());
    else if ((s = nmz_net_predict(net, x, y)) != NMZ_OK || (s = nmz_image_encode(y, c, h, wd, &png, &n)) != NMZ_OK)
        rc = api_lib_fail(e, s, "generate");
    else {
        nmzp_mw_kstr(w, "kind", "image");
        nmzp_mw_kbin(w, "image", png, n);
        rc = 0;
    }
    free(x);
    free(y);
    free(png);
    return rc;
}

/* a diffusion model's: "prime" (the text the images show; none: no text) to "count" images by DDIM ("steps",
 * "guidance", "seed"), each a PNG file's bytes */
static int work_generate_diffusion(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    nmz_diffuse_opts o = nmz_diffuse_defaults();
    int64_t steps = o.steps, count = 1, c, h, wd, k;
    long long seed = (long long)o.seed;
    double g = o.guidance;
    int bad = 0, rc = 0;
    float *y = NULL;
    nmz_status s;
    /* (1..its timesteps, an int in the library; PROTOCOL.md: it was 100 000) */
    get_int(req, "steps", 1, INT_MAX, &steps, e, &bad);
    get_count(req, INT64_MAX, &count, e, &bad); /* (2.3.0: max_generate_count alone; it was 1024 at most too) */
    if (bad) return -1;
    if (!nmzp_is_nil(nmzp_get(req, "seed")) && (!nmzp_get_int(req, "seed", &seed) || seed < 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "seed is a non-negative integer");
    if (!nmzp_is_nil(nmzp_get(req, "guidance")) && (!nmzp_get_num(req, "guidance", &g) || !(g >= 0 && isfinite(g))))
        return api_fail(e, NMZP_E_BAD_REQUEST, "guidance is a finite number of 0 or more (1: none)"); /* (round 5d: 100 at most before) */
    o.steps = (int)steps;
    o.guidance = g;
    o.seed = (uint64_t)seed;
    nmz_net_image_output(net, &c, &h, &wd);
    if (!(y = malloc((size_t)count * (size_t)c * (size_t)h * (size_t)wd * sizeof *y)))
        return api_fail(e, NMZP_E_OUT_OF_MEMORY, "out of memory");
    if ((s = nmz_net_diffuse(net, nmzp_get_str(req, "prime"), count, &o, y)) != NMZ_OK) {
        free(y);
        return api_lib_fail(e, s, "generate");
    }
    nmzp_mw_kstr(w, "kind", "images");
    nmzp_mw_kint(w, "seed", seed);
    nmzp_mw_key(w, "images");
    nmzp_mw_arr(w);
    for (k = 0; k < count && !rc; k++) {
        unsigned char *png = NULL;
        size_t n = 0;
        if ((s = nmz_image_encode(y + (size_t)k * (size_t)c * (size_t)h * (size_t)wd, c, h, wd, &png, &n)) != NMZ_OK)
            rc = api_lib_fail(e, s, "generate");
        else nmzp_mw_bin(w, png, n);
        free(png);
    }
    nmzp_mw_end_arr(w);
    free(y);
    return rc;
}

int work_generate(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    float *image = NULL; /* "image": a join model's, decoded */
    int r;
    if (nmz_net_diffusion(net, NULL)) return work_generate_diffusion(net, req, w, e);
    if (nmz_net_image_output(net, NULL, NULL, NULL)) return work_generate_image(net, req, w, e);
    {
        const char **stops = NULL;
        r = work_generate_with(net, req, w, e, &image, &stops);
        free((void *)stops);
    }
    free(image);
    return r;
}

/* --------------------------------------------------------------- trace */

/* the sample of models.trace, .step and .gradcheck into x and t (empty tensors): "text" for a text model (last_only:
 * the last position's target only, the view compare shows), else "inputs" and "target", or "dataset" and "sample" */
static int request_sample(nmz_net *net, const nmzp_val *req, int last_only, nmz_tensor *x, nmz_tensor *t, api_error *e) {
    const nmz_layer *l0 = nmz_net_layer_count(net) ? nmz_net_layer(net, 0) : NULL;
    int64_t nin = nmz_net_input_size(net), nout = nmz_net_output_size(net), k, shape[NMZ_MAX_RANK + 1];
    int rank = 1;
    if (!l0) return api_fail(e, NMZP_E_INVALID_ARGUMENT, "the model has no layers");
    if (nmz_net_is_sequence(net)) { /* the text: inputs = all but its last unit, targets = the next ones */
        const char *text = nmzp_get_str(req, "text");
        int *ids = NULL;
        int64_t m = 0, V = nout, s2[3];
        if (!text) return api_fail(e, NMZP_E_BAD_REQUEST, "a text model takes \"text\"");
        if (encode_text(net, text, 2, INT64_MAX, &ids, &m, e)) return -1; /* each predicts the next (2.3.0: any; it was 10 000) */
        shape[0] = 1;
        shape[1] = m - 1;
        s2[0] = 1;
        s2[1] = m - 1;
        s2[2] = V;
        if (nmz_tensor_init(x, 2, shape) != NMZ_OK || nmz_tensor_init(t, 3, s2) != NMZ_OK) {
            free(ids);
            nmz_tensor_free(x);
            return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        }
        for (k = 0; k < m - 1; k++) {
            x->data[k] = (float)ids[k];
            if (!last_only || k == m - 2) t->data[(size_t)k * (size_t)V + (size_t)ids[k + 1]] = 1.0f; /* last_only: compare's view */
        }
        free(ids);
    } else {
        const nmzp_val *in = nmzp_get(req, "inputs"), *tg = nmzp_get(req, "target");
        const char *dataset = nmzp_get_str(req, "dataset");
        shape[0] = 1;
        for (k = 0; k < l0->in_rank; k++) shape[rank++] = l0->in_shape[k];
        if (nmz_tensor_init(x, rank, shape) != NMZ_OK) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        {
            int64_t ts[2];
            ts[0] = 1;
            ts[1] = nout;
            if (nmz_tensor_init(t, 2, ts) != NMZ_OK) {
                nmz_tensor_free(x);
                return api_fail(e, NMZP_E_INTERNAL, "out of memory");
            }
        }
        if (dataset) {
            int64_t sample = 0;
            int bad = 0;
            nmz_dataset *ds = NULL;
            get_int(req, "sample", 0, INT64_MAX - 1, &sample, e, &bad); /* (2.3.0: whole; it was an int) */
            if (bad || work_data(net, dataset, sample + 1, -1, 0, &ds, e)) return -1;
            if (sample >= ds->n_samples) {
                api_fail(e, NMZP_E_INVALID_ARGUMENT, "sample %" PRId64 " is out of range (0..%" PRId64 ")", sample,
                         ds->n_samples - 1);
                work_dataset_free(ds);
                return -1;
            }
            nmz_dataset_inputs(ds, NULL, sample, 1, x->data); /* cut now from a lazy series */
            memcpy(t->data, ds->y + (size_t)sample * (size_t)nout, (size_t)nout * sizeof(float));
            work_dataset_free(ds);
        } else {
            float *xv = NULL, *tv = NULL;
            int64_t rx = 0, rt = 0;
            if (!in || numbers(in, "inputs", nin, 1, &xv, &rx, e) || rx != 1) {
                if (in && !e->message)
                    api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"inputs\": one sample of %" PRId64 " number(s)", nin);
                if (!in) api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"inputs\": %" PRId64 " number(s) for this model", nin);
                free(xv);
                return -1;
            }
            if (!tg || numbers(tg, "target", nout, 1, &tv, &rt, e) || rt != 1) {
                if (!tg) api_fail(e, NMZP_E_INVALID_ARGUMENT, "\"target\": %" PRId64 " number(s) for this model", nout);
                free(xv);
                free(tv);
                return -1;
            }
            memcpy(x->data, xv, (size_t)nin * sizeof(float));
            memcpy(t->data, tv, (size_t)nout * sizeof(float));
            free(xv);
            free(tv);
        }
    }
    return 0;
}

/* a recording as the library's JSON lines (through a scratch file), at most the server's max_events; the sizes the
 * lines carry (a pass's step, a time step, the items' shapes) noted (§4.5) */
static int trace_lines(nmz_trace_recorder *rec, nmzp_buf *out, int64_t *events, int *truncated, api_error *e) {
    char path[CFG_PATH], tname[64], hex[13];
    unsigned char rnd[6];
    size_t i, n;
    FILE *f;
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(tname, sizeof tname, ".trace.%s.tmp", hex);
    if (plat_join(path, sizeof path, g_srv.cfg.datasets_dir, tname) || !(f = plat_fopen(path, "w+b")))
        return api_fail(e, NMZP_E_INTERNAL, "cannot write the trace");
    n = nmz_trace_recorder_count(rec);
    if (n > (size_t)g_srv.cfg.trace_max_events) {
        n = (size_t)g_srv.cfg.trace_max_events;
        *truncated = 1;
    }
    for (i = 0; i < n; i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        int k, d;
        api_size_seen("step", ev->step);
        api_size_seen("time_step", ev->time_step);
        for (k = 0; k < ev->n_items; k++)
            for (d = 0; ev->items[k].t && d < ev->items[k].t->rank; d++) api_size_seen("shape", ev->items[k].t->shape[d]);
        nmz_trace_event_write_json(ev, f);
    }
    fclose(f);
    {
        size_t len;
        char *text = plat_read_file(path, SIZE_MAX, &len); /* (2.3.0: whole; it was at most 2 GiB) */
        plat_remove(path);
        if (!text) return api_fail(e, NMZP_E_INTERNAL, "cannot read the trace back");
        nmzp_buf_add(out, text, len);
        free(text);
    }
    *events = (int64_t)n;
    return 0;
}

int work_trace(nmz_net *net, const nmzp_val *req, nmzp_buf *out, int64_t *events, int *truncated, api_error *e) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_trace_pass p;
    nmz_status s;
    int last_only = 0, r = -1;
    memset(&p, 0, sizeof p);
    *events = *truncated = 0;
    nmzp_get_bool(req, "last_only", &last_only);
    if (request_sample(net, req, last_only && nmz_net_is_sequence(net), &x, &t, e)) goto out;
    /* the program's trace: an evaluation pass, every gradient, the update previewed (nothing changes); its memory and
     * the trace's checked first */
    if ((s = nmz_net_trace_pass(net, &x, &t, nmz_net_train_config(net), 0, NMZ_PASS_RECORD, -1, &p)) != NMZ_OK) {
        api_lib_fail(e, s, "trace");
        goto out;
    }
    r = trace_lines(p.rec, out, events, truncated, e) ? -1 : 0;
out:
    nmz_trace_pass_free(&p);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    return r;
}

/* every parameter after the other (a host copy): the size of a step's update */
static float *params_copy(nmz_net *net) {
    size_t n = (size_t)nmz_net_param_count(net), at = 0;
    float *p = n <= SIZE_MAX / sizeof *p ? malloc((n ? n : 1) * sizeof *p) : NULL;
    int i, j;
    for (i = 0; p && i < nmz_net_layer_count(net); i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const nmz_tensor *v = nmz_layer_param_value(l, j);
            if (at + (size_t)v->size > n) break;
            memcpy(p + at, v->data, (size_t)v->size * sizeof *p);
            at += (size_t)v->size;
        }
    }
    return p;
}

int work_step(nmz_net *net, const nmzp_val *req, nmzp_buf *out, int64_t *events, int *truncated, nmzp_mw *w,
              api_error *e) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_trace_recorder *rec = NULL;
    nmz_train_opts o = *nmz_net_train_config(net);
    nmz_status s;
    float *before = NULL, *after = NULL;
    double L = 0, L_after = 0, sq = 0, mx = 0;
    size_t i, n = (size_t)nmz_net_param_count(net);
    int want_trace = 0, r = -1;
    *events = *truncated = 0;
    nmzp_get_bool(req, "trace", &want_trace);
    /* this step's (2.3.0's round 5d: the steps it parses are o's own, freed at the end; the net's are not o's) */
    if ((nmzp_get(req, "options") || nmzp_get(req, "args")) && work_options(req, &o, e)) {
        nmz_train_opts_free(&o);
        return -1;
    }
    if (request_sample(net, req, 0, &x, &t, e)) goto out;
    if (!(before = params_copy(net)) || (want_trace && nmz_trace_recorder_create(&rec) != NMZ_OK)) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    /* the program's step: a pass in training mode, its gradients, one update (one backward pass) */
    if (rec) nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    s = nmz_net_forward_mode(net, &x, 1, NULL);
    if (s == NMZ_OK) s = nmz_net_backward(net, &t, &L);
    if (s == NMZ_OK && o.clip_norm > 0) s = nmz_net_clip_gradients(net, o.clip_norm, NULL, NULL);
    if (s == NMZ_OK) s = nmz_net_optimizer_step(net, &o, o.learning_rate);
    nmz_net_set_trace(net, NULL, NULL);
    /* the loss after the update, on the same input (evaluation mode) */
    if (s == NMZ_OK) s = nmz_net_forward_mode(net, &x, 0, NULL);
    if (s == NMZ_OK) s = nmz_net_compute_loss(net, &t, &L_after);
    if (s != NMZ_OK) {
        api_lib_fail(e, s, "step");
        goto out;
    }
    if (rec && (nmz_trace_recorder_status(rec) != NMZ_OK || trace_lines(rec, out, events, truncated, e))) {
        if (!e->message) api_fail(e, NMZP_E_INTERNAL, "out of memory while recording the trace");
        goto out;
    }
    if (!(after = params_copy(net))) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory");
        goto out;
    }
    for (i = 0; i < n; i++) {
        double d = fabs((double)after[i] - before[i]);
        sq += d * d;
        if (d > mx) mx = d;
    }
    api_size(w, "step", nmz_net_step(net));
    nmzp_mw_kfloat(w, "loss", L);
    nmzp_mw_kfloat(w, "loss_after", L_after);
    nmzp_mw_kfloat(w, "update_norm", sqrt(sq));
    nmzp_mw_kfloat(w, "update_max", mx);
    api_size(w, "weights", (long long)n);
    r = 0;
out:
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    free(before);
    free(after);
    nmz_train_opts_free(&o);
    return r;
}

/* a tensor of a request, the program's own sample: {"shape": [int, ...], "data": bin of float32}; with classes (the
 * model's outputs), a target may give classes instead, {"shape": [int, ...], "ids": bin of int32}: one-hot over the
 * classes, of shape + [classes], all zero where the id is -1 (PROTOCOL §12.6) */
static int request_tensor(const nmzp_val *req, const char *key, int64_t classes, nmz_tensor *out, api_error *e) {
    const nmzp_val *m = nmzp_get(req, key), *sh = nmzp_get(m, "shape");
    size_t n = 0, ni = 0, i;
    const unsigned char *d = nmzp_bin(nmzp_get(m, "data"), &n),
                        *ids = classes > 0 ? nmzp_bin(nmzp_get(m, "ids"), &ni) : NULL;
    int64_t shape[NMZ_MAX_RANK];
    uint64_t count = 1; /* the values the shape names (ids: before the classes) */
    int rank, big = 0;
    nmz_status s;
    if (!m || !sh || sh->type != NMZP_ARRAY || sh->n < 1 || sh->n > (size_t)NMZ_MAX_RANK - (ids != NULL) ||
        (!d && !ids))
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\" is {\"shape\": [int], \"data\": bin of float32}%s", key,
                        classes > 0 ? " or {\"shape\": [int], \"ids\": bin of int32}" : "");
    for (i = 0; i < sh->n; i++) {
        long long v = 0;
        /* (2.3.0) whole: it was at most an int's; the size is checked against the bytes, then by the library */
        if (!nmzp_int(sh->items[i], &v) || v < 1)
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\": its shape is whole numbers from 1", key);
        shape[i] = v;
        if (count > UINT64_MAX / (uint64_t)v) big = 1;
        else count *= (uint64_t)v;
    }
    rank = (int)sh->n;
    /* the bytes sent are what the shape names, checked before anything is allocated for it: a shape past what the
     * bytes hold is refused as the shape it is */
    if (big || count > (uint64_t)(ids ? ni : n) / 4 || count * 4 != (uint64_t)(ids ? ni : n)) {
        char dims[NMZ_MAX_RANK * 22 + 4];
        size_t at = 0;
        for (i = 0; i < sh->n && at < sizeof dims; i++)
            at += (size_t)snprintf(dims + at, sizeof dims - at, "%s%" PRId64, i ? ", " : "[", shape[i]);
        if (at < sizeof dims) snprintf(dims + at, sizeof dims - at, "]");
        return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\": %zu bytes of %s for its shape %s", key, ids ? ni : n,
                        ids ? "ids" : "data", dims);
    }
    if (ids) shape[rank++] = classes;
    if ((s = nmz_tensor_init(out, rank, shape)) != NMZ_OK)
        return s == NMZ_ERR_NOMEM ? api_lib_fail(e, s, key)
                                  : api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\": %s", key, nmz_last_error());
    if (!ids) {
        nmzp_f32_read(d, (size_t)out->size, out->data);
        return 0;
    }
    for (i = 0; i < (size_t)count; i++) { /* nmz_tensor_init zeroed the rest */
        int32_t id;
        nmzp_i32_read(ids + 4 * i, 1, &id);
        if (id < -1 || id >= classes)
            return api_fail(e, NMZP_E_BAD_REQUEST, "\"%s\": the id %" PRId32 " is no class of the model's %" PRId64
                            " (or -1)", key, id, classes);
        if (id >= 0) out->data[i * (size_t)classes + (size_t)id] = 1.0f;
    }
    return 0;
}

static void view_line(const char *line, void *ud) {
    nmzp_buf *b = ud;
    nmzp_buf_add(b, line, strlen(line));
    nmzp_buf_add(b, "\n", 1);
}

/* (2.3.0) a view's count: up to an int's (it was below 10^9) */
static int view_int(const nmzp_val *v, const char *k, int def) {
    long long x;
    return nmzp_get_int(v, k, &x) && x >= -1 && x <= INT_MAX ? (int)x : def;
}

/* (2.3.0) a view's position in a text or an image: whole (a view's int was below 10^9) */
static int64_t view_pos(const nmzp_val *v, const char *k, int64_t def) {
    long long x;
    return nmzp_get_int(v, k, &x) && x >= -1 ? x : def;
}

int work_explain(nmz_net *net, const nmzp_val *req, int apply, nmzp_buf *text, nmzp_mw *w, api_error *e) {
    const nmzp_val *vw = nmzp_get(req, "view"), *at = nmzp_get(vw, "at");
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_train_opts o = *nmz_net_train_config(net);
    nmz_explain_opts eo = nmz_explain_defaults();
    nmz_explain_seq seq;
    nmz_trace_pass p;
    nmz_status s;
    int b, r = -1;
    memset(&p, 0, sizeof p);
    if (!vw || vw->type != NMZP_MAP) return api_fail(e, NMZP_E_BAD_REQUEST, "\"view\" is a map (the view's choices)");
    if ((nmzp_get(req, "options") || nmzp_get(req, "args")) && work_options(req, &o, e)) {
        nmz_train_opts_free(&o); /* (its own steps; the net's are not o's) */
        return -1;
    }
    if (request_tensor(req, "x", 0, &x, e) || request_tensor(req, "t", nmz_net_output_size(net), &t, e)) goto out;
    eo.ascii = nmzp_get_bool(vw, "ascii", &b) && b;
    eo.legend = nmzp_get_bool(vw, "legend", &b) && b;
    eo.full = nmzp_get_bool(vw, "full", &b) && b;
    eo.max_rows = view_int(vw, "max_rows", eo.max_rows);
    eo.max_terms = view_int(vw, "max_terms", eo.max_terms);
    if (at && at->type == NMZP_ARRAY && at->n == 3) {
        long long c = 0, y = 0, xx = 0;
        nmzp_int(at->items[0], &c);
        nmzp_int(at->items[1], &y);
        nmzp_int(at->items[2], &xx);
        eo.at_set = 1;
        eo.at_c = c;
        eo.at_y = y;
        eo.at_x = xx;
    }
    memset(&seq, 0, sizeof seq);
    seq.unit = view_int(vw, "unit", -1);
    seq.layer = view_int(vw, "layer", -1);
    seq.pos = view_pos(vw, "pos", -1);
    seq.head = view_int(vw, "head", -1);
    seq.attn_n = view_int(vw, "attn_n", 1);
    /* the pass and its view, as the program makes them for a model of its own: what the view prints recorded */
    if ((s = nmz_net_trace_view(net, &x, &t, &o, apply, &eo, &seq, &p)) != NMZ_OK) {
        api_lib_fail(e, s, apply ? "step" : "trace");
        goto out;
    }
    seq.sv = p.sv.T ? &p.sv : NULL;
    seq.grad_e = p.grad_e;
    if ((s = nmz_explain_trace(p.rec, net, &eo, apply, &seq, view_line, text)) != NMZ_OK || text->oom) {
        api_fail(e, NMZP_E_INTERNAL, "out of memory writing the view");
        goto out;
    }
    nmzp_mw_kfloat(w, "loss", p.loss);
    api_size(w, "step", nmz_net_step(net));
    nmzp_mw_kstr(w, "format", "text"); /* the view's lines, UTF-8 */
    nmzp_mw_kint(w, "size", (long long)text->len);
    r = 0;
out:
    nmz_trace_pass_free(&p);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_train_opts_free(&o);
    return r;
}

int work_gradcheck(nmz_net *net, const nmzp_val *req, nmzp_mw *w, api_error *e) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result g;
    nmz_status s;
    int r = -1;
    if (request_sample(net, req, 0, &x, &t, e)) goto out;
    if ((s = nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 0, 0, 0, &g)) != NMZ_OK) { /* the program's: evaluation mode */
        api_lib_fail(e, s, "gradcheck");
        goto out;
    }
    api_size(w, "checked", (long long)g.checked);
    api_size(w, "failures", (long long)g.failures);
    api_size(w, "kinks", (long long)g.kinks);
    nmzp_mw_kfloat(w, "max_abs_error", g.max_abs_err);
    nmzp_mw_kfloat(w, "max_rel_error", g.max_rel_err);
    nmzp_mw_key(w, "worst");
    nmzp_mw_map(w);
    nmzp_mw_kint(w, "layer", g.worst_layer);
    nmzp_mw_kstr(w, "param", g.worst_param ? g.worst_param : ""); /* (a pointer since 2.3.0: an array before) */
    api_size(w, "index", (long long)g.worst_index);
    nmzp_mw_kfloat(w, "analytic", g.worst_analytic);
    nmzp_mw_kfloat(w, "numeric", g.worst_numeric);
    nmzp_mw_end_map(w);
    nmzp_mw_kbool(w, "passed", g.failures == 0);
    r = 0;
out:
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    return r;
}

/* ------------------------------------------------------------ options */

char *work_train_describe(const nmz_train_opts *o) {
    /* (2.3.0's round 5d) the library gives the whole length, as snprintf: one buffer of that size */
    size_t n = nmz_train_describe(o, NULL, 0);
    char *t = n < SIZE_MAX ? malloc(n + 1) : NULL;
    if (t) nmz_train_describe(o, t, n + 1);
    return t;
}

char *work_train_setting(const nmz_net *net, int i) {
    size_t n = nmz_net_train_setting_size(net, i); /* (with its NUL) */
    char *t = malloc(n ? n : 1);
    if (!t) return NULL;
    t[0] = '\0';
    if (nmz_net_train_setting(net, i, t, n ? n : 1) != NMZ_OK) t[0] = '\0';
    return t;
}

int work_option_tokens(const nmzp_val *opts, arg_list *a, api_error *e) {
    size_t i;
    if (!opts) return 0;
    if (opts->type != NMZP_MAP) return api_fail(e, NMZP_E_BAD_REQUEST, "\"options\" is a map");
    for (i = 0; i < opts->n; i++) { /* (2.3.0) as many as come, of any length: there were at most 100, a value of
                                     * at most 62 bytes and a name of at most 40 */
        const nmzp_val *v = opts->items[i];
        char *flag, num[40];
        size_t k;
        int bv, r;
        if (nmzp_bool(v, &bv)) {
            if (!strcmp(v->key, "shuffle") || !strcmp(v->key, "carry")) {
                r = arg_push(a, !strcmp(v->key, "shuffle") ? (bv ? "--shuffle" : "--no-shuffle") : (bv ? "--carry" : "--no-carry"), e);
            } else if (!strcmp(v->key, "decay_all")) {
                if (!bv) continue;
                r = arg_push(a, "--decay-all", e);
            } else {
                return api_fail(e, NMZP_E_INVALID_ARGUMENT, "option '%s' is not a true/false option", v->key);
            }
            if (r) return -1;
            continue;
        }
        if (v->type == NMZP_INT) snprintf(num, sizeof num, "%lld", v->i);
        else if (v->type == NMZP_FLOAT) snprintf(num, sizeof num, "%.17g", v->f);
        else if (v->type != NMZP_STR || strlen(v->s) != v->len)
            return api_fail(e, NMZP_E_BAD_REQUEST, "option '%s' needs a number or a string", v->key);
        if (!(flag = str_printf("--%s", v->key))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
        for (k = 2; flag[k]; k++)
            if (flag[k] == '_') flag[k] = '-';
        r = arg_push(a, flag, e) || arg_push(a, v->type == NMZP_STR ? v->s : num, e);
        free(flag);
        if (r) return -1;
    }
    return 0;
}

int work_options(const nmzp_val *req, nmz_train_opts *o, api_error *e) {
    const nmzp_val *args = nmzp_get(req, "args"), *opts = nmzp_get(req, "options");
    arg_list a = {0};
    int i, r = -1;
    unsigned mask = 0;
    if (args && opts) return api_fail(e, NMZP_E_BAD_REQUEST, "send \"options\" or \"args\", not both");
    if (args) {
        if (args->type != NMZP_ARRAY) return api_fail(e, NMZP_E_BAD_REQUEST, "\"args\" is an array of strings");
        for (i = 0; i < (int)args->n; i++) { /* (2.3.0) any number, of any length: they were at most 256 of 63 */
            const char *s = nmzp_str(args->items[i]);
            if (!s || strlen(s) != args->items[i]->len) {
                api_fail(e, NMZP_E_BAD_REQUEST, "\"args\" is an array of strings");
                goto out;
            }
            if (arg_push(&a, s, e)) goto out;
        }
    } else if (work_option_tokens(opts, &a, e)) {
        goto out;
    }
    for (i = 0; i < a.ac; i++) {
        int k = nmz_train_option(a.ac, a.av, &i, o, &mask);
        if (k < 0) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "%s", nmz_last_error());
            goto out;
        }
        if (k == 0) {
            api_fail(e, NMZP_E_INVALID_ARGUMENT, "unknown training option '%s'", a.av[i]);
            goto out;
        }
    }
    r = 0;
out:
    arg_list_free(&a);
    if (r) return r;
    if (o->max_epochs > g_srv.cfg.max_epochs)
        return api_fail(e, NMZP_E_INVALID_ARGUMENT, "epochs %d is more than this server allows (%d)", o->max_epochs,
                        g_srv.cfg.max_epochs);
    return 0;
}
