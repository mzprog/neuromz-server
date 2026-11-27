/* work.c — every call into the NeuroMZ library: building models from
 * words (nmz_model_new), loading them and their data, describing them,
 * choosing the device for the calling thread, and the inference requests.
 * Each request works on its own nmz_net, loaded for it (decision S11), so
 * threads never share a net. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_layer.h"
#include "server.h"

int api_lib_fail(api_error *e, nmz_status s, const char *what) {
    if (s == NMZ_ERR_NOMEM && strstr(nmz_last_error(), "GPU memory"))
        return api_fail(e, 507, "out_of_memory", "%s: %s", what, nmz_last_error());
    if (s == NMZ_ERR_NOMEM) return api_fail(e, 500, "internal", "%s: out of memory", what);
    if (s == NMZ_ERR_NUMERIC) return api_fail(e, 422, "numeric", "%s: %s", what, nmz_last_error());
    if (s == NMZ_ERR_UNSUPPORTED) return api_fail(e, 503, "unavailable", "%s: %s", what, nmz_last_error());
    return api_fail(e, 422, "invalid_argument", "%s: %s", what, nmz_last_error());
}

/* --------------------------------------------------------- building */

typedef struct build_ctx {
    nmzp_jw *lines;
} build_ctx;

static void collect_line(const char *line, void *user) {
    build_ctx *b = (build_ctx *)user;
    if (b->lines) nmzp_jw_str(b->lines, line);
}

/* --data NAME: a text dataset on this server */
static int data_path(const char *name, char *path, size_t n, char *err, size_t errn, void *user) {
    char format[16];
    api_error e;
    (void)user;
    if (!nmzp_name_valid(name)) {
        snprintf(err, errn,
                 "'%s' is not a dataset on this server: upload the text (PUT /v1/datasets/NAME?format=text) and "
                 "pass its name as \"dataset\" (or --data NAME)",
                 name);
        return 1;
    }
    if (store_dataset_files(name, path, n, format, sizeof format, NULL, 0, &e)) {
        snprintf(err, errn, "%s", e.message);
        return 1;
    }
    if (strcmp(format, "text")) {
        snprintf(err, errn, "the dataset '%s' is %s, not text: a text model's vocabulary is built from a text", name,
                 format);
        return 1;
    }
    return 0;
}

/* Before the library allocates anything: every number in the description's
 * layer specs and input shape (the arguments that are not options or their
 * values) at most max_layer_size (decision S10). 0 = fine, -1 = refused. */
static int check_sizes(char *const *args, int n, api_error *e) {
    int i;
    for (i = 0; i < n; i++) {
        const char *p = args[i];
        if (p[0] == '-' && p[1] == '-') { /* an option; its value, if it has one, is checked by the library */
            i++;
            continue;
        }
        while (*p) {
            if (*p >= '0' && *p <= '9') {
                double v = 0;
                while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
                if (v > g_srv.cfg.max_layer_size)
                    return api_fail(e, 422, "invalid_argument",
                                    "'%.60s': %.0f is larger than this server allows in a model ([limits] "
                                    "max_layer_size = %d)",
                                    args[i], v, g_srv.cfg.max_layer_size);
            } else {
                p++;
            }
        }
    }
    return 0;
}

int work_build(char *const *args, int n, const user *u, nmz_net **out, nmzp_jw *lines, api_error *e) {
    nmz_model_env env;
    build_ctx b;
    nmz_status s;
    (void)u;
    *out = NULL;
    if (check_sizes(args, n, e)) return -1;
    memset(&env, 0, sizeof env);
    b.lines = lines;
    env.print = collect_line;
    env.user = &b;
    env.data_path = data_path;
    *out = NULL;
    s = nmz_model_new(n, args, &env, out);
    if (s != NMZ_OK) {
        if (s == NMZ_ERR_NOMEM) return api_fail(e, 413, "payload_too_large", "the model does not fit in memory: %s", nmz_last_error());
        if (s == NMZ_ERR_IO) return api_fail(e, 422, "invalid_argument", "%s", nmz_last_error());
        return api_fail(e, 422, "invalid_argument", "%s", nmz_last_error()[0] ? nmz_last_error() : "the model was not built");
    }
    { /* the weights alone, against the largest model the store keeps */
        double mib = (double)nmz_net_param_count(*out) * sizeof(float) / 1048576.0;
        if (mib > g_srv.cfg.max_model_mb) {
            long long params = (long long)nmz_net_param_count(*out);
            nmz_net_free(*out);
            *out = NULL;
            return api_fail(e, 413, "payload_too_large",
                            "the model has %lld parameters (%.0f MiB), over this server's max_model_mb = %d", params, mib,
                            g_srv.cfg.max_model_mb);
        }
    }
    return 0;
}

int work_load(const char *path, nmz_net **out, api_error *e) {
    nmz_status s = nmz_net_load(out, path);
    if (s != NMZ_OK) {
        *out = NULL;
        return api_fail(e, 422, "invalid_argument", "not a model file NeuroMZ can read: %s", nmz_last_error());
    }
    return 0;
}

/* ------------------------------------------------------------- data */

int work_data(nmz_net *net, const char *dataset, int limit, int header, int seq_len, nmz_dataset **out, api_error *e) {
    char path[CFG_PATH], labels[CFG_PATH], format[16];
    nmz_status s;
    *out = NULL;
    if (!dataset || !*dataset) return api_fail(e, 400, "bad_request", "a dataset is needed");
    if (store_dataset_files(dataset, path, sizeof path, format, sizeof format, labels, sizeof labels, e)) return -1;
    if (nmz_net_is_sequence(net)) {
        nmz_text_opts to = nmz_text_defaults();
        const nmz_vocab *v = nmz_net_vocab(net);
        if (strcmp(format, "text"))
            return api_fail(e, 422, "invalid_argument", "a text model reads text; '%s' is %s", dataset, format);
        if (!v) return api_fail(e, 422, "invalid_argument", "this sequence model has no vocabulary");
        to.vocab = v;
        to.items = v->items;
        to.seq_len = seq_len > 0 ? seq_len
                     : nmz_net_train_config(net)->seq_len > 0 ? nmz_net_train_config(net)->seq_len
                                                              : 64;
        if ((s = nmz_dataset_load_text(out, path, &to)) != NMZ_OK) return api_lib_fail(e, s, "reading the text");
        if (limit > 0 && limit < (*out)->n_samples) nmz_dataset_truncate(*out, limit);
        return 0;
    }
    if (!strcmp(format, "text"))
        return api_fail(e, 422, "invalid_argument", "'%s' is text, but this model is not a text model", dataset);
    if (!strcmp(format, "idx-images")) {
        s = nmz_dataset_load_idx(out, path, labels, limit);
    } else {
        nmz_csv_opts co = nmz_csv_defaults();
        co.n_inputs = nmz_net_input_size(net);
        co.header = header;
        s = nmz_dataset_load_csv(out, path, &co);
        if (s == NMZ_OK && limit > 0 && limit < (*out)->n_samples) nmz_dataset_truncate(*out, limit);
    }
    if (s != NMZ_OK) return api_lib_fail(e, s, "reading the data");
    if ((*out)->n_inputs != nmz_net_input_size(net) || (*out)->n_outputs != nmz_net_output_size(net)) {
        api_fail(e, 422, "invalid_argument",
                 "%s has %d input(s) and %d target value(s) per sample%s, but the model has %d input(s) and %d output(s)",
                 dataset, (*out)->n_inputs, (*out)->n_outputs, (*out)->n_classes ? " (one-hot classes)" : "",
                 nmz_net_input_size(net), nmz_net_output_size(net));
        nmz_dataset_free(*out);
        *out = NULL;
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------- describing */

void work_describe(nmz_net *net, int full, nmzp_jw *w) {
    int i, nl = nmz_net_layer_count(net), nc = nmz_net_class_count(net);
    const nmz_layer *l0 = nl ? nmz_net_layer(net, 0) : NULL;
    const nmz_vocab *v = nmz_net_vocab(net);
    const nmz_train_opts *o = nmz_net_train_config(net);
    nmzp_jw_kint(w, "params", (long long)nmz_net_param_count(net));
    nmzp_jw_kbool(w, "sequence", nmz_net_is_sequence(net));
    nmzp_jw_key(w, "input_shape");
    nmzp_jw_arr(w);
    for (i = 0; l0 && i < l0->in_rank; i++) nmzp_jw_int(w, l0->in_shape[i] == NMZ_ANY_LENGTH ? -1 : l0->in_shape[i]);
    nmzp_jw_end_arr(w);
    nmzp_jw_kint(w, "outputs", nmz_net_output_size(net));
    nmzp_jw_kstr(w, "loss", nmz_loss_name(nmz_net_loss_kind(net)));
    nmzp_jw_kstr(w, "normalization", nmz_norm_name(nmz_net_normalization(net, NULL, NULL, NULL, NULL)));
    if (v) nmzp_jw_kint(w, "vocab_size", v->size);
    else nmzp_jw_knull(w, "vocab_size");
    nmzp_jw_kint(w, "train_steps", nmz_net_step(net));
    if (nc > 0) {
        nmzp_jw_key(w, "classes");
        nmzp_jw_arr(w);
        for (i = 0; i < nc; i++) nmzp_jw_str(w, nmz_net_class_name(net, i));
        nmzp_jw_end_arr(w);
    }
    if (!full) return;
    nmzp_jw_key(w, "layers");
    nmzp_jw_arr(w);
    for (i = 0; i < nl; i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        char d[200];
        long long p = 0;
        int k;
        for (k = 0; k < nmz_layer_param_count(l); k++) p += (long long)nmz_layer_param_value(l, k)->size;
        nmz_layer_describe(l, d, sizeof d);
        nmzp_jw_obj(w);
        nmzp_jw_kint(w, "index", i);
        nmzp_jw_kstr(w, "type", nmz_layer_type(l));
        nmzp_jw_kstr(w, "description", d);
        nmzp_jw_kint(w, "params", p);
        nmzp_jw_end_obj(w);
    }
    nmzp_jw_end_arr(w);
    nmzp_jw_key(w, "config");
    nmzp_jw_obj(w);
    {
        char line[600];
        nmz_train_describe(o, line, sizeof line);
        nmzp_jw_kstr(w, "summary", line);
    }
    nmzp_jw_kstr(w, "optimizer", nmz_optimizer_name(o->optimizer));
    nmzp_jw_knum(w, "lr", o->learning_rate);
    nmzp_jw_knum(w, "momentum", o->momentum);
    nmzp_jw_kint(w, "batch", o->batch_size);
    nmzp_jw_kint(w, "epochs", o->max_epochs);
    nmzp_jw_knum(w, "target_loss", o->target_loss);
    nmzp_jw_kstr(w, "schedule", nmz_schedule_name(o->schedule));
    nmzp_jw_kbool(w, "shuffle", o->shuffle);
    if (o->optimizer == NMZ_OPT_ADAMW) nmzp_jw_knum(w, "weight_decay", o->weight_decay);
    if (o->seq_len > 0) nmzp_jw_kint(w, "seq_len", o->seq_len);
    if (o->val_fraction > 0) nmzp_jw_knum(w, "val", o->val_fraction);
    if (o->clip_norm > 0) nmzp_jw_knum(w, "clip", o->clip_norm);
    if (o->patience > 0) nmzp_jw_kint(w, "patience", o->patience);
    nmzp_jw_end_obj(w);
}

/* ---------------------------------------------------------- devices */

int work_device(const char *requested, char *used, size_t n, api_error *e) {
    const char *dev = requested && *requested ? requested : g_srv.cfg.backend;
    nmz_status s;
    if (strcmp(dev, "auto") && strcmp(dev, "cpu") && strcmp(dev, "cuda"))
        return api_fail(e, 400, "bad_request", "device must be auto, cpu or cuda, got '%s'", dev);
    if (!strcmp(dev, "auto")) dev = g_srv.default_device;
    if (!strcmp(dev, "cuda") && !g_srv.cuda_usable)
        return api_fail(e, 503, "unavailable", "the cuda device is not available on this server: %s", g_srv.cuda_reason);
    if ((s = nmz_backend_select_thread(dev)) != NMZ_OK)
        return api_fail(e, 503, "unavailable", "device %s: %s", dev, nmz_last_error());
    snprintf(used, n, "%s", dev);
    return 0;
}

void work_device_done(void) { nmz_backend_select_thread(NULL); }

/* -------------------------------------------------------- inference */

static int argmax(const float *v, int n) {
    int i, b = 0;
    for (i = 1; i < n; i++)
        if (v[i] > v[b]) b = i;
    return b;
}

/* a JSON number into an int field: 1 = given */
static int get_int(const nmzp_json *req, const char *key, long lo, long hi, long *out, api_error *e, int *bad) {
    double d;
    const nmzp_json *j = nmzp_json_get(req, key);
    if (!j || j->type == NMZP_JSON_NULL) return 0;
    if (!nmzp_json_num(j, &d) || d != floor(d) || d < (double)lo || d > (double)hi) {
        api_fail(e, 400, "bad_request", "%s must be an integer in %ld..%ld", key, lo, hi);
        *bad = 1;
        return 0;
    }
    *out = (long)d;
    return 1;
}

/* the ids of text under the model's vocabulary (normalised as the model does) */
static int encode_text(nmz_net *net, const char *text, int **ids, int *n, api_error *e) {
    const nmz_vocab *v = nmz_net_vocab(net);
    uint32_t *cp = NULL;
    size_t m = 0, k;
    if (!v) return api_fail(e, 422, "invalid_argument", "this model has no vocabulary (it is not a text model)");
    if (nmz_utf8_decode(text, strlen(text), &cp, &m, NULL) != NMZ_OK)
        return api_fail(e, 422, "invalid_argument", "the text is not valid UTF-8");
    m = nmz_text_normalize(cp, m, v->normalize);
    if (m == 0 || m > 100000) {
        free(cp);
        return api_fail(e, 422, "invalid_argument", "the text needs 1 to 100000 characters");
    }
    *ids = malloc(m * sizeof **ids);
    if (!*ids) {
        free(cp);
        return api_fail(e, 500, "internal", "out of memory");
    }
    for (k = 0; k < m; k++) {
        int id = nmz_vocab_index(v, cp[k]);
        if (id < 0) {
            char u[8] = {0};
            nmz_utf8_encode(cp[k], u);
            free(cp);
            free(*ids);
            *ids = NULL;
            return api_fail(e, 422, "invalid_argument", "'%s' (U+%04X) is not in the model's vocabulary", u,
                            (unsigned)cp[k]);
        }
        (*ids)[k] = id;
    }
    free(cp);
    *n = (int)m;
    return 0;
}

static void outputs_json(nmzp_jw *w, nmz_net *net, const float *y, int rows, int nout) {
    int r, k, nc = nmz_net_class_count(net);
    nmzp_jw_key(w, "outputs");
    nmzp_jw_arr(w);
    for (r = 0; r < rows; r++) {
        nmzp_jw_arr(w);
        for (k = 0; k < nout; k++) nmzp_jw_num(w, y[(size_t)r * nout + k]);
        nmzp_jw_end_arr(w);
    }
    nmzp_jw_end_arr(w);
    nmzp_jw_key(w, "predicted");
    nmzp_jw_arr(w);
    for (r = 0; r < rows; r++) nmzp_jw_int(w, argmax(y + (size_t)r * nout, nout));
    nmzp_jw_end_arr(w);
    nmzp_jw_key(w, "classes");
    if (nc == nout) {
        nmzp_jw_arr(w);
        for (k = 0; k < nc; k++) nmzp_jw_str(w, nmz_net_class_name(net, k));
        nmzp_jw_end_arr(w);
    } else {
        nmzp_jw_null(w);
    }
}

int work_predict(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e) {
    const nmzp_json *in = nmzp_json_get(req, "inputs");
    const char *text = nmzp_json_get_str(req, "text"), *dataset = nmzp_json_get_str(req, "dataset");
    int nin = nmz_net_input_size(net), nout = nmz_net_output_size(net), bad = 0;
    nmz_status s;
    if (text) { /* the next character of a text */
        int *ids = NULL, n = 0, i, V, order[10], k;
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y;
        int shape[2];
        if (!nmz_net_is_sequence(net))
            return api_fail(e, 422, "invalid_argument", "\"text\" is for text models; this one takes \"inputs\"");
        if (encode_text(net, text, &ids, &n, e)) return -1;
        shape[0] = 1;
        shape[1] = n;
        if (nmz_tensor_init(&x, 2, shape) != NMZ_OK) {
            free(ids);
            return api_fail(e, 500, "internal", "out of memory");
        }
        for (i = 0; i < n; i++) x.data[i] = (float)ids[i];
        free(ids);
        s = nmz_net_forward(net, &x, &y);
        nmz_tensor_free(&x);
        if (s != NMZ_OK) return api_lib_fail(e, s, "predict");
        V = nout;
        { /* the 10 most likely next characters at the last position */
            const float *p = y->data + (size_t)(n - 1) * V;
            int m = V < 10 ? V : 10, j;
            for (k = 0; k < m; k++) {
                int best = -1;
                for (j = 0; j < V; j++) {
                    int used = 0, q;
                    for (q = 0; q < k; q++) used |= order[q] == j;
                    if (!used && (best < 0 || p[j] > p[best])) best = j;
                }
                order[k] = best;
            }
            nmzp_jw_obj(w);
            nmzp_jw_kstr(w, "text", text);
            nmzp_jw_key(w, "next");
            nmzp_jw_arr(w);
            for (k = 0; k < m; k++) {
                char u[8] = {0};
                nmz_utf8_encode(nmz_net_vocab(net)->codepoints[order[k]], u);
                nmzp_jw_obj(w);
                nmzp_jw_kstr(w, "char", u);
                nmzp_jw_knum(w, "p", p[order[k]]);
                nmzp_jw_end_obj(w);
            }
            nmzp_jw_end_arr(w);
            nmzp_jw_end_obj(w);
        }
        return 0;
    }
    if (nmz_net_is_sequence(net) && in)
        return api_fail(e, 422, "invalid_argument", "a text model takes \"text\" (the characters so far)");
    if (dataset) { /* one sample of a dataset */
        long sample = 0;
        nmz_dataset *ds = NULL;
        float *y;
        get_int(req, "sample", 0, 100000000L, &sample, e, &bad);
        if (bad) return -1;
        if (work_data(net, dataset, (int)sample + 1, -1, 0, &ds, e)) return -1;
        if (sample >= ds->n_samples) {
            int n = ds->n_samples;
            nmz_dataset_free(ds);
            return api_fail(e, 422, "invalid_argument", "sample %ld is out of range (0..%d)", sample, n - 1);
        }
        if (!(y = malloc((size_t)nout * sizeof *y))) {
            nmz_dataset_free(ds);
            return api_fail(e, 500, "internal", "out of memory");
        }
        s = nmz_net_predict(net, ds->x + (size_t)sample * ds->n_inputs, y);
        if (s != NMZ_OK) {
            free(y);
            nmz_dataset_free(ds);
            return api_lib_fail(e, s, "predict");
        }
        nmzp_jw_obj(w);
        outputs_json(w, net, y, 1, nout);
        nmzp_jw_key(w, "targets");
        nmzp_jw_arr(w);
        nmzp_jw_arr(w);
        {
            int k;
            for (k = 0; k < ds->n_outputs; k++) nmzp_jw_num(w, ds->y[(size_t)sample * ds->n_outputs + k]);
        }
        nmzp_jw_end_arr(w);
        nmzp_jw_end_arr(w);
        nmzp_jw_end_obj(w);
        free(y);
        nmz_dataset_free(ds);
        return 0;
    }
    if (!in || in->type != NMZP_JSON_ARRAY || in->n == 0)
        return api_fail(e, 400, "bad_request", "send \"inputs\" (numbers, or arrays of numbers), \"dataset\" + \"sample\", or \"text\"");
    {
        int rows = in->items[0]->type == NMZP_JSON_ARRAY ? (int)in->n : 1, r, k, shape[NMZ_MAX_RANK + 1], rank = 1;
        const nmz_layer *l0 = nmz_net_layer(net, 0);
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y;
        if (rows > 100000) return api_fail(e, 413, "payload_too_large", "at most 100000 samples per request");
        shape[0] = rows;
        for (k = 0; k < l0->in_rank; k++) shape[rank++] = l0->in_shape[k];
        if (nmz_tensor_init(&x, rank, shape) != NMZ_OK) return api_fail(e, 500, "internal", "out of memory");
        for (r = 0; r < rows; r++) {
            const nmzp_json *row = rows == 1 && in->items[0]->type != NMZP_JSON_ARRAY ? in : in->items[r];
            if (row->type != NMZP_JSON_ARRAY || (int)row->n != nin) {
                nmz_tensor_free(&x);
                return api_fail(e, 422, "invalid_argument", "sample %d has %d number(s); the model takes %d", r,
                                row->type == NMZP_JSON_ARRAY ? (int)row->n : 1, nin);
            }
            for (k = 0; k < nin; k++) {
                double d;
                if (!nmzp_json_num(row->items[k], &d)) {
                    nmz_tensor_free(&x);
                    return api_fail(e, 400, "bad_request", "inputs must be numbers");
                }
                x.data[(size_t)r * nin + k] = (float)d;
            }
        }
        s = nmz_net_forward(net, &x, &y);
        nmz_tensor_free(&x);
        if (s != NMZ_OK) return api_lib_fail(e, s, "predict");
        nmzp_jw_obj(w);
        outputs_json(w, net, y->data, rows, nout);
        nmzp_jw_knull(w, "targets");
        nmzp_jw_end_obj(w);
    }
    return 0;
}

int work_test(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e) {
    const char *dataset = nmzp_json_get_str(req, "dataset");
    long limit = 0;
    int bad = 0, header = -1, hb, nout = nmz_net_output_size(net), r, c;
    double loss = 0, acc = 0;
    nmz_dataset *ds = NULL;
    nmz_status s;
    get_int(req, "limit", 0, 1000000000L, &limit, e, &bad);
    if (bad) return -1;
    if (nmzp_json_get_bool(req, "header", &hb)) header = hb;
    if (!dataset) return api_fail(e, 400, "bad_request", "\"dataset\" is required");
    if (work_data(net, dataset, (int)limit, header, 0, &ds, e)) return -1;
    if ((s = nmz_net_evaluate(net, ds, &loss, &acc)) != NMZ_OK) {
        nmz_dataset_free(ds);
        return api_lib_fail(e, s, "test");
    }
    nmzp_jw_obj(w);
    nmzp_jw_kstr(w, "dataset", dataset);
    nmzp_jw_kint(w, "samples", ds->n_samples);
    nmzp_jw_knum(w, "loss", loss);
    nmzp_jw_knum(w, "accuracy", acc);
    if (ds->time_steps && nmz_net_loss_kind(net) == NMZ_LOSS_CROSS_ENTROPY) nmzp_jw_knum(w, "perplexity", exp(loss));
    else nmzp_jw_knull(w, "perplexity");
    if (!ds->time_steps && nout > 1 && nout <= 100) { /* a confusion matrix, in batches */
        int *cm = calloc((size_t)nout * nout, sizeof *cm), nc = nmz_net_class_count(net);
        int bsz = 256, first;
        for (first = 0; cm && first < ds->n_samples; first += bsz) {
            int rows = ds->n_samples - first < bsz ? ds->n_samples - first : bsz, k, shape[NMZ_MAX_RANK + 1], rank = 1;
            const nmz_layer *l0 = nmz_net_layer(net, 0);
            nmz_tensor x = NMZ_TENSOR_EMPTY;
            const nmz_tensor *y;
            shape[0] = rows;
            for (k = 0; k < l0->in_rank; k++) shape[rank++] = l0->in_shape[k];
            if (nmz_tensor_init(&x, rank, shape) != NMZ_OK) break;
            memcpy(x.data, ds->x + (size_t)first * ds->n_inputs, (size_t)rows * ds->n_inputs * sizeof(float));
            s = nmz_net_forward(net, &x, &y);
            if (s == NMZ_OK)
                for (r = 0; r < rows; r++)
                    cm[argmax(ds->y + (size_t)(first + r) * nout, nout) * nout + argmax(y->data + (size_t)r * nout, nout)]++;
            nmz_tensor_free(&x);
            if (s != NMZ_OK) break;
        }
        nmzp_jw_key(w, "classes");
        if (nc == nout) {
            nmzp_jw_arr(w);
            for (c = 0; c < nc; c++) nmzp_jw_str(w, nmz_net_class_name(net, c));
            nmzp_jw_end_arr(w);
        } else {
            nmzp_jw_null(w);
        }
        nmzp_jw_key(w, "confusion");
        if (cm) {
            nmzp_jw_arr(w);
            for (r = 0; r < nout; r++) {
                nmzp_jw_arr(w);
                for (c = 0; c < nout; c++) nmzp_jw_int(w, cm[r * nout + c]);
                nmzp_jw_end_arr(w);
            }
            nmzp_jw_end_arr(w);
        } else {
            nmzp_jw_null(w);
        }
        free(cm);
    } else {
        nmzp_jw_knull(w, "classes");
        nmzp_jw_knull(w, "confusion");
    }
    nmzp_jw_end_obj(w);
    nmz_dataset_free(ds);
    return 0;
}

/* is `full` a line of the text file at path (the known items of new_only) */
static int line_in_file(const char *path, const char *full) {
    size_t n, len = strlen(full);
    char *text = plat_read_file(path, (size_t)256 << 20, &n), *p;
    int found = 0;
    if (!text) return 0;
    for (p = text; p && *p && !found;) {
        char *nl = strchr(p, '\n');
        size_t l = nl ? (size_t)(nl - p) : strlen(p);
        if (l && p[l - 1] == '\r') l--;
        found = l == len && !memcmp(p, full, len);
        p = nl ? nl + 1 : NULL;
    }
    free(text);
    return found;
}

int work_generate(nmz_net *net, const nmzp_json *req, nmzp_jw *w, api_error *e) {
    nmz_gen_opts g = nmz_gen_defaults();
    const nmz_vocab *v = nmz_net_vocab(net);
    const char *dataset = nmzp_json_get_str(req, "dataset");
    char data_file[CFG_PATH] = "";
    long count = 0, n;
    double d;
    int bad = 0, length_set = 0, new_only = 0, b, i;
    uint64_t seed = 1;
    if (!v || !nmz_net_is_sequence(net)) return api_fail(e, 422, "invalid_argument", "generate needs a text model");
    if (nmzp_json_get_str(req, "prime")) g.prime = nmzp_json_get_str(req, "prime");
    if (get_int(req, "length", 1, 1000000, &n, e, &bad)) g.length = (int)n, length_set = 1;
    if (get_int(req, "top_k", 0, 1000000, &n, e, &bad)) g.top_k = (int)n;
    if (get_int(req, "count", 1, 10000, &n, e, &bad)) count = n;
    if (get_int(req, "context", 1, 100000, &n, e, &bad)) g.context = (int)n;
    if (nmzp_json_get(req, "seed")) { /* up to 2^53: the seed is a JSON number */
        if (!nmzp_json_get_num(req, "seed", &d) || d < 0 || d > 9007199254740992.0 || d != floor(d))
            return api_fail(e, 400, "bad_request", "seed must be a non-negative integer");
        seed = (uint64_t)d;
    }
    if (bad) return -1;
    if (nmzp_json_get_num(req, "temperature", &d)) {
        if (!(d > 0)) return api_fail(e, 400, "bad_request", "temperature must be > 0");
        g.temperature = (float)d;
    }
    if (nmzp_json_get_bool(req, "no_cache", &b)) g.no_cache = b;
    if (nmzp_json_get_bool(req, "new_only", &b)) new_only = b;
    if (dataset) {
        char format[16];
        if (store_dataset_files(dataset, data_file, sizeof data_file, format, sizeof format, NULL, 0, e)) return -1;
    }
    if (new_only && !data_file[0] && nmz_net_knows_item(net, "") < 0)
        return api_fail(e, 422, "invalid_argument",
                        "new_only: this model does not record its training items; give \"dataset\"");
    nmzp_jw_obj(w);
    if (!v->items) { /* running text: one passage per seed */
        char **outs;
        if (!count) count = 1;
        if (!length_set) g.length = 300;
        g.seed = seed;
        if (!(outs = calloc((size_t)count, sizeof *outs))) return api_fail(e, 500, "internal", "out of memory");
        {
            nmz_status s = nmz_net_generate_batch(net, &g, (int)count, outs, NULL);
            if (s != NMZ_OK) {
                free(outs);
                return api_lib_fail(e, s, "generate");
            }
        }
        nmzp_jw_kstr(w, "kind", "text");
        nmzp_jw_key(w, "texts");
        nmzp_jw_arr(w);
        for (i = 0; i < count; i++) {
            nmzp_buf t;
            nmzp_buf_init(&t);
            nmzp_buf_str(&t, g.prime ? g.prime : "");
            nmzp_buf_str(&t, outs[i]);
            nmzp_jw_str(w, t.data ? t.data : "");
            nmzp_buf_free(&t);
            free(outs[i]);
        }
        nmzp_jw_end_arr(w);
        free(outs);
    } else { /* items: distinct ones, judged in seed order (the program's generate) */
        char **seen;
        int made = 0, attempts = 0;
        if (!count) count = 10;
        if (!length_set) g.length = 64;
        g.stop_at_end = 1;
        if (!(seen = calloc((size_t)count, sizeof *seen))) return api_fail(e, 500, "internal", "out of memory");
        nmzp_jw_kstr(w, "kind", "items");
        nmzp_jw_key(w, "items");
        nmzp_jw_arr(w);
        while (made < count && attempts < count * 50) {
            int rows = (int)count - made, r, k;
            char **outs;
            nmz_status s;
            if (rows > 1024) rows = 1024;
            if (rows > count * 50 - attempts) rows = (int)count * 50 - attempts;
            g.seed = seed + (uint64_t)attempts;
            if (!(outs = calloc((size_t)rows, sizeof *outs))) break;
            if ((s = nmz_net_generate_batch(net, &g, rows, outs, NULL)) != NMZ_OK) {
                free(outs);
                for (k = 0; k < made; k++) free(seen[k]);
                free(seen);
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
                len = strlen(out);
                if (len && out[len - 1] == '\n') out[--len] = '\0';
                for (k = 0; k < made && !dup; k++) dup = !strcmp(seen[k], out);
                if (len) {
                    nmzp_buf full;
                    nmzp_buf_init(&full);
                    nmzp_buf_str(&full, g.prime ? g.prime : "");
                    nmzp_buf_str(&full, out);
                    known = data_file[0] ? line_in_file(data_file, full.data) : nmz_net_knows_item(net, full.data) > 0;
                    if (!dup && !(new_only && known)) {
                        nmzp_jw_obj(w);
                        nmzp_jw_kstr(w, "text", full.data);
                        nmzp_jw_kbool(w, "known", known);
                        nmzp_jw_end_obj(w);
                    }
                    nmzp_buf_free(&full);
                }
                if (!len || dup || (new_only && known)) {
                    free(out);
                    continue;
                }
                seen[made++] = out;
            }
            free(outs);
        }
        nmzp_jw_end_arr(w);
        nmzp_jw_kint(w, "attempts", attempts);
        for (i = 0; i < made; i++) free(seen[i]);
        free(seen);
    }
    nmzp_jw_end_obj(w);
    return 0;
}

/* --------------------------------------------------------------- trace */

int work_trace(nmz_net *net, const nmzp_json *req, nmzp_buf *out, int *events, int *truncated, api_error *e) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_trace_recorder *rec = NULL;
    const nmz_layer *l0 = nmz_net_layer_count(net) ? nmz_net_layer(net, 0) : NULL;
    int nin = nmz_net_input_size(net), nout = nmz_net_output_size(net), k, rank = 1, shape[NMZ_MAX_RANK + 1];
    nmz_train_opts o = *nmz_net_train_config(net);
    nmz_status s;
    size_t i, n;
    char path[CFG_PATH], tname[64], hex[13];
    unsigned char rnd[6];
    FILE *f;
    *events = *truncated = 0;
    if (!l0) return api_fail(e, 422, "invalid_argument", "the model has no layers");
    if (nmz_net_is_sequence(net)) { /* the text: inputs = all but the last character, targets = the next ones */
        const char *text = nmzp_json_get_str(req, "text");
        int *ids = NULL, m = 0, V = nout, s2[3];
        if (!text) return api_fail(e, 400, "bad_request", "a text model traces \"text\"");
        if (encode_text(net, text, &ids, &m, e)) return -1;
        if (m < 2 || m > 10000) {
            free(ids);
            return api_fail(e, 422, "invalid_argument", "the text needs 2 to 10000 characters (each predicts the next)");
        }
        shape[0] = 1;
        shape[1] = m - 1;
        s2[0] = 1;
        s2[1] = m - 1;
        s2[2] = V;
        if (nmz_tensor_init(&x, 2, shape) != NMZ_OK || nmz_tensor_init(&t, 3, s2) != NMZ_OK) {
            free(ids);
            nmz_tensor_free(&x);
            return api_fail(e, 500, "internal", "out of memory");
        }
        for (k = 0; k < m - 1; k++) {
            x.data[k] = (float)ids[k];
            t.data[(size_t)k * V + ids[k + 1]] = 1.0f;
        }
        free(ids);
    } else {
        const nmzp_json *in = nmzp_json_get(req, "inputs"), *tg = nmzp_json_get(req, "target");
        const char *dataset = nmzp_json_get_str(req, "dataset");
        shape[0] = 1;
        for (k = 0; k < l0->in_rank; k++) shape[rank++] = l0->in_shape[k];
        if (nmz_tensor_init(&x, rank, shape) != NMZ_OK) return api_fail(e, 500, "internal", "out of memory");
        {
            int ts[2];
            ts[0] = 1;
            ts[1] = nout;
            if (nmz_tensor_init(&t, 2, ts) != NMZ_OK) {
                nmz_tensor_free(&x);
                return api_fail(e, 500, "internal", "out of memory");
            }
        }
        if (dataset) {
            long sample = 0;
            int bad = 0;
            nmz_dataset *ds = NULL;
            get_int(req, "sample", 0, 100000000L, &sample, e, &bad);
            if (bad || work_data(net, dataset, (int)sample + 1, -1, 0, &ds, e)) goto fail;
            if (sample >= ds->n_samples) {
                api_fail(e, 422, "invalid_argument", "sample %ld is out of range (0..%d)", sample, ds->n_samples - 1);
                nmz_dataset_free(ds);
                goto fail;
            }
            memcpy(x.data, ds->x + (size_t)sample * nin, (size_t)nin * sizeof(float));
            memcpy(t.data, ds->y + (size_t)sample * nout, (size_t)nout * sizeof(float));
            nmz_dataset_free(ds);
        } else {
            if (!in || in->type != NMZP_JSON_ARRAY || (int)in->n != nin) {
                api_fail(e, 422, "invalid_argument", "\"inputs\": %d number(s) for this model", nin);
                goto fail;
            }
            if (!tg || tg->type != NMZP_JSON_ARRAY || (int)tg->n != nout) {
                api_fail(e, 422, "invalid_argument", "\"target\": %d number(s) for this model", nout);
                goto fail;
            }
            for (k = 0; k < nin; k++) {
                double d = 0;
                if (!nmzp_json_num(in->items[k], &d)) {
                    api_fail(e, 400, "bad_request", "inputs must be numbers");
                    goto fail;
                }
                x.data[k] = (float)d;
            }
            for (k = 0; k < nout; k++) {
                double d = 0;
                if (!nmzp_json_num(tg->items[k], &d)) {
                    api_fail(e, 400, "bad_request", "target must be numbers");
                    goto fail;
                }
                t.data[k] = (float)d;
            }
        }
    }
    if (nmz_trace_recorder_create(&rec) != NMZ_OK) {
        api_fail(e, 500, "internal", "out of memory");
        goto fail;
    }
    /* the program's trace: an evaluation pass, every gradient, the update previewed (nothing changes) */
    nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    s = nmz_net_forward_mode(net, &x, 0, NULL);
    if (s == NMZ_OK) s = nmz_net_backward(net, &t, NULL);
    if (s == NMZ_OK && o.clip_norm > 0) s = nmz_net_clip_gradients(net, o.clip_norm, NULL, NULL);
    if (s == NMZ_OK) s = nmz_net_optimizer_preview(net, &o, o.learning_rate);
    nmz_net_set_trace(net, NULL, NULL);
    if (s != NMZ_OK) {
        api_lib_fail(e, s, "trace");
        goto fail;
    }
    if (nmz_trace_recorder_status(rec) != NMZ_OK) {
        api_fail(e, 500, "internal", "out of memory while recording the trace");
        goto fail;
    }
    /* the library's own JSON lines, through a scratch file */
    nmzp_random(rnd, sizeof rnd);
    nmzp_hex(rnd, sizeof rnd, hex);
    snprintf(tname, sizeof tname, ".trace.%s.tmp", hex);
    if (plat_join(path, sizeof path, g_srv.cfg.datasets_dir, tname) || !(f = plat_fopen(path, "w+b"))) {
        api_fail(e, 500, "internal", "cannot write the trace");
        goto fail;
    }
    n = nmz_trace_recorder_count(rec);
    if (n > (size_t)g_srv.cfg.trace_max_events) {
        n = (size_t)g_srv.cfg.trace_max_events;
        *truncated = 1;
    }
    for (i = 0; i < n; i++) nmz_trace_event_write_json(nmz_trace_recorder_get(rec, i), f);
    fclose(f);
    {
        size_t len;
        char *text = plat_read_file(path, (size_t)1 << 31, &len);
        plat_remove(path);
        if (!text) {
            api_fail(e, 500, "internal", "cannot read the trace back");
            goto fail;
        }
        nmzp_buf_add(out, text, len);
        free(text);
    }
    *events = (int)n;
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    return 0;
fail:
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    return -1;
}

/* ------------------------------------------------------------ options */

int work_option_tokens(const nmzp_json *opts, char **av, char (*store)[64], int max, int *ac, api_error *e) {
    size_t i;
    if (!opts) return 0;
    if (opts->type != NMZP_JSON_OBJECT || opts->n > 100) return api_fail(e, 400, "bad_request", "\"options\" is an object");
    for (i = 0; i < opts->n; i++) {
        const nmzp_json *v = opts->items[i];
        char flag[64];
        size_t k;
        int bv;
        if (*ac + 2 > max) return api_fail(e, 400, "bad_request", "too many options");
        if (strlen(v->key) > 40) return api_fail(e, 422, "invalid_argument", "unknown training option '%.40s'", v->key);
        snprintf(flag, sizeof flag, "--%s", v->key);
        for (k = 2; flag[k]; k++)
            if (flag[k] == '_') flag[k] = '-';
        if (nmzp_json_bool(v, &bv)) {
            if (!strcmp(v->key, "shuffle") || !strcmp(v->key, "carry")) {
                snprintf(store[*ac], 64, "--%s%s", bv ? "" : "no-", v->key);
            } else if (!strcmp(v->key, "decay_all")) {
                if (!bv) continue;
                snprintf(store[*ac], 64, "--decay-all");
            } else {
                return api_fail(e, 422, "invalid_argument", "option '%s' is not a true/false option", v->key);
            }
            av[*ac] = store[*ac];
            (*ac)++;
            continue;
        }
        snprintf(store[*ac], 64, "%s", flag);
        av[*ac] = store[*ac];
        (*ac)++;
        if (v->type == NMZP_JSON_NUMBER) snprintf(store[*ac], 64, "%.17g", v->number);
        else if (v->type == NMZP_JSON_STRING && v->len < 63) snprintf(store[*ac], 64, "%s", v->string);
        else return api_fail(e, 400, "bad_request", "option '%s' needs a number or a string", v->key);
        av[*ac] = store[*ac];
        (*ac)++;
    }
    return 0;
}

int work_options(const nmzp_json *req, nmz_train_opts *o, api_error *e) {
    const nmzp_json *args = nmzp_json_get(req, "args"), *opts = nmzp_json_get(req, "options");
    char *av[256], store[256][64];
    int ac = 0, i;
    unsigned mask = 0;
    if (args && opts) return api_fail(e, 400, "bad_request", "send \"options\" or \"args\", not both");
    if (args) {
        if (args->type != NMZP_JSON_ARRAY || args->n > 256) return api_fail(e, 400, "bad_request", "\"args\" is an array of strings");
        for (i = 0; i < (int)args->n; i++) {
            const char *s = nmzp_json_str(args->items[i]);
            if (!s || strlen(s) >= 64) return api_fail(e, 400, "bad_request", "\"args\" holds strings of up to 63 characters");
            strcpy(store[ac], s);
            av[ac] = store[ac];
            ac++;
        }
    } else if (work_option_tokens(opts, av, store, 256, &ac, e)) {
        return -1;
    }
    for (i = 0; i < ac; i++) {
        int r = nmz_train_option(ac, av, &i, o, &mask);
        if (r < 0) return api_fail(e, 422, "invalid_argument", "%s", nmz_last_error());
        if (r == 0) return api_fail(e, 422, "invalid_argument", "unknown training option '%s'", av[i]);
    }
    if (o->max_epochs > g_srv.cfg.max_epochs)
        return api_fail(e, 422, "invalid_argument", "epochs %d is more than this server allows (%d)", o->max_epochs,
                        g_srv.cfg.max_epochs);
    return 0;
}
