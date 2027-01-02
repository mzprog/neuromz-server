/* jobs_batches.c — batches of jobs (PROTOCOL.md §12.10) and the
 * subscriptions to a job's events (§9), on the queue of jobs.c. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nmzp_json.h"
#include "server.h"
#include "jobs_internal.h"

/* ------------------------------------------------------------ batches */

static void batch_object(const batch *b, nmzp_mw *w) { /* lock held */
    job *j;
    int64_t counts[N_STATES] = {0}, njobs = 0, unknown = 0, paused = 0;
    long long done = 0, total = 0; /* epochs x batches of big jobs */
    int i;
    const char *state;
    for (j = g_jobs; j; j = j->next) {
        long long t;
        if (strcmp(j->batch_id, b->id)) continue;
        njobs++;
        counts[j->state]++;
        if (WAITING(j) && j->paused) paused++;
        done += j->batches_done;
        t = steps_total(j);
        if (j->state == J_SUCCEEDED && t < j->batches_done) t = j->batches_done;
        if (!t && !(j->type[0] && strcmp(j->type, "train"))) unknown++; /* predict, importance: no mini-batches */
        total += t;
    }
    if (counts[J_RUNNING] || counts[J_PREPARING]) state = "running";
    else if (counts[J_QUEUED] || counts[J_HELD]) state = counts[J_SUCCEEDED] + counts[J_FAILED] + counts[J_CANCELLED] + counts[J_INTERRUPTED] ? "running" : "queued";
    else if (!njobs) state = "empty";
    else if (counts[J_INTERRUPTED]) state = "interrupted";
    else if (counts[J_FAILED]) state = "failed";
    else if (counts[J_CANCELLED]) state = "cancelled";
    else state = "succeeded";
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "id", b->id);
    nmzp_mw_kstr(w, "project", b->project);
    nmzp_mw_kstr(w, "owner", b->owner);
    nmzp_mw_kstr(w, "label", b->label && b->label[0] ? b->label : NULL);
    nmzp_mw_kint(w, "created", b->created);
    if (b->expected) nmzp_mw_kint(w, "expected", b->expected); /* the jobs announced at its creation */
    nmzp_mw_kstr(w, "state", state);
    nmzp_mw_kint(w, "jobs", njobs);
    nmzp_mw_kint(w, "jobs_finished", counts[J_SUCCEEDED] + counts[J_FAILED] + counts[J_CANCELLED] + counts[J_INTERRUPTED]);
    nmzp_mw_key(w, "counts");
    nmzp_mw_map(w);
    for (i = 0; i < N_STATES; i++) nmzp_mw_kint(w, k_state[i], counts[i]);
    nmzp_mw_end_map(w);
    api_size(w, "done", done);
    api_size(w, "total", total);
    nmzp_mw_kint(w, "total_unknown", unknown); /* jobs that have not started: their batches are not known yet */
    nmzp_mw_kint(w, "paused", paused); /* (round 6a: batch-pause) its waiting jobs held back (a user's or the server's) */
    nmzp_mw_kstr(w, "unit", "batches");
    nmzp_mw_end_map(w);
}

int jobs_batch_create(const char *project, const char *label, int64_t jobs, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    if (!(b = calloc(1, sizeof *b))) return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    if (label && *label && !(b->label = str_printf("%s", label))) {
        free(b);
        return api_fail(e, NMZP_E_INTERNAL, "out of memory");
    }
    plat_lock(&g_mu);
    if (jobs > 0) { /* all of them fit now (queued or held), or the batch is refused whole */
        int64_t q, h;
        promote();
        jobs_room_now(project, u->name, &q, &h);
        if (jobs > q + h) {
            plat_unlock(&g_mu);
            free(b->label);
            free(b);
            return api_fail(e, NMZP_E_QUEUE_FULL, "a batch of %" PRId64 " jobs does not fit: %" PRId64 " fit now (%" PRId64 " in the queue, %" PRId64 " held for "
                            "it; max_held_per_user %d, max_held %d); submit at most %" PRId64 ", or wait for jobs to finish",
                            jobs, q + h, q, h, g_srv.cfg.max_held_per_user, g_srv.cfg.max_held, q + h);
        }
        b->expected = jobs;
    }
    b->seq = ++g_bseq;
    snprintf(b->id, sizeof b->id, "b%" PRId64, b->seq);
    snprintf(b->project, sizeof b->project, "%s", project);
    snprintf(b->owner, sizeof b->owner, "%s", u->name);
    b->created = nmzp_now();
    b->next = g_batches;
    g_batches = b;
    write_batch(b);
    batch_object(b, w);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s project=%s user=%s", b->id, project, log_quote(u->name));
    return 0;
}

int jobs_batch_json(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    int ok;
    plat_lock(&g_mu);
    b = find_batch(id);
    ok = b && accounts_role(b->project, u) >= ROLE_READER;
    if (ok) batch_object(b, w);
    plat_unlock(&g_mu);
    return ok ? 0 : api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
}

int jobs_batches_json(const char *project, const char *cursor, int64_t limit, nmzp_mw *w, api_error *e) {
    batch *b;
    int64_t shown = 0, after = 0;
    const char *last = NULL;
    int more = 0;
    if (cursor && (cursor[0] != 'b' || (after = atol(cursor + 1)) <= 0))
        return api_fail(e, NMZP_E_BAD_REQUEST, "cursor is an answer's \"next\"");
    nmzp_mw_map(w);
    nmzp_mw_key(w, "items");
    nmzp_mw_arr(w);
    plat_lock(&g_mu);
    for (b = g_batches; b; b = b->next) {
        if (strcmp(b->project, project) || (after && b->seq >= after)) continue;
        if (shown == limit) {
            more = 1;
            break;
        }
        batch_object(b, w);
        last = b->id;
        shown++;
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kstr(w, "next", more ? last : NULL);
    plat_unlock(&g_mu);
    nmzp_mw_end_map(w);
    return 0;
}

int jobs_batch_cancel(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    job *j;
    int n = 0;
    plat_lock(&g_mu);
    b = find_batch(id);
    if (!b || accounts_role(b->project, u) < ROLE_READER) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
    }
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->batch_id, id) || (!WAITING(j) && !WORKING(j)) || !may_manage(j, u)) continue;
        j->cancel = 1;
        if (WAITING(j)) finish(j, J_CANCELLED); /* held ones too, in this one step: none joins the queue meanwhile */
        n++;
    }
    batch_object(b, w);
    promote(); /* the places it had in the queue go to other held jobs, even while every worker is busy */
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s cancelled=%d user=%s", id, n, log_quote(u->name));
    return 0;
}

/* (round 6a: batch-pause) batches.pause: every waiting job of the batch is paused, as jobs.pause pauses one: the one
 * running finishes, and nothing more of it starts (a plan stops after its current stage). batches.resume: the jobs a
 * user paused start again; one the server paused (it failed, or did not fit in memory) is left for its own resume,
 * which runs it again. Into w: {"batch": the batch, "paused" | "resumed": [ids]} */
int jobs_batch_pause(const char *id, int pause, const user *u, nmzp_mw *w, api_error *e) {
    batch *b;
    job *j;
    int n = 0, server_paused = 0, waiting = 0;
    plat_lock(&g_mu);
    b = find_batch(id);
    if (!b || accounts_role(b->project, u) < ROLE_READER) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
    }
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->batch_id, id) || !WAITING(j) || !may_manage(j, u)) continue;
        waiting++;
        if (pause ? j->paused : !j->paused) continue;
        if (!pause && j->refused) {
            server_paused++;
            continue;
        }
        n++;
    }
    if (!n) {
        plat_unlock(&g_mu);
        if (!waiting) return api_fail(e, NMZP_E_CONFLICT, "nothing of the batch %s is waiting to start, so there is nothing to %s", id, pause ? "pause" : "resume");
        if (pause) return api_fail(e, NMZP_E_CONFLICT, "every waiting job of the batch %s is paused already", id);
        if (server_paused)
            return api_fail(e, NMZP_E_CONFLICT, "the batch %s has no job you paused: the server paused %d of its jobs (a "
                            "failure or too little memory), and resuming each of those runs it again", id, server_paused);
        return api_fail(e, NMZP_E_CONFLICT, "no job of the batch %s is paused", id);
    }
    nmzp_mw_map(w);
    nmzp_mw_key(w, pause ? "paused" : "resumed");
    nmzp_mw_arr(w);
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->batch_id, id) || !WAITING(j) || !may_manage(j, u)) continue;
        if (pause ? j->paused : !j->paused || j->refused) continue;
        j->paused = pause;
        if (pause) job_text(&j->waiting, "paused with its batch (resuming the batch lets it start)");
        else job_text(&j->waiting, NULL);
        push_state(j, "state");
        nmzp_mw_str(w, j->id);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "batch");
    batch_object(b, w);
    nmzp_mw_end_map(w);
    plat_cond_broadcast(&g_work);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s %s=%d user=%s", id, pause ? "paused" : "resumed", n, log_quote(u->name));
    return 0;
}

/* who may delete a finished job: its owner with train, or the
 * project's owner, being at least a trainer of its project; or an admin */
static int may_delete(const job *j, const user *u) {
    return (u->perms & PERM_ADMIN) || (accounts_role(j->project, u) >= ROLE_TRAINER && may_manage(j, u));
}

static int unlink_job(job *j) { /* lock held: 0 = gone */
    job **pp;
    for (pp = &g_jobs; *pp; pp = &(*pp)->next)
        if (*pp == j) {
            *pp = j->next;
            remove_job_files(j->id);
            free_job(j);
            return 0;
        }
    return -1;
}

int jobs_delete(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    job *j;
    int r = 0;
    snprintf(e->job, sizeof e->job, "%.23s", id);
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) r = api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
    else if (!may_delete(j, u))
        r = api_fail(e, NMZP_E_FORBIDDEN, "%s may not delete job %s (it belongs to %s; a project's trainers delete their own "
                     "jobs, its owners every job)", u->name, id, j->owner);
    else if (WAITING(j) || WORKING(j))
        r = api_fail(e, NMZP_E_CONFLICT, "job %s is %s: only a finished job is deleted (`jobs cancel %s` first)", id,
                     k_state[j->state], id);
    else if (j->watchers)
        r = api_fail(e, NMZP_E_CONFLICT, "job %s is being followed right now; try again in a moment", id);
    else {
        nmzp_mw_map(w);
        nmzp_mw_kstr(w, "deleted", id);
        nmzp_mw_end_map(w);
        unlink_job(j);
        log_line(LOG_INFO, "job", "id=%s message=%s user=%s", id, log_quote("deleted"), log_quote(u->name));
    }
    plat_unlock(&g_mu);
    if (!r) e->job[0] = '\0';
    return r;
}

/* who may delete a batch: its owner with train, the project's owner, or an admin */
static int may_delete_batch(const batch *b, const user *u) {
    return (u->perms & PERM_ADMIN) || (accounts_role(b->project, u) >= ROLE_TRAINER &&
                                       (!strcmp(b->owner, u->name) || accounts_role(b->project, u) >= ROLE_OWNER));
}

static int listed(job *const *v, int n, const job *j) {
    int k;
    for (k = 0; k < n; k++)
        if (v[k] == j) return 1;
    return 0;
}

/* jobs.prune: now, what keep_finished_hours would delete later: the succeeded, failed and cancelled jobs u may
 * delete that the filters let through, and each batch whose last job goes with them. Waiting, running and
 * interrupted jobs (an interrupted one runs again) stay, and so does a job being followed. */
int jobs_prune(const char *project, const char *model, const char *tag, const char *state, long long older_than_s,
               int dry_run, const user *u, nmzp_mw *w, api_error *e) {
    job *j, **gone = NULL;
    batch **pb;
    int n = 0, cap = 0, followed = 0, k, nb = 0;
    long long now = nmzp_now();
    if (state && *state && strcmp(state, "succeeded") && strcmp(state, "failed") && strcmp(state, "cancelled"))
        return api_fail(e, NMZP_E_BAD_REQUEST, "state is succeeded, failed or cancelled: only finished jobs are pruned");
    if (older_than_s < 0) return api_fail(e, NMZP_E_BAD_REQUEST, "older_than is seconds, 0 or more");
    plat_lock(&g_mu);
    for (j = g_jobs; j; j = j->next) {
        if (project ? strcmp(j->project, project) != 0 : !visible(j, u)) continue;
        if (j->state != J_SUCCEEDED && j->state != J_FAILED && j->state != J_CANCELLED) continue;
        if ((state && *state && strcmp(state, k_state[j->state])) || (model && *model && strcmp(model, j->model)) ||
            (tag && *tag && !has_tag(j, tag)) || now - j->finished < older_than_s || !may_delete(j, u))
            continue;
        if (j->watchers) {
            followed++;
            continue;
        }
        if (n == cap) {
            job **g = realloc(gone, (size_t)(cap = cap ? cap * 2 : 64) * sizeof *g);
            if (!g) {
                plat_unlock(&g_mu);
                free(gone);
                return api_fail(e, NMZP_E_INTERNAL, "out of memory");
            }
            gone = g;
        }
        gone[n++] = j;
    }
    nmzp_mw_map(w);
    nmzp_mw_kbool(w, "dry_run", dry_run);
    nmzp_mw_key(w, "deleted");
    nmzp_mw_arr(w);
    for (k = 0; k < n; k++) nmzp_mw_str(w, gone[k]->id);
    nmzp_mw_end_arr(w);
    nmzp_mw_key(w, "batches"); /* those whose last job is among them */
    nmzp_mw_arr(w);
    for (pb = &g_batches; *pb;) {
        batch *b = *pb;
        int mine = 0, left = 0;
        for (j = g_jobs; j && !left; j = j->next)
            if (!strcmp(j->batch_id, b->id)) {
                if (listed(gone, n, j)) mine = 1;
                else left = 1;
            }
        if (!mine || left || !may_delete_batch(b, u)) {
            pb = &b->next;
            continue;
        }
        nmzp_mw_str(w, b->id);
        nb++;
        if (dry_run) {
            pb = &b->next;
            continue;
        }
        {
            char p[CFG_PATH];
            if (!job_file(b->id, ".batch.json", p, sizeof p)) plat_remove(p);
        }
        *pb = b->next;
        free(b->label);
        free(b);
    }
    nmzp_mw_end_arr(w);
    nmzp_mw_kint(w, "followed", followed); /* being followed right now: kept */
    nmzp_mw_end_map(w);
    for (k = 0; k < n && !dry_run; k++) unlink_job(gone[k]);
    plat_unlock(&g_mu);
    free(gone);
    if (!dry_run && (n || nb))
        log_line(LOG_INFO, "job", "message=%s jobs=%d batches=%d user=%s", log_quote("pruned"), n, nb, log_quote(u->name));
    return 0;
}

int jobs_batch_delete(const char *id, const user *u, nmzp_mw *w, api_error *e) {
    batch *b, **pb;
    job *j, *next;
    int active = 0, denied = 0, n = 0;
    char who[NAME_N] = "";
    plat_lock(&g_mu);
    b = find_batch(id);
    if (!b || accounts_role(b->project, u) < ROLE_READER) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_NOT_FOUND, "no batch %s", id);
    }
    if (!(u->perms & PERM_ADMIN) && (accounts_role(b->project, u) < ROLE_TRAINER ||
                                     (strcmp(b->owner, u->name) && accounts_role(b->project, u) < ROLE_OWNER))) {
        plat_unlock(&g_mu);
        return api_fail(e, NMZP_E_FORBIDDEN, "%s may not delete batch %s (it belongs to %s)", u->name, id, b->owner);
    }
    for (j = g_jobs; j; j = j->next) {
        if (strcmp(j->batch_id, id)) continue;
        if (WAITING(j) || WORKING(j) || j->watchers) active++;
        else if (!may_delete(j, u) && !denied++) snprintf(who, sizeof who, "%s", j->owner);
    }
    if (active || denied) {
        plat_unlock(&g_mu);
        if (active)
            return api_fail(e, NMZP_E_CONFLICT, "batch %s has %d job(s) not finished: only a finished batch is deleted "
                            "(`batch cancel %s` first)", id, active, id);
        return api_fail(e, NMZP_E_FORBIDDEN, "batch %s holds %d job(s) of other users (%s): its project's owner deletes it",
                        id, denied, who);
    }
    for (j = g_jobs; j; j = next) {
        next = j->next;
        if (!strcmp(j->batch_id, id)) {
            unlink_job(j);
            n++;
        }
    }
    for (pb = &g_batches; *pb; pb = &(*pb)->next)
        if (*pb == b) {
            char p[CFG_PATH];
            if (!job_file(b->id, ".batch.json", p, sizeof p)) plat_remove(p);
            *pb = b->next;
            free(b->label);
            free(b);
            break;
        }
    nmzp_mw_map(w);
    nmzp_mw_kstr(w, "deleted", id);
    nmzp_mw_kint(w, "jobs", n);
    nmzp_mw_end_map(w);
    plat_unlock(&g_mu);
    log_line(LOG_INFO, "batch", "id=%s message=%s jobs=%d user=%s", id, log_quote("deleted"), n, log_quote(u->name));
    return 0;
}

/* ------------------------------------------------------ subscriptions */

/* an EVENT payload: {"event", "seq", "data"}, the data already encoded */
static int event_payload(nmzp_buf *b, const char *type, int64_t seq, const void *data, size_t n) {
    nmzp_mw w;
    nmzp_buf_clear(b);
    nmzp_mw_init(&w, b);
    nmzp_mw_map(&w);
    nmzp_mw_kstr(&w, "event", type);
    nmzp_mw_kint(&w, "seq", seq);
    nmzp_mw_key(&w, "data");
    nmzp_mw_raw(&w, data, n);
    nmzp_mw_end_map(&w);
    return nmzp_mw_done(&w);
}

static int batch_payload(nmzp_buf *b, const job *j) { /* lock held */
    nmzp_buf d;
    nmzp_mw w;
    int r;
    nmzp_buf_init(&d);
    nmzp_mw_init(&w, &d);
    nmzp_mw_map(&w);
    if (j->type[0] && strcmp(j->type, "train")) { /* (round 6d) predict, importance, collect: the job's done and total
                                                   * in its unit, as its object says them (they were a train's: 0) */
        api_size(&w, "done", j->prog_done);
        api_size(&w, "total", j->prog_total);
        nmzp_mw_kstr(&w, "unit", !strcmp(j->type, "predict") ? "rows" : !strcmp(j->type, "collect") ? "bytes" : "passes");
        if (!strcmp(j->type, "collect")) { /* the chunks cut and the items added so far */
            api_size(&w, "chunks", j->co.chunks);
            api_size(&w, "added", j->co.added);
        }
        nmzp_mw_end_map(&w);
        r = nmzp_mw_done(&w) || event_payload(b, "batch", 0, d.data, d.len);
        nmzp_buf_free(&d);
        return r;
    }
    nmzp_mw_kint(&w, "epoch", j->epoch + 1);
    api_size(&w, "batch", j->batch);
    api_size(&w, "batches", j->batches);
    num_or_null(&w, "loss", j->loss, 1);
    nmzp_mw_kfloat(&w, "learning_rate", j->lr);
    api_size(&w, "done", j->batches_done);
    api_size(&w, "total", steps_total(j));
    if (j->phase[0]) job_phase(j, &w);
    nmzp_mw_end_map(&w);
    r = nmzp_mw_done(&w) || event_payload(b, "batch", 0, d.data, d.len);
    nmzp_buf_free(&d);
    return r;
}

/* a job's subscription ends with its "end" event: the job finished. An
 * interrupted job's last numbered event is a "state": the subscription
 * then ends with that one (it is the job's last word until it runs again). */
static int is_last(const job *j, int k) { /* lock held */
    if (!strcmp(j->ev[k].type, "end")) return 1;
    return k == j->n_ev - 1 && j->state == J_INTERRUPTED;
}

/* (2.3.0) what a client without wide_sizes cannot read (§4.5): the subscription's head, an event's data or a live
 * batch event carries a size past 2^31-1, noted on this thread since the last take (or found in ev). 1: *note says
 * which */
static int too_wide(const sub_sink *s, const jevent *ev, size_note *note) {
    api_size_note_free(note); /* (one noted before: not this one's) */
    if (ev && !s->wide) api_size_scan(ev->data, ev->n, k_not_sizes);
    api_size_take(note);
    return note->key && !s->wide;
}

int jobs_subscribe(const char *id, long long after, const user *u, sub_sink *s, api_error *e) {
    job *j;
    nmzp_buf b, head;
    nmzp_mw w;
    int64_t sent_seq = -1;
    int sent = 0, r = 0;
    double last_send, last_batch = 0;
    size_note wide = {NULL, 0};
    plat_lock(&g_mu);
    j = find(id);
    if (!j || !visible(j, u)) {
        plat_unlock(&g_mu);
        snprintf(e->job, sizeof e->job, "%.23s", id);
        api_fail(e, NMZP_E_NOT_FOUND, "no job %s", id);
        return 1; /* the caller answers with the error */
    }
    j->watchers++;
    nmzp_buf_init(&b);
    nmzp_buf_init(&head);
    nmzp_mw_init(&w, &head);
    nmzp_mw_map(&w);
    nmzp_mw_key(&w, "job");
    api_size_take(NULL);
    job_object(j, &w);
    nmzp_mw_end_map(&w);
    while (sent < j->n_ev && j->ev[sent].id <= after) sent++;
    sent_seq = j->batch_seq; /* live batch events from now on */
    if (too_wide(s, NULL, &wide)) { /* refused before its head: the request's ERROR (§4.5) */
        j->watchers--;
        plat_cond_broadcast(&g_events);
        plat_unlock(&g_mu);
        nmzp_buf_free(&head);
        nmzp_buf_free(&b);
        snprintf(e->job, sizeof e->job, "%.23s", id);
        api_size_refuse(&wide, e);
        api_size_note_free(&wide);
        return 1;
    }
    plat_unlock(&g_mu);
    if (nmzp_mw_done(&w)) r = -1;
    else if ((r = s->send(s->user, NMZP_RESPONSE, NMZP_MORE, head.data, head.len)) > 0) r = 4; /* refused: e says */
    nmzp_buf_free(&head);
    last_send = nmzp_clock();
    plat_lock(&g_mu);
    while (!r) {
        double now;
        if (*s->abort) { /* unsubscribed (ABORT), or the connection is closing */
            r = 1;
            break;
        }
        if (sent < j->n_ev) { /* the numbered events, in order; the payload is built under the lock */
            int last = is_last(j, sent);
            int bad;
            if (too_wide(s, &j->ev[sent], &wide)) { /* this one and the rest are not for this client: it ends here */
                r = 3;
                break;
            }
            bad = event_payload(&b, j->ev[sent].type, j->ev[sent].id, j->ev[sent].data, j->ev[sent].n);
            sent++;
            plat_unlock(&g_mu);
            if (bad) r = -1;
            else if ((r = s->send(s->user, NMZP_EVENT, last ? 0 : NMZP_MORE, b.data, b.len)) > 0) r = 4;
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            if (last) break; /* the subscription's last frame went out */
            continue;
        }
        if (j->state == J_INTERRUPTED && sent >= j->n_ev && j->n_ev) { /* subscribed after the interruption's event */
            r = 2;
            break;
        }
        now = nmzp_clock();
        if (j->state == J_RUNNING && j->batch_seq != sent_seq && now - last_batch >= 0.25) { /* live: at most 4 a second */
            int bad;
            api_size_take(NULL);
            bad = batch_payload(&b, j);
            if (too_wide(s, NULL, &wide)) {
                r = 3;
                break;
            }
            sent_seq = j->batch_seq;
            last_batch = now;
            plat_unlock(&g_mu);
            if (bad) r = -1;
            else if ((r = s->send(s->user, NMZP_EVENT, NMZP_MORE, b.data, b.len)) > 0) r = 4;
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            continue;
        }
        if (now - last_send >= 30) { /* quiet: a PING shows whether the client is still there */
            plat_unlock(&g_mu);
            if (s->ping && s->ping(s->user)) r = -1;
            last_send = nmzp_clock();
            plat_lock(&g_mu);
            continue;
        }
        if (g_stopping && !WORKING(j) && sent >= j->n_ev) {
            r = 2; /* stopping, and nothing more will come */
            break;
        }
        plat_cond_wait(&g_events, &g_mu, j->state == J_RUNNING ? 250 : 1000);
    }
    j->watchers--;
    plat_cond_broadcast(&g_events);
    plat_unlock(&g_mu);
    nmzp_buf_free(&b);
    if (r != 3) api_size_note_free(&wide); /* (a live batch event's noted size, not sent: forgotten) */
    if (r == 2) {
        snprintf(e->job, sizeof e->job, "%.23s", id);
        if (g_stopping) api_fail(e, NMZP_E_SHUTTING_DOWN, "the server is stopping: job %s continues after the restart", id);
        else api_fail(e, NMZP_E_SHUTTING_DOWN, "job %s was interrupted by a restart: retrying it runs it again", id);
        return 1;
    }
    if (r == 3) { /* the subscription ends with the refusal (§4.5) */
        snprintf(e->job, sizeof e->job, "%.23s", id);
        api_size_refuse(&wide, e);
        api_size_note_free(&wide);
        return 1;
    }
    if (r == 4) return 1; /* (round 6a) a frame past the client's limits for a client that does not split: e says */
    if (r == 1) api_fail(e, NMZP_E_CANCELLED, "unsubscribed");
    return r;
}
