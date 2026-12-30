/* auth.c — tokens and the handshake's proof (PROTOCOL.md §6). The tokens
 * file has one line per token:
 *
 *   # NAME   PERMISSIONS   TOKEN
 *   alice    read,train    sha256:5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8
 *   ci       read          plain-text-token-also-works
 *
 * The hash is the key K of the challenge and response: a client proves it
 * knows the token with HMAC-SHA256(K, label || Ns || Nc), and the token
 * never travels. The client's key id is compared with every entry's, and
 * the proof in constant time. Plain-text entries are hashed
 * when the file is read. */
#include <stdlib.h>
#include <string.h>

#include "server.h"

typedef struct token_entry {
    unsigned char hash[32]; /* K = SHA-256(token) */
    unsigned char kid[8];   /* its key id */
    user u;
} token_entry;

static token_entry *g_tokens;
static int g_n;
static plat_mutex g_mu = PLAT_MUTEX_INIT;

int auth_parse_perms(const char *s, unsigned *out) {
    unsigned p = 0;
    while (*s) {
        const char *comma = strchr(s, ',');
        size_t l = comma ? (size_t)(comma - s) : strlen(s);
        if (l == 4 && !strncmp(s, "read", 4)) p |= PERM_READ;
        else if (l == 5 && !strncmp(s, "train", 5)) p |= PERM_READ | PERM_TRAIN;
        else if (l == 5 && !strncmp(s, "admin", 5)) p |= PERM_READ | PERM_TRAIN | PERM_ADMIN;
        else return -1;
        if (!comma) break;
        s = comma + 1;
    }
    if (!p) return -1;
    *out = p;
    return 0;
}

static int hexbyte(const char *h) {
    int v = 0, i;
    for (i = 0; i < 2; i++) {
        char c = h[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    return v;
}

int auth_load_text(const char *text, const char *name, char *err, size_t errn) {
    const char *p = text;
    int line_no = 0, cap = 0, n = 0;
    token_entry *t = NULL;
    char *line = NULL; /* (2.3.0) a line of any length: it was refused past 1023 bytes */
    size_t line_cap = 0;
    while (*p) {
        char *f[3] = {NULL, NULL, NULL}, *s;
        int nf = 0;
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        line_no++;
        if (len + 1 > line_cap) {
            char *nb = realloc(line, len + 1);
            if (!nb) {
                snprintf(err, errn, "out of memory");
                free(line);
                free(t);
                return -1;
            }
            line = nb;
            line_cap = len + 1;
        }
        memcpy(line, p, len);
        line[len] = '\0';
        p = nl ? nl + 1 : p + len;
        for (s = line; *s && nf < 3;) {
            while (*s == ' ' || *s == '\t' || *s == '\r') *s++ = '\0';
            if (!*s || *s == '#') break;
            f[nf++] = s;
            while (*s && *s != ' ' && *s != '\t' && *s != '\r') s++;
        }
        if (nf == 0) continue;
        if (nf == 3 && *s) *s++ = '\0'; /* the end of the token */
        while (*s == ' ' || *s == '\t' || *s == '\r') s++;
        if (nf != 3 || (*s && *s != '#')) {
            snprintf(err, errn, "%s:%d: expected NAME PERMISSIONS TOKEN", name, line_no);
            free(line);
            free(t);
            return -1;
        }
        if (n == cap) {
            token_entry *nt;
            cap = cap ? cap * 2 : 8;
            nt = realloc(t, (size_t)cap * sizeof *nt);
            if (!nt) {
                free(line);
                free(t);
                snprintf(err, errn, "out of memory");
                return -1;
            }
            t = nt;
        }
        memset(&t[n], 0, sizeof t[n]);
        if (strlen(f[0]) >= sizeof t[n].u.name || !*f[0]) {
            snprintf(err, errn, "%s:%d: a user name of 1-%d characters (the system's limit for a file name)", name,
                     line_no, PLAT_NAME_MAX); /* (2.3.0: it was 64) */
            free(line);
            free(t);
            return -1;
        }
        strcpy(t[n].u.name, f[0]);
        if (auth_parse_perms(f[1], &t[n].u.perms)) {
            snprintf(err, errn, "%s:%d: permissions are read, train, admin (comma-separated), got '%s'", name, line_no,
                     f[1]);
            free(line);
            free(t);
            return -1;
        }
        if (!strncmp(f[2], "sha256:", 7)) {
            int i;
            if (strlen(f[2]) != 7 + 64) {
                snprintf(err, errn, "%s:%d: sha256: needs 64 hex digits", name, line_no);
                free(line);
                free(t);
                return -1;
            }
            for (i = 0; i < 32; i++) {
                int b = hexbyte(f[2] + 7 + 2 * i);
                if (b < 0) {
                    snprintf(err, errn, "%s:%d: sha256: needs 64 hex digits", name, line_no);
                    free(line);
                    free(t);
                    return -1;
                }
                t[n].hash[i] = (unsigned char)b;
            }
        } else {
            nmzp_sha256 h;
            if (strlen(f[2]) < 16) {
                snprintf(err, errn, "%s:%d: a token of at least 16 characters", name, line_no);
                free(line);
                free(t);
                return -1;
            }
            nmzp_sha256_init(&h);
            nmzp_sha256_update(&h, f[2], strlen(f[2]));
            nmzp_sha256_final(&h, t[n].hash);
        }
        nmzp_auth_key_id(t[n].hash, t[n].kid);
        n++;
    }
    free(line);
    plat_lock(&g_mu);
    free(g_tokens);
    g_tokens = t;
    g_n = n;
    plat_unlock(&g_mu);
    return 0;
}

int auth_new_token(const char *name, const char *perms, char *token, size_t tn, char *line, size_t ln) {
    unsigned char r[24];
    char hex[49], hash[65];
    unsigned p;
    if (!name || !*name || strlen(name) > PLAT_NAME_MAX || strpbrk(name, " \t#") || auth_parse_perms(perms, &p)) return -1;
    if (nmzp_random(r, sizeof r)) return -1;
    nmzp_hex(r, sizeof r, hex);
    snprintf(token, tn, "nmz_%s", hex);
    nmzp_sha256_hex(token, strlen(token), hash);
    snprintf(line, ln, "%-16s %-16s sha256:%s", name, perms, hash);
    return 0;
}

int auth_load(const char *path, int create, char *err, size_t errn) {
    size_t n;
    char *text;
    if (!plat_exists(path)) {
        char token[80], line[NAME_N + 128], dir[CFG_PATH], body[NAME_N + 480];
        if (!create) {
            snprintf(err, errn,
                     "the tokens file %s does not exist: add a token with `neuromz-server --new-token NAME PERMS` "
                     "(it prints the line for the file), or start the server once in a console",
                     path);
            return -1;
        }
        snprintf(dir, sizeof dir, "%s", path);
        plat_dirname(dir);
        if (plat_mkdirs(dir) || auth_new_token("admin", "admin", token, sizeof token, line, sizeof line)) {
            snprintf(err, errn, "cannot create the tokens file %s", path);
            return -1;
        }
        snprintf(body, sizeof body,
                 "# neuromz-server tokens: NAME PERMISSIONS TOKEN (permissions read, train, admin)\n"
                 "# add lines with: neuromz-server --new-token NAME PERMISSIONS\n%s\n",
                 line);
        if (plat_write_file(path, body, strlen(body))) {
            snprintf(err, errn, "cannot write the tokens file %s", path);
            return -1;
        }
        /* the only time the token itself is shown: on the console, never in the log */
        fprintf(stderr,
                "neuromz-server: created %s with one admin token (it is stored hashed; keep it now):\n  %s\n",
                path, token);
    }
    if (!(text = plat_read_file(path, SIZE_MAX, &n))) { /* (2.3.0: whole; it was at most 1 MiB) */
        snprintf(err, errn, "cannot read the tokens file %s", path);
        return -1;
    }
    {
        int r = auth_load_text(text, path, err, errn);
        free(text);
        return r;
    }
}

int auth_verify(const unsigned char key_id[8], const unsigned char ns[32], const unsigned char nc[32],
                const unsigned char proof[32], user *u, unsigned char key[32]) {
    int i, found = -1;
    plat_lock(&g_mu);
    for (i = 0; i < g_n; i++) { /* every entry, no early exit */
        unsigned char expect[32];
        int ok;
        if (!nmzp_ct_equal(key_id, g_tokens[i].kid, 8)) continue; /* key ids are public: they travel in the clear */
        nmzp_auth_proof(g_tokens[i].hash, 0, ns, nc, expect);
        ok = nmzp_ct_equal(expect, proof, 32);
        found = ok && found < 0 ? i : found;
    }
    if (found >= 0) {
        if (u) {
            *u = g_tokens[found].u;
            u->legacy = 1; /* a tokens-file entry: no account; its permissions are its role in "default" */
            snprintf(u->via, sizeof u->via, "hmac-sha256");
            snprintf(u->project, sizeof u->project, "%s", DEFAULT_PROJECT);
        }
        if (key) memcpy(key, g_tokens[found].hash, 32);
    }
    plat_unlock(&g_mu);
    return found >= 0;
}

void auth_perms_text(unsigned p, char *out, size_t n) {
    snprintf(out, n, "%s%s%s", p & PERM_READ ? "read" : "", p & PERM_TRAIN ? ",train" : "", p & PERM_ADMIN ? ",admin" : "");
}

void auth_free(void) {
    plat_lock(&g_mu);
    free(g_tokens);
    g_tokens = NULL;
    g_n = 0;
    plat_unlock(&g_mu);
}

int auth_count(void) { return g_n; }

int auth_entry(int i, char *name, size_t n, unsigned *perms, unsigned char key[32]) {
    int r = -1;
    plat_lock(&g_mu);
    if (i >= 0 && i < g_n) {
        snprintf(name, n, "%s", g_tokens[i].u.name);
        *perms = g_tokens[i].u.perms;
        memcpy(key, g_tokens[i].hash, 32);
        r = 0;
    }
    plat_unlock(&g_mu);
    return r;
}
