/* plat.c — the server's portability layer (no platform code outside it and service.c): threads, locks,
 * files, signals and the default places of state and configuration, for
 * Windows and POSIX (the Windows service is service.c). */
#if !defined(_WIN32)
#define _XOPEN_SOURCE 700 /* POSIX 2008 and XSI: realpath */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#endif

#include "plat.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <aclapi.h>
#include <shellapi.h>
#include <stdint.h>
#include <wchar.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/types.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#endif

/* ------------------------------------------------------------ threads */

typedef struct start_args {
    plat_thread_fn fn;
    void *arg;
} start_args;

#if defined(_WIN32)
static DWORD WINAPI trampoline(LPVOID p) {
    start_args a = *(start_args *)p;
    free(p);
    a.fn(a.arg);
    return 0;
}
#else
static void *trampoline(void *p) {
    start_args a = *(start_args *)p;
    free(p);
    a.fn(a.arg);
    return NULL;
}
#endif

static start_args *pack(plat_thread_fn fn, void *arg) {
    start_args *a = malloc(sizeof *a);
    if (a) a->fn = fn, a->arg = arg;
    return a;
}

int plat_thread_start(plat_thread *t, plat_thread_fn fn, void *arg) {
    start_args *a = pack(fn, arg);
    if (!a) return -1;
#if defined(_WIN32)
    t->h = CreateThread(NULL, 0, trampoline, a, 0, NULL);
    if (!t->h) {
        free(a);
        return -1;
    }
#else
    t->ok = pthread_create(&t->t, NULL, trampoline, a) == 0;
    if (!t->ok) {
        free(a);
        return -1;
    }
#endif
    return 0;
}

void plat_thread_join(plat_thread *t) {
#if defined(_WIN32)
    if (t->h) {
        WaitForSingleObject(t->h, INFINITE);
        CloseHandle(t->h);
        t->h = NULL;
    }
#else
    if (t->ok) pthread_join(t->t, NULL);
    t->ok = 0;
#endif
}

int plat_thread_detached(plat_thread_fn fn, void *arg) {
    start_args *a = pack(fn, arg);
    if (!a) return -1;
#if defined(_WIN32)
    {
        HANDLE h = CreateThread(NULL, 0, trampoline, a, 0, NULL);
        if (!h) {
            free(a);
            return -1;
        }
        CloseHandle(h);
    }
#else
    {
        pthread_t t;
        pthread_attr_t at;
        int r;
        pthread_attr_init(&at);
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        r = pthread_create(&t, &at, trampoline, a);
        pthread_attr_destroy(&at);
        if (r) {
            free(a);
            return -1;
        }
    }
#endif
    return 0;
}

#if defined(_WIN32)
void plat_mutex_init(plat_mutex *m) { InitializeSRWLock(m); }
void plat_mutex_destroy(plat_mutex *m) { (void)m; }
void plat_lock(plat_mutex *m) { AcquireSRWLockExclusive(m); }
void plat_unlock(plat_mutex *m) { ReleaseSRWLockExclusive(m); }
void plat_cond_init(plat_cond *c) { InitializeConditionVariable(c); }
void plat_cond_destroy(plat_cond *c) { (void)c; }
void plat_cond_wait(plat_cond *c, plat_mutex *m, int ms) {
    SleepConditionVariableSRW(c, m, ms < 0 ? INFINITE : (DWORD)ms, 0);
}
void plat_cond_broadcast(plat_cond *c) { WakeAllConditionVariable(c); }
#else
void plat_mutex_init(plat_mutex *m) { pthread_mutex_init(m, NULL); }
void plat_mutex_destroy(plat_mutex *m) { pthread_mutex_destroy(m); }
void plat_lock(plat_mutex *m) { pthread_mutex_lock(m); }
void plat_unlock(plat_mutex *m) { pthread_mutex_unlock(m); }
void plat_cond_init(plat_cond *c) { pthread_cond_init(c, NULL); }
void plat_cond_destroy(plat_cond *c) { pthread_cond_destroy(c); }
void plat_cond_wait(plat_cond *c, plat_mutex *m, int ms) {
    if (ms < 0) {
        pthread_cond_wait(c, m);
    } else {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += ms / 1000;
        ts.tv_nsec += (long)(ms % 1000) * 1000000L;
        if (ts.tv_nsec >= 1000000000L) ts.tv_sec++, ts.tv_nsec -= 1000000000L;
        pthread_cond_timedwait(c, m, &ts);
    }
}
void plat_cond_broadcast(plat_cond *c) { pthread_cond_broadcast(c); }
#endif

/* -------------------------------------------------------------- files */

/* dir/name in memory of its own (NULL: out of memory). (2.3.0) a walk through a directory builds its paths so,
 * whatever their length: in 1100 bytes, a longer one was skipped without a word */
static char *join_new(const char *dir, const char *name) {
    size_t dl = strlen(dir), nl = strlen(name);
    int need_sep = dl && dir[dl - 1] != '/' && dir[dl - 1] != '\\';
    char *p;
    if (dl > SIZE_MAX - nl - 2 || !(p = malloc(dl + nl + 2))) return NULL;
    memcpy(p, dir, dl);
    if (need_sep) p[dl++] = PLAT_SEP;
    memcpy(p + dl, name, nl + 1);
    return p;
}

#if defined(_WIN32)
static wchar_t *wide(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    wchar_t *w;
    if (n <= 0) return NULL;
    w = malloc((size_t)n * sizeof *w);
    if (w && MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n) <= 0) {
        free(w);
        return NULL;
    }
    return w;
}

static int narrow(const wchar_t *w, char *out, size_t n) {
    int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, n > INT_MAX ? INT_MAX : (int)n, NULL, NULL);
    return k > 0 ? 0 : -1;
}

/* w as UTF-8 in memory of its own (NULL: out of memory, or not UTF-16) */
static char *narrow_new(const wchar_t *w) {
    int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *out;
    if (k <= 0 || !(out = malloc((size_t)k))) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, out, k, NULL, NULL) <= 0) {
        free(out);
        return NULL;
    }
    return out;
}

/* a path for the file API: one whose full form has 240 characters or more gets the extended-length prefix
 * (\\?\, or \\?\UNC\ on a share), so a deep directory does not meet MAX_PATH (260 characters, 248 for a
 * directory): an upload's partial file alone has a name of 100 and more (project+user+name+sha256+size).
 * GetFullPathNameW makes the path absolute with backslashes first, as the prefix needs (it turns
 * the API's own normalisation off). Shorter paths are passed as they are. */
static wchar_t *wpath(const char *path) {
    wchar_t *w = wide(path), *full, *out;
    DWORD n, k;
    size_t fl;
    if (!w || !wcsncmp(w, L"\\\\?\\", 4)) return w;
    if ((n = GetFullPathNameW(w, 0, NULL, NULL)) == 0 || !(full = malloc((size_t)n * sizeof *full))) return w;
    k = GetFullPathNameW(w, n, full, NULL);
    fl = k > 0 && k < n ? wcslen(full) : 0;
    if (fl >= 240 && (out = malloc((fl + 8) * sizeof *out)) != NULL) {
        int unc = full[0] == L'\\' && full[1] == L'\\';
        const wchar_t *pre = unc ? L"\\\\?\\UNC\\" : L"\\\\?\\";
        size_t pl = wcslen(pre), skip = unc ? 2 : 0;
        memcpy(out, pre, pl * sizeof *out);
        memcpy(out + pl, full + skip, (fl - skip + 1) * sizeof *out);
        free(w);
        w = out;
    }
    free(full);
    return w;
}

/* --- private files on Windows: a protected DACL with three entries, full control for the server's own
 * account (the process token's user: the service's LocalSystem, or whoever runs it), SYSTEM and
 * Administrators, as `icacls PATH /inheritance:r /grant:r USER:(F) *S-1-5-18:(F) *S-1-5-32-544:(F)`. A
 * directory's entries are inherited by what is created in it. */
static int win_private_sids(PSID *user, PSID *sys, PSID *adm, BYTE *tokbuf, DWORD tokn) {
    SID_IDENTIFIER_AUTHORITY nt = {SECURITY_NT_AUTHORITY};
    HANDLE tok;
    DWORD len = 0;
    BOOL ok;
    *sys = *adm = NULL;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return -1;
    ok = GetTokenInformation(tok, TokenUser, tokbuf, tokn, &len);
    CloseHandle(tok);
    if (!ok) return -1;
    *user = ((TOKEN_USER *)tokbuf)->User.Sid;
    if (!AllocateAndInitializeSid(&nt, 1, SECURITY_LOCAL_SYSTEM_RID, 0, 0, 0, 0, 0, 0, 0, sys) ||
        !AllocateAndInitializeSid(&nt, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS, 0, 0, 0, 0, 0, 0, adm)) {
        if (*sys) FreeSid(*sys);
        *sys = NULL;
        return -1;
    }
    return 0;
}

/* 1 = the DACL lets in someone other than the three (or inherits, or is absent), 0 = private, -1 = unknown */
static int win_is_open(const wchar_t *wp, PSID user, PSID sys, PSID adm) {
    PACL dacl = NULL;
    PSECURITY_DESCRIPTOR sd = NULL;
    SECURITY_DESCRIPTOR_CONTROL ctl = 0;
    DWORD rev = 0, i;
    ACL_SIZE_INFORMATION info;
    int open = 0;
    memset(&info, 0, sizeof info);
    if (GetNamedSecurityInfoW((LPWSTR)wp, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, NULL, NULL, &dacl, NULL, &sd) !=
        ERROR_SUCCESS)
        return -1;
    if (!dacl || !GetSecurityDescriptorControl(sd, &ctl, &rev) || !(ctl & SE_DACL_PROTECTED) ||
        !GetAclInformation(dacl, &info, sizeof info, AclSizeInformation))
        open = 1;
    for (i = 0; !open && i < info.AceCount; i++) {
        ACE_HEADER *h;
        if (!GetAce(dacl, i, (LPVOID *)&h)) {
            open = 1;
        } else if (h->AceType == ACCESS_ALLOWED_ACE_TYPE) {
            PSID sid = (PSID)&((ACCESS_ALLOWED_ACE *)h)->SidStart;
            if (!EqualSid(sid, user) && !EqualSid(sid, sys) && !EqualSid(sid, adm)) open = 1;
        }
    }
    LocalFree(sd);
    return open;
}

/* make wp private; *was_open: whether it let others in before (when it could be read) */
static int win_private(const wchar_t *wp, int is_dir, int *was_open) {
    BYTE tokbuf[256];
    PSID user = NULL, sys = NULL, adm = NULL;
    EXPLICIT_ACCESS_W ea[3];
    PACL acl = NULL;
    DWORD r, k;
    int open;
    if (win_private_sids(&user, &sys, &adm, tokbuf, sizeof tokbuf)) return -1;
    open = win_is_open(wp, user, sys, adm);
    if (was_open) *was_open = open == 1;
    if (open == 0) {
        FreeSid(sys);
        FreeSid(adm);
        return 0;
    }
    ZeroMemory(ea, sizeof ea);
    for (k = 0; k < 3; k++) {
        ea[k].grfAccessPermissions = GENERIC_ALL;
        ea[k].grfAccessMode = SET_ACCESS;
        ea[k].grfInheritance = is_dir ? SUB_CONTAINERS_AND_OBJECTS_INHERIT : NO_INHERITANCE;
        ea[k].Trustee.TrusteeForm = TRUSTEE_IS_SID;
        ea[k].Trustee.TrusteeType = k == 0 ? TRUSTEE_IS_USER : TRUSTEE_IS_WELL_KNOWN_GROUP;
    }
    ea[0].Trustee.ptstrName = (LPWSTR)user;
    ea[1].Trustee.ptstrName = (LPWSTR)sys;
    ea[2].Trustee.ptstrName = (LPWSTR)adm;
    r = SetEntriesInAclW(3, ea, NULL, &acl);
    if (r == ERROR_SUCCESS)
        r = SetNamedSecurityInfoW((LPWSTR)wp, SE_FILE_OBJECT,
                                  DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, NULL, NULL, acl, NULL);
    if (acl) LocalFree(acl);
    FreeSid(sys);
    FreeSid(adm);
    return r == ERROR_SUCCESS ? 0 : -1;
}
#endif

/* POSIX: what the server creates is its own: files 0600, directories 0700 (plat_private_init sets the
 * umask, so the library's own writes of models and tables are covered too; a file opened for writing is
 * set to 0600 even when it existed with a wider mode, so a rewrite or an atomic replace keeps it private) */
#if !defined(_WIN32)
static void private_fd(FILE *f, const char *mode) {
    if (f && (mode[0] == 'w' || mode[0] == 'a' || strchr(mode, '+'))) (void)fchmod(fileno(f), 0600);
}
#endif

void plat_private_init(void) {
#if !defined(_WIN32)
    umask(077);
#endif
}

int plat_private(const char *path, int is_dir, int *was_open) {
    if (was_open) *was_open = 0;
#if defined(_WIN32)
    {
        wchar_t *wp = wpath(path);
        int r;
        if (!wp) return -1;
        if (GetFileAttributesW(wp) == INVALID_FILE_ATTRIBUTES) {
            free(wp);
            return 0; /* absent */
        }
        r = win_private(wp, is_dir, was_open);
        free(wp);
        return r;
    }
#else
    {
        struct stat st;
        if (stat(path, &st)) return errno == ENOENT ? 0 : -1;
        (void)is_dir;
        if (st.st_uid != geteuid()) /* an administrator's file (root:neuromz 640 under systemd): theirs to set; */
            return st.st_mode & 007 ? -1 : 0; /* readable by every user, it is reported as not private */
        if (!(st.st_mode & 077)) return 0;
        if (was_open) *was_open = 1;
        return chmod(path, S_ISDIR(st.st_mode) ? 0700 : 0600) ? -1 : 0;
    }
#endif
}

int plat_private_tree(const char *dir, int *opened) {
    int was = 0, rc = plat_private(dir, 1, &was);
    if (was) (*opened)++;
#if !defined(_WIN32) /* Windows: the directory's protected, inherited entries reach what is in it */
    {
        DIR *d = opendir(dir);
        struct dirent *e;
        if (!d) return rc;
        while ((e = readdir(d)) != NULL) {
            char *full;
            struct stat st;
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            if (!(full = join_new(dir, e->d_name))) {
                rc = -1;
                continue;
            }
            if (lstat(full, &st)) {
                free(full);
                continue;
            }
            if (S_ISDIR(st.st_mode)) {
                if (plat_private_tree(full, opened)) rc = -1;
            } else if (S_ISREG(st.st_mode)) {
                was = 0;
                if (plat_private(full, 0, &was)) rc = -1;
                if (was) (*opened)++;
            }
            free(full);
        }
        closedir(d);
    }
#endif
    return rc;
}

FILE *plat_fopen(const char *path, const char *mode) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path), *wm = wide(mode);
    int made = (mode[0] == 'w' || mode[0] == 'a') && wp && GetFileAttributesW(wp) == INVALID_FILE_ATTRIBUTES;
    FILE *f = wp && wm ? _wfopen(wp, wm) : NULL;
    /* a file this open creates is the server's own, as 0600 is on POSIX; one that existed keeps what it
     * has (the start-up's fix made it private) */
    if (f && made) (void)win_private(wp, 0, NULL);
    free(wp);
    free(wm);
    return f;
#else
    FILE *f = fopen(path, mode);
    private_fd(f, mode);
    return f;
#endif
}

/* plat_fopen for a file that another thread may delete or replace while this one holds it open
 * ("wb", "r+b" or "rb"). POSIX allows that anyway; Windows refuses to delete a file that any
 * handle opened without FILE_SHARE_DELETE (as _wfopen opens every file), so a resumed upload
 * that took a partial file over from a connection still open could not remove it
 * at its end. Opened here, a file can be deleted while held: its name goes (at once on NTFS since
 * Windows 10 1809, else when the last handle closes) and its bytes when the last handle closes. */
FILE *plat_fopen_shared(const char *path, const char *mode) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    int wr = mode[0] == 'w' || strchr(mode, '+') != NULL, fd;
    HANDLE h;
    FILE *f;
    if (!wp) return NULL;
    h = CreateFileW(wp, wr ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                    mode[0] == 'w' ? CREATE_ALWAYS : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    /* created now (not an existing file overwritten): the server's own */
    if (h != INVALID_HANDLE_VALUE && mode[0] == 'w' && GetLastError() != ERROR_ALREADY_EXISTS)
        (void)win_private(wp, 0, NULL);
    free(wp);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    fd = _open_osfhandle((intptr_t)h, wr ? _O_BINARY : _O_BINARY | _O_RDONLY);
    if (fd < 0) {
        CloseHandle(h);
        return NULL;
    }
    if (!(f = _fdopen(fd, mode))) _close(fd); /* closes the handle too */
    return f;
#else
    FILE *f = fopen(path, mode);
    private_fd(f, mode);
    return f;
#endif
}

int plat_is_dir(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    DWORD a = wp ? GetFileAttributesW(wp) : INVALID_FILE_ATTRIBUTES;
    free(wp);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

/* cut an open file to n bytes (flushed first); 0 = ok */
int plat_ftruncate(FILE *f, long long n) {
    if (fflush(f) != 0) return -1;
#if defined(_WIN32)
    return _chsize_s(_fileno(f), n) == 0 ? 0 : -1;
#else
    return ftruncate(fileno(f), (off_t)n) == 0 ? 0 : -1;
#endif
}

/* the last modification, seconds since 1970 (-1 if absent) */
long long plat_file_mtime(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    WIN32_FILE_ATTRIBUTE_DATA a;
    BOOL ok;
    ULARGE_INTEGER t;
    memset(&a, 0, sizeof a); /* MSVC cannot see that a failed call leaves it unread (C4701) */
    ok = wp ? GetFileAttributesExW(wp, GetFileExInfoStandard, &a) : FALSE;
    free(wp);
    if (!ok) return -1;
    t.LowPart = a.ftLastWriteTime.dwLowDateTime;
    t.HighPart = a.ftLastWriteTime.dwHighDateTime;
    return (long long)(t.QuadPart / 10000000ULL) - 11644473600LL; /* 100 ns since 1601 */
#else
    struct stat st;
    return stat(path, &st) == 0 ? (long long)st.st_mtime : -1;
#endif
}

/* (2.3.0) a file's last write in microseconds since 1970 (0 = absent): it tells a model file replaced after its
 * metadata was written (a crash between the two writes). Microseconds: exact in a JSON number (a double) */
long long plat_file_stamp(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    WIN32_FILE_ATTRIBUTE_DATA a;
    BOOL ok;
    ULARGE_INTEGER t;
    memset(&a, 0, sizeof a);
    ok = wp ? GetFileAttributesExW(wp, GetFileExInfoStandard, &a) : FALSE;
    free(wp);
    if (!ok) return 0;
    t.LowPart = a.ftLastWriteTime.dwLowDateTime;
    t.HighPart = a.ftLastWriteTime.dwHighDateTime;
    return (long long)(t.QuadPart / 10ULL) - 11644473600000000LL; /* 100 ns since 1601 */
#else
    struct stat st;
    if (stat(path, &st)) return 0;
#if defined(__APPLE__)
    return (long long)st.st_mtimespec.tv_sec * 1000000LL + st.st_mtimespec.tv_nsec / 1000;
#else
    return (long long)st.st_mtim.tv_sec * 1000000LL + st.st_mtim.tv_nsec / 1000;
#endif
#endif
}

/* (round 5e) which file a path is (its volume and its number there), how many names it has (hard links) and its
 * size: what deleting a name really frees. 0 = it exists */
int plat_file_id(const char *path, plat_fid *out) {
    memset(out, 0, sizeof *out);
#if defined(_WIN32)
    {
        wchar_t *wp = wpath(path);
        HANDLE h = wp ? CreateFileW(wp, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                                    FILE_FLAG_BACKUP_SEMANTICS, NULL)
                      : INVALID_HANDLE_VALUE;
        BY_HANDLE_FILE_INFORMATION fi;
        BOOL ok;
        free(wp);
        if (h == INVALID_HANDLE_VALUE) return -1;
        ok = GetFileInformationByHandle(h, &fi);
        CloseHandle(h);
        if (!ok) return -1;
        out->dev = fi.dwVolumeSerialNumber;
        out->ino = ((uint64_t)fi.nFileIndexHigh << 32) | fi.nFileIndexLow;
        out->links = (int64_t)fi.nNumberOfLinks;
        out->size = (int64_t)(((uint64_t)fi.nFileSizeHigh << 32) | fi.nFileSizeLow);
        return 0;
    }
#else
    {
        struct stat st;
        if (stat(path, &st)) return -1;
        out->dev = (uint64_t)st.st_dev;
        out->ino = (uint64_t)st.st_ino;
        out->links = (int64_t)st.st_nlink;
        out->size = (int64_t)st.st_size;
        return 0;
    }
#endif
}

int plat_exists(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    DWORD a = wp ? GetFileAttributesW(wp) : INVALID_FILE_ATTRIBUTES;
    free(wp);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static int mkdir1(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    BOOL ok = wp ? CreateDirectoryW(wp, NULL) : FALSE;
    DWORD e = GetLastError();
    /* the server's own, as 0700 is on POSIX: what is made in it inherits the three entries */
    if (ok) (void)win_private(wp, 1, NULL);
    free(wp);
    return ok || e == ERROR_ALREADY_EXISTS ? 0 : -1;
#else
    return mkdir(path, 0700) == 0 || errno == EEXIST ? 0 : -1; /* the server's own */
#endif
}

int plat_mkdirs(const char *path) {
    size_t i, n = strlen(path);
    char *buf; /* (2.3.0) a path of any length: one of 1024 bytes or more failed */
    int r;
    if (n == 0 || !(buf = malloc(n + 1))) return -1;
    memcpy(buf, path, n + 1);
    for (i = 1; i < n; i++) {
        if (buf[i] == '/' || buf[i] == '\\') {
            char c = buf[i];
            if (i == 2 && buf[1] == ':') continue; /* C:\ */
            buf[i] = '\0';
            if (!plat_is_dir(buf) && mkdir1(buf)) {
                free(buf);
                return -1;
            }
            buf[i] = c;
        }
    }
    r = plat_is_dir(buf) || mkdir1(buf) == 0 ? 0 : -1;
    free(buf);
    return r;
}

int plat_remove(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    BOOL ok = wp ? DeleteFileW(wp) : FALSE;
    DWORD e = GetLastError();
    free(wp);
    return ok || e == ERROR_FILE_NOT_FOUND ? 0 : -1;
#else
    return remove(path) == 0 || errno == ENOENT ? 0 : -1;
#endif
}

int plat_rmdir(const char *path) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path);
    BOOL ok = wp ? RemoveDirectoryW(wp) : FALSE;
    DWORD e = GetLastError();
    free(wp);
    return ok || e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? 0 : -1;
#else
    return rmdir(path) == 0 || errno == ENOENT ? 0 : -1;
#endif
}

int plat_remove_tree(const char *path) {
    char *full; /* (2.3.0) any length: one of 1100 bytes or more was left behind */
    int rc = 0;
#if defined(_WIN32)
    char *pattern, *name;
    wchar_t *wp;
    WIN32_FIND_DATAW fd;
    HANDLE h;
    if (!plat_is_dir(path)) return plat_remove(path);
    if (!(pattern = join_new(path, "*"))) return -1;
    wp = wpath(pattern);
    free(pattern);
    if (!wp) return -1;
    h = FindFirstFileW(wp, &fd);
    free(wp);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            const wchar_t *n = fd.cFileName;
            if (n[0] == L'.' && (!n[1] || (n[1] == L'.' && !n[2]))) continue;
            name = narrow_new(n);
            full = name ? join_new(path, name) : NULL;
            free(name);
            if (!full) {
                rc = -1;
                continue;
            }
            /* a link to a directory (a junction) is removed itself, never followed */
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                if (plat_remove_tree(full)) rc = -1;
            } else if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? plat_rmdir(full) : plat_remove(full)) {
                rc = -1;
            }
            free(full);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
#else
    struct stat st;
    DIR *d;
    struct dirent *e;
    if (lstat(path, &st)) return errno == ENOENT ? 0 : -1;
    if (!S_ISDIR(st.st_mode)) return plat_remove(path);
    if ((d = opendir(path)) != NULL) {
        while ((e = readdir(d)) != NULL) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
            if (!(full = join_new(path, e->d_name))) {
                rc = -1;
                continue;
            }
            if (lstat(full, &st) == 0 && S_ISDIR(st.st_mode)) { /* a symbolic link is removed itself, never followed */
                if (plat_remove_tree(full)) rc = -1;
            } else if (plat_remove(full)) {
                rc = -1;
            }
            free(full);
        }
        closedir(d);
    }
#endif
    return plat_rmdir(path) ? -1 : rc;
}

int plat_rename_replace(const char *from, const char *to) {
#if defined(_WIN32)
    wchar_t *wf = wpath(from), *wt = wpath(to);
    BOOL ok = FALSE;
    int tries;
    /* a reader holding the target open makes the replace fail for a moment: retry (2 s at most) */
    for (tries = 0; wf && wt && tries < 50; tries++) {
        if ((ok = MoveFileExW(wf, wt, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) != FALSE) break;
        if (GetLastError() != ERROR_ACCESS_DENIED && GetLastError() != ERROR_SHARING_VIOLATION) break;
        Sleep(40);
    }
    free(wf);
    free(wt);
    return ok ? 0 : -1;
#else
    return rename(from, to) == 0 ? 0 : -1;
#endif
}

long long plat_file_size(const char *path) {
    FILE *f = plat_fopen(path, "rb");
    long long n;
    if (!f) return -1;
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    n = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    n = (long long)ftello(f);
#endif
    fclose(f);
    return n;
}

int plat_fseek64(FILE *f, long long offset) {
#if defined(_WIN32)
    return _fseeki64(f, offset, SEEK_SET) ? -1 : 0;
#else
    return fseeko(f, (off_t)offset, SEEK_SET) ? -1 : 0;
#endif
}

long long plat_disk_free(const char *path) {
#if defined(_WIN32)
    ULARGE_INTEGER avail = {0}; /* set when ok (MSVC C4701 cannot see that) */
    wchar_t *w = wpath(path);
    BOOL ok = w && GetDiskFreeSpaceExW(w, &avail, NULL, NULL);
    free(w);
    return ok ? (long long)avail.QuadPart : -1;
#else
    struct statvfs st;
    if (statvfs(path, &st)) return -1;
    return (long long)st.f_bavail * (long long)st.f_frsize;
#endif
}

char *plat_read_file(const char *path, size_t max, size_t *n) {
    FILE *f = plat_fopen(path, "rb");
    char *buf = NULL;
    size_t len = 0, cap = 0;
    if (n) *n = 0;
    if (!f) return NULL;
    for (;;) {
        size_t k;
        if (len + 65536 + 1 > cap) {
            size_t nc = cap ? cap * 2 : 65536 + 1;
            char *nb;
            while (nc < len + 65536 + 1) nc *= 2;
            nb = realloc(buf, nc);
            if (!nb) {
                free(buf);
                fclose(f);
                return NULL;
            }
            buf = nb;
            cap = nc;
        }
        k = fread(buf + len, 1, 65536, f);
        len += k;
        if (len > max) {
            free(buf);
            fclose(f);
            return NULL;
        }
        if (k < 65536) break;
    }
    if (ferror(f)) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    buf[len] = '\0';
    if (n) *n = len;
    return buf;
}

long long plat_read_line(FILE *f, char **buf, size_t *cap) {
    size_t len = 0;
    for (;;) {
        size_t got;
        if (*cap - len < 2) { /* room for a piece and its NUL */
            size_t nc = *cap ? *cap * 2 : 256;
            char *nb;
            if (nc < *cap || !(nb = realloc(*buf, nc))) return -1;
            *buf = nb;
            *cap = nc;
        }
        if (!fgets(*buf + len, (int)(*cap - len > 1u << 30 ? 1u << 30 : *cap - len), f)) {
            if (!len) return -1; /* the end */
            break;               /* a last line without its end */
        }
        got = strlen(*buf + len);
        len += got;
        if (len && (*buf)[len - 1] == '\n') {
            len--;
            break;
        }
        if (got == 0) break; /* a NUL byte: the line ends there */
    }
    if (len && (*buf)[len - 1] == '\r') len--;
    (*buf)[len] = '\0';
    return (long long)len;
}

/* ---------------------------------------------------- on the disk (2.3.0) */

static int g_sync = 1; /* [storage] sync_writes */

void plat_set_sync(int on) { g_sync = on != 0; }

/* the file's bytes on the disk, not only in the system's cache (with sync_writes): 0 = ok */
int plat_sync_file(const char *path) {
    if (!g_sync) return 0;
#if defined(_WIN32)
    {
        wchar_t *w = wpath(path);
        HANDLE h = w ? CreateFileW(w, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL)
                     : INVALID_HANDLE_VALUE;
        BOOL ok;
        free(w);
        if (h == INVALID_HANDLE_VALUE) return -1;
        ok = FlushFileBuffers(h);
        CloseHandle(h);
        return ok ? 0 : -1;
    }
#else
    {
        int fd = open(path, O_RDONLY), r;
        if (fd < 0) return -1;
        r = fsync(fd);
        close(fd);
        return r ? -1 : 0;
    }
#endif
}

/* the directory holding path: its entries (a rename into it) on the disk. Windows' NTFS journals them, and
 * MoveFileEx writes through: nothing to do there */
int plat_sync_parent(const char *path) {
    if (!g_sync) return 0;
#if defined(_WIN32)
    (void)path;
    return 0;
#else
    {
        char dir[PATH_MAX];
        const char *slash = strrchr(path, '/');
        size_t n = slash ? (size_t)(slash - path) : 0;
        int fd, r;
        if (n >= sizeof dir) return -1;
        if (n) memcpy(dir, path, n);
        else dir[n++] = '.';
        dir[n] = '\0';
        if ((fd = open(dir, O_RDONLY)) < 0) return -1;
        r = fsync(fd);
        close(fd);
        return r ? -1 : 0;
    }
#endif
}

/* tests only (NMZS_TEST_CRASH=POINT:N): the server ends at once, as at a power cut or when the system kills it,
 * the Nth time it comes to POINT; a POINT ending in "_partial" first cuts `file` to half its bytes (a write torn
 * in the middle). Never set in use */
typedef struct test_point {
    int read_env, want_n, seen;
    char want[64];
} test_point;

static int test_point_hit(test_point *t, const char *env, const char *point) { /* the Nth time at POINT */
    if (!t->read_env) {
        const char *e = getenv(env), *colon = e ? strrchr(e, ':') : NULL;
        t->read_env = 1;
        if (e && colon && (size_t)(colon - e) < sizeof t->want) {
            memcpy(t->want, e, (size_t)(colon - e));
            t->want[colon - e] = '\0';
            t->want_n = atoi(colon + 1);
        }
    }
    return t->want[0] && !strcmp(point, t->want) && ++t->seen == t->want_n;
}

/* tests only (NMZS_TEST_FAIL=POINT:N): 1 the Nth time at POINT, where the caller then fails as on an error */
int plat_test_fail(const char *point) {
    static test_point t;
    return test_point_hit(&t, "NMZS_TEST_FAIL", point);
}

/* tests only (NMZS_TEST_PAUSE=POINT:MS): each time at POINT the server waits MS milliseconds there (what happens
 * meanwhile, as the clock's next second, comes in the middle). Never set in use */
void plat_test_pause(const char *point) {
    static int read_env;
    static int64_t ms; /* (an int64_t since 2.3.0's round 5d: it was a long) */
    static char want[64]; /* (tests only: the points' names are short) */
    if (!read_env) {
        const char *e = getenv("NMZS_TEST_PAUSE"), *colon = e ? strrchr(e, ':') : NULL;
        read_env = 1;
        if (e && colon && (size_t)(colon - e) < sizeof want) {
            memcpy(want, e, (size_t)(colon - e));
            want[colon - e] = '\0';
            ms = strtoll(colon + 1, NULL, 10);
        }
    }
    if (!want[0] || strcmp(point, want) || ms <= 0) return;
#if defined(_WIN32)
    Sleep((DWORD)ms);
#else
    {
        struct timespec t;
        t.tv_sec = (time_t)(ms / 1000);
        t.tv_nsec = (long)(ms % 1000) * 1000000L; /* (timespec's own type) */
        nanosleep(&t, NULL);
    }
#endif
}

static volatile int *g_stop_flag;

void plat_test_crash(const char *point, const char *file) {
    static test_point t, ts;
    if (test_point_hit(&ts, "NMZS_TEST_STOP", point) && g_stop_flag) { /* a clean stop asked there, as SIGTERM */
        *g_stop_flag = 1;
        /* the caller waits here while the server's main loop sees it and interrupts the running jobs, so that the
         * stop comes at this point, not some batches later (a short test job could end first) */
#if defined(_WIN32)
        Sleep(3000);
#else
        {
            struct timespec ts3 = {3, 0};
            nanosleep(&ts3, NULL);
        }
#endif
        return;
    }
    if (!test_point_hit(&t, "NMZS_TEST_CRASH", point)) return;
    if (file) {
        size_t n = strlen(point);
        if (n > 8 && !strcmp(point + n - 8, "_partial")) {
            long long size = plat_file_size(file);
#if defined(_WIN32)
            wchar_t *w = wpath(file);
            int fd = w ? _wopen(w, _O_RDWR | _O_BINARY) : -1;
            free(w);
            if (fd >= 0) {
                _chsize_s(fd, size / 2);
                _close(fd);
            }
#else
            if (truncate(file, (off_t)(size / 2))) { /* (as far as it goes) */
            }
#endif
        }
    }
    fflush(NULL);
    _exit(137);
}

/* the temporary files a write left when the process ended in its middle (2.3.0), in dir: plat_write_file's
 * (NAME.PID.K.tmp) and the model store's (.NAME.HEX.tmp). At start-up, before anything writes: the count removed */
typedef struct stale {
    const char *dir;
    int n;
} stale;

static int digits_between(const char *s, const char *end) { /* s .. end: one or more digits */
    if (s >= end) return 0;
    for (; s < end; s++)
        if (*s < '0' || *s > '9') return 0;
    return 1;
}

static void stale_one(const char *name, void *ud) {
    stale *st = (stale *)ud;
    size_t n = strlen(name);
    const char *end = name + n - 4, *b, *a; /* ".tmp" */
    int ours = 0;
    char *path;
    if (n < 6) return;
    if (name[0] == '.') ours = 1; /* the store's */
    else { /* NAME.PID.K.tmp */
        for (b = end - 1; b > name && *b != '.'; b--) {
        }
        for (a = b - 1; a > name && *a != '.'; a--) {
        }
        ours = a > name && digits_between(b + 1, end) && digits_between(a + 1, b);
    }
    if (ours && (path = join_new(st->dir, name)) != NULL) {
        if (!plat_remove(path)) st->n++;
        free(path);
    }
}

int plat_remove_stale_tmp(const char *dir) {
    stale st;
    st.dir = dir;
    st.n = 0;
    plat_list_dir(dir, ".tmp", stale_one, &st);
    return st.n;
}

static int write_file_as(const char *path, const char *tmp, const void *p, size_t n, int sync);

static int write_file(const char *path, const void *p, size_t n, int sync) {
    /* (2.3.0) the temporary name in memory of its own: in 1100 bytes, a longer path's was cut, and written beside
     * the wrong file */
    size_t tn = strlen(path) + 64;
    char *tmp = malloc(tn);
    static uint64_t counter; /* (2.3.0's round 5d: 64-bit; it was an unsigned long, 32 bits on Windows) */
    uint64_t k;
    const char *base;
    int r;
    if (!tmp) return -1;
    base = strrchr(path, '/');
#if defined(_WIN32)
    if (strrchr(path, '\\') && (!base || strrchr(path, '\\') > base)) base = strrchr(path, '\\');
#endif
    base = base ? base + 1 : path;
    /* a unique temporary name next to the target, then an atomic replace */
#if defined(_WIN32)
    k = (uint64_t)InterlockedIncrement64((volatile LONG64 *)&counter);
    snprintf(tmp, tn, "%s.%lu.%" PRIu64 ".tmp", path, (unsigned long)GetCurrentProcessId(), k);
#else
    k = __sync_add_and_fetch(&counter, 1);
    snprintf(tmp, tn, "%s.%lld.%" PRIu64 ".tmp", path, (long long)getpid(), k);
#endif
    r = write_file_as(path, tmp, p, n, sync);
    if (r) { /* (2.3.0) a name its file system takes, but not with the temporary's ending (a long model or dataset
              * name): .PID.K.tmp in its folder, which start-up removes as it does the others */
        char *dir = malloc(strlen(path) + 2);
        size_t tl = strlen(tmp) - (size_t)(base - path);
        if (dir) {
            snprintf(dir, strlen(path) + 2, "%.*s", base > path ? (int)(base - path) : 1, base > path ? path : ".");
            if (tl > (size_t)plat_name_max(dir)) {
                snprintf(tmp, tn, "%.*s.%lu.%lu.tmp", (int)(base - path), path,
#if defined(_WIN32)
                         (unsigned long)GetCurrentProcessId(),
#else
                         (unsigned long)getpid(),
#endif
                         k);
                r = write_file_as(path, tmp, p, n, sync);
            }
            free(dir);
        }
    }
    free(tmp);
    return r;
}

int plat_write_file(const char *path, const void *p, size_t n) { return write_file(path, p, n, g_sync); }

int plat_write_file_unsynced(const char *path, const void *p, size_t n) { return write_file(path, p, n, 0); }

static int write_file_as(const char *path, const char *tmp, const void *p, size_t n, int sync) {
    FILE *f;
    if (!(f = plat_fopen(tmp, "wb"))) return -1;
#if defined(_WIN32)
    { /* the replacement is as private as the directory makes it, and no less (tokens, accounts) */
        wchar_t *wt = wpath(tmp);
        if (wt) (void)win_private(wt, 0, NULL);
        free(wt);
    }
#endif
    if (n && fwrite(p, 1, n, f) != n) {
        fclose(f);
        plat_remove(tmp);
        return -1;
    }
    if (fflush(f)) {
        fclose(f);
        plat_remove(tmp);
        return -1;
    }
#if defined(_WIN32)
    if (sync && _commit(_fileno(f))) { /* on the disk before it replaces the old file (sync_writes) */
#else
    if (sync && fsync(fileno(f))) {
#endif
        fclose(f);
        plat_remove(tmp);
        return -1;
    }
    if (fclose(f)) {
        plat_remove(tmp);
        return -1;
    }
    if (plat_rename_replace(tmp, path)) {
        plat_remove(tmp);
        return -1;
    }
    if (sync) (void)plat_sync_parent(path); /* the rename on the disk too (sync_writes) */
    return 0;
}

int plat_list_dir(const char *dir, const char *suffix, void (*fn)(const char *name, void *user), void *user) {
    size_t sl = strlen(suffix);
    int rc = 0; /* (2.3.0) every entry, whatever its path's length: in 1100 bytes, a longer one was skipped */
#if defined(_WIN32)
    char *pattern, *name;
    wchar_t *wp;
    WIN32_FIND_DATAW fd;
    HANDLE h;
    if (!(pattern = join_new(dir, "*"))) return -1;
    wp = wpath(pattern);
    free(pattern);
    if (!wp) return -1;
    h = FindFirstFileW(wp, &fd);
    free(wp);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        size_t nl;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        if (!(name = narrow_new(fd.cFileName))) {
            rc = -1;
            continue;
        }
        nl = strlen(name);
        if (nl >= sl && !strcmp(name + nl - sl, suffix)) fn(name, user);
        free(name);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    struct dirent *e;
    if (!d) return 0;
    while ((e = readdir(d)) != NULL) {
        size_t nl = strlen(e->d_name);
        char *full;
        int there;
        if (nl < sl || strcmp(e->d_name + nl - sl, suffix)) continue;
        if (!(full = join_new(dir, e->d_name))) {
            rc = -1;
            continue;
        }
        there = plat_exists(full);
        free(full);
        if (there) fn(e->d_name, user);
    }
    closedir(d);
#endif
    return rc;
}

int plat_name_max(const char *dir) {
#if defined(_WIN32)
    (void)dir;
    return PLAT_NAME_MAX;
#else
    char *d = malloc(strlen(dir) + 2);
    long v = -1;
    if (!d) return PLAT_NAME_MAX;
    strcpy(d, *dir ? dir : ".");
    for (;;) { /* a folder made on first use (a project's): its nearest existing parent's */
        char *slash;
        errno = 0;
        v = pathconf(d, _PC_NAME_MAX);
        if (v > 0 || errno != ENOENT || !strcmp(d, "/") || !strcmp(d, ".")) break;
        if (!(slash = strrchr(d, '/'))) strcpy(d, "."); /* a relative path's first folder: the current one's */
        else if (slash == d) slash[1] = '\0';
        else *slash = '\0';
    }
    free(d);
    return v > 0 && v < PLAT_NAME_MAX ? (int)v : PLAT_NAME_MAX; /* -1 with errno 0: no limit of its own */
#endif
}

int plat_join(char *out, size_t n, const char *dir, const char *name) {
    size_t dl = strlen(dir);
    int need_sep = dl && dir[dl - 1] != '/' && dir[dl - 1] != '\\';
    int k = snprintf(out, n, "%s%s%s", dir, need_sep ? (PLAT_SEP == '/' ? "/" : "\\") : "", name);
    return k < 0 || (size_t)k >= n ? -1 : 0;
}

int plat_realpath(const char *path, char *out, size_t n) {
#if defined(_WIN32)
    wchar_t *wp = wpath(path), *full; /* (2.3.0) the final path whatever its length: one of 1024 or more failed */
    HANDLE h;
    DWORD k, need;
    int r;
    if (!wp) return -1;
    h = CreateFileW(wp, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                    FILE_FLAG_BACKUP_SEMANTICS, NULL);
    free(wp);
    if (h == INVALID_HANDLE_VALUE) return -1;
    need = GetFinalPathNameByHandleW(h, NULL, 0, FILE_NAME_NORMALIZED); /* (with its NUL) */
    full = need ? malloc((size_t)need * sizeof *full) : NULL;
    k = full ? GetFinalPathNameByHandleW(h, full, need, FILE_NAME_NORMALIZED) : 0;
    CloseHandle(h);
    if (k == 0 || k >= need) {
        free(full);
        return -1;
    }
    r = !wcsncmp(full, L"\\\\?\\", 4) ? narrow(full + 4, out, n) : narrow(full, out, n);
    free(full);
    return r;
#else
    char buf[PATH_MAX];
    if (!realpath(path, buf)) return -1;
    if (strlen(buf) >= n) return -1;
    strcpy(out, buf);
    return 0;
#endif
}

void plat_dirname(char *path) {
    char *a = strrchr(path, '/'), *b = strrchr(path, '\\'), *s = a > b ? a : b;
    if (s) *s = '\0';
    else strcpy(path, ".");
}

/* --------------------------------------------------------- the system */

/* the program's arguments in UTF-8, like every path inside the server: on
 * Windows main() gets the ANSI code page's bytes, where a folder named in
 * Arabic, say, became "????" and could not be opened. Kept for the life of
 * the program; argv as it was when the conversion is not possible. */
char **plat_utf8_args(int argc, char **argv) {
#if defined(_WIN32)
    int n = 0, i;
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &n);
    char **out = w && n == argc ? calloc((size_t)n + 1, sizeof *out) : NULL;
    for (i = 0; out && i < n; i++) {
        int k = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, NULL, 0, NULL, NULL);
        if (k <= 0 || !(out[i] = malloc((size_t)k)) ||
            WideCharToMultiByte(CP_UTF8, 0, w[i], -1, out[i], k, NULL, NULL) <= 0) {
            while (i >= 0) free(out[i--]);
            free(out);
            out = NULL;
        }
    }
    if (w) LocalFree(w);
    return out ? out : argv;
#else
    (void)argc;
    return argv;
#endif
}

const char *plat_getenv(const char *name) {
#if defined(_WIN32)
    /* the UTF-8 form of a (wide) environment variable; the last 4 kept for the thread (2.3.0: whole, in memory of its
     * own; a value of 2048 bytes or more read as unset) */
    static NMZS_TLS char *buf[4];
    static NMZS_TLS int k;
    wchar_t *wn = wide(name), *wv;
    char *v;
    if (!wn) return NULL;
    wv = _wgetenv(wn);
    free(wn);
    if (!wv || !(v = narrow_new(wv))) return NULL;
    k = (k + 1) % 4;
    free(buf[k]);
    buf[k] = v;
    return v;
#else
    return getenv(name);
#endif
}

int plat_setenv(const char *name, const char *value) {
#if defined(_WIN32)
    wchar_t *wn = wide(name), *wv = wide(value);
    int r = wn && wv ? _wputenv_s(wn, wv) : -1;
    free(wn);
    free(wv);
    return r ? -1 : 0;
#else
    return setenv(name, value, 1);
#endif
}

int plat_exe_path(char *out, size_t n) {
#if defined(_WIN32)
    /* (2.3.0) a path of any length: one of 1024 characters or more failed */
    DWORD cap = 1024, k = 0;
    wchar_t *w = NULL;
    int r;
    for (;;) {
        wchar_t *nw = realloc(w, (size_t)cap * sizeof *w);
        if (!nw) break;
        w = nw;
        k = GetModuleFileNameW(NULL, w, cap);
        if (k == 0 || k < cap || cap >= 32768) break; /* (32 767: the longest path Windows has) */
        cap *= 2;
    }
    r = w && k > 0 && k < cap ? narrow(w, out, n) : -1;
    free(w);
    return r;
#else
    ssize_t k = readlink("/proc/self/exe", out, n - 1);
    if (k <= 0) return -1;
    out[k] = '\0';
    return 0;
#endif
}

const char *plat_home(void) {
#if defined(_WIN32)
    const char *h = plat_getenv("USERPROFILE");
#else
    const char *h = getenv("HOME");
#endif
    return h ? h : "";
}

int plat_stderr_is_terminal(void) {
#if defined(_WIN32)
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(STDERR_FILENO) != 0;
#endif
}

/* a secret's memory, grown: the old copy cleared before it is freed */
static int secret_grow(char **buf, size_t *cap, size_t need) {
    size_t nc = *cap ? *cap : 256;
    char *nb;
    while (nc < need) {
        if (nc > SIZE_MAX / 2) return -1;
        nc *= 2;
    }
    if (nc == *cap) return 0;
    if (!(nb = malloc(nc))) return -1;
    if (*buf) {
        memcpy(nb, *buf, *cap);
        memset(*buf, 0, *cap);
        free(*buf);
    }
    *buf = nb;
    *cap = nc;
    return 0;
}

char *plat_read_password(const char *prompt) {
    char *out = NULL;
    size_t len = 0, cap = 0;
    int ok = 1;
#if defined(_WIN32)
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    int tty = _isatty(_fileno(stdin)) && GetConsoleMode(in, &mode);
    if (tty) {
        /* the console's UTF-16, as UTF-8: fgets would give the console's code page (720, 1252, ...),
         * and a verifier of those bytes matches no client that sends the password in UTF-8. Read a piece at a
         * time to the line's end (2.3.0: it was cut at 511 characters) */
        wchar_t w[512];
        int got_line = 0;
        fprintf(stderr, "%s", prompt);
        fflush(stderr);
        SetConsoleMode(in, mode & ~(DWORD)ENABLE_ECHO_INPUT);
        while (ok && !got_line) {
            DWORD got = 0;
            int k;
            if (!ReadConsoleW(in, w, (DWORD)(sizeof w / sizeof w[0]) - 1, &got, NULL) || got == 0) {
                ok = len > 0;
                break;
            }
            w[got] = L'\0';
            got_line = got > 0 && w[got - 1] == L'\n';
            k = WideCharToMultiByte(CP_UTF8, 0, w, (int)got, NULL, 0, NULL, NULL);
            if (k <= 0 || secret_grow(&out, &cap, len + (size_t)k + 1) ||
                WideCharToMultiByte(CP_UTF8, 0, w, (int)got, out + len, k, NULL, NULL) <= 0)
                ok = 0;
            else
                len += (size_t)k;
        }
        SetConsoleMode(in, mode);
        fprintf(stderr, "\n");
        SecureZeroMemory(w, sizeof w);
    } else {
        int c;
        while ((c = getc(stdin)) != EOF && c != '\n') {
            if (secret_grow(&out, &cap, len + 2)) {
                ok = 0;
                break;
            }
            out[len++] = (char)c;
        }
        if (c == EOF && len == 0) ok = 0;
    }
#else
    struct termios old, quiet;
    int tty = isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &old) == 0, c;
    if (tty) {
        fprintf(stderr, "%s", prompt);
        quiet = old;
        quiet.c_lflag &= ~(tcflag_t)ECHO;
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &quiet);
    }
    /* (2.3.0) the whole line, however long: it was read into 512 bytes, and the rest of a longer line stayed in
     * standard input */
    while ((c = getc(stdin)) != EOF && c != '\n') {
        if (secret_grow(&out, &cap, len + 2)) {
            ok = 0;
            break;
        }
        out[len++] = (char)c;
    }
    if (c == EOF && len == 0) ok = 0;
    if (tty) {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &old);
        fprintf(stderr, "\n");
    }
#endif
    if (ok && secret_grow(&out, &cap, len + 1)) ok = 0;
    if (!ok) {
        if (out) memset(out, 0, cap);
        free(out);
        return NULL;
    }
    out[len] = '\0';
    while (len && (out[len - 1] == '\n' || out[len - 1] == '\r')) out[--len] = '\0';
    return out;
}

int plat_stdin_is_terminal(void) {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0;
#else
    return isatty(STDIN_FILENO) != 0;
#endif
}

int plat_is_root(void) {
#if defined(_WIN32)
    return 0;
#else
    return geteuid() == 0;
#endif
}

#if defined(_WIN32)
static BOOL WINAPI on_console(DWORD type) {
    (void)type;
    if (g_stop_flag) *g_stop_flag = 1;
    return TRUE;
}
#else
static void on_signal(int sig) {
    (void)sig;
    if (g_stop_flag) *g_stop_flag = 1;
}
#endif

void plat_on_stop(volatile int *flag) {
    g_stop_flag = flag;
#if defined(_WIN32)
    SetConsoleCtrlHandler(on_console, TRUE);
#else
    {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = on_signal;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
        sa.sa_handler = SIG_IGN;
        sigaction(SIGPIPE, &sa, NULL);
    }
#endif
}

/* ------------------------------------------------ the server's default places */

void plat_state_dir(char *out, size_t n) {
#if defined(_WIN32)
    const char *pd = plat_getenv("ProgramData");
    snprintf(out, n, "%s\\NeuroMZ", pd && *pd ? pd : "C:\\ProgramData");
#else
    const char *xdg = getenv("XDG_DATA_HOME"), *sd = getenv("STATE_DIRECTORY");
    if (sd && *sd) /* systemd's StateDirectory= (the first, if several) */
        snprintf(out, n, "%.*s", (int)(strchr(sd, ':') ? (size_t)(strchr(sd, ':') - sd) : strlen(sd)), sd);
    else if (plat_is_root() || !*plat_home())
        snprintf(out, n, "/var/lib/neuromz");
    else if (xdg && *xdg)
        snprintf(out, n, "%s/neuromz", xdg);
    else
        snprintf(out, n, "%s/.local/share/neuromz", plat_home());
#endif
}

void plat_tokens_file(char *out, size_t n, const char *state_dir) {
#if defined(_WIN32)
    plat_join(out, n, state_dir, "tokens.conf");
#else
    const char *cd = getenv("CONFIGURATION_DIRECTORY"); /* systemd's ConfigurationDirectory= */
    (void)state_dir;
    if (cd && *cd)
        snprintf(out, n, "%.*s/tokens.conf", (int)(strchr(cd, ':') ? (size_t)(strchr(cd, ':') - cd) : strlen(cd)), cd);
    else if (plat_is_root() || !*plat_home()) snprintf(out, n, "/etc/neuromz/tokens.conf");
    else snprintf(out, n, "%s/.config/neuromz/tokens.conf", plat_home());
#endif
}

int plat_config_files(char paths[][PLAT_CONFIG_PATH], const char *state_dir) {
    int np = 0;
#if defined(_WIN32)
    plat_join(paths[np++], PLAT_CONFIG_PATH, state_dir, "server.conf");
#else
    (void)state_dir;
    snprintf(paths[np++], PLAT_CONFIG_PATH, "/etc/neuromz/server.conf");
    if (*plat_home() && strlen(plat_home()) + 30 < PLAT_CONFIG_PATH) /* (a home too long for a path: not looked at) */
        snprintf(paths[np++], PLAT_CONFIG_PATH, "%s/.config/neuromz/server.conf", plat_home());
#endif
    return np;
}

const char *plat_service_usage(void) {
#if defined(_WIN32)
    return "  --install-service        register the Windows service NeuroMZServer (as administrator)\n"
           "  --uninstall-service      remove it\n";
#else
    return "";
#endif
}
