/* plat.h — the server's operating-system layer: threads, locks, condition
 * variables, files and directories, the stop signal. Windows (Win32) and
 * POSIX (pthreads); sockets are in the protocol library (nmzp). Paths are
 * UTF-8 everywhere (UTF-16 underneath on Windows). */
#ifndef NMZS_PLAT_H
#define NMZS_PLAT_H

#include <stddef.h>
#include <stdio.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
typedef SRWLOCK plat_mutex;
typedef CONDITION_VARIABLE plat_cond;
#define PLAT_MUTEX_INIT SRWLOCK_INIT
#define PLAT_SEP '\\'
#else
#include <pthread.h>
typedef pthread_mutex_t plat_mutex;
typedef pthread_cond_t plat_cond;
#define PLAT_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#define PLAT_SEP '/'
#endif

#if defined(_MSC_VER)
#define NMZS_TLS __declspec(thread)
#else
#define NMZS_TLS _Thread_local
#endif

/* ------------------------------------------------------------ threads */

typedef void (*plat_thread_fn)(void *arg);
typedef struct plat_thread {
#if defined(_WIN32)
    HANDLE h;
#else
    pthread_t t;
    int ok;
#endif
} plat_thread;

int plat_thread_start(plat_thread *t, plat_thread_fn fn, void *arg); /* 0 = ok */
void plat_thread_join(plat_thread *t);
int plat_thread_detached(plat_thread_fn fn, void *arg);             /* 0 = ok */

void plat_mutex_init(plat_mutex *m);
void plat_mutex_destroy(plat_mutex *m);
void plat_lock(plat_mutex *m);
void plat_unlock(plat_mutex *m);
void plat_cond_init(plat_cond *c);
void plat_cond_destroy(plat_cond *c);
/* wait (with the mutex held) at most ms milliseconds; ms < 0 = forever */
void plat_cond_wait(plat_cond *c, plat_mutex *m, int ms);
void plat_cond_broadcast(plat_cond *c);

/* -------------------------------------------------------------- files */

FILE *plat_fopen(const char *path, const char *mode);
int plat_mkdirs(const char *path);                /* every missing level; 0 = ok */
int plat_remove(const char *path);                /* a file; 0 = ok or absent */
int plat_rename_replace(const char *from, const char *to); /* atomic replace; 0 = ok */
int plat_exists(const char *path);                /* a regular file */
int plat_is_dir(const char *path);
long long plat_file_size(const char *path);       /* -1 if absent */
/* read a whole file (max bytes at most): malloc'd, NUL-terminated; NULL on error */
char *plat_read_file(const char *path, size_t max, size_t *n);
/* write a whole file atomically (temp file + replace); 0 = ok */
int plat_write_file(const char *path, const void *p, size_t n);
/* the names of the regular files in dir ending in suffix: calls fn(name) for each */
int plat_list_dir(const char *dir, const char *suffix, void (*fn)(const char *name, void *user), void *user);
/* dir + sep + name into out; -1 if it does not fit */
int plat_join(char *out, size_t n, const char *dir, const char *name);
/* the canonical absolute form of an existing path (symlinks resolved); 0 = ok */
int plat_realpath(const char *path, char *out, size_t n);
/* the directory part of a path (in place) */
void plat_dirname(char *path);

/* --------------------------------------------------------- the system */

const char *plat_getenv(const char *name);  /* UTF-8; NULL if unset */
int plat_setenv(const char *name, const char *value);
/* the running program's path */
int plat_exe_path(char *out, size_t n);
/* ~ (POSIX $HOME, Windows %USERPROFILE%), "" if unknown */
const char *plat_home(void);
int plat_is_root(void); /* POSIX: euid 0; Windows: 0 */
int plat_stderr_is_terminal(void); /* a person can read what goes to stderr (not a log, a journal or a pipe) */
/* SIGINT/SIGTERM (POSIX), Ctrl+C/close (Windows console) set *flag */
void plat_on_stop(volatile int *flag);

#endif
