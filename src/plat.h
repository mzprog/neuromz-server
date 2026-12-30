/* plat.h — the server's operating-system layer: threads, locks, condition
 * variables, files and directories, the stop signal. Windows (Win32) and
 * POSIX (pthreads); sockets are in the protocol library (nmzp). Paths are
 * UTF-8 everywhere (UTF-16 underneath on Windows). */
#ifndef NMZS_PLAT_H
#define NMZS_PLAT_H

#include <stddef.h>
#include <stdint.h>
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
FILE *plat_fopen_shared(const char *path, const char *mode); /* another thread may delete it meanwhile ("wb", "r+b", "rb") */
int plat_mkdirs(const char *path);                /* every missing level; 0 = ok */
int plat_remove(const char *path);                /* a file; 0 = ok or absent */
int plat_rmdir(const char *path);                 /* an empty directory; 0 = ok or absent */
int plat_remove_tree(const char *path);           /* a directory and everything in it (links not followed); 0 = ok or absent */
/* private files: the umask 077 (POSIX; call first); a file or directory made private (POSIX 0600/0700;
 * Windows: a protected DACL for the server's account, SYSTEM and Administrators), *was_open = whether others
 * could read it before; 0 = ok or absent. plat_private_tree: a directory and (POSIX) everything in it,
 * *opened counts what was open */
void plat_private_init(void);
int plat_private(const char *path, int is_dir, int *was_open);
int plat_private_tree(const char *dir, int *opened);
int plat_rename_replace(const char *from, const char *to); /* atomic replace; 0 = ok */
char **plat_utf8_args(int argc, char **argv);    /* main()'s arguments in UTF-8 (Windows: from the wide command line) */
int plat_exists(const char *path);                /* a regular file */
int plat_is_dir(const char *path);
long long plat_file_size(const char *path);       /* -1 if absent */
long long plat_file_stamp(const char *path);      /* (2.3.0) the last write, in µs: 0 if absent */
/* (round 5e) a file's identity: its volume and number there, its names (hard links) and size; 0 = it exists */
typedef struct plat_fid {
    uint64_t dev, ino;
    int64_t links, size;
} plat_fid;
int plat_file_id(const char *path, plat_fid *out);
long long plat_file_mtime(const char *path);      /* seconds since 1970, -1 if absent */
int plat_fseek64(FILE *f, long long offset);      /* from the start, past 2 GiB too; 0 = ok */
long long plat_disk_free(const char *path);       /* bytes free for this process on path's file system, -1 if unknown */
int plat_ftruncate(FILE *f, long long n);          /* an open file cut to n bytes; 0 = ok */
/* read a whole file (max bytes at most; SIZE_MAX: any size): malloc'd, NUL-terminated; NULL on error */
char *plat_read_file(const char *path, size_t max, size_t *n);
/* (2.3.0) the next line of f, whole, without its end ("\n", "\r\n"), into *buf (grown as needed: free it after):
 * its length, -1 at the end of the file (or out of memory) */
long long plat_read_line(FILE *f, char **buf, size_t *cap);
/* write a whole file atomically (temp file + replace); 0 = ok */
int plat_write_file(const char *path, const void *p, size_t n); /* whole, then renamed into place (synced: below) */
/* (2.3.0) the same, atomic, without waiting for the disk (sync_writes or not): what a crash may lose, and the
 * server can do without (a job's progress between its synced writes) */
int plat_write_file_unsynced(const char *path, const void *p, size_t n);
/* (2.3.0) a file and the directory of a path on the disk before it counts as written; off with set_sync(0)
 * ([storage] sync_writes): 0 = ok */
void plat_set_sync(int on);
int plat_sync_file(const char *path);
int plat_sync_parent(const char *path);
/* (2.3.0) tests only: NMZS_TEST_CRASH=POINT:N ends the process at once the Nth time POINT is reached;
 * NMZS_TEST_STOP=POINT:N asks there for a clean stop, as SIGTERM would */
void plat_test_crash(const char *point, const char *file);
int plat_test_fail(const char *point); /* (2.3.0) tests only: NMZS_TEST_FAIL=POINT:N, 1 the Nth time at POINT */
void plat_test_pause(const char *point); /* (2.3.0) tests only: NMZS_TEST_PAUSE=POINT:MS waits MS each time at POINT */
/* (2.3.0) the temporary files of writes cut short (a crash): removed from dir at start-up; the count */
int plat_remove_stale_tmp(const char *dir);
/* the names of the regular files in dir ending in suffix: calls fn(name) for each */
int plat_list_dir(const char *dir, const char *suffix, void (*fn)(const char *name, void *user), void *user);
/* (2.3.0) the longest file name the file system takes in dir (its nearest existing folder): POSIX pathconf's
 * _PC_NAME_MAX, at most PLAT_NAME_MAX; Windows 255 (NTFS, exFAT, FAT32's long names) */
int plat_name_max(const char *dir);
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
int plat_stdin_is_terminal(void);
/* a line from standard input, whole, without echo when it is a terminal (prompt on stderr): malloc'd (clear it, then
 * free it), NULL when there is none (2.3.0: it was read into the caller's buffer, and a longer line cut) */
char *plat_read_password(const char *prompt);
/* SIGINT/SIGTERM (POSIX), Ctrl+C/close (Windows console) set *flag */
void plat_on_stop(volatile int *flag);

/* ------------------------------------------- the server's default places */

/* (2.3.0) the system's limit for a file name (NAME_MAX of <limits.h>; Windows 255): the longest name the server
 * keeps for what becomes a file name (PROTOCOL.md §1: user, project, model and dataset names) */
#if !defined(_WIN32)
#include <limits.h>
#endif
#if defined(NAME_MAX) && !defined(_WIN32)
#define PLAT_NAME_MAX NAME_MAX
#else
#define PLAT_NAME_MAX 255
#endif

#define PLAT_CONFIG_PATH 4096 /* a path: config.h's CFG_PATH (the system's PATH_MAX; 1024 before 2.3.0) */
/* where state lives by default: %ProgramData%\NeuroMZ; systemd's
 * StateDirectory, /var/lib/neuromz (root), $XDG_DATA_HOME/neuromz or
 * ~/.local/share/neuromz */
void plat_state_dir(char *out, size_t n);
/* the default tokens file: STATE\tokens.conf; systemd's
 * ConfigurationDirectory, /etc/neuromz (root) or ~/.config/neuromz */
void plat_tokens_file(char *out, size_t n, const char *state_dir);
/* the configuration files read when there is no --config, in order (at most
 * 2): STATE\server.conf; /etc/neuromz/server.conf, ~/.config/neuromz/server.conf */
int plat_config_files(char paths[][PLAT_CONFIG_PATH], const char *state_dir);
/* --help's lines for the system's service options ("" where there are none) */
const char *plat_service_usage(void);

#endif
