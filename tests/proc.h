/* proc.h — start, wait for and stop a child process (the server, the
 * conformance suite) for the integration test. */
#ifndef NMZS_PROC_H
#define NMZS_PROC_H

typedef struct proc {
    long long handle; /* HANDLE or pid */
    int pid;
} proc;

/* argv[0] is the program; output (stdout and stderr) appended to log */
int proc_start(proc *p, const char *const *argv, const char *log);
/* the same, standard input read from the file in (NULL: inherited) */
int proc_start_in(proc *p, const char *const *argv, const char *log, const char *in);
/* 0 = it exited (*code), -2 = still running after timeout_ms */
int proc_wait(proc *p, int timeout_ms, int *code);
/* a clean stop (SIGTERM / Ctrl+Break), then a hard one after 15 s */
void proc_stop(proc *p);
/* a hard stop at once (a crash: SIGKILL / TerminateProcess) */
void proc_kill(proc *p);

#endif
