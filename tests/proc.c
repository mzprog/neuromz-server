/* proc.c — child processes for the integration test (Windows / POSIX). */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include "proc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
static void quote(char *out, size_t n, const char *arg) {
    size_t w = strlen(out);
    const char *p;
    if (w + 3 >= n) return;
    out[w++] = '"';
    for (p = arg; *p && w + 3 < n; p++) {
        if (*p == '"') out[w++] = '\\';
        out[w++] = *p;
    }
    out[w++] = '"';
    out[w++] = ' ';
    out[w] = '\0';
}

int proc_start_in(proc *p, const char *const *argv, const char *log, const char *in) {
    char cmd[8192] = "";
    wchar_t wcmd[8192], wlog[1024];
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    SECURITY_ATTRIBUTES sa;
    HANDLE out, input = NULL;
    int i;
    for (i = 0; argv[i]; i++) quote(cmd, sizeof cmd, argv[i]);
    MultiByteToWideChar(CP_UTF8, 0, cmd, -1, wcmd, 8192);
    MultiByteToWideChar(CP_UTF8, 0, log, -1, wlog, 1024);
    memset(&sa, 0, sizeof sa);
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    out = CreateFileW(wlog, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS,
                      FILE_ATTRIBUTE_NORMAL, NULL);
    if (out == INVALID_HANDLE_VALUE) return -1;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = out;
    si.hStdError = out;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    if (in) {
        wchar_t win[1024];
        MultiByteToWideChar(CP_UTF8, 0, in, -1, win, 1024);
        input = CreateFileW(win, GENERIC_READ, FILE_SHARE_READ, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (input == INVALID_HANDLE_VALUE) {
            CloseHandle(out);
            return -1;
        }
        si.hStdInput = input;
    }
    if (!CreateProcessW(NULL, wcmd, NULL, NULL, TRUE, CREATE_NEW_PROCESS_GROUP, NULL, NULL, &si, &pi)) {
        CloseHandle(out);
        if (input) CloseHandle(input);
        return -1;
    }
    CloseHandle(out);
    if (input) CloseHandle(input);
    CloseHandle(pi.hThread);
    p->handle = (long long)(intptr_t)pi.hProcess;
    p->pid = (int)pi.dwProcessId;
    return 0;
}

int proc_wait(proc *p, int timeout_ms, int *code) {
    HANDLE h = (HANDLE)(intptr_t)p->handle;
    DWORD c = 0;
    if (WaitForSingleObject(h, timeout_ms < 0 ? INFINITE : (DWORD)timeout_ms) != WAIT_OBJECT_0) return -2;
    GetExitCodeProcess(h, &c);
    if (code) *code = (int)c;
    CloseHandle(h);
    p->handle = 0;
    return 0;
}

int proc_start(proc *p, const char *const *argv, const char *log) { return proc_start_in(p, argv, log, NULL); }

void proc_kill(proc *p) {
    if (!p->handle) return;
    TerminateProcess((HANDLE)(intptr_t)p->handle, 9);
    proc_wait(p, 5000, NULL);
}

void proc_stop(proc *p) {
    if (!p->handle) return;
    /* the server stops cleanly on Ctrl+Break; without a console (CI) only a hard stop is possible */
    if (GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, (DWORD)p->pid) && proc_wait(p, 15000, NULL) == 0) return;
    TerminateProcess((HANDLE)(intptr_t)p->handle, 1);
    proc_wait(p, 5000, NULL);
}
#else
int proc_start_in(proc *p, const char *const *argv, const char *log, const char *in) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int fd = open(log, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd >= 0) {
            dup2(fd, 1);
            dup2(fd, 2);
            close(fd);
        }
        if (in && (fd = open(in, O_RDONLY)) >= 0) {
            dup2(fd, 0);
            close(fd);
        }
        execv(argv[0], (char *const *)argv);
        _exit(127);
    }
    p->pid = (int)pid;
    p->handle = pid;
    return 0;
}

int proc_wait(proc *p, int timeout_ms, int *code) {
    int st = 0, waited = 0;
    for (;;) {
        pid_t r = waitpid((pid_t)p->pid, &st, WNOHANG);
        if (r == (pid_t)p->pid) {
            if (code) *code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
            p->handle = 0;
            return 0;
        }
        if (r < 0) {
            p->handle = 0;
            return 0;
        }
        if (timeout_ms >= 0 && waited >= timeout_ms) return -2;
        {
            struct timespec ts = {0, 20000000L};
            nanosleep(&ts, NULL);
        }
        waited += 20;
    }
}

int proc_start(proc *p, const char *const *argv, const char *log) { return proc_start_in(p, argv, log, NULL); }

void proc_kill(proc *p) {
    if (!p->handle) return;
    kill((pid_t)p->pid, SIGKILL);
    proc_wait(p, 5000, NULL);
}

void proc_stop(proc *p) {
    if (!p->handle) return;
    kill((pid_t)p->pid, SIGTERM);
    if (proc_wait(p, 15000, NULL) == 0) return;
    kill((pid_t)p->pid, SIGKILL);
    proc_wait(p, 5000, NULL);
}
#endif
