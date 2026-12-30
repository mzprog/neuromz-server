/* service.c — the Windows service NeuroMZServer (a native service, so nothing else needs installing): installed
 * with --install-service (as administrator) to start automatically, run by
 * the service manager with --service, stopped by its stop control (the
 * same clean shutdown as Ctrl+C). On Linux the foreground mode runs under
 * systemd. Also the port file for --port 0. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "server.h"
#include "service.h"

/* ---------------------------------------------------------- port file */

static const char *g_port_file;

static void port_writer(void *arg) {
    (void)arg;
    while (!g_srv.stop) { /* the listener binds within a moment (2.3.0: however long the start takes; it was 30 s) */
        int port = conn_port();
        if (port > 0) {
            char text[16];
            snprintf(text, sizeof text, "%d\n", port);
            if (plat_write_file(g_port_file, text, strlen(text)))
                log_line(LOG_ERROR, "start", "message=%s", log_quote("cannot write the port file"));
            return;
        }
        nmzp_sleep_ms(50);
    }
}

void service_write_port_later(const char *path) {
    g_port_file = path;
    plat_thread_detached(port_writer, NULL);
}

#if defined(_WIN32)

#define SERVICE_NAME L"NeuroMZServer"

static SERVICE_STATUS_HANDLE g_status;
static SERVICE_STATUS g_ss;

static void report(DWORD state, DWORD exit_code) {
    g_ss.dwServiceType = SERVICE_WIN32_OWN_PROCESS;
    g_ss.dwCurrentState = state;
    g_ss.dwControlsAccepted = state == SERVICE_RUNNING ? SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN : 0;
    g_ss.dwWin32ExitCode = exit_code ? ERROR_SERVICE_SPECIFIC_ERROR : NO_ERROR;
    g_ss.dwServiceSpecificExitCode = exit_code;
    g_ss.dwWaitHint = state == SERVICE_STOP_PENDING ? 30000 : 0;
    if (g_status) SetServiceStatus(g_status, &g_ss);
}

static DWORD WINAPI control(DWORD code, DWORD type, LPVOID data, LPVOID ctx) {
    (void)type;
    (void)data;
    (void)ctx;
    if (code == SERVICE_CONTROL_STOP || code == SERVICE_CONTROL_SHUTDOWN) {
        report(SERVICE_STOP_PENDING, 0);
        g_srv.stop = 1;
    }
    return NO_ERROR;
}

static void WINAPI service_main(DWORD argc, LPWSTR *argv) {
    int rc;
    (void)argc;
    (void)argv;
    g_status = RegisterServiceCtrlHandlerExW(SERVICE_NAME, control, NULL);
    if (!g_status) return;
    report(SERVICE_RUNNING, 0);
    rc = server_run(1);
    report(SERVICE_STOPPED, (DWORD)rc);
}

int service_dispatch(void) {
    SERVICE_TABLE_ENTRYW table[2];
    table[0].lpServiceName = (LPWSTR)SERVICE_NAME;
    table[0].lpServiceProc = service_main;
    table[1].lpServiceName = NULL;
    table[1].lpServiceProc = NULL;
    if (!StartServiceCtrlDispatcherW(table)) {
        fprintf(stderr, "error: --service is for the Windows service manager (install with --install-service)\n");
        return 1;
    }
    return 0;
}

/* s as UTF-16 in memory of its own (NULL: not UTF-8, or out of memory) */
static wchar_t *widen_new(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    wchar_t *w;
    if (n <= 0 || !(w = malloc((size_t)n * sizeof *w))) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n) <= 0) {
        free(w);
        return NULL;
    }
    return w;
}

int service_install(const char *config_path) {
    /* (2.3.0) paths of the system's length and a command of any length: the command was cut at 2399 bytes, and the
     * service then started something else */
    char exe[CFG_PATH], cfg[CFG_PATH], st[CFG_PATH], *cmd;
    wchar_t *wcmd;
    SC_HANDLE scm, svc;
    SERVICE_DESCRIPTIONW desc;
    if (plat_exe_path(exe, sizeof exe)) {
        fprintf(stderr, "error: cannot find this program's path\n");
        return 1;
    }
    if (config_path) {
        if (plat_realpath(config_path, cfg, sizeof cfg)) {
            fprintf(stderr, "error: the configuration file %s does not exist\n", config_path);
            return 1;
        }
    } else {
        config_state_dir(st, sizeof st);
        if (plat_join(cfg, sizeof cfg, st, "server.conf")) {
            fprintf(stderr, "error: the state directory's path is too long\n");
            return 1;
        }
    }
    if (!(cmd = str_printf("\"%s\" --service --config \"%s\"", exe, cfg))) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }
    if (!(wcmd = widen_new(cmd))) {
        free(cmd);
        return 1;
    }
    if (!(scm = OpenSCManagerW(NULL, NULL, SC_MANAGER_CREATE_SERVICE))) {
        fprintf(stderr, "error: cannot open the service manager (run this as administrator): error %lu\n",
                (unsigned long)GetLastError());
        free(cmd);
        free(wcmd);
        return 1;
    }
    svc = CreateServiceW(scm, SERVICE_NAME, L"NeuroMZ server", SERVICE_ALL_ACCESS, SERVICE_WIN32_OWN_PROCESS,
                         SERVICE_AUTO_START, SERVICE_ERROR_NORMAL, wcmd, NULL, NULL, NULL, NULL, NULL);
    free(wcmd);
    if (!svc) {
        DWORD e = GetLastError();
        CloseServiceHandle(scm);
        free(cmd);
        fprintf(stderr, "error: cannot create the service NeuroMZServer: %s (error %lu)\n",
                e == ERROR_SERVICE_EXISTS ? "it exists already (--uninstall-service first)" : "", (unsigned long)e);
        return 1;
    }
    desc.lpDescription = (LPWSTR)L"Hosts NeuroMZ models and runs training and inference jobs (NeuroMZ protocol).";
    ChangeServiceConfig2W(svc, SERVICE_CONFIG_DESCRIPTION, &desc);
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    printf("installed the service NeuroMZServer (starts with Windows; account LocalSystem)\n"
           "  command: %s\n  start it now: sc.exe start NeuroMZServer   (or: net start NeuroMZServer)\n"
           "  the log: [logging] file, else %%ProgramData%%\\NeuroMZ\\server.log\n",
           cmd);
    free(cmd);
    if (!plat_exists(cfg)) printf("  note: %s does not exist yet: the defaults apply (--example-config shows them)\n", cfg);
    return 0;
}

int service_uninstall(void) {
    SC_HANDLE scm, svc;
    SERVICE_STATUS ss;
    if (!(scm = OpenSCManagerW(NULL, NULL, SC_MANAGER_CONNECT))) {
        fprintf(stderr, "error: cannot open the service manager (run this as administrator)\n");
        return 1;
    }
    if (!(svc = OpenServiceW(scm, SERVICE_NAME, SERVICE_STOP | DELETE | SERVICE_QUERY_STATUS))) {
        CloseServiceHandle(scm);
        fprintf(stderr, "error: the service NeuroMZServer is not installed (or this is not an administrator)\n");
        return 1;
    }
    ControlService(svc, SERVICE_CONTROL_STOP, &ss);
    if (!DeleteService(svc)) {
        fprintf(stderr, "error: cannot delete the service: error %lu\n", (unsigned long)GetLastError());
        CloseServiceHandle(svc);
        CloseServiceHandle(scm);
        return 1;
    }
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    printf("removed the service NeuroMZServer (models, datasets and tokens stay where they are)\n");
    return 0;
}

#else

int service_dispatch(void) {
    fprintf(stderr, "error: --service is for Windows; on Linux run the foreground mode under systemd "
                    "(dist/neuromz-server.service)\n");
    return 2;
}

int service_install(const char *config_path) {
    (void)config_path;
    fprintf(stderr, "error: --install-service is for Windows; on Linux use dist/neuromz-server.service (README)\n");
    return 2;
}

int service_uninstall(void) {
    fprintf(stderr, "error: --uninstall-service is for Windows; on Linux: systemctl disable --now neuromz-server\n");
    return 2;
}

#endif
