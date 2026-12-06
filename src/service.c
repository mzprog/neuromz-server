/* service.c — the Windows service NeuroMZServer (a native service, so nothing else needs installing): installed
 * with --install-service (as administrator) to start automatically, run by
 * the service manager with --service, stopped by its stop control (the
 * same clean shutdown as Ctrl+C). On Linux the foreground mode runs under
 * systemd. Also the port file for --port 0. */
#include <stdio.h>
#include <string.h>

#include "server.h"
#include "service.h"

/* ---------------------------------------------------------- port file */

static const char *g_port_file;

static void port_writer(void *arg) {
    int i;
    (void)arg;
    for (i = 0; i < 600 && !g_srv.stop; i++) { /* the listener binds within a moment */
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

static int widen(const char *s, wchar_t *out, int n) { return MultiByteToWideChar(CP_UTF8, 0, s, -1, out, n) > 0 ? 0 : -1; }

int service_install(const char *config_path) {
    char exe[1024], cfg[1024], cmd[2400], st[CFG_PATH];
    wchar_t wcmd[2400];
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
        plat_join(cfg, sizeof cfg, st, "server.conf");
    }
    snprintf(cmd, sizeof cmd, "\"%s\" --service --config \"%s\"", exe, cfg);
    if (widen(cmd, wcmd, 2400)) return 1;
    if (!(scm = OpenSCManagerW(NULL, NULL, SC_MANAGER_CREATE_SERVICE))) {
        fprintf(stderr, "error: cannot open the service manager (run this as administrator): error %lu\n",
                (unsigned long)GetLastError());
        return 1;
    }
    svc = CreateServiceW(scm, SERVICE_NAME, L"NeuroMZ server", SERVICE_ALL_ACCESS, SERVICE_WIN32_OWN_PROCESS,
                         SERVICE_AUTO_START, SERVICE_ERROR_NORMAL, wcmd, NULL, NULL, NULL, NULL, NULL);
    if (!svc) {
        DWORD e = GetLastError();
        CloseServiceHandle(scm);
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
