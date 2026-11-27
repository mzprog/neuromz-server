/* service.h — running as a system service: the Windows service (install,
 * uninstall, the service manager's entry point); on Linux systemd runs the
 * foreground mode (dist/neuromz-server.service). */
#ifndef NMZS_SERVICE_H
#define NMZS_SERVICE_H

int server_run(int service_mode); /* main.c */
int service_install(const char *config_path);
int service_uninstall(void);
int service_dispatch(void);
/* write the bound port to path once the listener is up (tests, --port 0) */
void service_write_port_later(const char *path);

#endif
