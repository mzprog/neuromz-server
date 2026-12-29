/* log.h — structured logs: one line per request and per job event, as
 * logfmt (`ts=... level=info event=request id=r12 status=200 ms=3.1`), to
 * stderr or a file. Tokens never reach the log. */
#ifndef NMZS_LOG_H
#define NMZS_LOG_H

enum { LOG_DEBUG, LOG_INFO, LOG_WARN, LOG_ERROR };

int log_open(const char *file, int level); /* file "" = stderr; 0 = ok */
void log_close(void);
int log_level_parse(const char *s);         /* -1 if unknown */
/* fields: "key=value key=value" already formatted (values with spaces are
 * quoted by log_quote) */
void log_line(int level, const char *event, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;
/* a value safe for logfmt: quoted and escaped if needed, whole (a ring of this thread's last 8, each in memory that
 * grows to fit) */
const char *log_quote(const char *s);

#endif
