/* build.c — the server's build id (S47): nmzs_build_id.h is written at every
 * build by cmake/build_id.cmake (the git short SHA of the source, "-dirty"
 * for a modified tree, and the build date). Kept to this one file, so a new
 * id recompiles nothing else. */
#include "nmzs_build_id.h"
#include "server.h"

const char *server_build_id(void) { return SERVER_BUILD_ID; }
