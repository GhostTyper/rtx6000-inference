#ifndef RTX_SERVER_H
#define RTX_SERVER_H

#include "engine.h"

int rtx_server_run_database(RtxEngine *engine, const char *checkpoint_ip, const char *prefix_ip, RtxError *error);

#endif
