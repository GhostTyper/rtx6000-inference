#ifndef RTX_TOOLS_H
#define RTX_TOOLS_H

#include "rtx.h"
#include "json.h"

bool rtx_tool_float(double value, char text[64], size_t *length);
bool rtx_tool_number(json_val *value, double *number, bool *integer);
/* Names are exact UTF-8 native identifiers. Dots and other non-delimiter punctuation are supported. */
bool rtx_tool_name_valid(const char *text, size_t length);
/* Gemma control markers cannot be represented inside a quoted native argument. */
bool rtx_tool_text_valid(const char *text, size_t length);

/* An exact declared name selects its parameter schema. Other valid names use the untyped decoder.
   NULL with an empty error means malformed model syntax. The caller keeps the raw text. */
json_mut_doc *rtx_tool_calls_parse(const char *text, size_t length, json_val *tools,
    char **content, size_t *content_length, RtxError *error);

#endif
