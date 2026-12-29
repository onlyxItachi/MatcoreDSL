// Same declaration bytes and layout as main.cpp, but very different destruction.
#pragma clang attribute push([[noreturn]], apply_to=function(is_member))
#include "api.h"
#pragma clang attribute pop
#include "main_body.h"
