// Stands in for the header of the same name that libdbus installs in a folder that differs per
// distribution, so the build needs only /usr/include/dbus-1.0.
#pragma once
#include <stdint.h>
#define DBUS_HAVE_INT64 1
typedef int64_t dbus_int64_t;
typedef uint64_t dbus_uint64_t;
typedef int32_t dbus_int32_t;
typedef uint32_t dbus_uint32_t;
typedef int16_t dbus_int16_t;
typedef uint16_t dbus_uint16_t;
