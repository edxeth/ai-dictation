// Small POSIX helpers of lad.gui: the pipe that wakes the window, and the user's clock format.
#define _GNU_SOURCE
#include <fcntl.h>
#include <langinfo.h>
#include <locale.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

// Writes the read end and the write end. Returns 0 when the system gives no pipe.
uint32_t lad_gui_pipe(int32_t *ends, size_t n) {
    int fds[2];
    if (n < 2 || pipe(fds) < 0) return 0;
    for (int i = 0; i < 2; i++) {
        fcntl(fds[i], F_SETFD, FD_CLOEXEC);
        fcntl(fds[i], F_SETFL, O_NONBLOCK);
        ends[i] = fds[i];
    }
    return 1;
}

// A full pipe already holds a wake-up, so a refused write loses nothing.
void lad_gui_wake(int32_t fd) {
    ssize_t wrote = write(fd, "", 1);
    (void)wrote;
}

void lad_gui_drain(int32_t fd) {
    char buffer[64];
    while (read(fd, buffer, sizeof buffer) == (ssize_t)sizeof buffer) {}
}

void lad_gui_close(int32_t fd) { close(fd); }

// Whether the user's locale writes times with AM and PM.
uint32_t lad_gui_twelve_hour(void) {
    locale_t locale = newlocale(LC_TIME_MASK, "", (locale_t)0);
    if (!locale) return 0;
    const char *format = nl_langinfo_l(T_FMT, locale);
    uint32_t twelve = strstr(format, "%r") || strstr(format, "%I") || strstr(format, "%p") || strstr(format, "%l");
    freelocale(locale);
    return twelve;
}
