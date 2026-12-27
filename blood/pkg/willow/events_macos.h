// UNTESTED on a Mac. What link.c takes from Linux and macOS lacks: eventfd and ppoll.
//
// To test it there, from blood/: `blood test pkg/willow` with and without Homebrew's curl, then one
// Willow dictation. The tests about cancel, wake and timeouts use this file. An app that is signed
// with the hardened runtime also needs the entitlement
// com.apple.security.cs.disable-library-validation, or macOS refuses Homebrew's library.
#include <fcntl.h>
#include <limits.h>

// Apple's libcurl is built without WebSocket support (8.7.1, USE_WEBSOCKETS unset in the
// config_mac/curl_config.h that Apple publishes), so Willow needs Homebrew's. With Apple's, everything
// but the WebSocket works.
static const char *const LIBCURL[] = {
    "/opt/homebrew/opt/curl/lib/libcurl.4.dylib",
    "/usr/lib/libcurl.4.dylib",
};

static const char NO_WEBSOCKET[] =
    "the libcurl of macOS cannot open a WebSocket; install Homebrew's with: brew install curl";

// A pipe: `fd` is readable from the first signal until the next clear.
struct event { int fd, write_end; };

static struct event new_event(void) {
    int ends[2];
    if (pipe(ends) < 0) return (struct event){-1, -1};
    for (int i = 0; i < 2; i++) {
        fcntl(ends[i], F_SETFD, FD_CLOEXEC);
        fcntl(ends[i], F_SETFL, O_NONBLOCK);
    }
    return (struct event){ends[0], ends[1]};
}

static void signal_event(struct event event) {
    // Fails only when the pipe is full, and then the event is already set.
    ssize_t ignored = write(event.write_end, &(char){1}, 1);
    (void)ignored;
}

static void clear_event(struct event event) {
    char signals[64];
    while (read(event.fd, signals, sizeof signals) == sizeof signals) {}
}

static void close_event(struct event event) {
    close(event.fd);
    close(event.write_end);
}

// poll() counts in milliseconds. Rounding up keeps the caller from asking again in a busy loop.
static int ppoll(struct pollfd *fds, nfds_t count, const struct timespec *timeout, const void *unused) {
    (void)unused;
    int64_t ms = (int64_t)timeout->tv_sec * 1000 + (timeout->tv_nsec + 999999) / 1000000;
    return poll(fds, count, ms > INT_MAX ? INT_MAX : (int)ms);
}
