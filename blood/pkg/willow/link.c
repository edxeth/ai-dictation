// The network side of lad.willow: one WebSocket per link and one HTTPS POST, over the system's
// libcurl and its TLS library.
//
// One thread drives a link. Other threads may only call lad_willow_link_wake() and
// lad_willow_link_cancel(). Every wait also watches the cancel event, so a cancel ends a blocked
// connect, send or wait at once.
//
// libcurl is loaded on first use: it brings about 20 other libraries, and most commands of the app
// need none of them.

#define _GNU_SOURCE
#include <curl/curl.h>
#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include "events_macos.h"
#else
#include <sys/eventfd.h>

// One thread signals an event, another one waits until `fd` is readable.
struct event { int fd; };

static struct event new_event(void) { return (struct event){eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)}; }

static void signal_event(struct event event) {
    // Fails only when the counter is full, and then the event is already set.
    ssize_t ignored = write(event.fd, &(uint64_t){1}, sizeof(uint64_t));
    (void)ignored;
}

static void clear_event(struct event event) {
    uint64_t count;
    ssize_t ignored = read(event.fd, &count, sizeof count);
    (void)ignored;
}

static void close_event(struct event event) { close(event.fd); }

static const char *const LIBCURL[] = {"libcurl.so.4"};
#endif

// Macros of the header that would not work on the fields of `lib`.
#undef curl_easy_setopt
#undef curl_easy_getinfo
#undef curl_multi_setopt

#define FUNCTIONS(X)                                                                               \
    X(curl_easy_init) X(curl_easy_cleanup) X(curl_easy_setopt) X(curl_easy_getinfo)                \
    X(curl_easy_perform) X(curl_easy_strerror) X(curl_multi_init) X(curl_multi_cleanup)            \
    X(curl_multi_setopt) X(curl_multi_add_handle) X(curl_multi_remove_handle)                      \
    X(curl_multi_perform) X(curl_multi_poll) X(curl_multi_info_read) X(curl_multi_strerror)        \
    X(curl_slist_append) X(curl_slist_free_all) X(curl_ws_send) X(curl_ws_recv)

#define FIELD(name) __typeof__(name) *name;
#define LOAD(name) ok = ok && (*(void **)&lib.name = dlsym(handle, #name));

static struct { FUNCTIONS(FIELD) } lib;
static bool lib_loaded;
static char lib_error[256];  // Why it is not loaded.
static pthread_once_t lib_once = PTHREAD_ONCE_INIT;

static void load_first_libcurl(void) {
    for (size_t i = 0; i < sizeof LIBCURL / sizeof *LIBCURL && !lib_loaded; i++) {
        void *handle = dlopen(LIBCURL[i], RTLD_NOW | RTLD_LOCAL);
        bool ok = handle != NULL;
        FUNCTIONS(LOAD)
        if (!ok) snprintf(lib_error, sizeof lib_error, "no usable libcurl: %s", dlerror());
        lib_loaded = ok;
    }
}

static size_t copy_message(const char *message, uint8_t *into, size_t cap) {
    size_t len = strnlen(message, cap);
    memcpy(into, message, len);
    return len;
}

static bool load_libcurl(void) {
    pthread_once(&lib_once, load_first_libcurl);
    return lib_loaded;
}

// Why no session can use libcurl; returns the length, 0 when one can. Loads it.
uint64_t lad_willow_libcurl_problem(uint8_t *into, size_t cap) {
    return load_libcurl() ? 0 : copy_message(lib_error, into, cap);
}

// Keep in step with the constants in link.blood.
enum status { DONE = 0, TIMED_OUT = 1, CANCELLED = 2, CLOSED = 3, FAILED = 4 };
enum watch { WATCH_WAKE = 1, WATCH_SOCKET = 2 };

// The kernel sends what it holds at once when a stalled network recovers, so it may hold only a
// few seconds of audio.
static const int SEND_BUFFER_BYTES = 128 * 1024;

struct link {
    CURL *easy;
    CURLM *multi;
    struct curl_slist *headers;
    curl_socket_t socket;
    struct event cancel_event;
    struct event wake_event;
    long http_status;
    int close_code;
    char message[CURL_ERROR_SIZE];
};

static int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int fail(struct link *l, CURLcode code) {
    if (l->message[0] == 0) snprintf(l->message, sizeof l->message, "%s", lib.curl_easy_strerror(code));
    return FAILED;
}

struct link *lad_willow_link_new(void) {
    struct link *l = calloc(1, sizeof *l);
    if (l == NULL) return NULL;
    l->socket = CURL_SOCKET_BAD;
    l->cancel_event = new_event();
    l->wake_event = new_event();
    if (l->cancel_event.fd < 0 || l->wake_event.fd < 0) {
        if (l->cancel_event.fd >= 0) close_event(l->cancel_event);
        if (l->wake_event.fd >= 0) close_event(l->wake_event);
        free(l);
        return NULL;
    }
    return l;
}

void lad_willow_link_wake(struct link *l) { signal_event(l->wake_event); }

void lad_willow_link_cancel(struct link *l) { signal_event(l->cancel_event); }

// Says goodbye when the connection can take it now, and drops the connection. Never blocks.
void lad_willow_link_hang_up(struct link *l) {
    if (l->socket != CURL_SOCKET_BAD) {
        size_t sent;
        const char normal_closure[2] = {0x03, (char)0xE8};  // 1000
        lib.curl_ws_send(l->easy, normal_closure, sizeof normal_closure, &sent, 0, CURLWS_CLOSE);
    }
    // A link that never connected may have no libcurl.
    if (l->multi != NULL && l->easy != NULL) lib.curl_multi_remove_handle(l->multi, l->easy);
    if (l->easy != NULL) lib.curl_easy_cleanup(l->easy);
    if (l->multi != NULL) lib.curl_multi_cleanup(l->multi);
    if (l->headers != NULL) lib.curl_slist_free_all(l->headers);
    l->easy = NULL;
    l->multi = NULL;
    l->headers = NULL;
    l->socket = CURL_SOCKET_BAD;
}

void lad_willow_link_free(struct link *l) {
    lad_willow_link_hang_up(l);
    close_event(l->cancel_event);
    close_event(l->wake_event);
    free(l);
}

// An unencrypted address is one of this machine (address.blood). The proxy of the environment, which can
// be elsewhere, would get the login in the clear.
static void keep_off_proxy(CURL *easy, const char *url, const char *tls) {
    if (strncasecmp(url, tls, strlen(tls)) != 0) lib.curl_easy_setopt(easy, CURLOPT_PROXY, "");
}

// `authorization` is a whole header line. libcurl follows no redirect here, so it goes to the host
// in `url` only.
int32_t lad_willow_link_connect(struct link *l, const char *url, const char *authorization,
                                const char *ca_file, int64_t timeout_ns) {
    int64_t deadline = now_ns() + timeout_ns;
    if (!load_libcurl()) {
        snprintf(l->message, sizeof l->message, "%s", lib_error);
        return FAILED;
    }
    l->easy = lib.curl_easy_init();
    l->multi = lib.curl_multi_init();
    l->headers = lib.curl_slist_append(NULL, authorization);
    if (l->easy == NULL || l->multi == NULL || l->headers == NULL) return fail(l, CURLE_OUT_OF_MEMORY);
    lib.curl_easy_setopt(l->easy, CURLOPT_ERRORBUFFER, l->message);
    lib.curl_easy_setopt(l->easy, CURLOPT_NOSIGNAL, 1L);
    // libcurl waits for a name lookup that got no answer, up to 10 s and more, when it is cleaned up.
    // Before 8.20 the option of the easy handle prevents it, since then that of the multi handle.
    lib.curl_easy_setopt(l->easy, CURLOPT_QUICK_EXIT, 1L);
#if LIBCURL_VERSION_NUM >= 0x081400
    lib.curl_multi_setopt(l->multi, CURLMOPT_QUICK_EXIT, 1L);
#endif
    lib.curl_easy_setopt(l->easy, CURLOPT_PROTOCOLS_STR, "ws,wss");
    lib.curl_easy_setopt(l->easy, CURLOPT_URL, url);
    keep_off_proxy(l->easy, url, "wss://");
    lib.curl_easy_setopt(l->easy, CURLOPT_HTTPHEADER, l->headers);
    lib.curl_easy_setopt(l->easy, CURLOPT_CONNECT_ONLY, 2L);  // Stop after the WebSocket upgrade.
    if (ca_file[0] != 0) lib.curl_easy_setopt(l->easy, CURLOPT_CAINFO, ca_file);
    lib.curl_multi_add_handle(l->multi, l->easy);

    for (int running = 1;;) {
        CURLMcode code = lib.curl_multi_perform(l->multi, &running);
        if (code != CURLM_OK) {
            snprintf(l->message, sizeof l->message, "%s", lib.curl_multi_strerror(code));
            return FAILED;
        }
        if (running == 0) break;
        int64_t left_ms = (deadline - now_ns()) / 1000000;
        if (left_ms <= 0) return TIMED_OUT;
        struct curl_waitfd cancel = {.fd = l->cancel_event.fd, .events = CURL_WAIT_POLLIN};
        lib.curl_multi_poll(l->multi, &cancel, 1, left_ms > 60000 ? 60000 : (int)left_ms, NULL);
        if (cancel.revents != 0) return CANCELLED;
    }
    int queued;
    CURLMsg *done = lib.curl_multi_info_read(l->multi, &queued);
    CURLcode result = done == NULL ? CURLE_FAILED_INIT : done->data.result;
    lib.curl_easy_getinfo(l->easy, CURLINFO_RESPONSE_CODE, &l->http_status);
#ifdef __APPLE__
    if (result == CURLE_UNSUPPORTED_PROTOCOL)
        snprintf(l->message, sizeof l->message, "%s", NO_WEBSOCKET);
#endif
    if (result != CURLE_OK) return fail(l, result);
    lib.curl_easy_getinfo(l->easy, CURLINFO_ACTIVESOCKET, &l->socket);
    setsockopt(l->socket, SOL_SOCKET, SO_SNDBUF, &SEND_BUFFER_BYTES, sizeof SEND_BUFFER_BYTES);
    return DONE;
}

// Waits for `events` on the socket or, with WATCH_WAKE, for a wake, which it consumes.
static int wait_until(struct link *l, short events, int watch_wake, int64_t deadline) {
    for (;;) {
        int64_t left = deadline - now_ns();
        if (left < 0) left = 0;
        struct timespec timeout = {.tv_sec = left / 1000000000, .tv_nsec = left % 1000000000};
        struct pollfd fds[3] = {
            {.fd = l->cancel_event.fd, .events = POLLIN},
            {.fd = watch_wake ? l->wake_event.fd : -1, .events = POLLIN},
            {.fd = events != 0 ? l->socket : -1, .events = events},
        };
        int ready = ppoll(fds, 3, &timeout, NULL);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0) {
            snprintf(l->message, sizeof l->message, "poll: %s", strerror(errno));
            return FAILED;
        }
        if (fds[0].revents != 0) return CANCELLED;
        if (ready == 0) return TIMED_OUT;
        if (fds[1].revents != 0) clear_event(l->wake_event);
        return DONE;
    }
}

// DONE when a watched event came, TIMED_OUT when none did. With no `watch` it is a pause that only
// a cancel ends early.
int32_t lad_willow_link_wait(struct link *l, uint32_t watch, int64_t timeout_ns) {
    return wait_until(l, watch & WATCH_SOCKET ? POLLIN : 0, watch & WATCH_WAKE, now_ns() + timeout_ns);
}

// Sends one binary message, waiting at most `timeout_ns` for the connection to take it.
int32_t lad_willow_link_send(struct link *l, const uint8_t *data, size_t len, int64_t timeout_ns) {
    int64_t deadline = now_ns() + timeout_ns;
    l->message[0] = 0;
    while (len > 0) {
        size_t sent = 0;
        CURLcode code = lib.curl_ws_send(l->easy, data, len, &sent, 0, CURLWS_BINARY);
        data += sent;
        len -= sent;
        if (code == CURLE_OK) continue;
        if (code != CURLE_AGAIN) return fail(l, code);
        int status = wait_until(l, POLLOUT, 0, deadline);
        if (status != DONE) return status;
    }
    return DONE;
}

// Reads the next piece of a message without waiting: TIMED_OUT when there is none. `last` tells
// whether the piece ends its message, `text` whether the message is a text message.
int32_t lad_willow_link_receive(struct link *l, uint8_t *into, size_t cap, uint64_t *len,
                                uint32_t *last, uint32_t *text) {
    const struct curl_ws_frame *frame = NULL;
    size_t got = 0;
    l->message[0] = 0;
    CURLcode code = lib.curl_ws_recv(l->easy, into, cap, &got, &frame);
    if (code == CURLE_AGAIN) return TIMED_OUT;
    if (code != CURLE_OK) return fail(l, code);
    *len = got;
    if (frame->flags & CURLWS_CLOSE) {
        // A close frame has at most 125 bytes and arrives whole.
        l->close_code = got >= 2 ? into[0] << 8 | into[1] : 1005;  // 1005: no code was sent.
        snprintf(l->message, sizeof l->message, "%.*s", got > 2 ? (int)got - 2 : 0, (char *)into + 2);
        return CLOSED;
    }
    // libcurl answers a ping itself and still reports it.
    if (frame->flags & (CURLWS_PING | CURLWS_PONG)) *len = 0;
    *last = frame->bytesleft == 0 && !(frame->flags & (CURLWS_CONT | CURLWS_PING | CURLWS_PONG));
    *text = (frame->flags & CURLWS_TEXT) != 0;
    return DONE;
}

int32_t lad_willow_link_http_status(const struct link *l) { return (int32_t)l->http_status; }

int32_t lad_willow_link_close_code(const struct link *l) { return l->close_code; }

// The last failure or close reason; returns its length.
uint64_t lad_willow_link_message(const struct link *l, uint8_t *into, size_t cap) {
    return copy_message(l->message, into, cap);
}

struct sink {
    uint8_t *into;
    size_t cap;
    size_t len;
};

static size_t collect(char *data, size_t size, size_t count, void *user) {
    struct sink *s = user;
    size_t len = size * count;
    if (len > s->cap - s->len) return CURL_WRITEFUNC_ERROR;
    memcpy(s->into + s->len, data, len);
    s->len += len;
    return len;
}

// Adds "`name``value`" to `headers`. False when the line would be cut off or there is no memory.
static bool add_header(struct curl_slist **headers, const char *name, const char *value) {
    char line[512];
    int len = snprintf(line, sizeof line, "%s%s", name, value);
    if (len < 0 || (size_t)len >= sizeof line) return false;
    struct curl_slist *longer = lib.curl_slist_append(*headers, line);
    if (longer != NULL) *headers = longer;
    return longer != NULL;
}

// POSTs JSON to the sign-in service. Returns the HTTP status with the answer in `into`, or 0 with
// an error message there. A cancel does not end it: an interrupted refresh would lose the login.
int32_t lad_willow_post_json(const char *url, const char *api_key, const char *ca_file,
                             const uint8_t *body, size_t body_len, int64_t timeout_ms, uint8_t *into,
                             size_t cap, uint64_t *len) {
    char error[CURL_ERROR_SIZE] = "";
    long status = 0;
    struct sink sink = {.into = into, .cap = cap};
    if (!load_libcurl()) {
        *len = copy_message(lib_error, into, cap);
        return 0;
    }
    CURL *easy = lib.curl_easy_init();
    struct curl_slist *headers = NULL;
    bool complete = add_header(&headers, "Content-Type: application/json", "") &&
                    add_header(&headers, "apikey: ", api_key) &&
                    add_header(&headers, "Authorization: Bearer ", api_key);
    if (!complete) snprintf(error, sizeof error, "the API key is too long for a header line, or memory ran out");
    CURLcode code = CURLE_OUT_OF_MEMORY;
    if (easy != NULL && complete) {
        lib.curl_easy_setopt(easy, CURLOPT_ERRORBUFFER, error);
        lib.curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
        lib.curl_easy_setopt(easy, CURLOPT_QUICK_EXIT, 1L);  // As in lad_willow_link_connect.
        lib.curl_easy_setopt(easy, CURLOPT_PROTOCOLS_STR, "http,https");
        lib.curl_easy_setopt(easy, CURLOPT_URL, url);
        keep_off_proxy(easy, url, "https://");
        lib.curl_easy_setopt(easy, CURLOPT_HTTPHEADER, headers);
        lib.curl_easy_setopt(easy, CURLOPT_POSTFIELDS, body);
        lib.curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)body_len);
        lib.curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, (long)timeout_ms);
        lib.curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, collect);
        lib.curl_easy_setopt(easy, CURLOPT_WRITEDATA, &sink);
        if (ca_file[0] != 0) lib.curl_easy_setopt(easy, CURLOPT_CAINFO, ca_file);
        code = lib.curl_easy_perform(easy);
        lib.curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &status);
    }
    lib.curl_slist_free_all(headers);
    lib.curl_easy_cleanup(easy);
    if (code == CURLE_OK) {
        *len = sink.len;
        return (int32_t)status;
    }
    *len = copy_message(error[0] != 0 ? error : lib.curl_easy_strerror(code), into, cap);
    return 0;
}
