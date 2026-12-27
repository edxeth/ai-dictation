// The network side of lad.willow: one WebSocket per link and one HTTPS POST, over the system's
// libcurl and its TLS library.
//
// One thread drives a link. Other threads may only call lad_willow_link_wake() and
// lad_willow_link_cancel(). Every wait also watches the cancel event, so a cancel ends a blocked
// connect, send or wait at once.

#define _GNU_SOURCE
#include <curl/curl.h>
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
#endif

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
    if (l->message[0] == 0) snprintf(l->message, sizeof l->message, "%s", curl_easy_strerror(code));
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
        curl_ws_send(l->easy, normal_closure, sizeof normal_closure, &sent, 0, CURLWS_CLOSE);
    }
    if (l->multi != NULL && l->easy != NULL) curl_multi_remove_handle(l->multi, l->easy);
    curl_easy_cleanup(l->easy);
    curl_multi_cleanup(l->multi);
    curl_slist_free_all(l->headers);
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

// `authorization` is a whole header line. libcurl follows no redirect here, so it goes to the host
// in `url` only.
int32_t lad_willow_link_connect(struct link *l, const char *url, const char *authorization,
                                const char *ca_file, int64_t timeout_ns) {
    int64_t deadline = now_ns() + timeout_ns;
    l->easy = curl_easy_init();
    l->multi = curl_multi_init();
    l->headers = curl_slist_append(NULL, authorization);
    if (l->easy == NULL || l->multi == NULL || l->headers == NULL) return fail(l, CURLE_OUT_OF_MEMORY);
    curl_easy_setopt(l->easy, CURLOPT_ERRORBUFFER, l->message);
    curl_easy_setopt(l->easy, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(l->easy, CURLOPT_PROTOCOLS_STR, "ws,wss");
    curl_easy_setopt(l->easy, CURLOPT_URL, url);
    curl_easy_setopt(l->easy, CURLOPT_HTTPHEADER, l->headers);
    curl_easy_setopt(l->easy, CURLOPT_CONNECT_ONLY, 2L);  // Stop after the WebSocket upgrade.
    if (ca_file[0] != 0) curl_easy_setopt(l->easy, CURLOPT_CAINFO, ca_file);
    curl_multi_add_handle(l->multi, l->easy);

    for (int running = 1;;) {
        CURLMcode code = curl_multi_perform(l->multi, &running);
        if (code != CURLM_OK) {
            snprintf(l->message, sizeof l->message, "%s", curl_multi_strerror(code));
            return FAILED;
        }
        if (running == 0) break;
        int64_t left_ms = (deadline - now_ns()) / 1000000;
        if (left_ms <= 0) return TIMED_OUT;
        struct curl_waitfd cancel = {.fd = l->cancel_event.fd, .events = CURL_WAIT_POLLIN};
        curl_multi_poll(l->multi, &cancel, 1, left_ms > 60000 ? 60000 : (int)left_ms, NULL);
        if (cancel.revents != 0) return CANCELLED;
    }
    int queued;
    CURLMsg *done = curl_multi_info_read(l->multi, &queued);
    CURLcode result = done == NULL ? CURLE_FAILED_INIT : done->data.result;
    curl_easy_getinfo(l->easy, CURLINFO_RESPONSE_CODE, &l->http_status);
#ifdef __APPLE__
    if (result == CURLE_UNSUPPORTED_PROTOCOL)
        snprintf(l->message, sizeof l->message, "%s", NO_WEBSOCKET);
#endif
    if (result != CURLE_OK) return fail(l, result);
    curl_easy_getinfo(l->easy, CURLINFO_ACTIVESOCKET, &l->socket);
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
        CURLcode code = curl_ws_send(l->easy, data, len, &sent, 0, CURLWS_BINARY);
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
    CURLcode code = curl_ws_recv(l->easy, into, cap, &got, &frame);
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

static size_t copy_message(const char *message, uint8_t *into, size_t cap) {
    size_t len = strnlen(message, cap);
    memcpy(into, message, len);
    return len;
}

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

// POSTs JSON to the sign-in service. Returns the HTTP status with the answer in `into`, or 0 with
// an error message there. A cancel does not end it: an interrupted refresh would lose the login.
int32_t lad_willow_post_json(const char *url, const char *api_key, const char *ca_file,
                             const uint8_t *body, size_t body_len, int64_t timeout_ms, uint8_t *into,
                             size_t cap, uint64_t *len) {
    char error[CURL_ERROR_SIZE] = "";
    char line[512];
    long status = 0;
    struct sink sink = {.into = into, .cap = cap};
    CURL *easy = curl_easy_init();
    struct curl_slist *headers = curl_slist_append(NULL, "Content-Type: application/json");
    snprintf(line, sizeof line, "apikey: %s", api_key);
    headers = curl_slist_append(headers, line);
    snprintf(line, sizeof line, "Authorization: Bearer %s", api_key);
    headers = curl_slist_append(headers, line);
    CURLcode code = CURLE_OUT_OF_MEMORY;
    if (easy != NULL && headers != NULL) {
        curl_easy_setopt(easy, CURLOPT_ERRORBUFFER, error);
        curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(easy, CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(easy, CURLOPT_URL, url);
        curl_easy_setopt(easy, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(easy, CURLOPT_POSTFIELDS, body);
        curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)body_len);
        curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, (long)timeout_ms);
        curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, collect);
        curl_easy_setopt(easy, CURLOPT_WRITEDATA, &sink);
        if (ca_file[0] != 0) curl_easy_setopt(easy, CURLOPT_CAINFO, ca_file);
        code = curl_easy_perform(easy);
        curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &status);
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(easy);
    if (code == CURLE_OK) {
        *len = sink.len;
        return (int32_t)status;
    }
    *len = copy_message(error[0] != 0 ? error : curl_easy_strerror(code), into, cap);
    return 0;
}
