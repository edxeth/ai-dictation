// UNTESTED on a Mac. The functions of libcurl that link.c calls, forwarded to a library that is
// opened on first use.
//
// Apple's libcurl is built without WebSocket support (8.7.1, USE_WEBSOCKETS unset in the
// config_mac/curl_config.h that Apple publishes), so Willow needs Homebrew's. Linking that one would keep the whole app from starting where it is missing, and Blood
// allows no link path to it. With Apple's, everything but the WebSocket works, and link.c tells what
// to install.
//
// To test it on a Mac: `blood test pkg/willow` with and without Homebrew's curl, then one Willow
// dictation. An app that is signed with the hardened runtime also needs the entitlement
// com.apple.security.cs.disable-library-validation, or macOS refuses Homebrew's library.
#include <curl/curl.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#undef curl_easy_setopt
#undef curl_easy_getinfo

static const char *const LIBRARIES[] = {
    "/opt/homebrew/opt/curl/lib/libcurl.4.dylib",
    "/usr/lib/libcurl.4.dylib",
};

#define FUNCTIONS(X)                                                                               \
    X(curl_easy_init) X(curl_easy_cleanup) X(curl_easy_setopt) X(curl_easy_getinfo)                \
    X(curl_easy_perform) X(curl_easy_strerror) X(curl_multi_init) X(curl_multi_cleanup)            \
    X(curl_multi_add_handle) X(curl_multi_remove_handle) X(curl_multi_perform) X(curl_multi_poll)  \
    X(curl_multi_info_read) X(curl_multi_strerror) X(curl_slist_append) X(curl_slist_free_all)     \
    X(curl_ws_send) X(curl_ws_recv)

#define FIELD(name) __typeof__(name) *name;
#define LOAD(name) ok = ok && (*(void **)&library.name = dlsym(handle, #name));

static struct { FUNCTIONS(FIELD) } library;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void open_library(void) {
    for (size_t i = 0; i < sizeof LIBRARIES / sizeof *LIBRARIES; i++) {
        void *handle = dlopen(LIBRARIES[i], RTLD_NOW | RTLD_LOCAL);
        bool ok = handle != NULL;
        FUNCTIONS(LOAD)
        if (ok) return;
    }
    // The second one is part of macOS.
    fprintf(stderr, "no usable libcurl: %s\n", dlerror());
    abort();
}

#define CALL(name) (pthread_once(&once, open_library), library.name)

CURL *curl_easy_init(void) { return CALL(curl_easy_init)(); }
void curl_easy_cleanup(CURL *easy) { CALL(curl_easy_cleanup)(easy); }
CURLcode curl_easy_perform(CURL *easy) { return CALL(curl_easy_perform)(easy); }
const char *curl_easy_strerror(CURLcode code) { return CALL(curl_easy_strerror)(code); }

// Every option that link.c sets is a long, a curl_off_t or a pointer: 64 bits, passed in the same way.
CURLcode curl_easy_setopt(CURL *easy, CURLoption option, ...) {
    va_list arguments;
    va_start(arguments, option);
    void *value = va_arg(arguments, void *);
    va_end(arguments);
    return CALL(curl_easy_setopt)(easy, option, value);
}

CURLcode curl_easy_getinfo(CURL *easy, CURLINFO info, ...) {
    va_list arguments;
    va_start(arguments, info);
    void *value = va_arg(arguments, void *);
    va_end(arguments);
    return CALL(curl_easy_getinfo)(easy, info, value);
}

CURLM *curl_multi_init(void) { return CALL(curl_multi_init)(); }
CURLMcode curl_multi_cleanup(CURLM *multi) { return CALL(curl_multi_cleanup)(multi); }
CURLMcode curl_multi_add_handle(CURLM *multi, CURL *easy) {
    return CALL(curl_multi_add_handle)(multi, easy);
}
CURLMcode curl_multi_remove_handle(CURLM *multi, CURL *easy) {
    return CALL(curl_multi_remove_handle)(multi, easy);
}
CURLMcode curl_multi_perform(CURLM *multi, int *running) {
    return CALL(curl_multi_perform)(multi, running);
}
CURLMcode curl_multi_poll(CURLM *multi, struct curl_waitfd *fds, unsigned int count, int timeout_ms,
                          int *ready) {
    return CALL(curl_multi_poll)(multi, fds, count, timeout_ms, ready);
}
CURLMsg *curl_multi_info_read(CURLM *multi, int *queued) {
    return CALL(curl_multi_info_read)(multi, queued);
}
const char *curl_multi_strerror(CURLMcode code) { return CALL(curl_multi_strerror)(code); }

struct curl_slist *curl_slist_append(struct curl_slist *list, const char *text) {
    return CALL(curl_slist_append)(list, text);
}
void curl_slist_free_all(struct curl_slist *list) { CALL(curl_slist_free_all)(list); }

CURLcode curl_ws_send(CURL *easy, const void *data, size_t len, size_t *sent, curl_off_t fragment,
                      unsigned int flags) {
    return CALL(curl_ws_send)(easy, data, len, sent, fragment, flags);
}
CURLcode curl_ws_recv(CURL *easy, void *into, size_t cap, size_t *got,
                      const struct curl_ws_frame **frame) {
    return CALL(curl_ws_recv)(easy, into, cap, got, frame);
}
