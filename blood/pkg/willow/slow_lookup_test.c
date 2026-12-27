// Prints how long a cancelled connect with its hang-up, and a POST with a limit of 200 ms, take while
// the name lookup hangs. A test in stream_tests.blood builds and runs it: with -rdynamic, libcurl uses
// the getaddrinfo of this program.
#include "link.c"

#include <netdb.h>

int getaddrinfo(const char *restrict name, const char *restrict service,
                const struct addrinfo *restrict hints, struct addrinfo **restrict result) {
    (void)name, (void)service, (void)hints, (void)result;
    sleep(3);
    return EAI_AGAIN;
}

static void *cancel_soon(void *link) {
    usleep(200 * 1000);
    lad_willow_link_cancel(link);
    return NULL;
}

int main(void) {
    struct link *l = lad_willow_link_new();
    pthread_t canceller;
    pthread_create(&canceller, NULL, cancel_soon, l);
    int64_t start = now_ns();
    int connected = lad_willow_link_connect(l, "ws://willow.invalid/", "A: b", "", 10000000000);
    lad_willow_link_free(l);
    printf("connect %d %s\n", connected, now_ns() - start < 1500000000 ? "in time" : "late");
    pthread_join(canceller, NULL);

    uint8_t answer[256];
    uint64_t len;
    start = now_ns();
    int status = lad_willow_post_json("http://willow.invalid/", "key", "", answer, 0, 200, answer,
                                      sizeof answer, &len);
    printf("post %d %s\n", status, now_ns() - start < 1500000000 ? "in time" : "late");
}
