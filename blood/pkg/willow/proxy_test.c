// Prints which connections go to the proxy of the environment. Nothing listens at their own addresses.
// A test in address_tests.blood builds and runs it.
#include "link.c"

#include <arpa/inet.h>

static int proxy;

// Whether the proxy was called since the last time.
static const char *way(void) {
    int client = accept4(proxy, NULL, NULL, SOCK_NONBLOCK);
    if (client < 0) return "direct";
    close(client);
    return "proxy";
}

static void connect_to(const char *url) {
    struct link *l = lad_willow_link_new();
    lad_willow_link_connect(l, url, "A: b", "", 200000000);
    lad_willow_link_free(l);
    printf("%s %s\n", url, way());
}

static void post_to(const char *url) {
    uint8_t answer[256];
    uint64_t len;
    lad_willow_post_json(url, "key", "", answer, 0, 200, answer, sizeof answer, &len);
    printf("%s %s\n", url, way());
}

int main(void) {
    struct sockaddr_in address = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t size = sizeof address;
    proxy = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    bind(proxy, (struct sockaddr *)&address, size);
    listen(proxy, 8);
    getsockname(proxy, (struct sockaddr *)&address, &size);
    char url[64];
    snprintf(url, sizeof url, "http://127.0.0.1:%d", ntohs(address.sin_port));
    unsetenv("no_proxy");
    unsetenv("NO_PROXY");
    setenv("http_proxy", url, 1);
    setenv("https_proxy", url, 1);
    setenv("all_proxy", url, 1);

    connect_to("ws://127.0.0.1:1/");
    connect_to("wss://127.0.0.1:1/");
    post_to("http://127.0.0.1:1/");
    post_to("https://127.0.0.1:1/");
}
