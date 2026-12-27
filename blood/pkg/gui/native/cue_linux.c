// The two short tones of the window, on one PipeWire stream that stays connected but inactive.
// Starting a program such as pw-play for each tone would add its start-up time to every cue.
//
// libpipewire is loaded on first use, so the window also runs on a system without it.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>

#define RATE 48000
#define PULSE_S 0.1
#define ATTACK_S 0.006
#define FLOOR 0.0001
#define TAIL_BUFFERS 4 // silence after a tone, so that pausing does not cut its end

#define PW_FUNCTIONS(X)                                                                            \
    X(pw_init) X(pw_thread_loop_new) X(pw_thread_loop_start) X(pw_thread_loop_stop)                \
    X(pw_thread_loop_destroy) X(pw_thread_loop_lock) X(pw_thread_loop_unlock)                      \
    X(pw_thread_loop_get_loop) X(pw_properties_new) X(pw_stream_new_simple) X(pw_stream_connect)   \
    X(pw_stream_dequeue_buffer) X(pw_stream_queue_buffer) X(pw_stream_set_active)                  \
    X(pw_stream_destroy)

#define FIELD(name) __typeof__(name) *name;
#define LOAD(name) ok = ok && (*(void **)&pw.name = dlsym(handle, #name));

static struct { PW_FUNCTIONS(FIELD) } pw;

struct cue {
    struct pw_thread_loop *loop;
    struct pw_stream *stream;
    double hertz, peak;
    uint32_t at;     // samples of the tone already written
    uint32_t silent; // buffers of silence since its end
};

// The gain ramps are exponential, as in the WebAudio version of the app.
static float tone(double hertz, double peak, uint32_t at) {
    double t = (double)at / RATE;
    if (t >= PULSE_S) return 0;
    double gain = t < ATTACK_S ? FLOOR * pow(peak / FLOOR, t / ATTACK_S)
                               : peak * pow(FLOOR / peak, (t - ATTACK_S) / (PULSE_S - ATTACK_S));
    return (float)(gain * sin(2 * M_PI * hertz * t));
}

// Runs on the loop thread, which may also pause the stream.
static void on_process(void *data) {
    struct cue *c = data;
    struct pw_buffer *b = pw.pw_stream_dequeue_buffer(c->stream);
    if (!b) return;
    struct spa_data *d = &b->buffer->datas[0];
    if (d->data) {
        uint32_t n = d->maxsize / sizeof(float);
        if (b->requested && b->requested < n) n = (uint32_t)b->requested;
        bool ended = c->at >= RATE * PULSE_S;
        for (uint32_t i = 0; i < n; i++) ((float *)d->data)[i] = tone(c->hertz, c->peak, c->at++);
        d->chunk->offset = 0;
        d->chunk->stride = sizeof(float);
        d->chunk->size = n * sizeof(float);
        if (ended) c->silent++;
    }
    pw.pw_stream_queue_buffer(c->stream, b);
    if (c->silent >= TAIL_BUFFERS) pw.pw_stream_set_active(c->stream, false);
}

static const struct pw_stream_events events = {PW_VERSION_STREAM_EVENTS, .process = on_process};

void lad_gui_cue_close(uint64_t cue) {
    struct cue *c = (struct cue *)(uintptr_t)cue;
    if (!c) return;
    pw.pw_thread_loop_stop(c->loop);
    if (c->stream) pw.pw_stream_destroy(c->stream);
    pw.pw_thread_loop_destroy(c->loop);
    free(c);
}

// Returns 0 when this system has no usable PipeWire. The window then stays silent.
uint64_t lad_gui_cue_open(void) {
    void *handle = dlopen("libpipewire-0.3.so.0", RTLD_NOW | RTLD_LOCAL);
    bool ok = handle != NULL;
    PW_FUNCTIONS(LOAD)
    if (!ok) return 0;
    pw.pw_init(NULL, NULL);
    struct cue *c = calloc(1, sizeof *c);
    c->loop = pw.pw_thread_loop_new("lad-cue", NULL);
    c->stream = pw.pw_stream_new_simple(
        pw.pw_thread_loop_get_loop(c->loop), "AI Dictation cue",
        pw.pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Playback",
                             PW_KEY_MEDIA_ROLE, "Notification", PW_KEY_APP_NAME, "AI Dictation",
                             PW_KEY_NODE_LATENCY, "256/48000", NULL),
        &events, c);
    uint8_t room[1024];
    struct spa_pod_builder builder = SPA_POD_BUILDER_INIT(room, sizeof room);
    const struct spa_pod *format = spa_format_audio_raw_build(
        &builder, SPA_PARAM_EnumFormat,
        &SPA_AUDIO_INFO_RAW_INIT(.format = SPA_AUDIO_FORMAT_F32, .rate = RATE, .channels = 1));
    if (!c->stream ||
        pw.pw_stream_connect(c->stream, PW_DIRECTION_OUTPUT, PW_ID_ANY,
                             PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_INACTIVE,
                             &format, 1) < 0) {
        lad_gui_cue_close((uintptr_t)c);
        return 0;
    }
    pw.pw_thread_loop_start(c->loop);
    return (uintptr_t)c;
}

// A second cue replaces one that still sounds.
void lad_gui_cue_play(uint64_t cue, double hertz, double peak) {
    struct cue *c = (struct cue *)(uintptr_t)cue;
    if (!c) return;
    pw.pw_thread_loop_lock(c->loop);
    c->hertz = hertz;
    c->peak = peak;
    c->at = 0;
    c->silent = 0;
    pw.pw_stream_set_active(c->stream, true);
    pw.pw_thread_loop_unlock(c->loop);
}

// For the test of the tone's shape.
void lad_gui_cue_tone(double hertz, double peak, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = tone(hertz, peak, (uint32_t)i);
}
