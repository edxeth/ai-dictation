// Microphone access for lad.mic: a PipeWire connection, capture streams and PortAudio devices.
//
// Both capture paths write mono PCM16 into a pipe. The reader blocks on the pipe, and closing the
// write end after the last sample is what ends a capture, so a stop cannot drop queued audio.
//
// libpipewire and libportaudio are loaded on first use: the program also starts on a system that
// has only one of them, and pays for neither until it needs the microphone.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <pipewire/pipewire.h>
#include <portaudio.h>
#include <spa/param/audio/format-utils.h>

#define PIPE_BYTES (1 << 20) // 32 s of 16 kHz audio while the reader is busy

#define PW_FUNCTIONS(X)                                                                            \
    X(pw_init) X(pw_thread_loop_new) X(pw_thread_loop_start) X(pw_thread_loop_stop)                \
    X(pw_thread_loop_destroy) X(pw_thread_loop_lock) X(pw_thread_loop_unlock)                      \
    X(pw_thread_loop_get_loop) X(pw_context_new) X(pw_context_destroy) X(pw_context_connect)       \
    X(pw_core_disconnect) X(pw_properties_new) X(pw_properties_set) X(pw_properties_setf)          \
    X(pw_stream_new) X(pw_stream_add_listener) X(pw_stream_connect) X(pw_stream_dequeue_buffer)    \
    X(pw_stream_queue_buffer) X(pw_stream_disconnect) X(pw_stream_destroy)

#define PA_FUNCTIONS(X)                                                                            \
    X(Pa_Initialize) X(Pa_Terminate) X(Pa_GetDeviceCount) X(Pa_GetDefaultInputDevice)              \
    X(Pa_GetDeviceInfo) X(Pa_GetHostApiInfo) X(Pa_GetErrorText) X(Pa_OpenStream)                   \
    X(Pa_StartStream) X(Pa_StopStream) X(Pa_CloseStream) X(Pa_SetStreamFinishedCallback)

#define FIELD(name) __typeof__(name) *name;
#define LOAD(name) ok = ok && (*(void **)&LIB.name = dlsym(handle, #name));

static struct { PW_FUNCTIONS(FIELD) } pw;
static struct { PA_FUNCTIONS(FIELD) } pa;
static bool pw_loaded, pa_loaded;
static pthread_once_t pw_once = PTHREAD_ONCE_INIT, pa_once = PTHREAD_ONCE_INIT;
// PortAudio is not thread-safe outside its stream callbacks.
static pthread_mutex_t pa_lock = PTHREAD_MUTEX_INITIALIZER;

static void load_pipewire(void) {
    void *handle = dlopen("libpipewire-0.3.so.0", RTLD_NOW | RTLD_LOCAL);
    bool ok = handle != NULL;
#define LIB pw
    PW_FUNCTIONS(LOAD)
#undef LIB
    if (ok) pw.pw_init(NULL, NULL);
    pw_loaded = ok;
}

static void load_portaudio(void) {
    void *handle = dlopen("libportaudio.so.2", RTLD_NOW | RTLD_LOCAL);
    bool ok = handle != NULL;
#define LIB pa
    PA_FUNCTIONS(LOAD)
#undef LIB
    pa_loaded = ok;
}

static double monotonic_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void set_text(char *out, size_t cap, const char *text) {
    if (cap) snprintf(out, cap, "%s", text);
}

// --- PipeWire connection ---------------------------------------------------------------------

struct mic {
    int refs; // the owner and each open capture; guarded by the loop lock
    struct pw_thread_loop *loop;
    struct pw_context *context;
    struct pw_core *core; // NULL while disconnected
    struct spa_hook core_hook;
    struct spa_source *lost, *retry;
    double connected_at;
    uint32_t failures;
};

// The delay grows while the connection keeps failing and starts over after a healthy run.
uint32_t lad_mic_retry_delay_s(double connected_s, uint32_t *failures) {
    static const uint32_t delays[] = {1, 2, 5, 15, 60};
    *failures = connected_s >= 30.0 ? 0 : *failures + 1;
    return delays[*failures < 4 ? *failures : 4];
}

static void schedule_retry(struct mic *m, const char *reason) {
    double connected = m->connected_at > 0 ? monotonic_s() - m->connected_at : 0;
    m->connected_at = 0;
    struct timespec delay = {.tv_sec = lad_mic_retry_delay_s(connected, &m->failures)};
    fprintf(stderr, "Microphone connection to PipeWire %s; reconnecting in %ld s\n", reason,
            (long)delay.tv_sec);
    pw_loop_update_timer(pw.pw_thread_loop_get_loop(m->loop), m->retry, &delay, NULL, false);
}

static void on_core_error(void *data, uint32_t id, int seq, int res, const char *message) {
    (void)seq, (void)message;
    struct mic *m = data;
    // The core cannot be freed inside its own event.
    if (id == PW_ID_CORE && res == -EPIPE)
        pw_loop_signal_event(pw.pw_thread_loop_get_loop(m->loop), m->lost);
}

static const struct pw_core_events core_events = {PW_VERSION_CORE_EVENTS, .error = on_core_error};

static bool connect_core(struct mic *m) {
    if (m->core) return true;
    m->core = pw.pw_context_connect(m->context, NULL, 0);
    if (!m->core) return false;
    pw_core_add_listener(m->core, &m->core_hook, &core_events, m);
    m->connected_at = monotonic_s();
    return true;
}

// Also destroys the streams of the connection, which ends their captures.
static void disconnect_core(struct mic *m) {
    if (!m->core) return;
    spa_hook_remove(&m->core_hook);
    pw.pw_core_disconnect(m->core);
    m->core = NULL;
}

static void on_lost(void *data, uint64_t count) {
    (void)count;
    struct mic *m = data;
    if (!m->core) return;
    disconnect_core(m);
    schedule_retry(m, "was lost");
}

static void on_retry(void *data, uint64_t expirations) {
    (void)expirations;
    if (!connect_core(data)) schedule_retry(data, "failed");
}

static void mic_unref(struct mic *m) {
    pw.pw_thread_loop_lock(m->loop);
    bool last = --m->refs == 0;
    pw.pw_thread_loop_unlock(m->loop);
    if (!last) return;
    pw.pw_thread_loop_stop(m->loop);
    disconnect_core(m);
    pw.pw_context_destroy(m->context);
    pw.pw_thread_loop_destroy(m->loop);
    free(m);
}

// Returns 0 when this system has no usable PipeWire library. A PipeWire that is not running is
// retried in the background. An empty remote is the user's PipeWire.
uint64_t lad_mic_open(const char *remote) {
    pthread_once(&pw_once, load_pipewire);
    if (!pw_loaded) return 0;
    struct mic *m = calloc(1, sizeof *m);
    m->refs = 1;
    m->loop = pw.pw_thread_loop_new("lad-mic", NULL);
    struct pw_loop *loop = pw.pw_thread_loop_get_loop(m->loop);
    // WirePlumber 0.5.19 and later keeps a node.slow-resume source idle instead of suspended while
    // a client with session.fast-capture-start is connected (see integrations/wireplumber).
    struct pw_properties *props = pw.pw_properties_new(
        PW_KEY_APP_NAME, "AI Dictation", "session.fast-capture-start", "true", NULL);
    if (remote[0]) pw.pw_properties_set(props, PW_KEY_REMOTE_NAME, remote);
    m->context = pw.pw_context_new(loop, props, 0);
    if (!m->context) {
        pw.pw_thread_loop_destroy(m->loop);
        free(m);
        return 0;
    }
    m->lost = pw_loop_add_event(loop, on_lost, m);
    m->retry = pw_loop_add_timer(loop, on_retry, m);
    if (!connect_core(m)) schedule_retry(m, "failed");
    pw.pw_thread_loop_start(m->loop);
    return (uintptr_t)m;
}

void lad_mic_close(uint64_t mic) {
    if (mic) mic_unref((struct mic *)(uintptr_t)mic);
}

// --- Capture ---------------------------------------------------------------------------------

struct resampler {
    int64_t in, out; // rates divided by their greatest common divisor
    int64_t phase;
    int32_t prev, cur;
};

struct capture {
    uint64_t id; // never reused, so a stop that arrives after the close finds nothing
    struct capture *next;
    int read_fd;
    pthread_mutex_t lock; // the audio thread writes while another thread can end the capture
    int write_fd;         // guarded by lock; -1 once the capture has ended
    atomic_int failed;   // the device or PipeWire ended the capture; set after reason
    char reason[128];
    atomic_ullong dropped;
    atomic_int heard; // the reader got at least one sample
    struct mic *mic; // PipeWire path
    struct pw_stream *stream;
    struct spa_hook stream_hook;
    PaStream *pa_stream; // PortAudio path
    atomic_int stopping; // Pa_StopStream also runs the finished callback
    bool resample;
    struct resampler resampler;
};

static struct resampler make_resampler(uint32_t in, uint32_t out) {
    uint32_t a = in, b = out;
    while (b) {
        uint32_t rest = a % b;
        a = b;
        b = rest;
    }
    return (struct resampler){.in = in / a, .out = out / a, .phase = -(int64_t)(out / a)};
}

// Linear interpolation with the same results as audioop.ratecv, which the Python app uses. Stops
// when out is full or the input is used up, and continues from there on the next call.
static size_t resample(struct resampler *r, const int16_t *in, size_t n, size_t *used,
                       int16_t *out, size_t cap) {
    size_t made = 0;
    while (made < cap) {
        if (r->phase < 0) {
            if (*used == n) break;
            r->prev = r->cur;
            r->cur = (int32_t)in[(*used)++] * 65536;
            r->phase += r->out;
        } else {
            int64_t mixed = (r->prev * r->phase + r->cur * (r->out - r->phase)) / r->out;
            out[made++] = (int16_t)(mixed >> 16);
            r->phase -= r->in;
        }
    }
    return made;
}

// Converts in blocks of block input samples. Returns the number of samples written to out.
uint64_t lad_mic_resample(uint32_t in_rate, uint32_t out_rate, uint64_t block, const int16_t *in,
                          size_t n, int16_t *out, size_t cap) {
    struct resampler r = make_resampler(in_rate, out_rate);
    size_t made = 0;
    for (size_t at = 0; at < n; at += block) {
        size_t used = 0, len = n - at < block ? n - at : block;
        made += resample(&r, in + at, len, &used, out + made, cap - made);
    }
    return made;
}

// Runs on the audio thread. The lock is contended only while the capture ends.
static void put(struct capture *c, const int16_t *samples, size_t n) {
    const char *at = (const char *)samples;
    size_t left = n * 2;
    pthread_mutex_lock(&c->lock);
    while (left && c->write_fd >= 0) {
        ssize_t wrote = write(c->write_fd, at, left);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote < 0) { // the reader is PIPE_BYTES behind
            atomic_fetch_add(&c->dropped, left / 2);
            break;
        }
        at += wrote;
        left -= (size_t)wrote;
    }
    pthread_mutex_unlock(&c->lock);
}

// A reason means that the device or PipeWire ended the capture.
static void end_capture(struct capture *c, const char *reason) {
    pthread_mutex_lock(&c->lock);
    if (c->write_fd >= 0) {
        if (reason) {
            set_text(c->reason, sizeof c->reason, reason);
            atomic_store(&c->failed, 1);
        }
        close(c->write_fd);
        c->write_fd = -1;
    }
    pthread_mutex_unlock(&c->lock);
}

static pthread_mutex_t live_lock = PTHREAD_MUTEX_INITIALIZER;
static struct capture *live; // captures that can be stopped by id; guarded by live_lock

static uint64_t add_live(struct capture *c) {
    static uint64_t last_id;
    pthread_mutex_lock(&live_lock);
    c->id = ++last_id;
    c->next = live;
    live = c;
    pthread_mutex_unlock(&live_lock);
    return (uintptr_t)c;
}

static struct capture *new_capture(void) {
    int fds[2];
    if (pipe2(fds, O_CLOEXEC) < 0) return NULL;
    fcntl(fds[1], F_SETFL, O_NONBLOCK);
    fcntl(fds[1], F_SETPIPE_SZ, PIPE_BYTES); // keeps the default size when refused
    struct capture *c = calloc(1, sizeof *c);
    c->read_fd = fds[0];
    c->write_fd = fds[1];
    pthread_mutex_init(&c->lock, NULL);
    return c;
}

static void free_capture(struct capture *c) {
    end_capture(c, NULL);
    close(c->read_fd);
    free(c);
}

static void on_process(void *data) {
    struct capture *c = data;
    struct pw_buffer *b;
    while ((b = pw.pw_stream_dequeue_buffer(c->stream))) {
        struct spa_data *d = &b->buffer->datas[0];
        if (d->data) {
            uint32_t offset = SPA_MIN(d->chunk->offset, d->maxsize);
            uint32_t size = SPA_MIN(d->chunk->size, d->maxsize - offset);
            put(c, SPA_PTROFF(d->data, offset, const int16_t), size / 2);
        }
        pw.pw_stream_queue_buffer(c->stream, b);
    }
}

static void on_state(void *data, enum pw_stream_state old, enum pw_stream_state state,
                     const char *error) {
    (void)old;
    if (state == PW_STREAM_STATE_ERROR) end_capture(data, error ? error : "PipeWire stream error");
}

static void on_destroy(void *data) {
    struct capture *c = data;
    spa_hook_remove(&c->stream_hook);
    c->stream = NULL;
    end_capture(c, "PipeWire connection lost");
}

static const struct pw_stream_events stream_events = {
    PW_VERSION_STREAM_EVENTS,
    .destroy = on_destroy,
    .state_changed = on_state,
    .process = on_process,
};

static bool connect_stream(struct capture *c, uint32_t rate) {
    struct pw_properties *props = pw.pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Capture", PW_KEY_MEDIA_ROLE,
        "Communication", NULL);
    pw.pw_properties_setf(props, PW_KEY_NODE_LATENCY, "%u/%u", rate / 100, rate);
    c->stream = pw.pw_stream_new(c->mic->core, "AI Dictation", props);
    if (!c->stream) return false;
    pw.pw_stream_add_listener(c->stream, &c->stream_hook, &stream_events, c);
    uint8_t buffer[1024];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buffer, sizeof buffer);
    const struct spa_pod *format = spa_format_audio_raw_build(
        &b, SPA_PARAM_EnumFormat,
        &SPA_AUDIO_INFO_RAW_INIT(.format = SPA_AUDIO_FORMAT_S16, .rate = rate, .channels = 1,
                                 .position = {SPA_AUDIO_CHANNEL_MONO}));
    if (pw.pw_stream_connect(c->stream, PW_DIRECTION_INPUT, PW_ID_ANY,
                             PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS |
                                 PW_STREAM_FLAG_RT_PROCESS,
                             &format, 1) >= 0)
        return true;
    pw.pw_stream_destroy(c->stream);
    return false;
}

// Records the default source. Returns 0 when PipeWire is not available.
uint64_t lad_mic_start_default(uint64_t mic, uint32_t rate) {
    struct mic *m = (struct mic *)(uintptr_t)mic;
    if (!m) return 0;
    struct capture *c = new_capture();
    if (!c) return 0;
    c->mic = m;
    pw.pw_thread_loop_lock(m->loop);
    bool ok = connect_core(m) && connect_stream(c, rate);
    if (ok) m->refs++;
    pw.pw_thread_loop_unlock(m->loop);
    if (ok) return add_live(c);
    free_capture(c);
    return 0;
}

static int on_pa_audio(const void *input, void *output, unsigned long frames,
                       const PaStreamCallbackTimeInfo *time, PaStreamCallbackFlags flags,
                       void *data) {
    (void)output, (void)time, (void)flags;
    struct capture *c = data;
    if (!input) return paContinue;
    if (!c->resample) {
        put(c, input, frames);
        return paContinue;
    }
    int16_t out[512];
    size_t used = 0, made;
    while ((made = resample(&c->resampler, input, frames, &used, out, 512))) put(c, out, made);
    return paContinue;
}

static void on_pa_finished(void *data) {
    struct capture *c = data;
    end_capture(c, atomic_load(&c->stopping) ? NULL : "the device stopped");
}

// Records one PortAudio device. Returns 0 and the reason when it cannot be opened.
uint64_t lad_mic_start_device(int32_t device, uint32_t rate, char *reason, size_t reason_cap) {
    pthread_once(&pa_once, load_portaudio);
    if (!pa_loaded) {
        set_text(reason, reason_cap, "libportaudio.so.2 is not available");
        return 0;
    }
    struct capture *c = new_capture();
    if (!c) {
        set_text(reason, reason_cap, strerror(errno));
        return 0;
    }
    pthread_mutex_lock(&pa_lock);
    PaError error = pa.Pa_Initialize();
    bool initialized = error == paNoError;
    if (initialized) {
        const PaDeviceInfo *info = pa.Pa_GetDeviceInfo(device);
        error = info ? paNoError : paInvalidDevice;
        if (info) {
            PaStreamParameters in = {.device = device, .channelCount = 1, .sampleFormat = paInt16,
                                     .suggestedLatency = info->defaultLowInputLatency};
            error = pa.Pa_OpenStream(&c->pa_stream, &in, NULL, rate, paFramesPerBufferUnspecified,
                                     paNoFlag, on_pa_audio, c);
            if (error == paInvalidSampleRate) {
                c->resample = true;
                c->resampler = make_resampler((uint32_t)info->defaultSampleRate, rate);
                error = pa.Pa_OpenStream(&c->pa_stream, &in, NULL, info->defaultSampleRate,
                                         paFramesPerBufferUnspecified, paNoFlag, on_pa_audio, c);
            }
        }
        if (error == paNoError) {
            pa.Pa_SetStreamFinishedCallback(c->pa_stream, on_pa_finished);
            error = pa.Pa_StartStream(c->pa_stream);
            if (error != paNoError) pa.Pa_CloseStream(c->pa_stream);
        }
    }
    if (error != paNoError) {
        set_text(reason, reason_cap, pa.Pa_GetErrorText(error));
        if (initialized) pa.Pa_Terminate();
    }
    pthread_mutex_unlock(&pa_lock);
    if (error == paNoError) return add_live(c);
    free_capture(c);
    return 0;
}

// Fills samples and returns their number, which is smaller only at the end of the capture.
uint64_t lad_mic_read(uint64_t capture, int16_t *samples, size_t n) {
    struct capture *c = (struct capture *)(uintptr_t)capture;
    size_t have = 0;
    while (have < n * 2) {
        ssize_t got = read(c->read_fd, (char *)samples + have, n * 2 - have);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        have += (size_t)got;
        atomic_store(&c->heard, 1);
    }
    return have / 2;
}

// Whether the device or PipeWire ended the capture, and why.
bool lad_mic_failed(uint64_t capture, char *reason, size_t reason_cap) {
    struct capture *c = (struct capture *)(uintptr_t)capture;
    if (!atomic_load(&c->failed)) return false;
    set_text(reason, reason_cap, c->reason);
    return true;
}

bool lad_mic_heard(uint64_t capture) {
    return atomic_load(&((struct capture *)(uintptr_t)capture)->heard);
}

uint64_t lad_mic_dropped(uint64_t capture) {
    return atomic_load(&((struct capture *)(uintptr_t)capture)->dropped);
}

void lad_mic_stop(uint64_t capture) {
    struct capture *c = (struct capture *)(uintptr_t)capture;
    if (c->mic) {
        pw.pw_thread_loop_lock(c->mic->loop);
        if (c->stream) {
            pw.pw_stream_disconnect(c->stream); // returns when the audio thread is done with it
            end_capture(c, NULL);
            pw.pw_stream_destroy(c->stream);
        }
        pw.pw_thread_loop_unlock(c->mic->loop);
        return;
    }
    pthread_mutex_lock(&pa_lock);
    if (c->pa_stream) {
        atomic_store(&c->stopping, 1);
        pa.Pa_StopStream(c->pa_stream);
        end_capture(c, NULL);
        pa.Pa_CloseStream(c->pa_stream);
        pa.Pa_Terminate();
        c->pa_stream = NULL;
    }
    pthread_mutex_unlock(&pa_lock);
}

uint64_t lad_mic_id(uint64_t capture) { return ((struct capture *)(uintptr_t)capture)->id; }

// Returns at once. PortAudio can be busy with a device list, so its capture only ends here, and its
// owner closes the device.
void lad_mic_stop_id(uint64_t id) {
    pthread_mutex_lock(&live_lock);
    struct capture *c = live;
    while (c && c->id != id) c = c->next;
    if (c && c->mic) lad_mic_stop((uintptr_t)c);
    if (c && !c->mic) end_capture(c, NULL);
    pthread_mutex_unlock(&live_lock);
}

void lad_mic_capture_close(uint64_t capture) {
    struct capture *c = (struct capture *)(uintptr_t)capture;
    pthread_mutex_lock(&live_lock);
    struct capture **at = &live;
    while (*at != c) at = &(*at)->next;
    *at = c->next;
    pthread_mutex_unlock(&live_lock);
    lad_mic_stop(capture);
    if (c->mic) mic_unref(c->mic);
    free_capture(c);
}

// --- Devices ---------------------------------------------------------------------------------

// Same layout as RawDevice in devices.blood.
struct device {
    uint32_t input_channels;
    uint32_t sample_rate;
    char name[256];
    char host_api[256];
};

// Fills in the PortAudio devices that fit; a device's id is its place. Returns the number of all
// devices, or -1 and the reason.
int32_t lad_mic_devices(struct device *devices, size_t cap, int32_t *default_input, char *reason,
                        size_t reason_cap) {
    pthread_once(&pa_once, load_portaudio);
    if (!pa_loaded) {
        set_text(reason, reason_cap, "libportaudio.so.2 is not available");
        return -1;
    }
    pthread_mutex_lock(&pa_lock);
    PaError result = pa.Pa_Initialize();
    bool initialized = result == paNoError;
    if (initialized) {
        result = pa.Pa_GetDeviceCount();
        *default_input = pa.Pa_GetDefaultInputDevice();
        for (int32_t i = 0; i < result && (size_t)i < cap; i++) {
            const PaDeviceInfo *d = pa.Pa_GetDeviceInfo(i);
            const PaHostApiInfo *host = pa.Pa_GetHostApiInfo(d->hostApi);
            devices[i].input_channels = (uint32_t)d->maxInputChannels;
            devices[i].sample_rate = (uint32_t)d->defaultSampleRate;
            set_text(devices[i].name, sizeof devices[i].name, d->name);
            set_text(devices[i].host_api, sizeof devices[i].host_api, host ? host->name : "unknown");
        }
    }
    if (result < 0) set_text(reason, reason_cap, pa.Pa_GetErrorText(result));
    if (initialized) pa.Pa_Terminate();
    pthread_mutex_unlock(&pa_lock);
    return result < 0 ? -1 : result;
}
