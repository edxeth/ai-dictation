// UNTESTED: written without a Mac. The two short tones of the window on macOS, with an AudioQueue
// that is created once and paused between tones. Same functions as cue_linux.c.
#include <AudioToolbox/AudioToolbox.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define RATE 48000
#define SAMPLES 5280 // the 100 ms pulse and 10 ms of silence
#define PULSE_S 0.1
#define ATTACK_S 0.006
#define FLOOR 0.0001

struct cue {
    AudioQueueRef queue;
    AudioQueueBufferRef buffer;
};

static float tone(double hertz, double peak, uint32_t at) {
    double t = (double)at / RATE;
    if (t >= PULSE_S) return 0;
    double gain = t < ATTACK_S ? FLOOR * pow(peak / FLOOR, t / ATTACK_S)
                               : peak * pow(FLOOR / peak, (t - ATTACK_S) / (PULSE_S - ATTACK_S));
    return (float)(gain * sin(2 * M_PI * hertz * t));
}

static void on_played(void *data, AudioQueueRef queue, AudioQueueBufferRef buffer) {
    (void)data, (void)buffer;
    AudioQueueStop(queue, false);
}

void lad_gui_cue_close(uint64_t cue) {
    struct cue *c = (struct cue *)(uintptr_t)cue;
    if (!c) return;
    AudioQueueDispose(c->queue, true);
    free(c);
}

uint64_t lad_gui_cue_open(void) {
    AudioStreamBasicDescription format = {
        .mSampleRate = RATE,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
        .mBytesPerPacket = sizeof(float),
        .mFramesPerPacket = 1,
        .mBytesPerFrame = sizeof(float),
        .mChannelsPerFrame = 1,
        .mBitsPerChannel = 32,
    };
    struct cue *c = calloc(1, sizeof *c);
    if (AudioQueueNewOutput(&format, on_played, c, NULL, NULL, 0, &c->queue) != noErr) {
        free(c);
        return 0;
    }
    if (AudioQueueAllocateBuffer(c->queue, SAMPLES * sizeof(float), &c->buffer) != noErr) {
        lad_gui_cue_close((uintptr_t)c);
        return 0;
    }
    return (uintptr_t)c;
}

void lad_gui_cue_play(uint64_t cue, double hertz, double peak) {
    struct cue *c = (struct cue *)(uintptr_t)cue;
    if (!c) return;
    AudioQueueStop(c->queue, true);
    float *samples = c->buffer->mAudioData;
    for (uint32_t i = 0; i < SAMPLES; i++) samples[i] = tone(hertz, peak, i);
    c->buffer->mAudioDataByteSize = SAMPLES * sizeof(float);
    AudioQueueEnqueueBuffer(c->queue, c->buffer, 0, NULL);
    AudioQueueStart(c->queue, NULL);
}

void lad_gui_cue_tone(double hertz, double peak, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = tone(hertz, peak, (uint32_t)i);
}
