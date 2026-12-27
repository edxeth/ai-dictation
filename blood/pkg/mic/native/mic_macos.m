// UNTESTED: written on Linux from Apple's documentation, never compiled or run on a Mac.
//
// Microphone access for lad.mic on macOS: an AudioQueue behind the same C functions as mic.c.
//
// To test it on a Mac, from blood/: `blood run lad.mic.check.main` (say something; the peak level must
// not be 0), the `devices` command, a recording with a device chosen by id and by name, one during
// which that device is unplugged (it must end with "the device was disconnected"), and one after
// the microphone permission was taken away in System Settings.
//
// What the documentation does not say, so what to look at first:
// - whether a queue with 10 ms buffers delivers them one by one (this sets the latency),
// - whether AudioQueueStop(queue, true) still delivers the buffer that is being filled (if not, a
//   stop loses up to 10 ms),
// - how a device with several channels becomes mono (mixed, or its first channel),
// - whether a queue on the default device moves to the new default when the user changes it.

#import <AVFoundation/AVFoundation.h>
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    RING_SAMPLES = 1 << 19, // 32 s of 16 kHz audio while the reader is busy, as in mic.c
    BUFFERS = 8,            // of 10 ms each
};

static void set_text(char *out, size_t cap, const char *text) {
    if (cap) snprintf(out, cap, "%s", text);
}

static void set_error(char *out, size_t cap, const char *operation, OSStatus error) {
    if (cap) snprintf(out, cap, "%s: Core Audio error %d", operation, (int)error);
}

// --- Devices ---------------------------------------------------------------------------------

static OSStatus get_property(AudioObjectID object, AudioObjectPropertySelector selector,
                             AudioObjectPropertyScope scope, void *out, UInt32 size) {
    AudioObjectPropertyAddress address = {selector, scope, kAudioObjectPropertyElementMain};
    return AudioObjectGetPropertyData(object, &address, 0, NULL, &size, out);
}

// The devices of the Mac, which the caller frees, or NULL and the error.
static AudioObjectID *copy_devices(UInt32 *count, OSStatus *error) {
    AudioObjectPropertyAddress address = {kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal,
                                          kAudioObjectPropertyElementMain};
    UInt32 size = 0;
    *error = AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &address, 0, NULL, &size);
    if (*error != noErr) return NULL;
    AudioObjectID *devices = calloc(1, size + sizeof(AudioObjectID)); // never of size 0
    *error = AudioObjectGetPropertyData(kAudioObjectSystemObject, &address, 0, NULL, &size, devices);
    if (*error != noErr) {
        free(devices);
        return NULL;
    }
    *count = size / sizeof(AudioObjectID);
    return devices;
}

static AudioObjectID default_input(void) {
    AudioObjectID device = kAudioObjectUnknown;
    get_property(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultInputDevice,
                 kAudioObjectPropertyScopeGlobal, &device, sizeof device);
    return device;
}

static uint32_t input_channels(AudioObjectID device) {
    AudioObjectPropertyAddress address = {kAudioDevicePropertyStreamConfiguration,
                                          kAudioObjectPropertyScopeInput,
                                          kAudioObjectPropertyElementMain};
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(device, &address, 0, NULL, &size) != noErr) return 0;
    if (size < sizeof(AudioBufferList)) return 0;
    AudioBufferList *streams = calloc(1, size);
    uint32_t channels = 0;
    if (AudioObjectGetPropertyData(device, &address, 0, NULL, &size, streams) == noErr)
        for (UInt32 i = 0; i < streams->mNumberBuffers; i++)
            channels += streams->mBuffers[i].mNumberChannels;
    free(streams);
    return channels;
}

struct device_info {
    uint32_t input_channels;
    uint32_t sample_rate;
};

// The list between lad_mic_devices_begin and lad_mic_devices_end, which hold the lock.
static pthread_mutex_t listed_lock = PTHREAD_MUTEX_INITIALIZER;
static AudioObjectID *listed;

// Returns the number of devices, or -1 and the reason. A result of 0 or more must be followed by
// lad_mic_devices_end. A device's id is its place in Core Audio's list. PortAudio, which the Python
// app uses, seems to number them in the same way; compare both lists before relying on it.
int32_t lad_mic_devices_begin(int32_t *default_index, char *reason, size_t reason_cap) {
    pthread_mutex_lock(&listed_lock);
    UInt32 count = 0;
    OSStatus error;
    listed = copy_devices(&count, &error);
    if (!listed) {
        pthread_mutex_unlock(&listed_lock);
        set_error(reason, reason_cap, "cannot list the audio devices", error);
        return -1;
    }
    AudioObjectID chosen = default_input();
    *default_index = -1;
    for (UInt32 i = 0; i < count; i++)
        if (listed[i] == chosen) *default_index = (int32_t)i;
    return (int32_t)count;
}

void lad_mic_device(int32_t index, struct device_info *info, char *name, size_t name_cap,
                    char *host_api, size_t host_api_cap) {
    AudioObjectID device = listed[index];
    Float64 rate = 0;
    get_property(device, kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal,
                 &rate, sizeof rate);
    info->input_channels = input_channels(device);
    info->sample_rate = (uint32_t)rate;
    CFStringRef text = NULL; // the caller of this property releases it
    get_property(device, kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, &text,
                 sizeof text);
    if (!text || !CFStringGetCString(text, name, (CFIndex)name_cap, kCFStringEncodingUTF8))
        set_text(name, name_cap, "unknown");
    if (text) CFRelease(text);
    set_text(host_api, host_api_cap, "Core Audio");
}

void lad_mic_devices_end(void) {
    free(listed);
    listed = NULL;
    pthread_mutex_unlock(&listed_lock);
}

// --- Capture ---------------------------------------------------------------------------------

// Core Audio calls back on threads of its own, and the documentation does not promise that a removed
// listener is not running any more. So callbacks and callers hold an id, never a pointer.
struct capture {
    uint64_t id;
    int refs;             // guarded by live_lock
    struct capture *next; // guarded by live_lock
    AudioObjectID device;
    pthread_mutex_t lock; // guards everything below; never held during a Core Audio call
    pthread_cond_t changed;
    AudioQueueRef queue; // NULL once somebody stops the capture
    int16_t *ring;
    size_t first, held;
    bool ran, ended, failed, heard;
    char reason[128];
    uint64_t dropped;
};

static pthread_mutex_t live_lock = PTHREAD_MUTEX_INITIALIZER;
static struct capture *live;

static struct capture *new_capture(AudioObjectID device) {
    static uint64_t last_id;
    struct capture *c = calloc(1, sizeof *c);
    c->ring = calloc(RING_SAMPLES, sizeof *c->ring); // takes memory only as far as it is used
    c->device = device;
    c->refs = 1;
    pthread_mutex_init(&c->lock, NULL);
    pthread_cond_init(&c->changed, NULL);
    pthread_mutex_lock(&live_lock);
    c->id = ++last_id;
    c->next = live;
    live = c;
    pthread_mutex_unlock(&live_lock);
    return c;
}

// NULL when the capture is closed. Every other result goes back to release().
static struct capture *acquire(uint64_t id) {
    pthread_mutex_lock(&live_lock);
    struct capture *c = live;
    while (c && c->id != id) c = c->next;
    if (c) c->refs++;
    pthread_mutex_unlock(&live_lock);
    return c;
}

static void release(struct capture *c) {
    pthread_mutex_lock(&live_lock);
    bool last = --c->refs == 0;
    pthread_mutex_unlock(&live_lock);
    if (!last) return;
    pthread_cond_destroy(&c->changed);
    pthread_mutex_destroy(&c->lock);
    free(c->ring);
    free(c);
}

// A reason means that the device ended the capture, not a stop.
static void end_capture(struct capture *c, const char *reason) {
    pthread_mutex_lock(&c->lock);
    if (!c->ended && !(reason && !c->queue)) {
        c->ended = true;
        c->failed = reason != NULL;
        if (reason) set_text(c->reason, sizeof c->reason, reason);
        pthread_cond_broadcast(&c->changed);
    }
    pthread_mutex_unlock(&c->lock);
}

static void on_audio(void *user, AudioQueueRef queue, AudioQueueBufferRef buffer,
                     const AudioTimeStamp *start, UInt32 packets,
                     const AudioStreamPacketDescription *descriptions) {
    (void)start, (void)packets, (void)descriptions;
    struct capture *c = acquire((uintptr_t)user);
    if (!c) return;
    const int16_t *samples = buffer->mAudioData;
    size_t n = buffer->mAudioDataByteSize / sizeof *samples;
    pthread_mutex_lock(&c->lock);
    if (!c->ended) {
        size_t fits = n < RING_SAMPLES - c->held ? n : RING_SAMPLES - c->held;
        for (size_t i = 0; i < fits; i++)
            c->ring[(c->first + c->held + i) % RING_SAMPLES] = samples[i];
        c->held += fits;
        c->dropped += n - fits;
        pthread_cond_broadcast(&c->changed);
    }
    bool more = c->queue && !c->ended;
    pthread_mutex_unlock(&c->lock);
    if (more) AudioQueueEnqueueBuffer(queue, buffer, 0, NULL);
    release(c);
}

// Tells when the queue starts and when it stops.
static void on_running(void *user, AudioQueueRef queue, AudioQueuePropertyID property) {
    struct capture *c = acquire((uintptr_t)user);
    if (!c) return;
    UInt32 running = 0, size = sizeof running;
    OSStatus error = AudioQueueGetProperty(queue, property, &running, &size);
    pthread_mutex_lock(&c->lock);
    bool stopped = error == noErr && !running && c->ran;
    if (running) c->ran = true;
    pthread_mutex_unlock(&c->lock);
    if (stopped) end_capture(c, "the device stopped");
    release(c);
}

static const AudioObjectPropertyAddress ALIVE = {
    kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};

// Without this an unplugged microphone could leave the reader waiting: that its queue then stops is
// not documented.
static OSStatus on_alive(AudioObjectID device, UInt32 count, const AudioObjectPropertyAddress *changes,
                         void *user) {
    (void)count, (void)changes;
    struct capture *c = acquire((uintptr_t)user);
    if (!c) return noErr;
    UInt32 alive = 0;
    if (get_property(device, ALIVE.mSelector, ALIVE.mScope, &alive, sizeof alive) != noErr || !alive)
        end_capture(c, "the device was disconnected");
    release(c);
    return noErr;
}

static void stop(struct capture *c) {
    pthread_mutex_lock(&c->lock);
    AudioQueueRef queue = c->queue;
    c->queue = NULL;
    pthread_mutex_unlock(&c->lock);
    if (!queue) return;
    AudioObjectRemovePropertyListener(c->device, &ALIVE, on_alive, (void *)(uintptr_t)c->id);
    AudioQueueStop(queue, true); // synchronous
    end_capture(c, NULL);
    AudioQueueDispose(queue, true); // no callback comes after this
}

static void close_capture(struct capture *c) {
    pthread_mutex_lock(&live_lock);
    struct capture **at = &live;
    while (*at != c) at = &(*at)->next;
    *at = c->next;
    pthread_mutex_unlock(&live_lock);
    stop(c);
    release(c);
}

// Selects the device of a queue; a queue without this uses the default input.
static OSStatus select_device(AudioQueueRef queue, AudioObjectID device) {
    CFStringRef uid = NULL;
    OSStatus error = get_property(device, kAudioDevicePropertyDeviceUID,
                                  kAudioObjectPropertyScopeGlobal, &uid, sizeof uid);
    if (error != noErr) return error;
    error = AudioQueueSetProperty(queue, kAudioQueueProperty_CurrentDevice, &uid, sizeof uid);
    CFRelease(uid);
    return error;
}

// The queue converts to the format it is asked for, so nothing here resamples.
static uint64_t start(AudioObjectID device, bool is_default, uint32_t rate, char *reason,
                      size_t reason_cap) {
    AudioStreamBasicDescription format = {
        .mSampleRate = rate,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
        .mBytesPerPacket = sizeof(int16_t),
        .mFramesPerPacket = 1,
        .mBytesPerFrame = sizeof(int16_t),
        .mChannelsPerFrame = 1,
        .mBitsPerChannel = 16,
    };
    struct capture *c = new_capture(device);
    void *user = (void *)(uintptr_t)c->id;
    const char *operation = "cannot open the microphone";
    AudioQueueRef queue = NULL;
    OSStatus error = AudioQueueNewInput(&format, on_audio, user, NULL, NULL, 0, &queue);
    if (error == noErr) {
        pthread_mutex_lock(&c->lock);
        c->queue = queue;
        pthread_mutex_unlock(&c->lock);
        if (!is_default) error = select_device(queue, device);
        for (int i = 0; i < BUFFERS && error == noErr; i++) {
            AudioQueueBufferRef buffer;
            UInt32 frames = rate >= 100 ? rate / 100 : 1;
            error = AudioQueueAllocateBuffer(queue, frames * sizeof(int16_t), &buffer);
            if (error == noErr) error = AudioQueueEnqueueBuffer(queue, buffer, 0, NULL);
        }
        if (error == noErr)
            error = AudioQueueAddPropertyListener(queue, kAudioQueueProperty_IsRunning, on_running, user);
        if (error == noErr) error = AudioObjectAddPropertyListener(device, &ALIVE, on_alive, user);
        if (error == noErr) {
            operation = "cannot start the microphone";
            error = AudioQueueStart(queue, NULL);
        }
    }
    if (error == noErr) return c->id;
    set_error(reason, reason_cap, operation, error);
    close_capture(c);
    return 0;
}

static bool may_record(void) {
    return [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] ==
           AVAuthorizationStatusAuthorized;
}

// Without permission macOS records silence instead of failing, so this fails instead. The question
// to the user needs NSMicrophoneUsageDescription in the Info.plist of the app (or of the terminal
// that started it); without that text macOS ends the program.
static void explain_permission(char *reason, size_t reason_cap) {
    if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] !=
        AVAuthorizationStatusNotDetermined) {
        set_text(reason, reason_cap,
                 "macOS does not allow the microphone; allow it in System Settings > Privacy & "
                 "Security > Microphone");
        return;
    }
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio
                             completionHandler:^(BOOL granted) {
                                 (void)granted; // the next recording looks again
                             }];
    set_text(reason, reason_cap,
             "macOS asks now whether the microphone may be used; allow it and record again");
}

// Core Audio needs no connection that is kept open, and nothing here can keep a microphone ready.
uint64_t lad_mic_open(const char *remote) {
    (void)remote;
    return 0;
}

void lad_mic_close(uint64_t mic) { (void)mic; }

// Returns 0 when it cannot record; lad.mic then tries the default device with
// lad_mic_start_device, which tells why.
uint64_t lad_mic_start_default(uint64_t mic, uint32_t rate) {
    (void)mic;
    @autoreleasepool {
        AudioObjectID device = default_input();
        if (device == kAudioObjectUnknown || !may_record()) return 0;
        return start(device, true, rate, NULL, 0);
    }
}

uint64_t lad_mic_start_device(int32_t index, uint32_t rate, char *reason, size_t reason_cap) {
    @autoreleasepool {
        if (!may_record()) {
            explain_permission(reason, reason_cap);
            return 0;
        }
        UInt32 count = 0;
        OSStatus error;
        AudioObjectID *devices = copy_devices(&count, &error);
        if (!devices) {
            set_error(reason, reason_cap, "cannot list the audio devices", error);
            return 0;
        }
        AudioObjectID device =
            index >= 0 && (UInt32)index < count ? devices[index] : kAudioObjectUnknown;
        free(devices);
        if (device == kAudioObjectUnknown) {
            set_text(reason, reason_cap, "no audio device has this number");
            return 0;
        }
        return start(device, false, rate, reason, reason_cap);
    }
}

// Fills samples and returns their number, which is smaller only at the end of the capture.
uint64_t lad_mic_read(uint64_t capture, int16_t *samples, size_t n) {
    struct capture *c = acquire(capture);
    if (!c) return 0;
    size_t have = 0;
    pthread_mutex_lock(&c->lock);
    while (have < n) {
        while (!c->held && !c->ended) pthread_cond_wait(&c->changed, &c->lock);
        if (!c->held) break;
        while (have < n && c->held) {
            samples[have++] = c->ring[c->first];
            c->first = (c->first + 1) % RING_SAMPLES;
            c->held--;
        }
        c->heard = true;
    }
    pthread_mutex_unlock(&c->lock);
    release(c);
    return have;
}

// Whether the device ended the capture, and why.
bool lad_mic_failed(uint64_t capture, char *reason, size_t reason_cap) {
    struct capture *c = acquire(capture);
    if (!c) return false;
    pthread_mutex_lock(&c->lock);
    bool failed = c->failed;
    if (failed) set_text(reason, reason_cap, c->reason);
    pthread_mutex_unlock(&c->lock);
    release(c);
    return failed;
}

bool lad_mic_heard(uint64_t capture) {
    struct capture *c = acquire(capture);
    if (!c) return false;
    pthread_mutex_lock(&c->lock);
    bool heard = c->heard;
    pthread_mutex_unlock(&c->lock);
    release(c);
    return heard;
}

uint64_t lad_mic_dropped(uint64_t capture) {
    struct capture *c = acquire(capture);
    if (!c) return 0;
    pthread_mutex_lock(&c->lock);
    uint64_t dropped = c->dropped;
    pthread_mutex_unlock(&c->lock);
    release(c);
    return dropped;
}

void lad_mic_stop(uint64_t capture) {
    struct capture *c = acquire(capture);
    if (!c) return;
    stop(c);
    release(c);
}

// The handle of a capture is its id.
uint64_t lad_mic_id(uint64_t capture) { return capture; }

void lad_mic_stop_id(uint64_t id) { lad_mic_stop(id); }

void lad_mic_capture_close(uint64_t capture) {
    struct capture *c = acquire(capture);
    if (!c) return;
    close_capture(c);
    release(c);
}

// --- For the tests of the Linux half ---------------------------------------------------------

// Only tests call these two. They describe PipeWire's reconnects and PortAudio's sample rates, so
// those tests fail on a Mac; the functions exist so that the other tests of lad.mic link there.
uint32_t lad_mic_retry_delay_s(double connected_s, uint32_t *failures) {
    (void)connected_s, (void)failures;
    return 0;
}

uint64_t lad_mic_resample(uint32_t in_rate, uint32_t out_rate, uint64_t block, const int16_t *in,
                          size_t n, int16_t *out, size_t cap) {
    (void)in_rate, (void)out_rate, (void)block, (void)in, (void)n, (void)out, (void)cap;
    return 0;
}
