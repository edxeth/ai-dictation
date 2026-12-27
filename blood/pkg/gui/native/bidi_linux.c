// The Unicode bidirectional algorithm by FriBidi. It is opened when the first right-to-left text comes, so
// the window also runs on a system without it; such text is then drawn from left to right, part by part.
// Only the window's thread calls these functions.
#include <dlfcn.h>
#include <fribidi/fribidi.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct {
    __typeof__(&fribidi_get_bidi_types) types;
    __typeof__(&fribidi_get_bracket_types) brackets;
    __typeof__(&fribidi_get_par_embedding_levels_ex) levels;
    __typeof__(&fribidi_get_mirror_char) mirror;
} bidi;

static bool open_bidi(void) {
    static bool tried, ready;
    if (tried) return ready;
    tried = true;
    void *lib = dlopen("libfribidi.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "local-ai-dictation: right-to-left text will be in the wrong order: %s\n", dlerror());
        return false;
    }
    bidi.types = (__typeof__(bidi.types))dlsym(lib, "fribidi_get_bidi_types");
    bidi.brackets = (__typeof__(bidi.brackets))dlsym(lib, "fribidi_get_bracket_types");
    bidi.levels = (__typeof__(bidi.levels))dlsym(lib, "fribidi_get_par_embedding_levels_ex");
    bidi.mirror = (__typeof__(bidi.mirror))dlsym(lib, "fribidi_get_mirror_char");
    ready = bidi.types && bidi.brackets && bidi.levels && bidi.mirror;
    return ready;
}

// The character at 'at' of valid UTF-8, and the number of its bytes.
static uint32_t decode(const uint8_t *s, size_t *size) {
    if (s[0] < 0x80) { *size = 1; return s[0]; }
    if (s[0] < 0xe0) { *size = 2; return (uint32_t)(s[0] & 0x1f) << 6 | (s[1] & 0x3f); }
    if (s[0] < 0xf0) { *size = 3; return (uint32_t)(s[0] & 0x0f) << 12 | (uint32_t)(s[1] & 0x3f) << 6 | (s[2] & 0x3f); }
    *size = 4;
    return (uint32_t)(s[0] & 0x07) << 18 | (uint32_t)(s[1] & 0x3f) << 12 | (uint32_t)(s[2] & 0x3f) << 6 | (s[3] & 0x3f);
}

// Writes the embedding level of each byte of 'text', valid UTF-8 whose paragraphs end with a line feed and
// all start from the left, as in a browser's block without a direction. Returns 0 when nothing in it runs
// from right to left, or when FriBidi is missing.
uint32_t lad_gui_bidi(const uint8_t *text, size_t len, uint8_t *out, size_t out_len) {
    if (len == 0 || len > INT_MAX / 16 || out_len < len || !open_bidi()) return 0;
    FriBidiChar *chars = malloc(len * sizeof *chars);
    FriBidiCharType *types = malloc(len * sizeof *types);
    FriBidiBracketType *brackets = malloc(len * sizeof *brackets);
    FriBidiLevel *levels = malloc(len * sizeof *levels);
    uint32_t mixed = 0;
    memset(out, 0, len);
    for (size_t from = 0; chars && types && brackets && levels && from < len;) {
        size_t to = from, size;
        FriBidiStrIndex n = 0;
        while (to < len && text[to] != '\n') {
            chars[n++] = decode(text + to, &size);
            to += size;
        }
        if (n > 0) {
            FriBidiParType base = FRIBIDI_PAR_LTR;
            bidi.types(chars, n, types);
            bidi.brackets(chars, n, types, brackets);
            if (bidi.levels(types, brackets, n, &base, levels) > 1) {
                mixed = 1;
                size_t at = from;
                for (FriBidiStrIndex i = 0; i < n; i++) {
                    decode(text + at, &size);
                    memset(out + at, (uint8_t)levels[i], size);
                    at += size;
                }
            }
        }
        from = to + 1;
    }
    free(chars);
    free(types);
    free(brackets);
    free(levels);
    return mixed;
}

// The character that shows 'c' in text from right to left: ")" for "(".
uint32_t lad_gui_mirror(uint32_t c) {
    FriBidiChar other = c;
    if (open_bidi()) bidi.mirror(c, &other);
    return other;
}
