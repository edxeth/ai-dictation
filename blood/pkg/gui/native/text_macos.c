// UNTESTED: written without a Mac. macOS finds a font for every script and draws emoji itself, so
// these answer "draw it as text". Same functions as text_linux.c.
#include <stddef.h>
#include <stdint.h>

uint32_t lad_gui_face_for(const uint8_t *base, size_t base_len, uint32_t cp, uint32_t lang, uint8_t *name, size_t name_len) {
    (void)base, (void)base_len, (void)cp, (void)lang, (void)name, (void)name_len;
    return 0;
}

uint32_t lad_gui_emoji(const uint8_t *text, size_t len, uint32_t edge, uint8_t *rgba, size_t rgba_len) {
    (void)text, (void)len, (void)edge, (void)rgba, (void)rgba_len;
    return 0;
}

// macOS puts a mixed line in its right order itself, and the window hands it whole lines.
uint32_t lad_gui_bidi(const uint8_t *text, size_t len, uint8_t *out, size_t out_len) {
    (void)text, (void)len, (void)out, (void)out_len;
    return 0;
}

uint32_t lad_gui_mirror(uint32_t c) { return c; }
