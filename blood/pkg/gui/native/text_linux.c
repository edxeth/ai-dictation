// What Blood UI's Linux text drawing lacks: a font for each script, and pictures for emoji. It draws a
// character that neither the chosen face nor one fixed second face has as an empty box.
// Only the window's thread calls these functions.
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <fontconfig/fontconfig.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <hb-ft.h>
#include <hb.h>

#define MAX_FACES 64u

// The fonts already found, so that a text with hundreds of ideographs asks Fontconfig once.
static struct found {
    char family[256];
    uint32_t lang;
    FcCharSet *chars;
} faces[MAX_FACES];
static uint32_t face_count;

static FcPattern *match(const char *family, uint32_t cp, const char *lang, bool emoji) {
    FcPattern *want = FcPatternCreate();
    FcPatternAddString(want, FC_FAMILY, (const FcChar8 *)family);
    if (lang) FcPatternAddString(want, FC_LANG, (const FcChar8 *)lang);
    if (emoji) FcPatternAddBool(want, FC_COLOR, FcTrue);
    if (cp) {
        FcCharSet *chars = FcCharSetCreate();
        FcCharSetAddChar(chars, cp);
        FcPatternAddCharSet(want, FC_CHARSET, chars);
        FcCharSetDestroy(chars);
        FcPatternAddBool(want, FC_SCALABLE, FcTrue);
        FcPatternAddBool(want, FC_COLOR, FcFalse);
    }
    FcConfigSubstitute(NULL, want, FcMatchPattern);
    FcDefaultSubstitute(want);
    FcResult result;
    FcPattern *got = FcFontMatch(NULL, want, &result);
    FcPatternDestroy(want);
    return got;
}

static FcCharSet *chars_of(FcPattern *font) {
    FcCharSet *chars = NULL;
    if (!font || FcPatternGetCharSet(font, FC_CHARSET, 0, &chars) != FcResultMatch) return NULL;
    return FcCharSetCopy(chars);
}

// The number, from 1, of a font that has 'cp', and its family in 'name' (ends with a NUL). Returns 0
// when the family 'base' has the character itself, or no font has it. 'lang' is 0, or 1 for Japanese
// and 2 for Korean, which write some shared characters in their own way.
uint32_t lad_gui_face_for(const uint8_t *base, size_t base_len, uint32_t cp, uint32_t lang, uint8_t *name, size_t name_len) {
    static char base_name[256];
    static FcCharSet *base_chars;
    if (base_len >= sizeof base_name || name_len == 0) return 0;
    if (!base_chars || strlen(base_name) != base_len || memcmp(base_name, base, base_len) != 0) {
        memcpy(base_name, base, base_len);
        base_name[base_len] = 0;
        if (base_chars) FcCharSetDestroy(base_chars);
        FcPattern *font = match(base_name, 0, NULL, false);
        base_chars = chars_of(font);
        if (font) FcPatternDestroy(font);
    }
    if (base_chars && FcCharSetHasChar(base_chars, cp)) return 0;
    uint32_t i = 0;
    while (i < face_count && !(faces[i].lang == lang && FcCharSetHasChar(faces[i].chars, cp))) i++;
    if (i == face_count) {
        if (face_count == MAX_FACES) return 0;
        FcPattern *font = match("sans-serif", cp, lang == 1 ? "ja" : lang == 2 ? "ko" : NULL, false);
        FcCharSet *chars = chars_of(font);
        FcChar8 *family = NULL;
        bool ok = chars && FcCharSetHasChar(chars, cp) && FcPatternGetString(font, FC_FAMILY, 0, &family) == FcResultMatch;
        if (ok) {
            snprintf(faces[i].family, sizeof faces[i].family, "%s", (const char *)family);
            faces[i].lang = lang;
            faces[i].chars = chars;
            face_count++;
        } else if (chars) {
            FcCharSetDestroy(chars);
        }
        if (font) FcPatternDestroy(font);
        if (!ok) return 0;
    }
    snprintf((char *)name, name_len, "%s", faces[i].family);
    return i + 1;
}

static FT_Face emoji_face(hb_font_t **shaper) {
    static bool tried;
    static FT_Face face;
    static hb_font_t *font;
    if (!tried) {
        tried = true;
        FT_Library library;
        FcPattern *got = match("emoji", 0, NULL, true);
        FcChar8 *file = NULL;
        int index = 0;
        if (got && FcPatternGetString(got, FC_FILE, 0, &file) == FcResultMatch && FT_Init_FreeType(&library) == 0) {
            FcPatternGetInteger(got, FC_INDEX, 0, &index);
            if (FT_New_Face(library, (const char *)file, index, &face) != 0) face = NULL;
        }
        if (got) FcPatternDestroy(got);
        if (face && !FT_HAS_COLOR(face)) face = NULL;
        if (face) {
            if (face->num_fixed_sizes > 0) FT_Select_Size(face, face->num_fixed_sizes - 1);
            else FT_Set_Pixel_Sizes(face, 0, 96);
            font = hb_ft_font_create_referenced(face);
        }
    }
    *shaper = font;
    return face;
}

// Draws the emoji 'text' into 'rgba', a square with 'edge' pixels on each side and straight alpha.
// Returns 0 when the system has no color font that can draw it.
uint32_t lad_gui_emoji(const uint8_t *text, size_t len, uint32_t edge, uint8_t *rgba, size_t rgba_len) {
    hb_font_t *shaper;
    FT_Face face = emoji_face(&shaper);
    if (!face || edge == 0 || rgba_len < (size_t)edge * edge * 4) return 0;
    hb_buffer_t *buffer = hb_buffer_create();
    hb_buffer_add_utf8(buffer, (const char *)text, (int)len, 0, (int)len);
    hb_buffer_guess_segment_properties(buffer);
    hb_shape(shaper, buffer, NULL, 0);
    unsigned count = 0;
    const hb_glyph_info_t *info = hb_buffer_get_glyph_infos(buffer, &count);
    uint32_t glyph = count ? info[0].codepoint : 0;
    hb_buffer_destroy(buffer);
    if (!glyph || FT_Load_Glyph(face, glyph, FT_LOAD_COLOR | FT_LOAD_RENDER) != 0) return 0;
    const FT_Bitmap *from = &face->glyph->bitmap;
    if (from->pixel_mode != FT_PIXEL_MODE_BGRA || from->width == 0 || from->rows == 0 || from->pitch < 0) return 0;
    memset(rgba, 0, (size_t)edge * edge * 4);
    double step = (double)(from->width > from->rows ? from->width : from->rows) / edge;
    double left = (from->width - step * edge) / 2, top = (from->rows - step * edge) / 2;
    for (uint32_t y = 0; y < edge; y++) {
        for (uint32_t x = 0; x < edge; x++) {
            // The mean of the source pixels under this one. Their colors are already times alpha.
            uint32_t sum[4] = {0}, n = 0;
            for (int sy = (int)floor(top + y * step); sy < (int)ceil(top + (y + 1) * step); sy++) {
                for (int sx = (int)floor(left + x * step); sx < (int)ceil(left + (x + 1) * step); sx++) {
                    n++;
                    if (sx < 0 || sy < 0 || sx >= (int)from->width || sy >= (int)from->rows) continue;
                    const uint8_t *p = from->buffer + (size_t)sy * (size_t)from->pitch + (size_t)sx * 4;
                    for (int i = 0; i < 4; i++) sum[i] += p[i];
                }
            }
            uint8_t *out = rgba + ((size_t)y * edge + x) * 4;
            if (!sum[3]) continue;
            for (int i = 0; i < 3; i++) {
                uint32_t color = (sum[2 - i] * 255 + sum[3] / 2) / sum[3];
                out[i] = (uint8_t)(color > 255 ? 255 : color);
            }
            out[3] = (uint8_t)(sum[3] / n);
        }
    }
    return 1;
}
