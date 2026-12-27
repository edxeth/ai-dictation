#!/bin/sh
# Makes the icon files that the C code embeds from the app's icon. Needs ImageMagick and Perl.
set -eu
cd "$(dirname "$0")"
source=../../../../desktop/electrobun/src/mainview/assets/local-ai-dictation-icon.png
for size in 24 48; do
    # StatusNotifierItem wants the bytes of each pixel as A, R, G, B.
    magick "$source" -resize "${size}x$size" -depth 8 RGBA:- |
        perl -0777 -pe 's/(...)(.)/$2$1/gs' > "icon-$size.argb"
done
magick "$source" -resize 36x36 -strip icon.png
