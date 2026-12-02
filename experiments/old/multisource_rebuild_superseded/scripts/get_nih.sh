#!/bin/bash
# ============================================================
# Download the NIH X-ray images we need.
#
# The website keeps all 112,120 images inside 12 big zip files.
# We cannot ask for one image on its own. So for each zip we:
#   1. download it
#   2. take out only the images on our list
#   3. delete the zip (so the disk does not fill up)
# We stop as soon as we have all 1,000 images.
# ============================================================

WORK=/private/tmp/claude-501/-Users-vivek-Desktop-Alzaimer-AgenticAI/dae34e29-1563-4e84-9d99-325862a920de/scratchpad/nih_dl
PICTURES=$WORK/images          # where the images we keep will go
LIST=$WORK/needed.txt          # the names of the 1,000 images we want
VERSION=36778e3b0e4f4b4fad31d1728d6190f3eda5b543
WEBSITE=https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/$VERSION/data/images

mkdir -p "$PICTURES"

# Make the list of wanted file names, one per line.
python3 -c "
import json
names = json.load(open('/Users/vivek/Desktop/Alzaimer-AgenticAI/chest-xray-pneumonia/results/multisource_rebuild/nih_needed_files.json'))
print('\n'.join(sorted(names)))
" > "$LIST"

WANTED=$(wc -l < "$LIST" | tr -d ' ')
echo "We want $WANTED images."

for NUMBER in 001 002 003 004 005 006 007 008 009 010 011 012; do

    HAVE=$(ls "$PICTURES" | wc -l | tr -d ' ')
    if [ "$HAVE" -ge "$WANTED" ]; then
        echo "We already have all $WANTED images. Stopping early."
        break
    fi

    ZIPFILE=$WORK/images_$NUMBER.zip
    echo "Zip $NUMBER: downloading (we have $HAVE of $WANTED so far)"
    curl -sSL --max-time 3600 --retry 5 --retry-delay 10 --retry-all-errors \
         -o "$ZIPFILE" "$WEBSITE/images_$NUMBER.zip" \
         -w "   downloaded %{size_download} bytes in %{time_total} seconds\n"

    # Which images inside this zip are on our list?
    unzip -Z1 "$ZIPFILE" | sed 's|.*/||' | sort > "$WORK/inside_$NUMBER.txt"
    comm -12 "$WORK/inside_$NUMBER.txt" "$LIST" > "$WORK/take_$NUMBER.txt"
    FOUND=$(wc -l < "$WORK/take_$NUMBER.txt" | tr -d ' ')
    echo "   this zip has $FOUND of the images we want"

    # Take out just those images.
    while read -r NAME; do
        unzip -o -j -q "$ZIPFILE" "*$NAME" -d "$PICTURES"
    done < "$WORK/take_$NUMBER.txt"

    rm -f "$ZIPFILE"          # free the disk again
    echo "   now have $(ls "$PICTURES" | wc -l | tr -d ' ') of $WANTED ; zip deleted"
done

echo "FINISHED: $(ls "$PICTURES" | wc -l | tr -d ' ') of $WANTED images are in $PICTURES"
