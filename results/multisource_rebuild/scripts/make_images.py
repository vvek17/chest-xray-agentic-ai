# ============================================================
# Make every picture look the same on the outside.
#
# Why: right now our Pneumonia pictures are wide JPEGs and the
# others are square PNGs. The model can use that as a clue.
# So we give every picture the same format, size and shape.
#
# For each picture we:
#   1. turn it grey (one colour channel)
#   2. put it in the middle of a black square (never stretch it)
#   3. make the square 512 x 512
#   4. save it as a PNG, always the same way
#
# We never touch the original files. We only write new copies.
# ============================================================
import csv, hashlib, os, sys
from PIL import Image

COHORT   = sys.argv[1]   # the list of 2,000 pictures we chose
NIH_DIR  = sys.argv[2]   # folder holding the downloaded NIH pictures
NEW_HOME = sys.argv[3]   # folder where the new copies will go
MANIFEST = sys.argv[4]   # the record file we write at the end


def file_fingerprint(path):
    """A short code that changes if even one byte of the file changes."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def tidy_picture(old_path, new_path):
    """Do the 4 steps above and save the result. Returns facts about both files."""
    with Image.open(old_path) as picture:
        old_width, old_height = picture.size
        old_format = picture.format
        grey = picture.convert("L")                 # step 1: grey

    side = max(old_width, old_height)               # step 2: black square
    square = Image.new("L", (side, side), 0)
    left = (side - old_width) // 2
    top  = (side - old_height) // 2
    square.paste(grey, (left, top))

    small = square.resize((512, 512), Image.Resampling.LANCZOS)   # step 3: 512 x 512
    small.save(new_path, format="PNG", optimize=False)            # step 4: always PNG

    return {"old_width": old_width, "old_height": old_height, "old_format": old_format,
            "new_width": 512, "new_height": 512, "new_format": "PNG",
            "old_sha256": file_fingerprint(old_path),
            "new_sha256": file_fingerprint(new_path),
            "old_bytes": os.path.getsize(old_path),
            "new_bytes": os.path.getsize(new_path)}


rows_in  = list(csv.DictReader(open(COHORT)))
rows_out = []
missing  = []

for row in rows_in:
    # Where is the original picture right now?
    if row["source"] == "NIH":
        old_path = os.path.join(NIH_DIR, row["ref"])     # ref is just a file name
    else:
        old_path = row["ref"]                            # ref is already a full path

    if not os.path.exists(old_path):
        missing.append(row["ref"])
        continue

    # Where will the new copy live?  e.g.  .../train/Pneumonia/NIH__00001234_000.png
    folder = os.path.join(NEW_HOME, row["split"], row["label"])
    os.makedirs(folder, exist_ok=True)
    name = row["source"] + "__" + os.path.basename(old_path)
    if not name.lower().endswith(".png"):
        name = os.path.splitext(name)[0] + ".png"
    new_path = os.path.join(folder, name)

    facts = tidy_picture(old_path, new_path)
    rows_out.append({"new_path": new_path, "old_path": old_path,
                     "old_filename": os.path.basename(old_path),
                     "label": row["label"], "source": row["source"],
                     "patient_group": row["group"], "split": row["split"],
                     "role": row.get("role", "main"), **facts})

columns = list(rows_out[0].keys())
with open(MANIFEST, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows_out)

print("pictures copied and tidied:", len(rows_out))
print("pictures missing         :", len(missing))
if missing[:5]:
    print("  first few missing:", missing[:5])
import collections
for key, number in sorted(collections.Counter(
        (r["split"], r["source"], r["label"]) for r in rows_out).items()):
    print("   ", key, number)
print("record written to:", MANIFEST)
