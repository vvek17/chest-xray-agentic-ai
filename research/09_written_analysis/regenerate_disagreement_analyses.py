"""Re-generate the 29 disagreement analyses with the fixed prompt and token limit.

Test only. No model is trained. Nothing in results/ is overwritten; output goes
to the scratchpad for comparison.
"""
import csv, json, sys, time
from pathlib import Path

ROOT = Path("/Users/vivek/Desktop/Alzaimer-AgenticAI/chest-xray-pneumonia")
OUT = Path("/private/tmp/claude-501/-Users-vivek-Desktop-Alzaimer-AgenticAI/e621db79-8df8-45a7-bf1d-25cb82eafabd/scratchpad")
sys.path.insert(0, str(ROOT))

from PIL import Image
from backend import conditional_review as review

DATA = ROOT / "Hybrid_Tested_Dataset_Bangladesh"

def resolve(rel):
    p = DATA / rel
    if p.is_file():
        return p
    # The saved table keeps a "Test/" prefix the folder does not have.
    parts = Path(rel).parts
    if parts and parts[0] == "Test":
        p = DATA / Path(*parts[1:])
    return p if p.is_file() else None

rows = list(csv.DictReader(open(ROOT / "research/08_final_test_bangladesh/first_run/bangladesh_truth_table.csv")))
dis = [x for x in rows if x["medsiglip_prediction"] != x["medgemma_prediction"]]
print(f"disagreements: {len(dis)}", flush=True)
print(f"prompt now ends with: ...{review.ANALYSIS_PROMPT[-60:]!r}", flush=True)

t = time.time(); print("loading MedGemma generator ...", flush=True)
bundle = review.load_generator()
print(f"  ok {time.time()-t:.1f}s\n", flush=True)

out = []
for i, row in enumerate(dis, 1):
    path = resolve(row["file"])
    if path is None:
        print(f"[{i}/{len(dis)}] MISSING {row['file']}", flush=True)
        continue
    t = time.time()
    with Image.open(path) as im:
        image = im.convert("RGB")
    text = review.generate_analysis(bundle, image)
    label = review.explicit_analysis_label(text)
    finished = text.strip().endswith((".", "!"))
    out.append({
        "case": row["case"], "file": row["file"],
        "reference_label": row["reference_label"],
        "medsiglip": row["medsiglip_prediction"], "medgemma": row["medgemma_prediction"],
        "hand_coded_before": row["analysis_support"],
        "parser_label_after": label,
        "ends_properly": finished, "chars": len(text), "text": text,
    })
    print(f"[{i}/{len(dis)}] {path.name:22} truth={row['reference_label']:9} "
          f"parser={str(label):9} ends={finished} {len(text):4}ch {time.time()-t:.0f}s", flush=True)

(OUT / "regen_29.json").write_text(json.dumps(out, indent=2) + "\n")

read = [r for r in out if r["parser_label_after"]]
print(f"\n{'='*60}")
print(f"regenerated        : {len(out)}")
print(f"ended properly     : {sum(r['ends_properly'] for r in out)}  (was 2 of 29)")
print(f"parser read a label: {len(read)}  (was 0 of 29)")
if read:
    agree = sum(1 for r in read if r["parser_label_after"] == r["reference_label"])
    print(f"  of those, matching the reference label: {agree} of {len(read)}")
    print(f"  labels: {dict((l, sum(1 for r in read if r['parser_label_after']==l)) for l in {r['parser_label_after'] for r in read})}")
print("DONE")
