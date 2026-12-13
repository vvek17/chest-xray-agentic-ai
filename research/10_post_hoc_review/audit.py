"""Read-only checks of saved results for the paper review (2026-12-10).

No model is loaded, trained or run. Every number comes from saved files.
Run from chest-xray-pneumonia/:  python research/10_post_hoc_review/audit.py
Writes results.json next to this file.
"""
import csv
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "research"
OUT = Path(__file__).resolve().parent / "results.json"
W_SIG, W_GEM = 0.4022068860747261, 0.5977931139252738   # saved fusion weights
report = {}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 3), round((c + h) / d, 3)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def auc(scores, labels):
    pos = [s for s, t in zip(scores, labels) if t == 1]
    neg = [s for s, t in zip(scores, labels) if t == 0]
    total = 0.0
    for p in pos:
        for n in neg:
            total += 1.0 if p > n else (0.5 if p == n else 0.0)
    return total / (len(pos) * len(neg))


def bootstrap_auc(scores, labels, repeats=2000):
    random.seed(0)
    idx = list(range(len(labels)))
    values = []
    for _ in range(repeats):
        pick = [random.choice(idx) for _ in idx]
        lab = [labels[i] for i in pick]
        if 0 < sum(lab) < len(lab):
            values.append(auc([scores[i] for i in pick], lab))
    values.sort()
    return [round(values[int(0.025 * len(values))], 3), round(values[int(0.975 * len(values))], 3)]


# 1. Overlap between the splits used by the hybrid, MedGemma head and MedSigLIP head
hy = rows(RES / "05_hybrid_model/dataset_splits.csv")
mg = rows(RES / "04_medgemma_model/dataset_splits.csv")
ms = rows(RES / "03_medsiglip_model/dataset_manifest.csv")
overlap = {}
for hsplit in ["validation", "test"]:
    h_img = {r["sha256"] for r in hy if r["split"] == hsplit}
    h_pat = {r["group_id"] for r in hy if r["split"] == hsplit}
    for msplit in ["Training", "Validation"]:
        m_img = {r["sha256"] for r in mg if r["split"] == msplit}
        m_pat = {r["group_id"] for r in mg if r["split"] == msplit}
        overlap[f"hybrid_{hsplit}_vs_medgemma_{msplit}"] = [len(h_img & m_img), len(h_pat & m_pat)]
    for ssplit in ["train", "val"]:
        s_img = {r["new_sha256"] for r in ms if r["split"] == ssplit}
        s_pat = {r["source"] + "|" + r["patient_group"] for r in ms if r["split"] == ssplit}
        overlap[f"hybrid_{hsplit}_vs_medsiglip_{ssplit}"] = [len(h_img & s_img), len(h_pat & s_pat)]
report["split_overlap_images_patients"] = overlap

# 2. Original internal test: who is in it, and how each probe does per collection
pred = rows(RES / "03_medsiglip_model/individual_predictions.csv")


def collection(name):
    if name.startswith("Normal-"):
        return "COVID-19 Radiography Normal (adult)"
    if name.startswith("CHNCXR"):
        return "Shenzhen Normal"
    if name.startswith("MCUCXR"):
        return "Montgomery Normal"
    return "Guangzhou (paediatric)"


def balanced(subset):
    p = [x for x in subset if x["truth"] == "Pneumonia"]
    n = [x for x in subset if x["truth"] == "Normal"]
    sens = sum(x["probe_correct"] == "1" for x in p) / len(p)
    spec = sum(x["probe_correct"] == "1" for x in n) / len(n)
    return round((sens + spec) / 2, 3)


internal = {}
for probe, prep in [("old_2class", "original"), ("old_2class", "tidied"), ("multisource", "tidied")]:
    subset = [x for x in pred if x["test_set"] == "original_internal_test"
              and x["probe"] == probe and x["preparation"] == prep]
    groups = {}
    for x in subset:
        key = x["truth"] + " / " + collection(x["file"])
        right, total = groups.get(key, (0, 0))
        groups[key] = (right + int(x["probe_correct"]), total + 1)
    internal[f"{probe}_{prep}"] = {"balanced_accuracy": balanced(subset),
                                   "per_collection": {k: f"{a}/{b}" for k, (a, b) in groups.items()}}
report["original_internal_test"] = internal

# 3. Initial against corrected probe, paired, with bootstrap intervals
paired = {}
for test_set in ["indiana_80", "new_test_all", "nih_existing_eval"]:
    old = {x["file"]: x for x in pred if x["test_set"] == test_set and x["probe"] == "old_2class" and x["preparation"] == "original"}
    new = {x["file"]: x for x in pred if x["test_set"] == test_set and x["probe"] == "multisource" and x["preparation"] == "tidied"}
    keys = sorted(old)
    random.seed(0)
    gains, news = [], []
    for _ in range(2000):
        pick = [random.choice(keys) for _ in keys]
        labels = {old[k]["truth"] for k in pick}
        if len(labels) == 2:
            a = balanced([old[k] for k in pick])
            b = balanced([new[k] for k in pick])
            gains.append(b - a)
            news.append(b)
    gains.sort()
    news.sort()
    old_only = sum(old[k]["probe_correct"] == "1" and new[k]["probe_correct"] == "0" for k in keys)
    new_only = sum(old[k]["probe_correct"] == "0" and new[k]["probe_correct"] == "1" for k in keys)
    paired[test_set] = {
        "n": len(keys),
        "initial": balanced([old[k] for k in keys]),
        "corrected": balanced([new[k] for k in keys]),
        "corrected_95ci": [round(news[50], 3), round(news[1949], 3)],
        "gain_95ci": [round(gains[50], 3), round(gains[1949], 3)],
        "initial_only_right": old_only,
        "corrected_only_right": new_only,
        "mcnemar_p": mcnemar_exact(old_only, new_only),
    }
report["initial_vs_corrected"] = paired

# 4. The 64 + 64 hybrid study: intervals and head-to-head tests
hyb = rows(RES / "05_hybrid_model/individual_predictions.csv")
hybrid = {}
for split in ["validation", "test"]:
    by_conf = {}
    for x in hyb:
        if x["split"] == split:
            by_conf.setdefault(x["configuration"], {})[x["relative_path"]] = x
    s, g = by_conf["medsiglip_only"], by_conf["medgemma_only"]
    b = sum(s[k]["correct"] == "True" and g[k]["correct"] == "False" for k in s)
    c = sum(s[k]["correct"] == "False" and g[k]["correct"] == "True" for k in s)
    out = {"medsiglip_only_right": b, "medgemma_only_right": c, "mcnemar_p": mcnemar_exact(b, c)}
    for conf, d in by_conf.items():
        answered = [x for x in d.values() if x["abstained"] != "True"]
        right = sum(x["correct"] == "True" for x in answered)
        out[conf] = {"answered": len(answered), "correct": right, "accuracy_95ci": wilson(right, len(answered))}
    margins = [float(x["medgemma_logit_pneumonia"]) - float(x["medgemma_logit_normal"]) for x in s.values()]
    out["medgemma_margin_range"] = [round(min(margins), 4), round(max(margins), 4)]
    hybrid[split] = out
report["hybrid_64_64"] = hybrid

# 5. Bangladesh final test: intervals, calibration and matched-coverage comparison
records = [json.loads(line) for line in open(RES / "08_final_test_bangladesh/first_run/bangladesh_pipeline_results.jsonl")]
decided = {r["file"]: r for r in rows(RES / "08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv")}
y = [1 if d["reference_label"] == "Pneumonia" else 0 for d in records]


def head(d, model, field):
    return d["pipeline"]["predictions"][model][field]


sig_raw = [head(d, "MedSigLIP", "raw_scores")["Pneumonia"] for d in records]
gem_raw = [head(d, "MedGemma", "raw_scores")["Pneumonia"] for d in records]
sig_cal = [head(d, "MedSigLIP", "calibrated_scores")["Pneumonia"] for d in records]
gem_cal = [head(d, "MedGemma", "calibrated_scores")["Pneumonia"] for d in records]
gem_margin = [head(d, "MedGemma", "logits")["Pneumonia"] - head(d, "MedGemma", "logits")["Normal"] for d in records]
sig_margin = [head(d, "MedSigLIP", "logits")["Pneumonia"] - head(d, "MedSigLIP", "logits")["Normal"] for d in records]
fused = [W_SIG * a + W_GEM * b for a, b in zip(sig_cal, gem_cal)]
bd = {}
bd["auc"] = {name: {"auc": round(auc(s, y), 3), "ci95": bootstrap_auc(s, y)}
             for name, s in [("medsiglip", sig_raw), ("medgemma", gem_raw), ("fused_calibrated", fused)]}

sig_ok = [(s >= 0.5) == bool(t) for s, t in zip(sig_raw, y)]
gem_ok = [(s >= 0.5) == bool(t) for s, t in zip(gem_raw, y)]
b = sum(a and not c for a, c in zip(sig_ok, gem_ok))
c = sum(c and not a for a, c in zip(sig_ok, gem_ok))
bd["heads_alone"] = {"medsiglip_correct": sum(sig_ok), "medgemma_correct": sum(gem_ok),
                     "medsiglip_only_right": b, "medgemma_only_right": c, "mcnemar_p": mcnemar_exact(b, c)}
for name, s in [("medsiglip", sig_raw), ("medgemma", gem_raw), ("fused_calibrated", fused)]:
    tp = sum(v >= 0.5 and t for v, t in zip(s, y))
    tn = sum(v < 0.5 and not t for v, t in zip(s, y))
    bd["heads_alone"][name + "_sens_spec_of_100"] = [tp, tn]

final = [decided[d["file"]] for d in records]
answered = [r for r in final if r["new_status"] == "accepted"]
tp = sum(r["truth"] == "Pneumonia" and r["new_decision"] == "Pneumonia" for r in answered)
fn = sum(r["truth"] == "Pneumonia" and r["new_decision"] == "Normal" for r in answered)
tn = sum(r["truth"] == "Normal" and r["new_decision"] == "Normal" for r in answered)
fp = sum(r["truth"] == "Normal" and r["new_decision"] == "Pneumonia" for r in answered)
bd["system"] = {
    "answered": len(answered), "tp_fn_tn_fp": [tp, fn, tn, fp],
    "sensitivity": [tp, tp + fn, wilson(tp, tp + fn)],
    "specificity": [tn, tn + fp, wilson(tn, tn + fp)],
    "answered_accuracy": [tp + tn, len(answered), wilson(tp + tn, len(answered))],
    "coverage": [len(answered), 200, wilson(len(answered), 200)],
    "precision": [tp, tp + fp],
}
deferred = [i for i, r in enumerate(final) if r["new_status"] != "accepted"]
bd["deferred"] = {"n": len(deferred), "labels": dict(Counter(final[i]["truth"] for i in deferred)),
                  "medsiglip_right": sum(sig_ok[i] for i in deferred),
                  "medgemma_right": sum(gem_ok[i] for i in deferred)}

# Same coverage for a single head: it defers its 25 least confident images
matched = {}
fused_ok = [(f >= 0.5) == bool(t) for f, t in zip(fused, y)]
for name, s, ok in [("medsiglip_calibrated", sig_cal, sig_ok), ("medgemma_calibrated", gem_cal, gem_ok),
                    ("fused_calibrated", fused, fused_ok)]:
    order = sorted(range(200), key=lambda i: abs(s[i] - 0.5))
    keep = order[len(deferred):]
    errors = sum(not ok[i] for i in keep)
    matched[name] = {"answered": len(keep), "errors": errors, "correct": len(keep) - errors}
bd["matched_coverage_single_head"] = matched

# Calibration under shift
def calibration(s):
    conf = [max(p, 1 - p) for p in s]
    hit = [(p >= 0.5) == bool(t) for p, t in zip(s, y)]
    bins = {}
    for cf, h in zip(conf, hit):
        bins.setdefault(min(int((cf - 0.5) / 0.05), 9), []).append((cf, h))
    ece = sum(len(v) / len(s) * abs(statistics.mean(a for a, _ in v) - statistics.mean(b for _, b in v))
              for v in bins.values())
    brier = statistics.mean((p - t) ** 2 for p, t in zip(s, y))
    return {"mean_confidence": round(statistics.mean(conf), 3), "accuracy": round(statistics.mean(hit), 3),
            "ece_10_bins": round(ece, 3), "brier": round(brier, 3)}


bd["calibration"] = {"medsiglip": calibration(sig_cal), "medgemma": calibration(gem_cal), "fused": calibration(fused)}
bd["medgemma_margin"] = {
    "range_all": [round(min(gem_margin), 4), round(max(gem_margin), 4)],
    "raw_score_within_0.45_0.55": sum(0.45 < r < 0.55 for r in gem_raw),
    "normal_median": round(statistics.median(m for m, t in zip(gem_margin, y) if t == 0), 4),
    "pneumonia_median": round(statistics.median(m for m, t in zip(gem_margin, y) if t == 1), 4),
    "normal_share_positive": sum(m > 0 for m, t in zip(gem_margin, y) if t == 0) / 100,
    "calibrated_above_0.9_or_below_0.1": sum(v > 0.9 or v < 0.1 for v in gem_cal),
}
# Slope of the saved MedGemma calibration, read back from margin -> calibrated score
pts = [(m, math.log(v / (1 - v))) for m, v in zip(gem_margin, gem_cal) if 1e-9 < v < 1 - 1e-9]
mx = statistics.mean(a for a, _ in pts)
my = statistics.mean(b for _, b in pts)
slope = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)
bd["medgemma_calibration_slope"] = round(slope, 1)
bd["medsiglip_normal_share_positive"] = sum(m > 0 for m, t in zip(sig_margin, y) if t == 0) / 100
report["bangladesh"] = bd

OUT.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
