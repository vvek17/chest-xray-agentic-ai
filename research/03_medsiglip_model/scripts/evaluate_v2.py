# ============================================================
# Corrected evaluation.
#   5 probes x several test sets, plus the prompt method,
#   plus probe+prompt mixed 50/50.
#   Also the four cross-hospital experiments.
# ============================================================
import csv, json, os, sys, time, collections
import numpy as np
import torch
from torch import nn
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
from backend import config
from backend.clean_image import clean_xray
from transformers import AutoModel, AutoProcessor

OUT = sys.argv[1]
CLASSES = ["Normal", "Pneumonia"]
clock = time.time()
def step(m): print("[%6.1fs] %s" % (time.time() - clock, m), flush=True)

def tidy_way(p):
    with Image.open(p) as pic: grey = pic.convert("L")
    w, h = grey.size; side = max(w, h)
    sq = Image.new("L", (side, side), 0); sq.paste(grey, ((side-w)//2, (side-h)//2))
    return sq.resize((512, 512), Image.Resampling.LANCZOS).convert("RGB")
def original_way(p): return clean_xray(p)

step("loading frozen MedSigLIP")
kind = torch.float32 if config.DEVICE == "cpu" else torch.float16
proc = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
net = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
net.eval().requires_grad_(False)

def numbers_for(paths, how):
    out = []
    for s in range(0, len(paths), 16):
        imgs = [how(p) for p in paths[s:s+16]]
        inp = proc(images=imgs, return_tensors="pt").to(config.DEVICE, kind)
        with torch.no_grad():
            v = net.get_image_features(**inp).pooler_output.float().cpu()
        out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out)

words = [config.CLASS_DESCRIPTIONS[c] for c in config.CLASS_NAMES]
tok = proc(text=words, padding="max_length", truncation=True, return_tensors="pt")
with torch.no_grad():
    TEXT = torch.nn.functional.normalize(
        net.get_text_features(**tok.to(config.DEVICE)).pooler_output.float().cpu(), dim=1)

def load_probe(path):
    s = torch.load(path, map_location="cpu", weights_only=False)
    cl = list(s.get("classes", config.CLASS_NAMES))
    lay = nn.Linear(1152, len(cl)); lay.load_state_dict(s["weights"]); lay.eval()
    return {"layer": lay, "classes": cl, "mean": s["mean"], "std": s["std"]}

probes = {"old_2class": load_probe(ROOT + "/models/probe_medsiglip-448_2class.pth")}
for n in ("control", "multisource", "guangzhou_350", "nih_350"):
    probes[n] = load_probe(os.path.join(OUT, n + "_probe.pth"))
step("probes loaded: " + ", ".join(probes))

def probe_scores(p, nums):
    x = torch.tensor((nums - p["mean"].numpy()) / p["std"].numpy(), dtype=torch.float32)
    with torch.no_grad(): s = p["layer"](x).softmax(1).numpy()
    c = {k: i for i, k in enumerate(p["classes"])}
    two = np.stack([s[:, c["Normal"]], s[:, c["Pneumonia"]]], 1)
    return two / two.sum(1, keepdims=True)

def prompt_scores(nums):
    s = ((torch.tensor(nums, dtype=torch.float32) @ TEXT.T)
         * net.logit_scale.float().exp().cpu()).softmax(1).numpy()
    c = {k: i for i, k in enumerate(config.CLASS_NAMES)}
    two = np.stack([s[:, c["Normal"]], s[:, c["Pneumonia"]]], 1)
    return two / two.sum(1, keepdims=True)

def measure(truth, guess, score_pneu=None):
    tp = int(((truth=="Pneumonia")&(guess=="Pneumonia")).sum())
    fn = int(((truth=="Pneumonia")&(guess=="Normal")).sum())
    tn = int(((truth=="Normal")&(guess=="Normal")).sum())
    fp = int(((truth=="Normal")&(guess=="Pneumonia")).sum())
    n = len(truth)
    rec = tp/(tp+fn) if tp+fn else 0.0
    spec = tn/(tn+fp) if tn+fp else 0.0
    pre = tp/(tp+fp) if tp+fp else 0.0
    f1 = 2*pre*rec/(pre+rec) if pre+rec else 0.0
    auc = ""
    if score_pneu is not None and len(set(truth)) == 2:
        auc = round(float(roc_auc_score((truth=="Pneumonia").astype(int), score_pneu)), 4)
    return {"n": n, "accuracy": round((tp+tn)/n,4), "balanced_accuracy": round((rec+spec)/2,4),
            "precision": round(pre,4), "pneumonia_recall": round(rec,4),
            "normal_specificity": round(spec,4), "f1": round(f1,4), "roc_auc": auc,
            "tp": tp, "fn": fn, "tn": tn, "fp": fp}

# ---------- test sets ----------
man = list(csv.DictReader(open(os.path.join(OUT, "dataset_manifest.csv"))))
sets = {}
orig = []
for lab in CLASSES:
    d = os.path.dirname(ROOT) + "/Chest_X-ray/Testing/" + lab
    for n in sorted(os.listdir(d)):
        if n.lower().endswith((".png",".jpg",".jpeg")): orig.append((os.path.join(d,n), lab))
sets["original_internal_test"] = orig
new_test = [r for r in man if r["split"]=="test" and r["role"]=="main"]
sets["new_test_all"] = [(r["new_path"], r["label"]) for r in new_test]
sets["new_test_guangzhou"] = [(r["new_path"], r["label"]) for r in new_test if r["source"]=="Guangzhou"]
sets["new_test_nih"] = [(r["new_path"], r["label"]) for r in new_test if r["source"]=="NIH"]
iu = ROOT + "/data/external/IU_Indiana"
lab80 = {r["filename"]: r["label"] for r in csv.DictReader(open(iu + "/labels.csv"))}
sets["indiana_80"] = [(os.path.join(iu,l,n), l) for n,l in sorted(lab80.items())]
forty = list(csv.DictReader(open(ROOT + "/research/01_old_experiment/indiana_pipeline_test/pipeline_results.csv")))
sets["indiana_40"] = [(os.path.join(iu,r["ground_truth"],r["filename"]), r["ground_truth"]) for r in forty]
nih = []
for r in csv.DictReader(open(ROOT + "/data/external/NIH/manifest.csv")):
    p = os.path.join(ROOT,"data/external/NIH",r["class"],r["image_id"]+".png")
    if os.path.exists(p): nih.append((p, r["class"]))
for part in ("dev","validation","final_test"):
    f = ROOT + "/data/external/NIH_development/manifests/" + part + ".csv"
    if os.path.exists(f):
        for r in csv.DictReader(open(f)):
            if os.path.exists(r["path"]) and r["true_label"] in CLASSES: nih.append((r["path"], r["true_label"]))
seen=set(); sets["nih_existing_eval"]=[(p,l) for p,l in nih if not (p in seen or seen.add(p))]
for k,v in sets.items():
    step("test set %-24s %5d  %s" % (k, len(v), {c: sum(1 for _,l in v if l==c) for c in CLASSES}))

# ---------- run ----------
results, rowsout = [], []
for name, items in sets.items():
    paths = [p for p,_ in items]; truth = np.array([l for _,l in items])
    nums = {}
    for hn, how in (("tidied", tidy_way), ("original", original_way)):
        t0=time.time(); nums[hn] = numbers_for(paths, how)
        step("%s prepared the %s way (%.0fs)" % (name, hn, time.time()-t0))
    pscore = prompt_scores(nums["tidied"])
    pguess = np.array([CLASSES[i] for i in pscore.argmax(1)])
    r = measure(truth, pguess, pscore[:,1]); r.update(test_set=name, probe="prompt_only",
        preparation="tidied", arm="prompt only"); results.append(r)

    for pname in probes:
        for hn in (("original","tidied") if pname=="old_2class" else ("tidied",)):
            sc = probe_scores(probes[pname], nums[hn])
            g = np.array([CLASSES[i] for i in sc.argmax(1)])
            r = measure(truth, g, sc[:,1]); r.update(test_set=name, probe=pname,
                preparation=hn, arm="probe only"); results.append(r)
            mix = (sc + pscore)/2
            mg = np.array([CLASSES[i] for i in mix.argmax(1)])
            rm = measure(truth, mg, mix[:,1])
            fixed = int(((g!=truth)&(mg==truth)).sum()); broke = int(((g==truth)&(mg!=truth)).sum())
            rm.update(test_set=name, probe=pname, preparation=hn, arm="probe + prompt 50/50",
                      combo_fixed_probe_errors=fixed, combo_broke_correct_probe=broke)
            results.append(rm)
            for i,(p,t) in enumerate(items):
                rowsout.append({"test_set":name,"probe":pname,"preparation":hn,
                    "file":os.path.basename(p),"truth":t,"probe_guess":g[i],
                    "probe_score_pneumonia":round(float(sc[i,1]),4),
                    "prompt_guess":pguess[i],"prompt_score_pneumonia":round(float(pscore[i,1]),4),
                    "combined_guess":mg[i],"combined_score_pneumonia":round(float(mix[i,1]),4),
                    "probe_correct":int(g[i]==t),"prompt_correct":int(pguess[i]==t),
                    "combined_correct":int(mg[i]==t)})

cols = ["test_set","probe","preparation","arm","n","accuracy","balanced_accuracy","precision",
        "pneumonia_recall","normal_specificity","f1","roc_auc","tp","fn","tn","fp",
        "combo_fixed_probe_errors","combo_broke_correct_probe"]
with open(os.path.join(OUT,"results.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
    for r in results: w.writerow({k:r.get(k,"") for k in cols})
with open(os.path.join(OUT,"individual_predictions.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rowsout[0].keys())); w.writeheader(); w.writerows(rowsout)

# ---------- cross-hospital table ----------
cross=[]
for pname, trained in (("guangzhou_350","Guangzhou"),("nih_350","NIH")):
    for tname, tset in (("Guangzhou","new_test_guangzhou"),("NIH","new_test_nih"),
                        ("Indiana (80)","indiana_80")):
        rows=[r for r in results if r["test_set"]==tset and r["probe"]==pname and r["arm"]=="probe only"]
        if rows:
            r=dict(rows[0]); r["trained_on"]=trained; r["tested_on"]=tname
            r["same_hospital"]= "yes" if trained==tname else "no"
            cross.append(r)
ccols=["trained_on","tested_on","same_hospital","n","accuracy","balanced_accuracy","precision",
       "pneumonia_recall","normal_specificity","f1","roc_auc","tp","fn","tn","fp"]
with open(os.path.join(OUT,"cross_source_results.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=ccols); w.writeheader()
    for r in cross: w.writerow({k:r.get(k,"") for k in ccols})
with open(os.path.join(OUT,"ablation_results.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
    for r in results:
        if r["arm"]!="probe only" or True: w.writerow({k:r.get(k,"") for k in cols})

print("\n=== CROSS-HOSPITAL ===")
print("%-12s %-14s %-6s %5s %9s %8s %8s" % ("trained on","tested on","same?","n","bal.acc","recall","spec"))
for r in cross:
    print("%-12s %-14s %-6s %5d %9.4f %8.4f %8.4f" % (r["trained_on"],r["tested_on"],
        r["same_hospital"],r["n"],r["balanced_accuracy"],r["pneumonia_recall"],r["normal_specificity"]))
step("saved results.csv, cross_source_results.csv, ablation_results.csv, individual_predictions.csv")
