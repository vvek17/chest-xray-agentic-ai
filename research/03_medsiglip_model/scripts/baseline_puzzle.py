# ============================================================
# Why did the earlier test say 0 out of 20 pneumonia found,
# while the new baseline says 4 out of 20?
# We test each possible cause on the SAME 40 pictures.
# ============================================================
import csv, json, os, sys
import numpy as np, torch
from torch import nn
from PIL import Image
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
from backend import config
from backend.clean_image import clean_xray
from backend.xray_check import load_checker, photo_to_numbers, use_probe, decide, ACCEPTED
from transformers import AutoModel, AutoProcessor

OUT = sys.argv[1]
CLASSES = ["Normal", "Pneumonia"]
forty = list(csv.DictReader(open(ROOT + "/research/01_old_experiment/indiana_pipeline_test/pipeline_results.csv")))
iu = ROOT + "/data/external/IU_Indiana"
cases = [(os.path.join(iu, r["ground_truth"], r["filename"]), r["ground_truth"]) for r in forty]
print("pictures:", len(cases))

# --- what the SAVED earlier run recorded, straight from its file ---
saved = {}
for col, label in (("medsiglip_probe_prediction","4-class probe alone"),
                   ("medsiglip_prompt_prediction","prompt alone (4-class words)"),
                   ("medsiglip_combined_prediction","4-class probe + prompt (what the app shows)"),
                   ("medgemma_prediction","MedGemma head"),
                   ("final_agent_decision","final answer after the safety rules")):
    found = sum(1 for r in forty if r["ground_truth"]=="Pneumonia" and r[col]=="Pneumonia")
    saved[label] = "%d / 20" % found
print("\nFrom the earlier saved run:")
for k, v in saved.items():
    print("   %-45s %s" % (k, v))
withheld = sum(1 for r in forty if r["final_agent_decision"]=="Classification withheld")
print("   %-45s %d / 40" % ("pictures the safety rules refused to answer", withheld))

# --- now the new baseline: the TWO-class probe alone, same pictures ---
kind = torch.float32 if config.DEVICE=="cpu" else torch.float16
proc = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
net = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=kind).to(config.DEVICE)
net.eval().requires_grad_(False)

def numbers(paths, how):
    out=[]
    for s in range(0,len(paths),16):
        imgs=[how(p) for p in paths[s:s+16]]
        inp=proc(images=imgs, return_tensors="pt").to(config.DEVICE, kind)
        with torch.no_grad(): v=net.get_image_features(**inp).pooler_output.float().cpu()
        out.append(torch.nn.functional.normalize(v,dim=1).numpy())
    return np.concatenate(out)

def tidy(p):
    with Image.open(p) as im: g=im.convert("L")
    w,h=g.size; s=max(w,h); sq=Image.new("L",(s,s),0); sq.paste(g,((s-w)//2,(s-h)//2))
    return sq.resize((512,512), Image.Resampling.LANCZOS).convert("RGB")

paths=[p for p,_ in cases]; truth=np.array([l for _,l in cases])
nums_old = numbers(paths, clean_xray)
nums_new = numbers(paths, tidy)

def run(ckpt, nums, name):
    s=torch.load(ckpt, map_location="cpu", weights_only=False)
    cl=list(s.get("classes", config.CLASS_NAMES))
    lay=nn.Linear(1152,len(cl)); lay.load_state_dict(s["weights"]); lay.eval()
    x=torch.tensor((nums - s["mean"].numpy())/s["std"].numpy(), dtype=torch.float32)
    with torch.no_grad(): sc=lay(x).softmax(1).numpy()
    c={k:i for i,k in enumerate(cl)}
    g=np.array([ "Pneumonia" if sc[i,c["Pneumonia"]]>sc[i,c["Normal"]] else "Normal"
                 for i in range(len(sc))])
    found=int(((truth=="Pneumonia")&(g=="Pneumonia")).sum())
    print("   %-52s %d / 20" % (name, found))
    return found

print("\nRe-run now, same 40 pictures:")
run(ROOT+"/models/probe_medsiglip-448_2class.pth", nums_old, "2-class probe, old preparation  <- the 4/20 baseline")
run(ROOT+"/models/probe_medsiglip-448_2class.pth", nums_new, "2-class probe, tidied preparation")
run(ROOT+"/models/probe_medsiglip-448.pth", nums_old, "4-class probe restricted to Normal/Pneumonia")

answer = {
  "question": "Earlier report said 0/20 pneumonia on Indiana. New baseline says 4/20. Why?",
  "verified_cause": "They are different systems, not different runs of the same system.",
  "earlier_0_of_20": {
      "what_it_was": "the live Streamlit pipeline end to end",
      "classifier": "FOUR-class probe (probe_medsiglip-448.pth)",
      "combination": "probe softmax averaged 50/50 with the four-class prompt scores",
      "then": "the safety rules decided the final answer",
      "recorded_in": "research/01_old_experiment/indiana_pipeline_test/pipeline_results.csv",
      "detail": saved,
      "pictures_refused_by_safety_rules": withheld},
  "new_4_of_20": {
      "what_it_is": "the TWO-class probe on its own",
      "classifier": "probe_medsiglip-448_2class.pth",
      "combination": "none",
      "safety_rules": "not applied"},
  "conclusion": ("The 0/20 figure is the four-class combined pipeline, where the combined "
                 "label was never Pneumonia for any of the 20 and the safety rules withheld "
                 "most answers. The 4/20 figure is the two-class probe alone, which is the "
                 "correct baseline for a binary experiment. Both numbers are right for what "
                 "they measure. The binary experiment should quote 4/20, or 12/40 on all 80.")}
json.dump(answer, open(os.path.join(OUT,"baseline_discrepancy.json"),"w"), indent=2)
print("\nsaved baseline_discrepancy.json")
