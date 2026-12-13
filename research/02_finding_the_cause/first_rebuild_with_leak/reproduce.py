# ============================================================
# How to run this whole experiment again from scratch.
#
# Run it from the project folder:
#     ../.venv/bin/python -B research/02_finding_the_cause/first_rebuild_with_leak/reproduce.py
#
# It does five things, in this order:
#   1. choose the 2,700 pictures      -> cohort_selection.csv
#   2. download the NIH pictures      -> a temporary folder
#   3. tidy every picture             -> Chest_X-ray_Multisource/
#   4. run the three gates            -> gate_results.json
#   5. train and test the probes      -> results.csv
#
# Nothing in the original dataset, the saved models, the prompts
# or the Streamlit app is changed. Everything new is written
# either here or into Chest_X-ray_Multisource/.
# ============================================================
import os, subprocess, sys

HERE    = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))          # .../chest-xray-pneumonia
DESKTOP = os.path.dirname(PROJECT)                        # .../Alzaimer-AgenticAI
PYTHON  = os.path.join(DESKTOP, ".venv", "bin", "python")
SCRIPTS = os.path.join(HERE, "scripts")
NEW_PICTURES = os.path.join(DESKTOP, "Chest_X-ray_Multisource")
NIH_TEMP = os.path.join(HERE, "nih_download", "images")

STEPS = [
    ("choose the pictures",
     [PYTHON, "-I", os.path.join(SCRIPTS, "choose_pictures.py")]),

    ("add extra Guangzhou pictures for the control probe",
     [PYTHON, "-I", os.path.join(SCRIPTS, "add_control_images.py")]),

    ("download the NIH pictures (about 42 GB passes through, kept: 1,000 images)",
     ["bash", os.path.join(SCRIPTS, "get_nih.sh")]),

    ("tidy every picture to grey 512x512 PNG",
     [PYTHON, "-I", os.path.join(SCRIPTS, "make_images.py"),
      os.path.join(HERE, "cohort_selection.csv"), NIH_TEMP, NEW_PICTURES,
      os.path.join(HERE, "dataset_manifest.csv")]),

    ("run gate A, gate B and gate C",
     [PYTHON, "-I", os.path.join(SCRIPTS, "run_gates.py"),
      os.path.join(HERE, "dataset_manifest.csv"), HERE]),

    ("train the control probe and the multisource probe",
     [PYTHON, "-I", os.path.join(SCRIPTS, "train_probes.py"),
      os.path.join(HERE, "dataset_manifest.csv"), HERE]),

    ("test all three probes on all the test sets",
     [PYTHON, "-I", os.path.join(SCRIPTS, "evaluate.py"), HERE]),
]

for number, (description, command) in enumerate(STEPS, start=1):
    print("\n" + "=" * 70)
    print("STEP %d of %d: %s" % (number, len(STEPS), description))
    print("=" * 70, flush=True)
    finished = subprocess.run(command, cwd=PROJECT)
    if finished.returncode != 0:
        print("\nSTEP %d stopped with an error. Nothing further was run." % number)
        print("If this was gate C, that is on purpose: the data was not balanced,")
        print("so training would not have been a fair test.")
        sys.exit(finished.returncode)

print("\nAll steps finished. Read findings.md first, then results.csv.")
