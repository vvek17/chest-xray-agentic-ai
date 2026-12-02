from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Original data (complete dataset, 15,600 images; we never change it)
RAW_DIR = PROJECT_ROOT.parent / "Chest_X-ray"

# Clean copy made by training/data_check.py (the model uses this one)
CLEAN_DIR = PROJECT_ROOT / "data" / "processed"

SPLITS = ["Training", "Validation", "Testing"]
TRAIN_DIR = CLEAN_DIR / "Training"
VAL_DIR = CLEAN_DIR / "Validation"
TEST_DIR = CLEAN_DIR / "Testing"

MODEL_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
LOGS_DIR = PROJECT_ROOT / "outputs" / "logs"

MEDSIGLIP_NAME = "google/medsiglip-448"

# ============================================================
# Upload safety rules (used by backend/xray_check.py, the web page and the tests)
# Chosen on the Validation set, confirmed once on the Testing set.
# ============================================================
SUPPORTED_LABELS = ["Normal", "Pneumonia"]   # the only answers the system may give

# Check 1: similarity to the training chest X-rays (0 to 1). Below this -> rejected.
# Validation X-rays: lowest 0.44. Non-X-ray screenshots: highest 0.42.
XRAY_SIMILARITY_LIMIT = 0.43

# Check 2: probability (4-class model) that the X-ray belongs to a class we do NOT support.
# At or above this -> needs review. 0.20 cut unsupported X-rays that got an answer
# from 1.9% to 0.6% (Validation) and from 3.2% to 1.3% (Testing).
OUT_OF_SCOPE_LIMIT = 0.20

# Check 3: confidence of the 2-class model. Below this -> needs review.
# 0.80 vs 0.90 gave the same error rate on Validation (1 wrong answer in ~930),
# and 0.90 rejected more good X-rays, so 0.80 is used. The model is well
# calibrated on Normal/Pneumonia X-rays (ECE 0.004 on Validation).
CONFIDENCE_LIMIT = 0.80

# Zero-shot (MedSigLIP only): the sentence used for each disease
CLASS_DESCRIPTIONS = {
    "Covid-19": "a chest x-ray showing covid-19 pneumonia",
    "Normal": "a normal chest x-ray",
    "Pneumonia": "a chest x-ray showing pneumonia",
    "Tuberculosis": "a chest x-ray showing tuberculosis",
}
FEATURES_DIR = PROJECT_ROOT / "outputs" / "features"   # saved MedSigLIP embeddings

# The 4 diseases (folder names, in A-B-C order)
CLASS_NAMES = ["Covid-19", "Normal", "Pneumonia", "Tuberculosis"]
NUM_CLASSES = len(CLASS_NAMES)

# The dataset is already split into Training, Validation and Testing folders,
# so we use those folders as they are.

# Data Augmentation
BRIGHTNESS = (0.64, 1.37) # (MIN, MAX)
CONTRAST   = (0.64, 1.37) # (MIN, MAX)


# Model Training
IMAGE_SIZE = 224
# MEAN = the average color of all those photos
# Red: 0.485, Green: 0.456, Blue: 0.406
# STD = how much the colors change from photo to photo
# Red: 0.229, Green: 0.224, Blue: 0.225
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001
SEED = 42
NUM_WORKERS = 2

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
