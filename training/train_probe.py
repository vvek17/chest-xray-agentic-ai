"""Train and evaluate classifiers on frozen MedSigLIP image embeddings.

Run with python -m training.train_probe. Uses cached embeddings when present.
"""

import argparse
import sys
from pathlib import Path

# Let the VS Code Run button find the project folders
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import copy

import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score
from transformers import AutoModel, AutoProcessor

from backend import config

IMAGE_TYPES = [".png", ".jpg", ".jpeg"]
BATCH_SIZE = 32


def number_type():
    return torch.float32 if config.DEVICE == "cpu" else torch.float16


def load_medsiglip():
    """Load the frozen MedSigLIP backbone and processor."""
    print(f"Loading {config.MEDSIGLIP_NAME} ...")
    processor = AutoProcessor.from_pretrained(config.MEDSIGLIP_NAME)
    model = AutoModel.from_pretrained(config.MEDSIGLIP_NAME, dtype=number_type())
    model = model.to(config.DEVICE)
    model.eval()
    return processor, model


def list_images(folder):
    """Return a list of (path, label number) for one split folder."""
    images = []
    for label, disease in enumerate(config.CLASS_NAMES):
        # Map each disease to its numerical label.
        for path in sorted((folder / disease).iterdir()):
            if path.suffix.lower() in IMAGE_TYPES:
                images.append((path, label))
    return images


def make_embeddings(folder, processor, model):
    """Give every X-ray in a folder to MedSigLIP. Return the numbers and the labels."""
    images = list_images(folder)
    all_embeddings = []
    all_labels = []

    with torch.no_grad():   # no learning
        for start in range(0, len(images), BATCH_SIZE):
            batch = images[start:start + BATCH_SIZE]

            photos = []
            for path, label in batch:
                photos.append(Image.open(path).convert("RGB"))
                all_labels.append(label)

            inputs = processor(images=photos, return_tensors="pt").to(config.DEVICE, number_type())

            embeddings = model.get_image_features(**inputs).pooler_output
            all_embeddings.append(embeddings.float().cpu())

            print(f"  {folder.name}: {min(start + BATCH_SIZE, len(images))} / {len(images)}", end="\r")

    print()
    return torch.cat(all_embeddings), torch.tensor(all_labels)


def get_embeddings(split, processor, model):
    """Load saved embeddings if we have them, else make them and save them."""
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # The file name includes the model name, so each model has its own saved numbers.
    model_short_name = config.MEDSIGLIP_NAME.split("/")[-1]
    save_path = config.FEATURES_DIR / f"{model_short_name}_{split}.pt"

    if save_path.exists():
        print(f"Using saved embeddings: {save_path.name}")
        saved = torch.load(save_path)
        return saved["embeddings"], saved["labels"]

    print(f"Making embeddings for {split} ...")
    embeddings, labels = make_embeddings(config.CLEAN_DIR / split, processor, model)
    torch.save({"embeddings": embeddings, "labels": labels}, save_path)
    return embeddings, labels


# ============================================================
# STEP 3: Print the results
# ============================================================
def print_results(title, true_labels, predicted_labels):
    """Print the accuracy for each disease and the confusion matrix."""
    n = config.NUM_CLASSES
    names = config.CLASS_NAMES

    # confusion[true][predicted] = how many photos
    confusion = []
    for i in range(n):
        confusion.append([0] * n)
    for true, predicted in zip(true_labels, predicted_labels):
        confusion[int(true)][int(predicted)] += 1

    print()
    print(title)
    total_correct = 0
    total_photos = 0
    for i in range(n):
        correct = confusion[i][i]
        total = sum(confusion[i])
        total_correct += correct
        total_photos += total
        print(f"  {names[i]:<13} {correct:>4} / {total:<4} correct ({correct / total:.1%})")
    print(f"  {'ALL':<13} {total_correct / total_photos:.2%}")

    print()
    print("  Confusion matrix (rows = TRUE disease, columns = PREDICTED disease)")
    header = f"  {'':<13}"
    for name in names:
        header += f"{name:>14}"
    print(header)
    for i in range(n):
        row = f"  {names[i]:<13}"
        for j in range(n):
            row += f"{confusion[i][j]:>14}"
        print(row)


# ============================================================
# STEP 2c: Linear probe trained with epochs (like train.py)
# Only this small layer learns. The big model stays frozen.
# ============================================================
def train_probe_with_epochs(train_X, train_y, val_X, val_y, activation="sigmoid"):
    """Train a linear layer for EPOCHS epochs and keep the best epoch on Validation."""
    # From numpy to PyTorch
    train_X = torch.tensor(train_X, dtype=torch.float32)
    train_y = torch.tensor(train_y, dtype=torch.long)
    val_X = torch.tensor(val_X, dtype=torch.float32)
    val_y = torch.tensor(val_y, dtype=torch.long)

    # Put all 1152 numbers on the same scale (using the Training numbers only)
    mean = train_X.mean(dim=0)
    std = train_X.std(dim=0) + 1e-6
    train_X = (train_X - mean) / std
    val_X = (val_X - mean) / std

    probe = nn.Linear(train_X.shape[1], config.NUM_CLASSES)
    if activation == "softmax":
        targets = train_y
        loss_function = nn.CrossEntropyLoss()
        probabilities = lambda logits: torch.softmax(logits, dim=1)
    else:
        targets = torch.nn.functional.one_hot(train_y, num_classes=config.NUM_CLASSES).float()
        loss_function = nn.BCEWithLogitsLoss()
        probabilities = torch.sigmoid
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.001)       # fixes the probe a little

    best_accuracy = -1.0
    best_epoch = 0
    best_weights = None

    print()
    print(f"Linear probe with epochs: training for {config.EPOCHS} epochs")
    for epoch in range(config.EPOCHS):
        # ---- Learn: go through all Training numbers in a new random order ----
        probe.train()
        order = torch.randperm(len(train_X))
        for start in range(0, len(order), 64):           # batches of 64
            batch = order[start:start + 64]
            optimizer.zero_grad()                         # 1. forget the old fixes
            guesses = probe(train_X[batch])               # 2. the probe guesses
            loss = loss_function(guesses, targets[batch])  # 3. how wrong?
            loss.backward()                               # 4. find how to fix it
            optimizer.step()                              # 5. fix it a little

        # ---- Check on Validation ----
        # The highest score still wins, exactly as before: sigmoid does not change the
        # order of the scores, so the accuracy can be compared with the old runs.
        probe.eval()
        with torch.no_grad():
            val_scores = probe(val_X)
            predicted = val_scores.argmax(dim=1)
            unsure = (probabilities(val_scores).max(dim=1).values < 0.5).float().mean().item()
        val_accuracy = (predicted == val_y).float().mean().item()

        print(f"  Epoch {epoch + 1}: validation accuracy = {val_accuracy:.2%} "
              f"(unsure: {unsure:.1%})", end="")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch + 1
            best_weights = copy.deepcopy(probe.state_dict())   # remember the best epoch
            print("  <- best so far")
        else:
            print()

    # Go back to the best epoch
    probe.load_state_dict(best_weights)
    print(f"  Best epoch: {best_epoch} ({best_accuracy:.2%})")

    # Save the best probe (and the scale numbers) for later, e.g. predict.py
    model_short_name = config.MEDSIGLIP_NAME.split("/")[-1]
    save_path = config.MODEL_DIR / f"probe_{model_short_name}.pth"
    if activation == "softmax":
        save_path = save_path.with_stem(f"{save_path.stem}_softmax")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": probe.state_dict(), "mean": mean, "std": std,
                "model_name": config.MEDSIGLIP_NAME, "best_epoch": best_epoch, "activation": activation}, save_path)
    print(f"  Saved: {save_path}")

    return probe, mean, std


def probe_predict(probe, mean, std, X):
    """Use the trained probe to pick a disease for each row of numbers."""
    X = torch.tensor(X, dtype=torch.float32)
    X = (X - mean) / std
    with torch.no_grad():
        return probe(X).argmax(dim=1).numpy()


# ============================================================
# STEP 2d: Zero-shot (MedSigLIP only) - no training at all
# ============================================================
def zero_shot_predict(processor, model, image_X):
    """Compare each X-ray with one sentence per disease, and pick the closest sentence."""
    sentences = []
    for disease in config.CLASS_NAMES:
        sentences.append(config.CLASS_DESCRIPTIONS[disease])

    print()
    print("Zero-shot sentences:")
    for disease, sentence in zip(config.CLASS_NAMES, sentences):
        print(f"  {disease:<13} \"{sentence}\"")

    # Turn the 4 sentences into numbers (the same kind of numbers as the images)
    text_inputs = processor(text=sentences, padding="max_length", return_tensors="pt").to(config.DEVICE)
    with torch.no_grad():
        text_X = model.get_text_features(**text_inputs).pooler_output.float().cpu()
    text_X = torch.nn.functional.normalize(text_X, dim=1)

    # How similar is each X-ray to each sentence? (higher = more similar)
    image_X = torch.tensor(image_X, dtype=torch.float32)     # already normalized in main()
    similarity = image_X @ text_X.T                          # one row per X-ray, one column per disease
    return similarity.argmax(dim=1).numpy()                  # the most similar sentence wins


def accuracy(true_labels, predicted_labels):
    correct = 0
    for true, predicted in zip(true_labels, predicted_labels):
        if int(true) == int(predicted):
            correct += 1
    return correct / len(true_labels)


# ============================================================
# Run everything
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=("sigmoid", "softmax"), default="sigmoid")
    activation = parser.parse_args().activation
    torch.manual_seed(config.SEED)

    # ---- Step 1: embeddings for the 3 parts ----
    processor, model = load_medsiglip()
    train_X, train_y = get_embeddings("Training", processor, model)
    val_X, val_y = get_embeddings("Validation", processor, model)
    test_X, test_y = get_embeddings("Testing", processor, model)
    print(f"Each X-ray is now {train_X.shape[1]} numbers.")

    # Make every embedding the same "length", so k-NN compares directions
    train_X = torch.nn.functional.normalize(train_X, dim=1).numpy()
    val_X = torch.nn.functional.normalize(val_X, dim=1).numpy()
    test_X = torch.nn.functional.normalize(test_X, dim=1).numpy()
    train_y = train_y.numpy()
    val_y = val_y.numpy()
    test_y = test_y.numpy()

    # ---- Step 2a: k-NN ----
    # Try a few values of k on Validation, and keep the best one.
    print()
    print("k-NN: choosing k on the Validation X-rays")
    best_k = None
    best_val_accuracy = 0
    for k in [1, 5, 10, 20, 50]:
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        knn.fit(train_X, train_y)
        val_accuracy = accuracy(val_y, knn.predict(val_X))
        print(f"  k = {k:<3} validation accuracy = {val_accuracy:.2%}")
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_k = k
    print(f"  Best k = {best_k}")

    knn = KNeighborsClassifier(n_neighbors=best_k, metric="cosine")
    knn.fit(train_X, train_y)
    print_results(f"k-NN (k = {best_k}): TEST RESULTS", test_y, knn.predict(test_X))

    # ---- Step 2b: Linear probe (logistic regression) ----
    scaler = StandardScaler()                      # put all 1152 numbers on the same scale
    train_scaled = scaler.fit_transform(train_X)
    val_scaled = scaler.transform(val_X)
    test_scaled = scaler.transform(test_X)

    probe = LogisticRegression(max_iter=3000)
    probe.fit(train_scaled, train_y)

    print()
    print(f"Linear probe: validation accuracy = {accuracy(val_y, probe.predict(val_scaled)):.2%}")
    print_results("Linear probe: TEST RESULTS", test_y, probe.predict(test_scaled))

    # ---- Step 2c: Linear probe with epochs, keep the best epoch ----
    epoch_probe, mean, std = train_probe_with_epochs(train_X, train_y, val_X, val_y, activation)
    print_results("Linear probe with epochs (best epoch): TEST RESULTS",
                  test_y, probe_predict(epoch_probe, mean, std, test_X))

    # ---- Step 2d: Zero-shot (only MedSigLIP understands words) ----
    print_results("Zero-shot (no training at all): TEST RESULTS",
                  test_y, zero_shot_predict(processor, model, test_X))


if __name__ == "__main__":
    main()
