"""Verify or finish the protected NIH evaluation with the frozen MedSigLIP cutoff."""

import json

from training.assert_nih_splits import check_splits
from training.dev_frozen_auc import METHOD, RESAMPLES
from training.score_frozen_nih import (
    CSV_FIELDS, MANIFESTS, OUT, SEED, atomic_json, digest, read_csv, score_cases, write_csv,
)
from training.validate_frozen_thresholds import evaluate_scores, verify_report, verify_thresholds


def main():
    frozen = verify_thresholds()
    output = OUT / "step6_final_test.json"
    if output.exists():
        print(json.dumps(verify_report("final_test", output), indent=2))
        return

    validation_path = OUT / "step4_validation.json"
    verify_report("validation", validation_path)
    check_splits(MANIFESTS)
    manifest = MANIFESTS / "final_test.csv"
    protocol = {
        "step": 6, "thresholds_sha256": digest(OUT / "thresholds.json"),
        "final_manifest_sha256": digest(manifest),
        "step1_protocol_sha256": digest(OUT / "step1_protocol.json"),
        "validation_report_sha256": digest(validation_path),
        "seed": SEED, "bootstrap_resamples": RESAMPLES,
    }
    protocol_path = OUT / "step6_protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Final protocol changed"
    else:
        atomic_json(protocol_path, protocol)

    scores = OUT / "final_test_scores.csv"
    if not scores.exists():
        write_csv(scores, score_cases("final_test", read_csv(manifest)), CSV_FIELDS)
    result = evaluate_scores("final_test", frozen["methods"][METHOD]["threshold"])
    report = {
        "stage": 6, "split": "final_test", "n": result["n"], "methods": {METHOD: result},
        "seed": SEED, "bootstrap_resamples": RESAMPLES, "nonfinite_scores": 0,
        "thresholds_sha256": protocol["thresholds_sha256"], "scores_sha256": digest(scores),
        "predictions_sha256": digest(OUT / "final_test_predictions.csv"), "retuning": False,
        "limitations": "This set was used in earlier project experiments. The final cutoff was frozen on development data.",
    }
    atomic_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
