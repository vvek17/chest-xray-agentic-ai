# 02. Finding the cause (paper Section V)

**Question.** Why did a probe with 95.63% internal accuracy score 6.5% on outside NIH images?

**Answer.** It was a shortcut. Each class came largely from its own source collection, so file format, size and acquisition style travelled with the label. The probe learned the source as well as the disease.

## Evidence

| Check | Result | Where |
|---|---|---|
| Metadata-only baseline on the original pool: file size, width, height and format, with no image model | 98.0% balanced accuracy | [first_rebuild_with_leak/findings.md](first_rebuild_with_leak/findings.md) |
| File formats in the original test partition | All 581 Pneumonia images were JPEG, all 583 TB images were PNG | [original_pool_audit/](original_pool_audit/) |
| Leak in the first rebuild | 114 mixed and 239 control training images overlapped earlier test data | [first_rebuild_with_leak/findings.md](first_rebuild_with_leak/findings.md) |
| Metadata baseline after the corrected rebuild | 0.710 on original files, 0.570 after reformatting | [../03_medsiglip_model/gate_results.json](../03_medsiglip_model/gate_results.json) |

## What is in this folder

| Folder | Contents |
|---|---|
| [original_pool_audit/](original_pool_audit/) | Inventory of all 15,600 images: formats, sizes, duplicates and load failures |
| [first_rebuild_with_leak/](first_rebuild_with_leak/) | The first two-source rebuild. It was discarded because of the leak, and it is kept as the record. |
| [pneumonia_external_investigation/](pneumonia_external_investigation/) | Why both models missed most Indiana pneumonia images |
| [pneumonia_prediction_trace/](pneumonia_prediction_trace/) | A two-image walkthrough of each model's answer, with occlusion maps |

## Code used

- [training/audit_original_pool.py](../../training/audit_original_pool.py) wrote `original_pool_audit/`.
- [training/create_new_distribution.py](../../training/create_new_distribution.py) and [training/assert_new_distribution.py](../../training/assert_new_distribution.py) built and checked the new data copies.
- `first_rebuild_with_leak/scripts/` and the `.py` files inside the two investigation folders are the experiment scripts.

## How to rerun

```sh
python -m training.audit_original_pool
```

The audit only reads the original images in `../Chest_X-ray/` and writes the inventory.
