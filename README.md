# Fine-tuning DeepSeek-OCR for Vietnamese Handwriting

QLoRA fine-tuning of [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR) (3B MoE vision-language model) on the UIT-HWDB-line handwritten Vietnamese dataset, plus an evaluation pipeline that compares the zero-shot baseline against the fine-tuned model using CER and WER.

Course project for *Introduction to Natural Language Processing* (Assignment 02). The full write-up is in [`Report.pdf`](Report.pdf).

## Results

Evaluated on 200 held-out handwritten lines that were never used for training or validation.

| Metric                      | Baseline (zero-shot) | Fine-tuned | Change                |
| --------------------------- | -------------------- | ---------- | --------------------- |
| Average CER                 | 45.77%               | **13.66%** | -32.11 pts (70% rel.) |
| Median CER                  | 35.37%               | **8.27%**  | -27.10 pts            |
| Average WER                 | 79.29%               | **28.63%** | -50.66 pts            |
| Lines with CER = 0          | 1 (0.5%)             | 34 (17.0%) | +16.5 pts             |
| Lines with CER ≤ 0.1        | 11 (5.5%)            | 118 (59.0%) | +53.5 pts            |
| Lines with CER ≤ 0.5        | 62.5%                | 98.5%      | +36.0 pts             |

The fine-tuned model is better than the baseline on 195 of 200 lines (97.5%), equal on 3, and worse on 2.

What the baseline gets wrong: it drops or swaps Vietnamese tone marks and sometimes hallucinates unrelated English text (for example, a line of handwriting decoded as `making myself lean in that that's that's ...`). After fine-tuning, the sampled errors I inspected are mostly local substitutions of a word or a diacritic (for example `mất` for `nói`, `gán` for `gái`) rather than whole-line failures.

Full statistics (CER buckets, percentiles, threshold accuracy, improvement breakdown) are in [`evaluation/more_eval.txt`](evaluation/more_eval.txt).

## Method

| Item            | Setting                                                                    |
| --------------- | -------------------------------------------------------------------------- |
| Base model      | `unsloth/DeepSeek-OCR`, loaded in 4-bit                                    |
| Fine-tuning     | LoRA (QLoRA), rank 16, alpha 16, dropout 0                                 |
| Target modules  | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Optimizer       | `adamw_8bit`, cosine schedule, warmup ratio 0.1, weight decay 0.001        |
| Learning rate   | 1e-3                                                                       |
| Batch size      | 1 per device, gradient accumulation 8 (effective batch size 8)            |
| Epochs          | 1                                                                          |
| Precision       | fp16                                                                       |
| Prompt          | `<image>\nFree OCR. `                                                      |
| Hardware        | Kaggle, 2 × Tesla T4                                                       |
| Libraries       | Unsloth, Transformers, PEFT, TRL                                           |

Data handling:

- Source: UIT-HWDB-line, about 7K labelled training lines and a separate test split.
- Images taller than 760 px are filtered out as outliers before training.
- The training split is divided 90% train / 10% validation (`random_state=42`).
- Only the answer tokens contribute to the loss; prompt tokens are masked with `-100` in a custom data collator.

Metrics:

- **CER**: Levenshtein distance between reference and prediction divided by reference length, computed per line (and as a concatenated corpus-level figure).
- **WER**: the same at word level.
- Both use [`jiwer`](https://github.com/jitsi/jiwer).

## Repository layout

```
.
├── deepseek_ocr_3b_eval.py        # Training + inference script (exported from the Kaggle notebook)
├── deepseek-ocr-3b-eval.ipynb     # The original Kaggle notebook, with outputs
├── combine_ocr_results.py         # Merges baseline/fine-tuned predictions, computes CER/WER and statistics
├── main.py                        # Entry point that runs combine_ocr_results on the CSVs in evaluation/
├── evaluation/
│   ├── ocr_baseline_results_comparison.csv    # Ground truth + baseline prediction per line
│   ├── ocr_finetuned_results_comparison.csv   # Ground truth + fine-tuned prediction per line
│   ├── ocr_combined_results_with_cer.csv      # Both predictions side by side, with per-line CER/WER
│   └── more_eval.txt                          # Printed statistics report
├── data/UIT_HWDB_line/            # Dataset (train_data/<id>/*.jpg + label.json, test_data/...)
└── Report.pdf                     # Full project report
```

## Reproducing

### 1. Re-run the evaluation on the saved predictions

This needs no GPU. It recomputes every number in the results table from the CSV files in `evaluation/`.

```bash
# Python 3.13+
uv sync            # or: pip install jiwer pandas
python main.py
```

### 2. Re-run training and inference

Training was done on Kaggle; the script is written for that environment.

1. Upload the UIT-HWDB-line dataset to Kaggle and attach it to a notebook with a GPU (T4 × 2).
2. Open `deepseek-ocr-3b-eval.ipynb`, or paste in `deepseek_ocr_3b_eval.py`.
3. Check that `root` (near the top of the script) points to your dataset path. It is currently `/kaggle/input/uit-hwdb-line/data/UIT_HWDB_line`.
4. Run all cells. The script evaluates the zero-shot baseline first, then trains, then evaluates the fine-tuned model, writing the two CSVs that `main.py` consumes.

Main dependencies installed in the notebook: `unsloth`, `transformers==4.56.2`, `trl==0.22.2`, `peft`, `bitsandbytes`, `datasets`, `jiwer`, `scikit-learn`, `einops`, `addict`, `easydict`.

## Dataset

UIT-HWDB (unconstrained Vietnamese handwriting database), line-level version. Each folder holds line images and a `label.json` mapping filenames to transcriptions, for example:

```json
{ "1.jpg": "KHÁI QUÁT VỀ BIỂN ĐẢO VIỆT NAM" }
```

Please obtain the dataset from its original authors and follow their license; it is not redistributed here.

## Limitations

- A CER of 13.66% is still too high for production OCR, where the usual target is below 5%. About 1% of lines are still almost fully wrong.
- Only 1 epoch was run with a single hyperparameter configuration. No learning-rate or rank sweep was done, so the numbers are probably not the best this setup can reach.
- The model was trained and tested on one dataset, so generalization to other handwriting collections or to printed documents is untested.
- Evaluation covers 200 lines, so small differences between configurations would not be statistically meaningful.

## Acknowledgements

- [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR) for the base model.
- [Unsloth](https://github.com/unslothai/unsloth) for memory-efficient fine-tuning.
- The UIT-HWDB authors for the dataset.
