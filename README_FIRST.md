# Tarjama AI — Colab T4 stage 1

This starter prepares a new training-only SentencePiece tokenizer from the expanded 48,905-pair OPUS-100 training snapshot, creates equal-size basic/curated training cohorts, and tests GRU training on CUDA. It does **not** train the full models yet. It does not open the official test data.

## On your Windows laptop

1. Extract `tarjama_colab_starter.zip` into your existing `C:\Users\Jana Ehab\Downloads\tarjama-ai` directory, allowing the **three scripts** (`make_colab_bundle.py`, `prepare_50k.py`, and `train_gru_gpu.py`) to be added. Keep your existing `gru_model.py` intact.
2. In PowerShell with `.venv` active, run `python make_colab_bundle.py` from the `tarjama-ai` directory. This creates `tarjama_colab_bundle.zip` from **your** expanded corpus and local source files. The packaging script checks the training data's SHA-256 against the original expansion report.
3. In Google Drive, create a folder named `TarjamaAI` inside My Drive and upload `tarjama_colab_bundle.zip` into it. Do not upload `.venv` or your entire project folder.
4. In Colab, open the included `Tarjama_GPU_Stage1.ipynb` notebook using File → Upload notebook, then run the cells from top to bottom. Keep the GPU runtime enabled.

## What the notebook does

- Mounts Google Drive and extracts the bundle into local Colab storage (`/content/tarjama-ai`) for faster reads.
- Verifies access to the T4 GPU through an actual CUDA tensor operation.
- Installs SentencePiece and trains a **shared ~8,000-token Unigram vocabulary** on the 48,905 training pairs only.
- Creates length-compatible 64-token cohorts (`train_basic_64`, `train_basic_matched_64`, `train_curated_64`) and a validation view using the **new tokenizer**. Official validation references are never used for tokenizer fitting.
- Saves tokenizer + preparation report to Drive and runs a 512-train/128-validation-pair, one-epoch GPU smoke experiment. Checkpoints and metrics are saved into Drive.

The 64-token cap is a compute constraint, *not* a translation-quality label. The curated variant removes the training examples flagged for extreme character-length ratios, not the ones flagged just because they are long. The baseline is random-sampled to the same pair count for an eventual controlled experiment. The validation split remains separate.

## Important limitations

- This is an engineering smoke experiment, **not** a translation-quality benchmark. Teacher-forced validation accuracy is not BLEU/chrF.
- Running more epochs does not guarantee generalization. We will assess the benchmark and throughput before determining the training budget.
- Colab free instances can disconnect or reach quota limits. Keep checkpoints, the tokenizer, and the source archive in Drive. Exact mid-epoch training resume isn't implemented in the starter.
- Do not publish the complete OPUS-100 training subset until its underlying source licenses and redistribution permissions have been checked.
