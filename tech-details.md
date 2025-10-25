### Project overview

- Purpose: Detect and mask personally identifiable information (PII) in text using a token classification model trained on a large synthetic PII dataset.
- Core components:
    - Training pipeline in `hf_model_train.ipynb`
    - Inference and masking in `test_pii_model.py`
    - Dataset in `PII43k.csv`
    - Saved artifacts in `pii_model_ai4privacy/` (checkpoints) and `pii_model_final/` (final model + mappings)
   

### Data

- Source: ai4privacy-style 43k synthetic dataset stored locally as `PII43k.csv`.
- Columns used:
    - `Filled Template`: full original sentence
    - `Tokenised Filled Template`: tokenized list (WordPiece-like, e.g., `rolf`, `##son`)
    - `Tokens`: BIO-style labels aligned to tokenized words/subwords (e.g., `B-FULLNAME`, `I-FULLNAME`, `O`)
- Parsing:
    - `hf_model_train.ipynb` reads CSV with `csv.DictReader`, validates exact schema, and uses `ast.literal_eval` to convert serialized lists into Python lists.
    - Invalid rows or mismatched lengths are skipped; parsed samples contain `tokens`, `labels`, and `text`.
   

### Labels and mappings

- Labels are deduplicated to build `label_list` (93 classes, `O` + many B-/I- tags), with `label2id` and `id2label` created accordingly.
- These mappings are saved alongside the final model as `pii_model_final/label_mappings.json` and are used at inference time by `test_pii_model.py`.
   

### Tokenization and label alignment

- Tokenization: `AutoTokenizer` with `is_split_into_words=True`.
- Alignment fix (critical): continuation subwords are labeled with `I-<ENTITY>` instead of being ignored. This teaches span continuity and materially improves multi-token entity recognition (names, IDs, emails, addresses).
   

### Model and device support

- Base: `distilbert-base-uncased` by default; notebook is set up to resume from latest checkpoint or `pii_model_final` when present to retain prior learning.
- Apple Silicon (M3/MPS): Both notebook and test script prefer `mps` if available, else `cuda`, else `cpu`. This allows training/inference on MacBook Pro M3.
   

### Training configuration

- Framework: Hugging Face `Trainer`.
- Data split: 80/20 train/validation.
- Data collator: `DataCollatorForTokenClassification`.
- Metrics: `seqeval` overall precision/recall/F1/accuracy with optional per-entity F1 surfacing.
- TrainingArguments (tuned for M3):
    - `num_train_epochs=6`
    - `learning_rate=3e-5`
    - `per_device_train_batch_size=16` on MPS (8 on non-MPS)
    - `per_device_eval_batch_size=32` on MPS (16 on non-MPS)
    - Cosine LR schedule with `warmup_ratio=0.1`
    - `weight_decay=0.01`
    - `gradient_accumulation_steps=1`
    - `eval_strategy="epoch"`, `save_strategy="epoch"`
    - `load_best_model_at_end=True`, `metric_for_best_model="f1"`
    - `fp16` only on CUDA; `bf16=False` for MPS stability
- Checkpoint resume:
    - STEP 6: loads tokenizer/model from latest `./pii_model_ai4privacy/checkpoint-*` or from `./pii_model_final` if present; else from the base model.
    - STEP 9: resumes trainer with `resume_from_checkpoint` if a checkpoint exists.
   

### Evaluation and saving

- After training, `trainer.evaluate()` reports validation metrics.
- Final model and tokenizer are saved to `pii_model_final/`.
- Label mappings are saved to `pii_model_final/label_mappings.json` for inference consistency.
   

### Inference and masking pipeline (`test_pii_model.py`)

- Loads tokenizer/model and `label_mappings.json`.
- Device selection mirrors notebook (MPS/CUDA/CPU).
- Detection:
    - Tokenizes with `return_offsets_mapping=True`.
    - Uses argmax logits to get token labels and reconstructs character-level spans by merging contiguous B-/I- tokens of the same entity type.
    - Robust handling of offsets from the tokenizer (tuples or lists) and special tokens/empty spans.
- Masking:
    - Sorts entities by start index and replaces spans in reverse order with tags like `[FULLNAME_1]`, storing a `replacements` dict.
    - Working examples include names, emails, phone numbers, addresses, IDs, credit cards, and SSNs.
- CLI behavior:
    - Non-interactive safe: interactive prompt only appears when stdin is a TTY. No EOF errors in CI/piped runs.
   

### How to run

- Environment (example):

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu
pip install transformers datasets evaluate ipywidgets jupyter tqdm
# For MPS, install torch from PyPI (>=2.0) and ensure macOS + Apple Silicon
```

- Train:
    - Open `hf_model_train.ipynb` in Jupyter and run all cells.
    - It will resume from the latest checkpoint if available and save the best model to `pii_model_final/`.
- Test:

```bash
python3 test_pii_model.py
```

  - Runs predefined test cases and optionally interactive testing in a terminal session.
 

### Directory and artifacts

- `PII43k.csv`: Dataset
- `hf_model_train.ipynb`: Full training pipeline (data load, parsing, mapping, tokenization, training, evaluation, saving, resume support)
- `test_pii_model.py`: Inference and masking, test harness
- `pii_model_ai4privacy/`: Training output directory with checkpoints (`checkpoint-*`)
- `pii_model_final/`: Final model (`config.json`, `pytorch_model.bin`/shards), tokenizer, `label_mappings.json`
   

### Improvements made and expected impact

- Subword alignment fix to use I-tags improves span integrity, reducing partial detections and increasing recall on multi-token entities.
- Character-offset reconstruction ensures accurate masking positions and multi-word entity merging.
- Training schedule and batch size tuned for M3 with MPS acceleration; longer training and better LR schedule should lift F1.
- Robust checkpoint resume preserves prior gains while incorporating fixes.
   

### Known considerations

- Class imbalance: many `O` tokens vs PII labels; consider focal loss or class-weighting if certain entity types underperform.
- Dataset noise: some rows contain odd labelings (e.g., `Suite` as CITY). Further filtering/cleaning can improve precision.
- Base model: DistilBERT is efficient; `roberta-base` or `bert-base-cased` can further improve accuracy if you can afford the cost.
- Regex-assisted post-processing can be used to normalize/validate certain entities (emails, credit cards, SSNs) to reduce false positives/negatives.
   

### Validation and monitoring

- Watch overall and per-entity F1 to identify weak classes.
- Save confusion or error analyses by comparing predicted vs true BIO spans (optionally export via a small evaluation script).
- Keep an eye on warnings:
    - MPS: `pin_memory` not supported warning is harmless.
    - Trainer resume: if batch size differs from checkpoint, the trainer warns; it still resumes weights/optimizer correctly.
   

### Next steps

- Optionally switch to `roberta-base` and train with the same notebook settings.
- Add early stopping on validation F1.
- Add a CRF head to enforce BIO constraints if span consistency still lags.
- Add unit tests for span stitching and masking to prevent regressions.
- Add a small CLI/REST wrapper for batch redaction workflows.
   
  If you want, I can prepare a minimal evaluation script to compute span-level precision/recall/F1 on the validation set outside the Trainer and produce a per-entity report.
