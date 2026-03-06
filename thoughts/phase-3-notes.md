# Phase 3: Implementation Notes

## What Was Built

### Source Files
- `src/data.py` — Data loading, tokenization, subword label alignment. Uses `tner/bc5cdr` with batched `dataset.map()`. 5 BIO labels with exact ID mapping from dataset.
- `src/model.py` — Model loading, training config, and full inference pipeline. Two separate tokenization paths: `is_split_into_words=True` for training, raw text + `return_offsets_mapping=True` for inference. BIO tag decoding merges B-/I- spans into entities with character offsets and mean confidence.
- `src/evaluate.py` — Test set evaluation via Trainer.predict, error categorization (FN/FP/type/boundary), length-accuracy analysis, confidence analysis.

### Notebooks
- `01_data_exploration.ipynb` — Dataset loading, raw examples, entity distribution charts, entity length histograms, subword alignment sanity check
- `02_train_ner.ipynb` — Full training pipeline with compute_metrics, training curves (loss + F1), model saving, 5-example sanity predictions
- `03_evaluation.ipynb` — Full test set P/R/F1, per-type breakdown, baseline comparison table, error categorization, 3 analysis plots (error types, length vs accuracy, confidence distribution), metrics.json export
- `04_demo.ipynb` — displacy visualization on 3 BC5CDR examples + 5 PA notes, domain transfer F1 comparison, failure mode analysis, "Closing the Gap" discussion

### Data & Config
- `data/synthetic_pa_notes.json` — 5 PA notes covering diabetes/GLP-1, oncology/immunotherapy, cardiology/PCSK9, rheumatology/biologic, orthopedic/imaging. All character offsets verified correct.
- `requirements.txt` — Pinned dependencies for reproducibility
- `README.md` — Full README with Mermaid architecture diagram, results tables, quick start, tech stack

## Decisions Made
1. Used `processing_class=tokenizer` in Trainer (not deprecated `tokenizer=` param) for transformers 5.x compatibility
2. metric_for_best_model="f1" matches compute_metrics return key exactly
3. Confidence per entity = mean of constituent token softmax probabilities
4. PA note character offsets auto-corrected via script (initial manual offsets had errors)
5. Error categorization uses token-level overlap to distinguish boundary errors from type errors
