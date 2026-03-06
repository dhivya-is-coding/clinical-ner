# Phase 4: Validation Report

## Automated Checks (All Passed)

| Check | Status |
|-------|--------|
| Label mappings match dataset (0:O, 1:B-Chemical, 2:B-Disease, 3:I-Disease, 4:I-Chemical) | PASS |
| 5 synthetic PA notes covering all 5 scenarios | PASS |
| All PA note character offsets verified correct | PASS |
| 01_data_exploration.ipynb — 15 cells | PASS |
| 02_train_ner.ipynb — 14 cells | PASS |
| 03_evaluation.ipynb — 13 cells | PASS |
| 04_demo.ipynb — 14 cells | PASS |
| data.py has load_bc5cdr, tokenize_and_align_labels, prepare_datasets | PASS |
| model.py has load_model, load_tokenizer, get_training_args, predict_entities, _decode_bio_tags, format_for_displacy | PASS |
| evaluate.py has run_evaluation, get_entity_spans_from_bio, categorize_errors, collect_all_errors, compute_length_accuracy, compute_confidence_data | PASS |
| README has all 7 required sections + Mermaid diagram + Colab badge | PASS |
| requirements.txt has all 8 dependencies | PASS |
| All 10 expected files present | PASS |

## Acceptance Criteria by Phase

### Phase 1: Data Pipeline
- [x] `load_bc5cdr()` loads `tner/bc5cdr` dataset
- [x] `tokenize_and_align_labels` handles batched input, aligns first subword → true label, continuation → -100, special tokens → -100
- [x] Sanity check cell prints 3 examples with side-by-side token-label alignment
- [x] Entity distribution chart cell present (Chemical + Disease counts)
- [x] Entity length distribution histogram cell present
- [x] `prepare_datasets` uses `batched=True` and removes original columns

### Phase 2: Model Training
- [x] `load_model` loads BioBERT with token classification head (num_labels=5)
- [x] Training args match spec: lr=2e-5, epochs=3, batch=16, eval_strategy="epoch", metric_for_best_model="f1"
- [x] `compute_metrics` uses seqeval for entity-level P/R/F1, returns "f1" key matching TrainingArguments
- [x] Training curves cell plots loss + F1 per epoch
- [x] Model + tokenizer saved to results/best_model
- [x] Sanity check: 5 test examples with predicted vs true entities

### Phase 3: Evaluation
- [x] Full test set evaluation with seqeval classification_report
- [x] Per-type breakdown (Chemical + Disease separately)
- [x] Baseline comparison table (BERT, BioBERT, PubMedBERT, OpenMed)
- [x] Error categorization: false_negative, false_positive, type_error, boundary_error
- [x] 10 concrete error examples shown
- [x] 3 analysis plots: error type distribution, length vs accuracy, confidence distribution
- [x] Metrics saved to results/metrics.json

### Phase 4: Demo + Domain Transfer
- [x] `predict_entities` works on raw text via `return_offsets_mapping=True`
- [x] displacy renders with custom colors (Chemical: #aa9cfc, Disease: #fc9ce7)
- [x] 3 BC5CDR in-distribution demos
- [x] 5 synthetic PA notes covering all scenarios from spec
- [x] Domain transfer F1 comparison table (BC5CDR test vs PA notes, overall + per type)
- [x] Failure mode analysis with specific examples
- [x] "Closing the Gap" discussion section

### Phase 5: README + Polish
- [x] README: Title, Why This Matters, Architecture (Mermaid), Results table, Key Findings, Quick Start, Tech Stack, Limitations + Next Steps
- [x] Colab badge
- [x] requirements.txt with all dependencies
- [x] File structure matches spec exactly

## What Needs to Happen in Colab

The code is complete and structurally validated. The following require GPU execution in Colab:
1. Run notebook 01 to verify dataset loads and sanity check prints correctly
2. Run notebook 02 to train the model (~15 min on T4)
3. Run notebook 03 to fill in results/metrics.json with actual numbers
4. Run notebook 04 to see displacy visualizations and domain transfer results
5. Update README.md results tables with actual F1 numbers after training

## Known Limitations
- Could not run full end-to-end test locally (no torch/GPU). All validation is structural + unit-level.
- README results tables have placeholder "—" values — fill in after Colab training run.
- The `processing_class=tokenizer` in Trainer is for transformers 5.x. If Colab has 4.x, change to `tokenizer=tokenizer`.
