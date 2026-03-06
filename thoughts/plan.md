# Phase 2: Implementation Plan — Clinical NER

## Overview
4 notebooks, 3 source files, 1 README. Build in order, validate each step before moving on.

---

## Implementation Phase 1: Data Pipeline
**Files:** `src/data.py`, `notebooks/01_data_exploration.ipynb`

### src/data.py
Functions to implement:
1. `get_label_mappings()` → returns `id2label`, `label2id` dicts using the dataset's tag scheme: {0:O, 1:B-Chemical, 2:B-Disease, 3:I-Disease, 4:I-Chemical}. Also returns `label_names` list for seqeval.
2. `load_bc5cdr()` → loads `tner/bc5cdr` dataset, returns train/val/test splits
3. `tokenize_and_align_labels(examples, tokenizer)` → batch tokenization function for `dataset.map(batched=True)`:
   - Tokenize with `is_split_into_words=True, truncation=True, max_length=512`
   - Align labels: first subword → true label, continuation subwords → -100, special tokens → -100
   - Returns dict with input_ids, attention_mask, labels
   - **MUST handle batched input:** `examples["tokens"]` is a list of lists. Iterate over batch.
   - **Edge case:** Empty sentences (unlikely but defensive). Skip or handle gracefully.
   - **No padding here** — padding is handled dynamically by DataCollatorForTokenClassification at training time. This keeps preprocessing clean.
4. `prepare_datasets(tokenizer)` → orchestrator: load → tokenize via `dataset.map(batched=True, remove_columns=dataset["train"].column_names)` → return tokenized datasets. Remove original columns (tokens, tags) since they're now input_ids/attention_mask/labels.

**Note on dataset.map():** Must pass `batched=True` for efficiency. The tokenize function receives batches of examples, not single examples. The `tner/bc5cdr` column names are `tokens` and `tags` (verified in research).

### notebooks/01_data_exploration.ipynb
Cells:
1. Install deps (`!pip install transformers datasets seqeval spacy matplotlib seaborn accelerate`)
2. Load dataset, print split sizes
3. Print 3 raw examples (tokens + tags)
4. Entity distribution: count B-Chemical, B-Disease across all splits (bar chart)
5. Entity length distribution: histogram of entity spans (single-token vs multi-token)
6. Tokenize 3 examples and print side-by-side: subword tokens ↔ aligned labels (sanity check)

### Acceptance Criteria
- [ ] `load_bc5cdr()` returns 3 splits with correct row counts (5228/5330/5865)
- [ ] `tokenize_and_align_labels` produces aligned labels where: len(labels) == len(input_ids), special tokens have -100, continuation subwords have -100
- [ ] Sanity check: 3 printed examples show correct alignment (manual visual inspection)
- [ ] Exploration notebook runs end-to-end without errors
- [ ] Entity distribution chart shows both Chemical and Disease counts

---

## Implementation Phase 2: Model Training
**Files:** `src/model.py` (partial), `notebooks/02_train_ner.ipynb`

### src/model.py (training-related parts)
1. `load_model(model_name, num_labels, id2label, label2id)` → loads BioBERT with token classification head
2. `get_training_args(output_dir)` → returns TrainingArguments with spec hyperparameters

### notebooks/02_train_ner.ipynb
Cells:
1. Install deps + import
2. Load tokenized datasets (from src/data.py)
3. Load model
4. Define `compute_metrics` function (seqeval-based)
5. Create DataCollatorForTokenClassification
6. Configure TrainingArguments:
   - output_dir="./results"
   - learning_rate=2e-5
   - num_train_epochs=3
   - per_device_train_batch_size=16
   - per_device_eval_batch_size=32
   - eval_strategy="epoch"
   - save_strategy="epoch"
   - load_best_model_at_end=True
   - metric_for_best_model="f1"  (matches compute_metrics key)
   - weight_decay=0.01
   - logging_steps=50
7. Create Trainer, train
8. Plot training curves: loss per epoch, F1 per epoch (from trainer.state.log_history)
9. Save best model + tokenizer
10. Quick sanity: predict on 5 test examples, print predicted vs true entities

### Acceptance Criteria
- [ ] Model loads without errors (expected warning about new classification head)
- [ ] Training completes 3 epochs without OOM on T4 (batch_size=16)
- [ ] Validation F1 increases over epochs (not random)
- [ ] Training curves plotted (loss decreasing, F1 increasing)
- [ ] Best checkpoint saved to ./results/
- [ ] Sanity predictions on 5 examples show reasonable entity extraction

---

## Implementation Phase 3: Evaluation
**Files:** `src/evaluate.py`, `notebooks/03_evaluation.ipynb`

### src/evaluate.py
1. `run_evaluation(trainer, tokenized_test, id2label)` → uses `trainer.predict(tokenized_test)` to get predictions on the test set. Converts numeric predictions + labels back to string BIO tags (skipping -100). Returns `(true_tag_lists, pred_tag_lists)` — each is a list of lists of string tags, ready for seqeval.

2. `get_entity_spans_from_bio(tags, tokens)` → converts BIO tag sequence + token list into entity spans: `[(entity_text, entity_type, token_start_idx, token_end_idx)]`. Used for error categorization on test set (token-level indices, since test set is pre-tokenized).

3. `categorize_errors(true_entities, pred_entities)` → for each sentence, compares true vs predicted entity spans. Categories:
   - **False Negative (missed):** True entity with no overlapping prediction
   - **False Positive (hallucinated):** Predicted entity with no overlapping true entity
   - **Type Error:** Predicted entity overlaps true entity with matching boundaries but wrong type
   - **Boundary Error:** Predicted entity overlaps true entity (same type) but boundaries differ
   - Returns a dict of lists, each containing `{"tokens": [...], "true_entity": ..., "pred_entity": ..., "error_type": ...}` for displaying concrete examples.
   - **Implementation detail:** Use token index overlap to determine matches. Two entities overlap if their token index ranges intersect.

4. `compute_length_accuracy(true_tag_lists, pred_tag_lists, tokens_lists)` → for each true entity, record its token length and whether it was correctly predicted. Returns data for the "entity length vs accuracy" plot.

5. `compute_confidence_analysis(model, tokenizer, dataset, id2label)` → for each predicted entity, record its mean token confidence and whether the prediction was correct. Returns data for the "confidence distribution" plot.

### notebooks/03_evaluation.ipynb
Cells:
1. Load best model + test dataset
2. Run full test set evaluation
3. Display: overall P/R/F1, per-type breakdown (seqeval classification_report)
4. Compare to published baselines table
5. Error analysis:
   a. Collect all errors using `categorize_errors`
   b. Show 5-10 concrete error examples with context
   c. Plot: error type distribution (bar chart)
   d. Plot: entity length vs accuracy (are longer entities harder?)
   e. Plot: confidence distribution for correct vs incorrect (histogram/KDE)

### Acceptance Criteria
- [ ] Full test set P/R/F1 computed and displayed
- [ ] Per-type breakdown shows Chemical and Disease separately
- [ ] Baseline comparison table included
- [ ] At least 5 concrete error examples shown with context
- [ ] 3 error analysis plots generated (error types, length vs accuracy, confidence)
- [ ] Results saved to results/metrics.json

---

## Implementation Phase 4: Demo + Domain Transfer
**Files:** `src/model.py` (inference parts), `data/synthetic_pa_notes.json`, `notebooks/04_demo.ipynb`

### src/model.py (inference-related additions)
1. `predict_entities(text, model, tokenizer, id2label)` → end-to-end inference on raw text string:
   - Tokenize raw text with `tokenizer(text, return_offsets_mapping=True, return_tensors="pt")`
   - **Critical:** This is RAW text input, NOT `is_split_into_words=True`. Different code path from training.
   - `return_offsets_mapping=True` gives character-level (start, end) for each subword token — essential for displacy
   - Run model forward pass (in `torch.no_grad()` context)
   - Get per-token logits → `torch.softmax(logits, dim=-1)` → predicted class + confidence per token
   - Skip special tokens ([CLS], [SEP]) using offset_mapping — they have offset (0,0)
   - Decode BIO tags: merge consecutive B-X/I-X tokens into entity spans
   - For each entity span: use offset_mapping to get character-level start (from first token's start) and end (from last token's end)
   - Confidence per entity: mean of constituent token confidences (or min — mean is more stable)
   - Return list of `{"text": str, "type": str, "start": int, "end": int, "confidence": float}`

2. `decode_bio_tags(predictions, offsets, id2label)` → helper that converts per-token BIO predictions into merged entity spans. Logic:
   - Iterate through tokens. When B-X encountered, start new entity.
   - Continue entity while I-X follows (same type). If I-Y (different type) or O, end current entity.
   - For each completed entity, compute character span from offsets and mean confidence.

3. `format_for_displacy(text, entities)` → converts entity list to displacy manual format:
   ```python
   {"text": text, "ents": [{"start": e["start"], "end": e["end"], "label": e["type"]} for e in entities]}
   ```

**Key subtlety:** During training, we tokenize pre-tokenized words (`is_split_into_words=True`). During inference, we tokenize raw text. The offset_mapping approach only works with raw text tokenization. These are two separate code paths — don't mix them.

### data/synthetic_pa_notes.json
5 PA notes with ground-truth annotations. Structure:
```json
[
  {
    "id": "pa_001",
    "scenario": "Diabetes + GLP-1",
    "text": "Patient is a 58-year-old...",
    "entities": [
      {"text": "type 2 diabetes mellitus", "type": "Disease", "start": 45, "end": 69},
      {"text": "metformin", "type": "Chemical", "start": 120, "end": 129}
    ]
  }
]
```

### notebooks/04_demo.ipynb
Cells:
1. Load best model
2. Define visualization helper (displacy rendering with custom colors)
3. Demo on 3 BC5CDR test abstracts (in-distribution) — show displacy + entity list
4. Load synthetic PA notes
5. Run model on all 5 PA notes — show displacy + entity list for each
6. Domain transfer analysis:
   a. For each PA note: run `predict_entities` → get predicted entities with char spans
   b. Compare predicted entities to ground-truth annotations using span-level matching:
      - True Positive: predicted entity matches ground truth in type AND character span (exact or within 2 chars tolerance? No — strict match per seqeval convention)
      - Compute per-note and aggregate P/R/F1
   c. Build comparison table: BC5CDR test F1 vs PA notes F1 (overall + per type)
   d. Failure mode analysis with specific examples from each PA note:
      - Brand-name drugs (Ozempic, Keytruda, Repatha, Humira) — model trained on generic names in PubMed
      - Clinical abbreviations (HbA1c, BMI, BID, UTIs) — may not appear as entities in PubMed training data
      - Multi-word disease names ("type 2 diabetes mellitus", "familial hypercholesterolemia")
      - Drug + dose patterns ("metformin 1000mg BID") — does model include dose? It shouldn't per the entity definition
      - Conversational clinical language vs formal PubMed abstract style
   e. "Closing the Gap" markdown section:
      - Explain distribution shift: PubMed abstracts vs clinical PA notes
      - With domain-specific annotated data (which Cohere has at scale), fine-tune on PA text
      - Active learning approach: use model predictions as pre-annotations, human corrects
      - This is exactly Cohere's ML pipeline: clinical NLP models trained on PA data

### Acceptance Criteria
- [ ] `predict_entities` works on arbitrary raw text strings
- [ ] displacy renders entities correctly for in-distribution examples
- [ ] 5 synthetic PA notes cover all 5 scenarios from spec
- [ ] Ground-truth annotations are accurate (character offsets match text)
- [ ] Domain transfer F1 computed and compared to BC5CDR test F1
- [ ] Failure modes discussed with specific examples
- [ ] "Closing the Gap" section written

---

## Implementation Phase 5: README + Polish
**Files:** `README.md`, `requirements.txt`, `results/`

### README.md sections
1. Title + one-liner
2. "Why This Matters" (2-3 sentences, PA automation context)
3. Architecture diagram (Mermaid)
4. Results table (overall + per-type + baseline comparison)
5. Key Findings (3-4 bullets from error analysis + domain transfer)
6. Quick Start (install, train, demo)
7. Tech Stack
8. Limitations + Next Steps
9. Colab badge

### requirements.txt
Pin versions for reproducibility.

### results/
- metrics.json (final numbers)
- training_curves.png
- error_analysis.png

### Acceptance Criteria
- [ ] README has all 8 sections
- [ ] Mermaid diagram renders correctly
- [ ] Results table filled with actual numbers
- [ ] Colab badge links work
- [ ] requirements.txt matches actual dependencies
- [ ] Repo structure matches spec exactly

---

## Build Order Summary

```
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5
 Data      Train     Evaluate   Demo       README
```

Each phase depends on the previous. Do NOT start Phase N+1 until Phase N's acceptance criteria are all checked.

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| Subword alignment bugs | Print 3 examples side-by-side in Phase 1, visually verify before moving to training |
| OOM on Colab T4 | batch_size=16 is safe for BERT-base on T4 (16GB VRAM). If OOM, reduce to 8. |
| Low F1 | 3 epochs may underfit slightly. Spec says don't chase perfect F1 — honest eval matters more. |
| Character offset mapping in demo | Use `return_offsets_mapping=True` in tokenizer. Test on known strings first. |
| Metric key mismatch | compute_metrics returns "f1", TrainingArguments uses metric_for_best_model="f1". Verify match before training. |
| Colab session timeout | save_strategy="epoch" saves checkpoint each epoch. Can resume with `Trainer(resume_from_checkpoint=True)`. |
| PA notes char offset errors | Write a validation function that checks every annotation's start/end against the text string. Run before evaluation. |
| Two tokenization code paths | Training: `is_split_into_words=True`. Inference: raw text + `return_offsets_mapping`. Keep these in separate functions, clearly named. |
| seqeval version compatibility | Pin seqeval==1.2.2. Verify it installs cleanly in Colab before writing evaluation code. |

## Notebook Cross-Dependencies

The notebooks import from src/. In Colab, the src/ directory isn't on the Python path by default. Each notebook needs:
```python
import sys
sys.path.append('..')  # or the repo root
```
Or better: structure as a Colab-friendly project where notebooks `%cd` into the repo root, then `from src.data import ...` works.

**Alternative:** Clone the repo in Colab, `%cd clinical-ner/`, then imports work naturally. Add a cell at the top of each notebook:
```python
# If running in Colab:
# !git clone https://github.com/[user]/clinical-ner.git
# %cd clinical-ner
```

For local development (building the project), just run notebooks from the repo root.

## File-Level Dependency Graph

```
src/data.py          ← standalone, no internal deps
src/model.py         ← imports from src/data.py (label mappings)
src/evaluate.py      ← imports from src/data.py (label mappings)

01_data_exploration  ← imports src/data.py
02_train_ner         ← imports src/data.py, src/model.py
03_evaluation        ← imports src/data.py, src/model.py, src/evaluate.py
04_demo              ← imports src/data.py, src/model.py
```

## Iteration Log
- **v1:** Initial plan from spec — 5 phases, acceptance criteria per phase
- **v2:** Deepened data pipeline — batched tokenization, column removal, edge cases, no-padding-at-map-time
- **v3:** Deepened inference pipeline — two separate tokenization paths (training vs inference), offset_mapping for char spans, BIO decoding logic, displacy formatting
- **v4:** Deepened error analysis — overlap-based error categorization, length/accuracy analysis, confidence analysis functions
- **v5:** Deepened domain transfer — strict span matching, failure mode taxonomy, closing-the-gap narrative. Added cross-notebook dependency handling, file dependency graph, risk mitigations for PA note annotations and seqeval compatibility.
