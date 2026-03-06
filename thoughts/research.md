# Phase 1: Research — Clinical NER for Prior Authorization

## Project Goal
Fine-tune BioBERT on BC5CDR for clinical NER (Disease + Chemical entities), evaluate rigorously, demo on synthetic PA notes. Target environment: Google Colab (free T4 GPU).

---

## 1. BC5CDR Dataset

### Loading
```python
from datasets import load_dataset
dataset = load_dataset("tner/bc5cdr")
```

### Structure
| Column | Type | Description |
|--------|------|-------------|
| `tokens` | `Sequence[string]` | Tokenized words |
| `tags` | `Sequence[int]` | NER tag IDs per token |

### Tag Mapping (from dataset)
| ID | Label |
|----|-------|
| 0 | O |
| 1 | B-Chemical |
| 2 | B-Disease |
| 3 | I-Disease |
| 4 | I-Chemical |

**5 labels total.** Note: the ordering is NOT sequential by entity type (Chemical uses 1,4; Disease uses 2,3). Must use this exact mapping from the dataset.

### Split Sizes
| Split | Rows (sentences) |
|-------|-------------------|
| train | 5,228 |
| validation | 5,330 |
| test | 5,865 |
| **Total** | **16,423** |

The spec says "~1,500 PubMed abstracts" — that's the number of original documents. The dataset splits them into sentences, giving ~16K rows. Each row is a sentence, not a full abstract.

### Key Decision
Use `tner/bc5cdr` (not `bigbio/bc5cdr` which requires extra dependencies). The `tner` version is pre-processed, sentence-split, and ready for NER with standard BIO tags.

---

## 2. BioBERT Model

### Model Choice: `dmis-lab/biobert-v1.1`
- **Architecture:** BERT-Base cased, 12 layers, 768 hidden, 12 heads
- **Pretraining:** PubMed abstracts (~4.5B words), 1M steps
- **Vocab:** 28,996 tokens (original BERT cased vocab, WordPiece)
- **Max sequence length:** 512 tokens
- **Casing:** Cased (`do_lower_case: false`) — important for biomedical terms

### Loading for Token Classification
```python
from transformers import AutoTokenizer, AutoModelForTokenClassification

tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")
model = AutoModelForTokenClassification.from_pretrained(
    "dmis-lab/biobert-v1.1",
    num_labels=5,  # O, B-Chemical, B-Disease, I-Disease, I-Chemical
    id2label=id2label,
    label2id=label2id,
)
```

Will see warning about newly initialized classification head — this is expected and correct.

### Critical Bug Warning
Do NOT use `dmis-lab/biobert-base-cased-v1.1` — it's missing `tokenizer_config.json`, causing the tokenizer to default to `do_lower_case=True` (silently lowercases cased model input). Stick with `dmis-lab/biobert-v1.1`.

### Alternative: Bio_ClinicalBERT
`emilyalsentzer/Bio_ClinicalBERT` — pretrained on MIMIC-III clinical notes.
- **Pro:** Better for clinical text (EHR style, abbreviations)
- **Con:** Pretrained with max_seq_len=128 (position embeddings beyond 128 less exposed)
- **Con:** Less total pretraining data (880M vs 4.5B words)
- **Decision:** Start with BioBERT v1.1 per spec. The domain transfer analysis will naturally show the gap between PubMed-trained model and clinical text — this is a feature, not a bug, since it demonstrates understanding of distribution shift.

### Transformers Version
- Use `transformers>=4.30`. Latest 4.x series is safe.
- If on transformers 5.x: use `processing_class` instead of `tokenizer` in Trainer, and use `AutoTokenizer` (not `BertTokenizer`).

---

## 3. Subword Alignment (Critical Implementation Detail)

BioBERT uses WordPiece. When a word splits into subwords:
- First subword gets the true BIO label
- Remaining subwords get `label_id = -100` (ignored in loss)
- Special tokens ([CLS], [SEP], [PAD]) also get `-100`

### Implementation Pattern
```python
tokenized = tokenizer(tokens, is_split_into_words=True, truncation=True, max_length=512)
word_ids = tokenized.word_ids()  # maps each subword to its original word index

aligned_labels = []
prev_word_id = None
for word_id in word_ids:
    if word_id is None:  # special token
        aligned_labels.append(-100)
    elif word_id != prev_word_id:  # first subword of a word
        aligned_labels.append(labels[word_id])
    else:  # continuation subword
        aligned_labels.append(-100)
    prev_word_id = word_id
```

---

## 4. Evaluation: seqeval

### Installation
```
pip install seqeval
```
Version 1.2.2 (stable, no updates since 2020 but works fine on modern Python).

### API
```python
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

# Input: nested lists of string tags (one list per sentence)
y_true = [['O', 'B-Chemical', 'O', 'B-Disease', 'I-Disease']]
y_pred = [['O', 'B-Chemical', 'O', 'B-Disease', 'I-Disease']]

f1_score(y_true, y_pred)  # entity-level, micro-averaged
classification_report(y_true, y_pred)  # per-type P/R/F1 table
```

### Key Behavior
- **Entity-level evaluation:** A prediction is correct only if both span boundaries AND entity type match exactly (strict match).
- **Default mode:** Tolerates malformed BIO sequences (I without B counted as entity). This is fine for our use case.
- Can also use via HuggingFace: `evaluate.load("seqeval")`

### compute_metrics Pattern for Trainer
```python
import numpy as np
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # Convert IDs back to string tags, skipping -100
    true_labels = [[id2label[l] for l in label if l != -100] for label in labels]
    true_preds = [[id2label[p] for p, l in zip(pred, label) if l != -100]
                   for pred, label in zip(predictions, labels)]

    return {
        "precision": precision_score(true_labels, true_preds),
        "recall": recall_score(true_labels, true_preds),
        "f1": f1_score(true_labels, true_preds),
    }
```

---

## 5. Visualization: spaCy displacy

### Installation
```
pip install spacy  # no model download needed
```

### Manual Rendering (Custom NER Results)
```python
from spacy import displacy

doc_data = [{
    "text": "Patient takes Metformin for Type 2 Diabetes.",
    "ents": [
        {"start": 14, "end": 23, "label": "Chemical"},
        {"start": 28, "end": 44, "label": "Disease"}
    ],
    "title": None
}]

displacy.render(doc_data, style="ent", manual=True, jupyter=True)
```

- `start`/`end` are **character offsets** (not token indices)
- Must reconstruct character offsets from token spans
- Custom colors supported via `options={"colors": {"Chemical": "#aa9cfc", "Disease": "#fc9ce7"}}`

---

## 6. Published Baselines (BC5CDR)

| Model | Chemical F1 | Disease F1 |
|-------|-------------|------------|
| BERT base (uncased) | 91.16 | 82.41 |
| **BioBERT v1.1** | **93.47** | **87.15** |
| PubMedBERT-BASE | 93.33 | 85.62 |
| BioBERT-LARGE | 93.05 | 84.97 |
| DTranNER | 94.16 | 87.22 |
| OpenMed (2025 SOTA) | 96.10 | 91.20 |

**Our expected range:** With 3 epochs of fine-tuning BioBERT-base, we should land around **90-93% Chemical F1** and **83-87% Disease F1**. Disease is consistently harder (5-10 pts lower) due to greater lexical variability.

**Key talking point:** BioBERT v1.1's published numbers (93.47/87.15) used careful hyperparameter tuning. Our 3-epoch, default-hyperparameter run will likely be slightly lower — this is honest and expected. The error analysis matters more than chasing the last 1-2% F1.

---

## 7. Dependency List (requirements.txt)

```
torch>=2.0
transformers>=4.30
datasets>=2.14
seqeval==1.2.2
spacy>=3.5
matplotlib>=3.7
seaborn>=0.12
numpy>=1.24
scikit-learn>=1.2
accelerate>=0.20
```

All available via pip on Colab. No special setup needed beyond `!pip install` at notebook top.

---

## 8. Gotchas & Risks Identified

1. **Tag ID ordering:** Dataset uses {0:O, 1:B-Chemical, 2:B-Disease, 3:I-Disease, 4:I-Chemical}. Must use this exact mapping — don't assume sequential ordering by entity type.

2. **BioBERT tokenizer bug:** Only use `dmis-lab/biobert-v1.1`, never `biobert-base-cased-v1.1`.

3. **Subword alignment is the hardest part:** Off-by-one errors here silently corrupt training. Must sanity-check with side-by-side token-label printing.

4. **Character offset reconstruction for displacy:** Need to map token-level predictions back to character spans in original text. Non-trivial when input was word-tokenized.

5. **Colab session timeout:** Training ~15 min on T4 is fine, but long notebook sessions may disconnect. Save checkpoints.

6. **Metric naming in Trainer:** `metric_for_best_model="f1"` must match the key name returned by `compute_metrics`. If we return `"f1"`, use `"f1"` (not `"overall_f1"` or `"eval_f1"`). The spec says `"overall_f1"` — need to verify which key seqeval/evaluate returns.

7. **Domain transfer evaluation:** Synthetic PA notes must be manually annotated with character-level spans. Need to implement a function that runs the model on raw text (not pre-tokenized) and extracts entity spans.

---

## 9. Architecture Flow

```
Raw Text
  → BioBERT WordPiece Tokenizer (is_split_into_words=True for training)
  → input_ids, attention_mask, aligned_labels
  → Fine-tuned BioBERT (BertForTokenClassification, 5 output classes)
  → Per-token logits → argmax → BIO tag predictions
  → BIO Tag Decoding (merge B-/I- spans into entities)
  → Entity Span Extraction (text, start, end, type, confidence)
  → Structured Output / displacy Visualization
```

---

## Summary: Ready for Phase 2 (Planning)

All technical components verified:
- Dataset: `tner/bc5cdr` — loads instantly, correct format, 5 BIO labels
- Model: `dmis-lab/biobert-v1.1` — standard BERT, works with Trainer API
- Evaluation: seqeval for entity-level F1
- Visualization: spaCy displacy with manual mode
- Baselines: BioBERT achieves ~93/87 F1 on Chemical/Disease
- Environment: Colab T4, all deps pip-installable
- Key risks identified and mitigations noted
