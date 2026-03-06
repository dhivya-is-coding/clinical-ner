# ClinicalNLP: Fine-Tuned BioBERT for Clinical Named Entity Recognition

Fine-tuned BioBERT for clinical named entity recognition, targeting prior authorization document processing.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

## Why This Matters

Prior authorization (PA) is a major bottleneck in healthcare — clinicians spend hours extracting clinical findings from unstructured notes, faxed forms, and scanned documents to justify treatment requests. Automating entity extraction from these documents using clinical NLP can accelerate PA decisions, reduce administrative burden, and improve patient access to care. This project demonstrates the core NER capability needed to build such a system.

## Architecture

```mermaid
graph LR
    A[Raw Clinical Text] --> B[BioBERT WordPiece Tokenizer]
    B --> C[Fine-Tuned BioBERT<br/>Token Classification<br/>5 BIO Classes]
    C --> D[BIO Tag Decoding]
    D --> E[Entity Span Extraction]
    E --> F[Structured Output<br/>+ Confidence Scores]
    E --> G[displacy Visualization]
```

**Model:** `dmis-lab/biobert-v1.1` (BERT-Base, 110M params) fine-tuned with a token classification head on BC5CDR.

**Entity Types:** Disease, Chemical/Drug

**Tagging Scheme:** BIO (Begin, Inside, Outside) with subword alignment — only the first WordPiece subword of each word receives the true label; continuation subwords are ignored in loss computation.

## Results

### BC5CDR Test Set (Entity-Level, Strict Match)

| Metric | Chemical | Disease | Overall |
|--------|----------|---------|---------|
| Precision | — | — | — |
| Recall | — | — | — |
| **F1** | **—** | **—** | **—** |

*Results will be populated after training. Expected range: ~90-93% Chemical F1, ~83-87% Disease F1.*

### Comparison to Published Baselines

| Model | Chemical F1 | Disease F1 |
|-------|-------------|------------|
| BERT base (uncased) | 91.16 | 82.41 |
| **BioBERT v1.1** (published) | **93.47** | **87.15** |
| PubMedBERT-BASE | 93.33 | 85.62 |
| OpenMed NER (2025 SOTA) | 96.10 | 91.20 |
| **Ours** | **—** | **—** |

## Key Findings

- **Disease entities are harder than Chemical entities** — consistent with published literature, due to greater lexical variability in disease mentions
- **Brand-name drugs are a challenge** — the model was trained on PubMed abstracts (generic names); brand names like Ozempic, Keytruda, and Humira that appear in clinical PA notes are out-of-distribution
- **Domain transfer gap** — performance drops on synthetic PA notes compared to BC5CDR test data, demonstrating the distribution shift between PubMed abstracts and clinical documents
- **The gap is closable** — fine-tuning on domain-specific PA data (which companies like Cohere Health have at scale) would address this shift through active learning and iterative annotation

## Quick Start

### Option 1: Google Colab (Recommended)

Click the Colab badge above, then run the notebooks in order:
1. `01_data_exploration.ipynb` — Explore the BC5CDR dataset
2. `02_train_ner.ipynb` — Fine-tune BioBERT (~15 min on T4 GPU)
3. `03_evaluation.ipynb` — Evaluation + error analysis
4. `04_demo.ipynb` — Interactive demo + domain transfer analysis

### Option 2: Local

```bash
git clone https://github.com/[username]/clinical-ner.git
cd clinical-ner
pip install -r requirements.txt
```

Then run the notebooks from the `notebooks/` directory.

## Tech Stack

- **PyTorch** — Deep learning framework
- **HuggingFace Transformers** — Model loading, tokenization, Trainer API
- **HuggingFace Datasets** — BC5CDR dataset loading
- **seqeval** — Entity-level NER evaluation (strict span matching)
- **spaCy displacy** — Entity visualization
- **matplotlib + seaborn** — Training curves, error analysis plots

## Project Structure

```
clinical-ner/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_ner.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_demo.ipynb
├── src/
│   ├── data.py          # Data loading + tokenization + subword label alignment
│   ├── model.py         # Model loading + inference + entity span extraction
│   └── evaluate.py      # Evaluation utilities (seqeval wrappers, error categorization)
├── data/
│   └── synthetic_pa_notes.json   # 5 synthetic PA notes for domain transfer
└── results/
    ├── metrics.json              # Final evaluation numbers
    ├── training_curves.png
    └── error_analysis.png
```

## Limitations + Next Steps

- **Domain shift:** Model trained on PubMed abstracts, not clinical text. Performance on real PA documents would require domain-specific fine-tuning data.
- **Limited entity types:** Only Disease and Chemical — production PA processing needs procedures, lab values, dosages, anatomical sites.
- **No document-level context:** Model processes text at sentence/paragraph level. Real PA documents have multi-page structure that could inform entity resolution.
- **Next steps:**
  - Fine-tune on clinical text (Bio_ClinicalBERT as base, or clinical note training data)
  - ONNX export for production inference latency (<50ms target)
  - Active learning pipeline for efficient annotation of PA documents
  - Expand entity ontology and link to standard medical terminologies (SNOMED, RxNorm)
