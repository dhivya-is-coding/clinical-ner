"""Data loading, tokenization, and subword label alignment for BC5CDR NER."""

from datasets import load_dataset


# BC5CDR tag scheme from tner/bc5cdr
LABEL_NAMES = ["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"]
ID2LABEL = {i: label for i, label in enumerate(LABEL_NAMES)}
LABEL2ID = {label: i for i, label in enumerate(LABEL_NAMES)}
NUM_LABELS = len(LABEL_NAMES)


def load_bc5cdr():
    """Load BC5CDR dataset from HuggingFace. Returns dict with train/validation/test splits."""
    dataset = load_dataset("tner/bc5cdr")
    return dataset


def tokenize_and_align_labels(examples, tokenizer, max_length=512):
    """Batch tokenization with subword label alignment.

    For each word that splits into multiple subwords:
    - First subword gets the true BIO label
    - Remaining subwords get -100 (ignored in loss)
    - Special tokens ([CLS], [SEP]) get -100
    """
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    all_labels = []
    for i, labels in enumerate(examples["tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        aligned_labels = []
        prev_word_id = None
        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            elif word_id != prev_word_id:
                aligned_labels.append(labels[word_id])
            else:
                aligned_labels.append(-100)
            prev_word_id = word_id
        all_labels.append(aligned_labels)

    tokenized["labels"] = all_labels
    return tokenized


def prepare_datasets(tokenizer, max_length=512):
    """Load BC5CDR and tokenize all splits with label alignment."""
    dataset = load_bc5cdr()
    tokenized = dataset.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer, max_length),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    return tokenized
