"""Evaluation utilities: seqeval wrappers, error categorization, analysis helpers."""

import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict

from src.data import ID2LABEL


def run_evaluation(trainer, tokenized_test):
    """Run model on test set via Trainer.predict. Returns (true_tag_lists, pred_tag_lists)."""
    predictions_output = trainer.predict(tokenized_test)
    logits = predictions_output.predictions
    labels = predictions_output.label_ids
    predictions = np.argmax(logits, axis=-1)

    true_tag_lists = []
    pred_tag_lists = []
    for pred_seq, label_seq in zip(predictions, labels):
        true_tags = []
        pred_tags = []
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                true_tags.append(ID2LABEL[l])
                pred_tags.append(ID2LABEL[p])
        true_tag_lists.append(true_tags)
        pred_tag_lists.append(pred_tags)

    return true_tag_lists, pred_tag_lists, logits, labels


def get_entity_spans_from_bio(tags, tokens):
    """Convert BIO tag + token lists into entity spans.

    Returns list of (entity_text, entity_type, token_start_idx, token_end_idx).
    end_idx is exclusive.
    """
    entities = []
    i = 0
    while i < len(tags):
        if tags[i].startswith("B-"):
            etype = tags[i][2:]
            start = i
            i += 1
            while i < len(tags) and tags[i] == f"I-{etype}":
                i += 1
            end = i
            entity_text = " ".join(tokens[start:end])
            entities.append((entity_text, etype, start, end))
        else:
            i += 1
    return entities


def categorize_errors(true_tags, pred_tags, tokens):
    """Compare true vs predicted entities for a single sentence.

    Returns list of error dicts with keys: error_type, true_entity, pred_entity, context.
    Error types: false_negative, false_positive, type_error, boundary_error.
    """
    true_ents = get_entity_spans_from_bio(true_tags, tokens)
    pred_ents = get_entity_spans_from_bio(pred_tags, tokens)

    errors = []
    matched_true = set()
    matched_pred = set()

    # Check each predicted entity against true entities
    for pi, (p_text, p_type, p_start, p_end) in enumerate(pred_ents):
        best_overlap = None
        best_ti = None
        for ti, (t_text, t_type, t_start, t_end) in enumerate(true_ents):
            # Check overlap
            overlap_start = max(p_start, t_start)
            overlap_end = min(p_end, t_end)
            if overlap_start < overlap_end:
                overlap = overlap_end - overlap_start
                if best_overlap is None or overlap > best_overlap:
                    best_overlap = overlap
                    best_ti = ti

        if best_ti is not None:
            t_text, t_type, t_start, t_end = true_ents[best_ti]
            matched_pred.add(pi)
            matched_true.add(best_ti)

            if p_start == t_start and p_end == t_end and p_type == t_type:
                pass  # Correct match
            elif p_start == t_start and p_end == t_end and p_type != t_type:
                errors.append({
                    "error_type": "type_error",
                    "true_entity": f"{t_text} [{t_type}]",
                    "pred_entity": f"{p_text} [{p_type}]",
                    "context": " ".join(tokens),
                })
            else:
                errors.append({
                    "error_type": "boundary_error",
                    "true_entity": f"{t_text} [{t_type}] ({t_start}:{t_end})",
                    "pred_entity": f"{p_text} [{p_type}] ({p_start}:{p_end})",
                    "context": " ".join(tokens),
                })
        else:
            errors.append({
                "error_type": "false_positive",
                "true_entity": None,
                "pred_entity": f"{p_text} [{p_type}]",
                "context": " ".join(tokens),
            })

    # Unmatched true entities are false negatives
    for ti, (t_text, t_type, t_start, t_end) in enumerate(true_ents):
        if ti not in matched_true:
            errors.append({
                "error_type": "false_negative",
                "true_entity": f"{t_text} [{t_type}]",
                "pred_entity": None,
                "context": " ".join(tokens),
            })

    return errors


def collect_all_errors(true_tag_lists, pred_tag_lists, raw_dataset):
    """Collect errors across all test examples."""
    all_errors = []
    for i, (true_tags, pred_tags) in enumerate(zip(true_tag_lists, pred_tag_lists)):
        tokens = raw_dataset[i]["tokens"]
        # Ensure token count matches tag count
        tokens_trimmed = tokens[:len(true_tags)]
        errors = categorize_errors(true_tags, pred_tags, tokens_trimmed)
        all_errors.extend(errors)
    return all_errors


def compute_length_accuracy(true_tag_lists, pred_tag_lists, raw_dataset):
    """For each true entity, record its token length and whether it was correctly predicted.

    Returns list of (length, is_correct) tuples.
    """
    results = []
    for i, (true_tags, pred_tags) in enumerate(zip(true_tag_lists, pred_tag_lists)):
        tokens = raw_dataset[i]["tokens"][:len(true_tags)]
        true_ents = get_entity_spans_from_bio(true_tags, tokens)
        pred_ents = get_entity_spans_from_bio(pred_tags, tokens)

        for t_text, t_type, t_start, t_end in true_ents:
            length = t_end - t_start
            is_correct = any(
                p_start == t_start and p_end == t_end and p_type == t_type
                for p_text, p_type, p_start, p_end in pred_ents
            )
            results.append((length, is_correct))
    return results


def compute_confidence_data(logits, labels):
    """For each non-ignored token, compute prediction confidence and correctness.

    Returns list of (confidence, is_correct) tuples.
    """
    results = []
    predictions = np.argmax(logits, axis=-1)

    for seq_logits, seq_labels, seq_preds in zip(logits, labels, predictions):
        for token_logits, label, pred in zip(seq_logits, seq_labels, seq_preds):
            if label == -100:
                continue
            probs = np.exp(token_logits) / np.exp(token_logits).sum()
            confidence = float(probs[pred])
            is_correct = int(pred) == int(label)
            results.append((confidence, is_correct))
    return results
