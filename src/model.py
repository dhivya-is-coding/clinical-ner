"""Model loading, training config, and inference for clinical NER."""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments

from src.data import ID2LABEL, LABEL2ID, NUM_LABELS


DEFAULT_MODEL_NAME = "dmis-lab/biobert-v1.1"


def load_model(model_name=DEFAULT_MODEL_NAME):
    """Load BioBERT with a token classification head."""
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return model


def load_tokenizer(model_name=DEFAULT_MODEL_NAME):
    """Load BioBERT tokenizer."""
    return AutoTokenizer.from_pretrained(model_name)


def get_training_args(output_dir="./results"):
    """Return TrainingArguments per spec."""
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=2e-5,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        weight_decay=0.01,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )


def predict_entities(text, model, tokenizer):
    """Run NER inference on a raw text string.

    Returns list of dicts: {"text", "type", "start", "end", "confidence"}
    where start/end are character offsets in the original text.
    """
    device = next(model.parameters()).device
    inputs = tokenizer(
        text,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    offset_mapping = inputs.pop("offset_mapping")[0]  # (seq_len, 2)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0]  # (seq_len, num_labels)

    probs = F.softmax(logits, dim=-1)
    predictions = torch.argmax(probs, dim=-1).cpu().tolist()
    confidences = probs.max(dim=-1).values.cpu().tolist()
    offsets = offset_mapping.cpu().tolist()

    return _decode_bio_tags(predictions, confidences, offsets, text)


def _decode_bio_tags(predictions, confidences, offsets, text):
    """Convert per-token BIO predictions into merged entity spans."""
    entities = []
    current_entity = None

    for idx, (pred, conf, (char_start, char_end)) in enumerate(
        zip(predictions, confidences, offsets)
    ):
        # Skip special tokens (offset is (0,0) for [CLS], [SEP], etc.)
        if char_start == 0 and char_end == 0:
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None
            continue

        label = ID2LABEL[pred]

        if label.startswith("B-"):
            if current_entity is not None:
                entities.append(current_entity)
            entity_type = label[2:]
            current_entity = {
                "type": entity_type,
                "start": char_start,
                "end": char_end,
                "confidences": [conf],
            }
        elif label.startswith("I-") and current_entity is not None:
            i_type = label[2:]
            if i_type == current_entity["type"]:
                current_entity["end"] = char_end
                current_entity["confidences"].append(conf)
            else:
                entities.append(current_entity)
                current_entity = None
        else:
            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None

    if current_entity is not None:
        entities.append(current_entity)

    # Finalize: compute mean confidence and extract text
    result = []
    for ent in entities:
        mean_conf = sum(ent["confidences"]) / len(ent["confidences"])
        result.append({
            "text": text[ent["start"]:ent["end"]],
            "type": ent["type"],
            "start": ent["start"],
            "end": ent["end"],
            "confidence": round(mean_conf, 4),
        })
    return result


def format_for_displacy(text, entities, title=None):
    """Convert entity list to spaCy displacy manual format."""
    return {
        "text": text,
        "ents": [{"start": e["start"], "end": e["end"], "label": e["type"]} for e in entities],
        "title": title,
    }
