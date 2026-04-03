import os
import pandas as pd
from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch
import numpy as np
from sklearn.metrics import accuracy_score

# Load dataset
base_path = "dataset"
texts = []
labels = []

for category in os.listdir(base_path):
    category_path = os.path.join(base_path, category)
    for file in os.listdir(category_path):
        file_path = os.path.join(category_path, file)
        with open(file_path, "r", encoding="utf-8") as f:
            texts.append(f.read())
            labels.append(category)

# Convert labels to numbers
label_names = list(set(labels))
label2id = {label: i for i, label in enumerate(label_names)}
id2label = {i: label for label, i in label2id.items()}

numeric_labels = [label2id[label] for label in labels]

data = pd.DataFrame({"text": texts, "label": numeric_labels})

dataset = Dataset.from_pandas(data)

# Split dataset
dataset = dataset.train_test_split(test_size=0.2)

# Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True)

dataset = dataset.map(tokenize, batched=True)

dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

# Load model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(label_names),
    id2label=id2label,
    label2id=label2id
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./bert_results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs"
)

# Metrics
def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics
)

# Train
trainer.train()

# Evaluate
results = trainer.evaluate()
print("DistilBERT Accuracy:", results["eval_accuracy"])

# Save model
model.save_pretrained("models/distilbert_model")
tokenizer.save_pretrained("models/distilbert_model")

print("DistilBERT model saved successfully!")