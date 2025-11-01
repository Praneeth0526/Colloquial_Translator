# CPU-only training fallback for memory-constrained systems
import pandas as pd
import torch
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, 
    TrainingArguments, Trainer, DataCollatorForSeq2Seq
)
from datasets import Dataset
import sacrebleu

print("FALLBACK: Training on CPU (slow but memory-safe)")

# Configuration
MODEL_NAME = "google/flan-t5-small"
MODEL_OUTPUT_DIR = "./flan_t5_cpu_model"
MAX_LENGTH = 32

# Force CPU usage
device = torch.device("cpu")

# Load model and tokenizer
print("Loading model on CPU...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.to(device)

# Load data
print("Loading training data...")
train_df = pd.read_csv('data/train.csv')
val_df = pd.read_csv('data/val.csv')

# Create datasets
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

def tokenize_function(examples):
    inputs = tokenizer(
        examples['source_text'], 
        max_length=MAX_LENGTH, 
        truncation=True, 
        padding=False
    )
    targets = tokenizer(
        examples['target_text'], 
        max_length=MAX_LENGTH, 
        truncation=True, 
        padding=False
    )
    inputs['labels'] = targets['input_ids']
    return inputs

# Tokenize datasets
train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)

# Training arguments for CPU
training_args = TrainingArguments(
    output_dir=MODEL_OUTPUT_DIR,
    num_train_epochs=2,  # Fewer epochs for CPU
    learning_rate=3e-4,  # Higher LR for faster convergence
    per_device_train_batch_size=4,  # Can use larger batches on CPU
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    eval_strategy="no",  # Skip evaluation for speed
    save_strategy="epoch",
    logging_steps=50,
    save_total_limit=1,
    report_to="none",
    use_cpu=True,  # Force CPU usage
)

# Compute metrics function
def compute_metrics(eval_preds):
    preds, labels = eval_preds
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = [[label] for label in tokenizer.batch_decode(labels, skip_special_tokens=True)]
    chrf = sacrebleu.corpus_chrf(decoded_preds, labels)
    return {"chrf": chrf.score}

# Initialize trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    compute_metrics=compute_metrics,
)

print("Starting CPU training (this will be slow but stable)...")
trainer.train()

print("Saving model...")
trainer.save_model(MODEL_OUTPUT_DIR)
tokenizer.save_pretrained(MODEL_OUTPUT_DIR)

print("CPU training complete!")