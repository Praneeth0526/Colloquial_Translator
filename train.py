import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    DataCollatorForSeq2Seq
)
from datasets import load_dataset
import numpy as np
import sacrebleu

# 1. Configuration
MODEL_NAME = "google/byt5-small"
MODEL_OUTPUT_DIR = "./saved_model"
MAX_LENGTH = 128 # From plan [cite: 56]

# 2. Load Tokenizer and Model
# We'll load in 8-bit to save costs/memory, as planned 
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    load_in_8bit=True, # Optimization
    device_map="auto"  # Automatically uses GPU if available
)

# 3. Load and Tokenize Data
print("Loading and tokenizing datasets...")
dataset = load_dataset('csv', data_files={
    'train': 'data/train.csv', 
    'validation': 'data/val.csv'
})

def tokenize_data(examples):
    # Input: Preprocessed Colloquial Kannada
    inputs = tokenizer(
        examples['source_text'], 
        max_length=MAX_LENGTH, 
        truncation=True, 
        padding='max_length'
    )
    
    # Target: English Translation
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples['target_text'], 
            max_length=MAX_LENGTH, 
            truncation=True, 
            padding='max_length'
        )
    
    inputs['labels'] = labels['input_ids']
    return inputs

tokenized_datasets = dataset.map(tokenize_data, batched=True, remove_columns=['source_text', 'target_text'])

# 4. Evaluation Metric (chrF, as recommended [cite: 83, 116])
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    
    # Decode predictions
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    # Replace -100 in labels (padding)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Get chrF score
    # Note: sacrebleu expects labels to be in a list of lists
    decoded_labels_list = [[label] for label in decoded_labels]
    chrf = sacrebleu.corpus_chrf(decoded_preds, decoded_labels_list)
    
    return {"chrf": chrf.score}

# 5. Set Training Arguments (from plan [cite: 56])
training_args = TrainingArguments(
    output_dir=MODEL_OUTPUT_DIR,
    num_train_epochs=5, # Plan suggests 3-5
    learning_rate=2e-5,
    per_device_train_batch_size=8,  # Lower for 8-bit
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4, # Optimization: Simulate batch size of 32
    evaluation_strategy="epoch",
    save_strategy="epoch",
    optim="adamw_8bit", # 8-bit AdamW optimizer [cite: 62]
    load_best_model_at_end=True,
    metric_for_best_model="chrf", # Use our key metric
    greater_is_better=True,
    fp16=False, # 8-bit is used instead
    report_to="none",
)

# 6. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['validation'],
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] # From plan [cite: 62]
)

# 7. Start Fine-Tuning
print("--- Starting End-to-End (ByT5) Fine-Tuning ---")
trainer.train()

# 8. Save the final model
print("--- Fine-Tuning Complete. Saving model. ---")
trainer.save_model(MODEL_OUTPUT_DIR)
tokenizer.save_pretrained(MODEL_OUTPUT_DIR)