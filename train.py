import os
import json
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertTokenizerFast,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
from datasets import load_dataset

# --- FILE PATHS ---
TOKENIZER_DIR = 'data/tokenizer'
TOKENIZER_FILE = os.path.join(TOKENIZER_DIR, 'kanglish_tokenizer.json')
CORPUS_FILE = 'data/cleaned_corpus.txt'
MODEL_OUTPUT_DIR = 'models/kanglish_bert_base'  # Where the final model will be saved


def main():
    """
    Trains a Masked Language Model (like BERT) from scratch
    on our cleaned Kanglish corpus.
    """
    print(f"Loading tokenizer from {TOKENIZER_DIR}...")
    tokenizer = BertTokenizerFast(
        tokenizer_file=TOKENIZER_FILE,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]"
    )

    # --- 1. Configure the Model ---

    # --- (THIS IS THE FIX) ---
    # Instead of tokenizer.vocab_size, we get the *exact* length
    # of the vocabulary, which is more robust.
    vocab_size = len(tokenizer.get_vocab())
    print(f"Using explicit vocabulary size: {vocab_size}")
    # --- (END FIX) ---

    print("Configuring a new BERT model (tiny)...")
    model_config = BertConfig(
        vocab_size=vocab_size,  # Use our new robust variable
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        hidden_size=256,
        max_position_embeddings=512
    )

    model = BertForMaskedLM(config=model_config)
    print(f"Model created with {model.num_parameters():,} parameters.")

    # --- 2. Load and Tokenize the Dataset ---
    print(f"Loading and tokenizing corpus from {CORPUS_FILE}...")
    dataset = load_dataset('text', data_files={'train': CORPUS_FILE})

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    print(f"\nSample of tokenized data:")
    print(tokenized_dataset['train'][0])

    # --- 3. Set up the Data Collator ---
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15
    )

    # --- 4. Set up the Trainer ---
    print("Configuring training arguments...")
    training_args = TrainingArguments(
        output_dir=MODEL_OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=5,
        per_device_train_batch_size=16,
        save_steps=10_000,
        save_total_limit=2,
        prediction_loss_only=True,
        logging_steps=500,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset["train"],
    )

    # --- 5. Start Training ---
    print("\n--- Starting Model Training ---")
    trainer.train()
    print("--- Training Complete ---")

    # --- 6. Save the Final Model ---
    final_model_path = os.path.join(MODEL_OUTPUT_DIR, 'final')
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"\nFinal model and tokenizer saved to: {final_model_path}")
    print("This model is now ready to be loaded and fine-tuned for any task!")


if __name__ == "__main__":
    main()