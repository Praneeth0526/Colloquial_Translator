# import os
# from datasets import load_dataset
# from transformers import (
#     BertTokenizerFast,
#     EncoderDecoderModel,
#     Seq2SeqTrainer,
#     Seq2SeqTrainingArguments
# )
#
# # --- FILE PATHS ---
# PRETRAINED_MODEL_PATH = 'models/kanglish_bert_base/final'
# TOKENIZER_DIR = 'data/tokenizer'
# TOKENIZER_FILE = os.path.join(TOKENIZER_DIR, 'kanglish_tokenizer.json')
# DATA_FILE = 'data/refined_data.csv'
# TRANSLATOR_MODEL_DIR = 'models/kanglish_translator'
#
# # --- 1. Load Tokenizer ---
# print(f"Loading tokenizer from {TOKENIZER_FILE}...")
# tokenizer = BertTokenizerFast(
#     tokenizer_file=TOKENIZER_FILE,
#     unk_token="[UNK]",
#     pad_token="[PAD]",
#     cls_token="[CLS]",
#     sep_token="[SEP]",
#     mask_token="[MASK]"
# )
# # Set special tokens for seq2seq model
# tokenizer.bos_token = tokenizer.cls_token
# tokenizer.eos_token = tokenizer.sep_token
#
#
# def preprocess_function(examples):
#     """
#     Tokenizes the source (Kanglish) and target (English) texts.
#     Uses the modern 'text_target' argument for labels.
#     """
#     model_inputs = tokenizer(
#         examples["colloquial_text"],
#         truncation=True,
#         padding="max_length",
#         max_length=64
#     )
#     labels = tokenizer(
#         text_target=examples["english_translation"],
#         truncation=True,
#         padding="max_length",
#         max_length=64
#     )
#     model_inputs["labels"] = labels["input_ids"]
#     return model_inputs
#
#
# def main():
#     """
#     Fine-tunes the pre-trained Kanglish BERT model into a
#     Kanglish-to-English translator.
#     """
#
#     # --- 2. Load and Preprocess Data ---
#     print(f"Loading and tokenizing data from {DATA_FILE}...")
#
#     # --- THIS IS THE FIX ---
#     # We are telling the CSV loader to skip any broken lines
#     # (like the one at 5366) instead of crashing.
#     dataset = load_dataset(
#         'csv',
#         data_files={'train': DATA_FILE},
#         on_bad_lines='skip'
#     )
#     # --- END FIX ---
#
#     train_test_split = dataset['train'].train_test_split(test_size=0.1)
#
#     tokenized_datasets = train_test_split.map(
#         preprocess_function,
#         batched=True,
#         remove_columns=train_test_split["train"].column_names
#     )
#
#     train_dataset = tokenized_datasets["train"]
#     eval_dataset = tokenized_datasets["test"]
#
#     print(f"Data preprocessed. Train examples: {len(train_dataset)}")
#
#     # --- 3. Configure the EncoderDecoderModel ---
#     print(f"Loading pre-trained 'brain' from {PRETRAINED_MODEL_PATH}...")
#
#     model = EncoderDecoderModel.from_encoder_decoder_pretrained(
#         encoder_pretrained_model_name_or_path=PRETRAINED_MODEL_PATH,
#         decoder_pretrained_model_name_or_path=PRETRAINED_MODEL_PATH
#     )
#
#     model.config.decoder_start_token_id = tokenizer.bos_token_id
#     model.config.eos_token_id = tokenizer.eos_token_id
#     model.config.pad_token_id = tokenizer.pad_token_id
#
#     model.tie_weights()
#     print("Model configured for translation.")
#
#     # --- 4. Set up Training ---
#     print("Configuring training arguments...")
#
#     steps_per_epoch = len(train_dataset) // 16
#     if steps_per_epoch == 0:
#         steps_per_epoch = 1
#
#     training_args = Seq2SeqTrainingArguments(
#         output_dir=TRANSLATOR_MODEL_DIR,
#         num_train_epochs=8,
#         per_device_train_batch_size=16,
#         per_device_eval_batch_size=16,
#         eval_strategy="steps",
#         do_eval=True,
#         logging_steps=steps_per_epoch,
#         eval_steps=steps_per_epoch,
#         save_steps=steps_per_epoch,
#         save_total_limit=2,
#         load_best_model_at_end=True,
#         predict_with_generate=True,
#     )
#
#     trainer = Seq2SeqTrainer(
#         model=model,
#         args=training_args,
#         tokenizer=tokenizer,
#         train_dataset=train_dataset,
#         eval_dataset=eval_dataset,
#     )
#
#     # --- 5. Start Fine-Tuning ---
#     print("\n--- Starting Translator Fine-Tuning ---")
#     trainer.train()
#     print("--- Fine-Tuning Complete ---")
#
#     # --- 6. Save the Final Model ---
#     final_model_path = os.path.join(TRANSLATOR_MODEL_DIR, 'final')
#     trainer.save_model(final_model_path)
#     tokenizer.save_pretrained(final_model_path)
#     print(f"\nFinal translator model saved to: {final_model_path}")
#     print("This model is now ready to translate!")
#
#
# if __name__ == "__main__":
#     main()

import os
from datasets import load_dataset
from transformers import (
    BertTokenizer,
    BertTokenizerFast,
    EncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)

# --- FILE PATHS ---
# 1. Our pre-trained KANGLISH model (The Encoder)
ENCODER_MODEL_PATH = 'models/kanglish_bert_base/final'
ENCODER_TOKENIZER_FILE = 'data/tokenizer/kanglish_tokenizer.json'

# 2. A pre-trained ENGLISH model (The Decoder)
DECODER_MODEL_NAME = 'bert-base-uncased'

# 3. Our training data (Both files)
DATA_FILES_LIST = ['data/refined_data.csv', 'data/Kanglish_Combined.csv']

TRANSLATOR_MODEL_DIR = 'models/kanglish_translator_final'  # Final version directory

# --- 1. Load Tokenizers ---
print(f"Loading KANGLISH tokenizer from {ENCODER_TOKENIZER_FILE}...")
source_tokenizer = BertTokenizerFast(
    tokenizer_file=ENCODER_TOKENIZER_FILE,
    unk_token="[UNK]", pad_token="[PAD]",
    cls_token="[CLS]", sep_token="[SEP]"
)

print(f"Loading ENGLISH tokenizer from {DECODER_MODEL_NAME}...")
target_tokenizer = BertTokenizer.from_pretrained(DECODER_MODEL_NAME)


# --- 2. Preprocessing Function ---
def preprocess_function(examples):
    """
    Tokenizes the source (Kanglish) and target (English) texts
    using their *separate* tokenizers.
    """
    model_inputs = source_tokenizer(
        examples["colloquial_text"],
        truncation=True, padding="max_length", max_length=64
    )

    labels = target_tokenizer(
        text_target=examples["english_translation"],
        truncation=True, padding="max_length", max_length=64
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


# --- 3. Main Function ---
def main():
    """
    Fine-tunes a hybrid model on the COMBINED dataset.
    """

    # --- Load and Preprocess Data ---
    print(f"Loading and tokenizing data from {DATA_FILES_LIST}...")

    dataset = load_dataset(
        'csv',
        data_files={'train': DATA_FILES_LIST},
        on_bad_lines='skip'
    )

    train_test_split = dataset['train'].train_test_split(test_size=0.1)

    tokenized_datasets = train_test_split.map(
        preprocess_function,
        batched=True,
        remove_columns=train_test_split["train"].column_names
    )

    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["test"]

    print(f"Data preprocessed. Total combined train examples: {len(train_dataset)}")

    # --- 4. Configure the Hybrid Model ---
    print(f"Loading KANGLISH encoder from {ENCODER_MODEL_PATH}...")
    print(f"Loading ENGLISH decoder from {DECODER_MODEL_NAME}...")

    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        encoder_pretrained_model_name_or_path=ENCODER_MODEL_PATH,
        decoder_pretrained_model_name_or_path=DECODER_MODEL_NAME
    )

    # --- 5. Configure Model for Translation ---
    model.config.decoder_start_token_id = target_tokenizer.cls_token_id
    model.config.eos_token_id = target_tokenizer.sep_token_id
    model.config.pad_token_id = target_tokenizer.pad_token_id
    model.config.vocab_size = target_tokenizer.vocab_size
    print("Model configured for translation.")

    # --- 6. Set up Training ---
    print("Configuring training arguments...")

    steps_per_epoch = len(train_dataset) // 16
    if steps_per_epoch == 0: steps_per_epoch = 1

    # --- THIS IS THE FIX (from your reference code) ---
    # Using the short 'eval_strategy' and 'do_eval=True'
    training_args = Seq2SeqTrainingArguments(
        output_dir=TRANSLATOR_MODEL_DIR,
        num_train_epochs=8,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,

        eval_strategy="steps",  # The short name from your code
        do_eval=True,  # Explicitly enable evaluation

        logging_steps=steps_per_epoch,
        eval_steps=steps_per_epoch,
        save_steps=steps_per_epoch,

        save_total_limit=2,
        load_best_model_at_end=True,
        predict_with_generate=True,
    )
    # --- END FIX ---

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        tokenizer=target_tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    # --- 7. Start Fine-Tuning ---
    print(f"\n--- Starting Translator Fine-Tuning (FINAL) on Combined Data ---")
    trainer.train()
    print("--- Fine-Tuning Complete ---")

    # --- 8. Save the Final Model ---
    final_model_path = os.path.join(TRANSLATOR_MODEL_DIR, 'final')
    trainer.save_model(final_model_path)

    # Save both tokenizers for easy loading later
    source_tokenizer.save_pretrained(final_model_path)
    target_tokenizer.save_pretrained(final_model_path)

    print(f"\nFinal translator (FINAL) saved to: {final_model_path}")


if __name__ == "__main__":
    main()