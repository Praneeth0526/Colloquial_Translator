import os
import torch
from transformers import EncoderDecoderModel, BertTokenizerFast

# --- FILE PATHS ---
# This should point to the final model directory saved by the trainer
MODEL_PATH = 'models/kanglish_translator/final'


def main():
    """
    Loads the fully trained Kanglish-to-English translator
    and provides an interactive prompt for translation.
    """

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model directory not found at {MODEL_PATH}")
        print("Please ensure the path is correct and you have trained the model.")
        return

    print(f"Loading translator model from: {MODEL_PATH}")

    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the model and the single tokenizer
    try:
        tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
        model = EncoderDecoderModel.from_pretrained(MODEL_PATH).to(device)
        model.eval()  # Set model to evaluation mode
    except Exception as e:
        print(f"Error loading model/tokenizer: {e}")
        return

    print("\n--- Kanglish Translator Ready ---")
    print("Type a Kanglish sentence and press Enter.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            text = input("Kanglish > ")
            if text.lower() in ['quit', 'exit']:
                break
            if not text.strip():
                continue

            # 1. Tokenize the input text
            inputs = tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt"
            )

            # 2. Move tensors to the correct device
            input_ids = inputs.input_ids.to(device)
            attention_mask = inputs.attention_mask.to(device)

            # 3. Generate the translation
            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_length=64,
                    num_beams=5,  # Use beam search for better results
                    early_stopping=True
                )

            # 4. Decode the output
            translation = tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Post-process to normalize spaces
            clean_translation = " ".join(translation.split())

            print(f"English  > {clean_translation}\n")

        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()