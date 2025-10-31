import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from preprocess import pre_normalize_kannada # Import our cleaning function

# 1. Configuration
MODEL_PATH = "./saved_model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load Fine-Tuned Model and Tokenizer
print("Loading fine-tuned model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval() # Set to evaluation mode

def translate_colloquial(text: str):
    """
    Translates a raw colloquial Kannada string to English.
    """
    print(f"Raw Input: {text}")
    
    # Step 1: Apply the *exact same* preprocessing
    pre_normalized_text = pre_normalize_kannada(text)
    print(f"Pre-Normalized Input: {pre_normalized_text}")

    # Step 2: Tokenize the preprocessed text
    inputs = tokenizer(
        pre_normalized_text, 
        return_tensors="pt", 
        max_length=128, 
        truncation=True
    ).to(DEVICE)

    # Step 3: Generate translation
    with torch.no_grad():
        output_ids = model.generate(
            inputs['input_ids'], 
            max_length=128, 
            num_beams=5, # Use beam search for better quality
            early_stopping=True
        )

    # Step 4: Decode and return
    translation = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return translation

# --- Example ---
if __name__ == "__main__":
    # Example from plan 
    test_sentence = "En guru en lyric nanage deslike"
    
    translation = translate_colloquial(test_sentence)
    
    print("-" * 20)
    print(f"Final English Translation: {translation}")
    # Expected output should be similar to: "What lyrics mate, I am unhappy"