# preprocess.py
import pandas as pd
from sklearn.model_selection import train_test_split
import re
from ai4bharat.transliteration import IndicXlit
import sys

# Initialize the transliterator (Roman -> Kannada)
print("Loading transliteration model (ai4bharat)...")
try:
    # [cite_start]Use beam_width=10 as suggested in the plan for accuracy [cite: 28]
    xlit = IndicXlit(source_lang='rom', target_lang='kan', beam_width=10)
    print("Transliteration model loaded successfully.")
except Exception as e:
    print(f"FATAL ERROR: Could not load transliteration model. {e}", file=sys.stderr)
    print("Please ensure you are in a compatible Python environment (e.g., 3.10) and 'ai4bharat-transliteration' is installed.", file=sys.stderr)
    sys.exit(1) # Exit the script with an error

def pre_normalize_kannada(text: str):
    """
    Applies rule-based cleanup and script standardization (transliteration).
    """
    # [cite_start]1. Rule-based slang/abbreviation mapping (from plan [cite: 31, 32])
    # You should expand this dictionary
    slang_map = {
        "maga": "snehita",
        "guru": "snehita", # Example from plan 
        "hogta idini": "hoguttiddene" # Example from plan [cite: 32]
    }
    for k, v in slang_map.items():
        text = re.sub(r'\b' + re.escape(k) + r'\b', v, text, flags=re.IGNORECASE)
    
    # 2. Check if text is Romanized (Latin script)
    is_romanized = any(c in 'abcdefghijklmnopqrstuvwxyz' for c in text.lower())
    
    if is_romanized:
        # [cite_start]Use the AI4Bharat model to convert Roman -> Native Kannada script [cite: 27]
        try:
            result = xlit.transliterate(text, top_k=1)
            return result[0] # Return the top transliterated string
        except Exception as e:
            print(f"Warning: Transliteration failed for '{text}'. Error: {e}")
            return text # Return original text on failure
    
    # 3. If not Romanized, just return the text with slang fixed
    return text

def main():
    # Load your raw, two-column (colloquial_text, english_translation) dataset
    try:
        df = pd.read_csv('data/raw_data.csv')
    except FileNotFoundError:
        print("Error: 'data/raw_data.csv' not found.", file=sys.stderr)
        print("Please place your 'colloquial_dataset.csv' as 'data/raw_data.csv'.", file=sys.stderr)
        sys.exit(1)

    if not {'colloquial_text', 'english_translation'}.issubset(df.columns):
        print("Error: CSV must contain 'colloquial_text' and 'english_translation' columns.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(df)} raw examples.")

    # Apply the preprocessing pipeline to the colloquial text
    print("Applying preprocessing (transliteration and rule-based cleanup)...")
    df['source_text'] = df['colloquial_text'].apply(pre_normalize_kannada)
    
    # The target text is just the English translation
    df['target_text'] = df['english_translation']
    
    processed_df = df[['source_text', 'target_text']].dropna()
    
    # [cite_start]Split the data (80/20) [cite: 42]
    train_df, val_df = train_test_split(processed_df, test_size=0.2, random_state=42)

    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/val.csv', index=False)
    
    print(f"Successfully processed and saved:")
    print(f"- {len(train_df)} training examples to data/train.csv")
    print(f"- {len(val_df)} validation examples to data/val.csv")

if __name__ == "__main__":
    main()