import pandas as pd
import re
import sys
import os

# --- FILE PATHS ---
# This is our new main dataset
RAW_CORPUS_FILE = 'data/rawtext.txt'

# This is our word-level dictionary (we'll use this later for vocabulary)
LEXICON_FILE = 'data/Train_Kanglish.csv'

# --- OUTPUT FILE ---
# The output will be a single, clean text file
DATA_DIR = 'data'
CLEANED_CORPUS_FILE = os.path.join(DATA_DIR, 'cleaned_corpus.txt')


def pre_normalize_romanized(text: str):
    """
    Applies rule-based cleanup for Kannada-English code-mixed text.
    (This is the same excellent function you provided)
    """
    if not isinstance(text, str):
        return ""  # Handle potential empty/NaN rows

    # Clean whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())

    # Common Kannada romanization normalizations
    romanization_fixes = {
        # Double letters
        r'(\w)\1{2,}': r'\1\1',  # Reduce multiple repeated chars to double

        # Common Kannada sound variations
        r'\banu\b': 'anu',
        r'\bhogta\b': 'hogutta',
        r'\bidini\b': 'iddene',
        r'\bmaga\b': 'maga',
        r'\bguru\b': 'guru',

        # English contractions
        r"won't": "will not",
        r"can't": "cannot",
        r"n't": " not",
        r"'re": " are",
        r"'ve": " have",
        r"'ll": " will",
        r"'d": " would"
    }

    for pattern, replacement in romanization_fixes.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Remove excessive punctuation
    text = re.sub(r'[.]{2,}', '.', text)
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)

    return text.strip()


def main():
    """
    Main preprocessing function to clean the raw text corpus
    from rawtext.txt.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Loading raw corpus from {RAW_CORPUS_FILE}...")
    try:
        with open(RAW_CORPUS_FILE, 'r', encoding='utf-8') as f:
            raw_lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: {RAW_CORPUS_FILE} not found. Make sure it's in the correct path.")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)

    print(f"Found {len(raw_lines)} raw lines.")

    cleaned_lines = []
    processed_count = 0
    for line in raw_lines:
        clean_line = pre_normalize_romanized(line)

        # Filter out empty or very short lines
        if len(clean_line) > 3:
            cleaned_lines.append(clean_line)
        processed_count += 1

    print(f"Processed {processed_count} lines. Kept {len(cleaned_lines)} clean lines.")

    # Save the new, clean corpus to a single text file
    with open(CLEANED_CORPUS_FILE, 'w', encoding='utf-8') as f:
        for line in cleaned_lines:
            f.write(line + '\n')

    print(f"\nSuccessfully saved clean corpus to {CLEANED_CORPUS_FILE}")
    print(f"This file is now ready for training.")

    # We can still load the lexicon to get stats, as the old script did
    try:
        kanglish_df = pd.read_csv(LEXICON_FILE)
        print(f"\nAlso loaded {len(kanglish_df)} words from lexicon {LEXICON_FILE}.")
    except Exception as e:
        print(f"\nWarning: Could not load {LEXICON_FILE}. {e}")

    print("\nSample of cleaned data:")
    for line in cleaned_lines[:5]:
        print(f"  > {line}")

    return


if __name__ == "__main__":
    main()