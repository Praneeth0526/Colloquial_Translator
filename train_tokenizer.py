import pandas as pd
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
import os
import sys

# --- FILE PATHS ---
CLEANED_CORPUS_FILE = 'data/cleaned_corpus.txt'
LEXICON_FILE = 'data/Train_Kanglish.csv'
TOKENIZER_DIR = 'data/tokenizer'
TOKENIZER_FILE = os.path.join(TOKENIZER_DIR, 'kanglish_tokenizer.json')
VOCAB_FILE = os.path.join(TOKENIZER_DIR, 'kanglish_vocab.txt')

# --- TOKENIZER SETTINGS ---
VOCAB_SIZE = 30000
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def load_lexicon_words():
    """
    Loads all unique words from our Train_Kanglish.csv lexicon.
    """
    print(f"Loading lexicon from {LEXICON_FILE}...")
    try:
        df = pd.read_csv(LEXICON_FILE)
        words = set(df['word'].dropna().astype(str).str.strip().tolist())
        print(f"Loaded {len(words)} unique words from lexicon.")
        return list(words)
    except FileNotFoundError:
        print(f"Warning: Lexicon file {LEXICON_FILE} not found. Proceeding without it.")
        return []
    except Exception as e:
        print(f"Error loading lexicon: {e}")
        return []


def main():
    """
    Trains a WordPiece tokenizer on the cleaned corpus and adds
    words from the lexicon.
    """
    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    # 1. Initialize the Tokenizer
    tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))

    # --- (NEW SECTION) ---
    # 2. Set up the Normalizer
    # This is the fix. We explicitly add a normalizer (lowercase + strip)
    # so it is not 'null' in the saved file.
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFC(),
        normalizers.Lowercase(),
        normalizers.StripAccents()
    ])
    # --- (END NEW SECTION) ---

    # 3. Set up the Pre-Tokenizer
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    # 4. Set up the Trainer
    # We must explicitly set lowercase=False here because our
    # normalizer is *already* handling it.
    trainer = trainers.WordPieceTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        lowercase=False  # Normalizer handles this
    )

    # 5. Train the Tokenizer
    print(f"Training tokenizer on {CLEANED_CORPUS_FILE}...")
    try:
        tokenizer.train([CLEANED_CORPUS_FILE], trainer=trainer)
        print("Training complete.")
    except Exception as e:
        print(f"Error during training: {e}")
        print(f"Please check that {CLEANED_CORPUS_FILE} exists and is not empty.")
        sys.exit(1)

    # 6. Load and Add Lexicon Words
    lexicon_words = load_lexicon_words()
    if lexicon_words:
        new_tokens_count = tokenizer.add_tokens(lexicon_words)
        print(f"Added {new_tokens_count} new tokens from the lexicon.")

    # 7. Set up the Decoder
    tokenizer.decoder = decoders.WordPiece(prefix="##")

    # 8. Save the Tokenizer
    tokenizer.save(TOKENIZER_FILE)
    print(f"\nSuccessfully saved tokenizer config to: {TOKENIZER_FILE}")

    # 9. Save the vocab.txt file
    print(f"Saving vocabulary file to: {VOCAB_FILE}...")
    vocab = tokenizer.get_vocab()
    sorted_vocab = sorted(vocab.items(), key=lambda item: item[1])

    with open(VOCAB_FILE, 'w', encoding='utf-8') as f:
        for token, _ in sorted_vocab:
            f.write(token + '\n')

    print("Vocabulary file saved.")

    # 10. Test the tokenizer
    print("\n--- Tokenizer Test ---")
    test_sentence = "Nange oota beku, how are you?"
    encoding = tokenizer.encode(test_sentence)

    print(f"Original: '{test_sentence}'")
    print(f"Tokens:   {encoding.tokens}")
    print(f"Token IDs: {encoding.ids}")

    decoded = tokenizer.decode(encoding.ids)
    print(f"Decoded:  '{decoded}'")  # Will be lowercase due to normalizer


if __name__ == "__main__":
    main()