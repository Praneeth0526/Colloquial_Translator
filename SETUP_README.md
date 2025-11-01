# Kanglish Translation Model Setup

This project creates a translation model for Kanglish (Kannada-English code-mixed) text using transformer models.

## Quick Setup

Run this single command to set everything up:

```bash
python setup_complete.py
```

## Manual Setup (if needed)

If the automatic setup fails, run these steps manually:

### 1. Install Dependencies

```bash
# If using virtual environment
source venv/bin/activate
pip install -r requirements.txt

# Or system-wide
pip install -r requirements.txt
```

### 2. Preprocess Data

The preprocessing script handles multiple data sources:
- `data/raw_data.csv` - Main dataset
- `data/Train_Kanglish.csv` - Word-level lexicon
- `data/rawtext.txt` - Raw text corpus

```bash
python preprocess.py
```

This will create:
- `data/cleaned_corpus.txt` - Cleaned training corpus

### 3. Train Tokenizer

```bash
python train_tokenizer.py
```

This creates:
- `data/tokenizer/kanglish_tokenizer.json` - Tokenizer configuration
- `data/tokenizer/kanglish_vocab.txt` - Vocabulary file

### 4. Train Model

```bash
# With GPU
python train.py

# CPU only (slower)
python train_cpu.py
```

## Data Files Used

### Input Files
- **raw_data.csv**: Main dataset with text data for training
- **Train_Kanglish.csv**: Word-level dictionary mapping words to languages (kn/en)
- **rawtext.txt**: Additional raw text corpus (if available)

### Generated Files
- **cleaned_corpus.txt**: Preprocessed and cleaned text corpus
- **kanglish_tokenizer.json**: Trained WordPiece tokenizer
- **kanglish_vocab.txt**: Vocabulary file

## Why Preprocessing is Needed

The preprocessing step (`preprocess.py`) is essential because:

1. **Data Integration**: Combines multiple data sources (CSV files, text files) into a single training corpus
2. **Text Normalization**: Applies Kanglish-specific normalization rules
3. **Quality Control**: Filters out short/empty lines and duplicates
4. **Tokenizer Preparation**: Creates clean text suitable for tokenizer training

The optimized preprocessing:
- Automatically detects text columns in CSV files
- Processes large files in batches to handle memory constraints
- Extracts words from Train_Kanglish.csv and creates training sentences
- Applies romanization fixes specific to Kannada

## Troubleshooting

### Tokenizer Error
If you get a tokenizer loading error:
```
TypeError: the JSON object must be str, bytes or bytearray, not NoneType
```

This means the tokenizer file is missing or corrupted. Fix by:
```bash
python create_basic_tokenizer.py  # Creates a basic working tokenizer
# OR
python preprocess.py && python train_tokenizer.py  # Full rebuild
```

### Missing Data Files
If data files are missing, the scripts will:
- Create basic sample data for testing
- Use available files and skip missing ones
- Provide clear error messages about what's missing

## File Structure

```
├── data/
│   ├── raw_data.csv           # Main dataset
│   ├── Train_Kanglish.csv     # Word lexicon
│   ├── cleaned_corpus.txt     # Generated: cleaned corpus
│   └── tokenizer/
│       ├── kanglish_tokenizer.json
│       └── kanglish_vocab.txt
├── preprocess.py              # Optimized preprocessing
├── train_tokenizer.py         # Tokenizer training
├── train.py                   # Main model training
└── setup_complete.py          # One-click setup
```

## Next Steps

After setup is complete:
1. Run `python train.py` to start training
2. Monitor training progress and adjust hyperparameters as needed
3. Use `predict.py` or `web_app.py` for inference
