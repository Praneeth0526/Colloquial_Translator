import os
from transformers import pipeline, BertTokenizerFast, BertForMaskedLM

# --- FILE PATHS ---
# This is the path where your final, trained model was saved
MODEL_PATH = 'models/kanglish_bert_base/final'


def main():
    """
    Loads the trained Kanglish model and tests it with the
    'fill-mask' pipeline.
    """

    # Check if the model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model directory not found at {MODEL_PATH}")
        print("Please make sure you have run train_model.py successfully.")
        return

    print(f"Loading model and tokenizer from: {MODEL_PATH}")

    # Load the model and tokenizer
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
    model = BertForMaskedLM.from_pretrained(MODEL_PATH)

    # Set up the 'fill-mask' pipeline
    # We set top_k=5 to see the top 5 predictions
    fill_mask = pipeline(
        "fill-mask",
        model=model,
        tokenizer=tokenizer,
        top_k=5
    )

    print("\n--- Model Test ---")
    print("Type a Kanglish sentence with '[MASK]' to see predictions.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            text = input("Input > ")
            if text.lower() in ['quit', 'exit']:
                break

            if '[MASK]' not in text:
                print("No '[MASK]' token found. Try again.")
                continue

            # Get the predictions
            predictions = fill_mask(text)

            print(f"\nPredictions for: '{text}'")
            print("=" * 30)

            # --- THIS IS THE FIX ---
            # We must check if the output is for a single mask (List[Dict])
            # or multiple masks (List[List[Dict]]).

            if predictions and isinstance(predictions[0], dict):
                # Single mask case: predictions is List[Dict]
                for result in predictions:
                    token_str = result['token_str']
                    score = result['score']
                    print(f"  Token: {token_str:<15} | Score: {score:.4f}")

            elif predictions and isinstance(predictions[0], list):
                # Multiple mask case: predictions is List[List[Dict]]
                mask_num = 1
                for mask_predictions in predictions:
                    print(f"--- Top 5 for MASK {mask_num} ---")
                    for result in mask_predictions:
                        token_str = result['token_str']
                        score = result['score']
                        print(f"  Token: {token_str:<15} | Score: {score:.4f}")
                    mask_num += 1
                    print("-" * 30)

            print("=" * 30)
            print("")

        except Exception as e:
            print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()