import json
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
# Path to the trainer state file from your last training run
TRAINER_STATE_PATH = 'trained_model/checkpoint-100/trainer_state.json'
# Where to save the output plot
OUTPUT_DIR = 'training_reports'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'training_metrics.png')

def plot_metrics():
    """
    Loads training and evaluation metrics from a trainer_state.json file
    and generates a plot of loss and accuracy (CHRF score).
    """
    if not os.path.exists(TRAINER_STATE_PATH):
        print(f"Error: Trainer state file not found at {TRAINER_STATE_PATH}")
        print("Please ensure you have trained a model and the path is correct.")
        return

    print(f"Loading metrics from {TRAINER_STATE_PATH}...")
    with open(TRAINER_STATE_PATH, 'r') as f:
        data = json.load(f)

    log_history = data.get('log_history', [])
    if not log_history:
        print("No log history found in the file.")
        return

    # Separate logs for training and evaluation
    train_logs = [log for log in log_history if 'loss' in log and 'eval_loss' not in log]
    eval_logs = [log for log in log_history if 'eval_loss' in log]

    # Extract data points for plotting
    train_steps = [log['step'] for log in train_logs]
    train_loss = [log['loss'] for log in train_logs]
    eval_steps = [log['step'] for log in eval_logs]
    eval_loss = [log['eval_loss'] for log in eval_logs]
    eval_chrf = [log['eval_chrf'] for log in eval_logs]

    print(f"Found {len(train_logs)} training steps and {len(eval_logs)} evaluation steps.")

    # --- PLOTTING ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Translator Model Training and Evaluation Metrics', fontsize=16)

    # Plot 1: Training and Validation Loss
    ax1.plot(train_steps, train_loss, 'o-', label='Training Loss', color='royalblue')
    ax1.plot(eval_steps, eval_loss, 's-', label='Validation Loss', color='darkorange')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training vs. Validation Loss')
    ax1.legend()
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Plot 2: Validation Accuracy (CHRF Score)
    ax2.plot(eval_steps, eval_chrf, '^-', label='Validation CHRF Score', color='green')
    ax2.set_xlabel('Training Steps')
    ax2.set_ylabel('CHRF Score')
    ax2.set_title('Validation Accuracy (CHRF)')
    ax2.legend()
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

    # --- SAVE THE PLOT ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUTPUT_FILE)

    print(f"\nSuccessfully generated and saved the plot to: {OUTPUT_FILE}")

if __name__ == "__main__":
    plot_metrics()

