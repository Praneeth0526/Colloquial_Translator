#!/usr/bin/env python3
"""
Simple Flask web interface for the colloquial Kannada translator
"""
from flask import Flask, render_template, request, jsonify
import torch
from transformers import BertTokenizerFast, EncoderDecoderModel

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = 'models/kanglish_translator_final/final'
print("Loading translation model...")

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)
model = EncoderDecoderModel.from_pretrained(MODEL_PATH).to(device)
model.eval()

def translate_text(text):
    """Translate colloquial Kannada to English"""
    inputs = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt"
    )

    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_length=64,
            num_beams=4,
            early_stopping=True
        )
    decoded_translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Post-process to normalize spaces
    return " ".join(decoded_translation.split())

@app.route('/')
def home():
    # The HTML template is now in a separate file
    return render_template("index.html")

@app.route('/translate', methods=['POST'])
def translate():
    data = request.json
    text = data.get('text', '')
    if text:
        translation = translate_text(text)
        return jsonify({'translation': translation})
    return jsonify({'error': 'No text provided'})

if __name__ == '__main__':
    print("🚀 Starting web interface at http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)