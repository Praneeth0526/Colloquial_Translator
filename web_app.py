#!/usr/bin/env python3
"""
Simple Flask web interface for the colloquial Kannada translator
"""
from flask import Flask, render_template, request, jsonify
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = "./flan_t5_cpu_model"
print("Loading translation model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
model.eval()

def translate_text(text):
    """Translate colloquial Kannada to English"""
    inputs = tokenizer(text, return_tensors="pt", max_length=32, truncation=True)
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=64,
            num_beams=4,
            length_penalty=0.6,
            early_stopping=True
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Colloquial Kannada Translator</title>
        <style>
            body { font-family: Arial; margin: 50px; background: #f5f5f5; }
            .container { max-width: 600px; margin: auto; background: white; padding: 30px; border-radius: 10px; }
            textarea { width: 100%; height: 100px; margin: 10px 0; padding: 10px; border: 2px solid #ddd; border-radius: 5px; }
            button { background: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 5px; cursor: pointer; }
            button:hover { background: #0056b3; }
            .result { margin-top: 20px; padding: 15px; background: #e7f3ff; border-radius: 5px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌟 Colloquial Kannada → English Translator</h1>
            <p>Enter your colloquial Kannada text (mixing Kannada + English):</p>
            
            <form id="translateForm">
                <textarea id="inputText" placeholder="Example: Avanu totally boring aagidaane."></textarea>
                <br>
                <button type="submit">Translate</button>
            </form>
            
            <div id="result" class="result" style="display:none;">
                <h3>Translation:</h3>
                <p id="translation"></p>
            </div>
        </div>

        <script>
            document.getElementById('translateForm').onsubmit = function(e) {
                e.preventDefault();
                const text = document.getElementById('inputText').value;
                
                fetch('/translate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({text: text})
                })
                .then(response => response.json())
                .then(data => {
                    document.getElementById('translation').textContent = data.translation;
                    document.getElementById('result').style.display = 'block';
                });
            };
        </script>
    </body>
    </html>
    '''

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