import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import gradio as gr

from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.utils import pad_sequences

# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent

# Locate the saved model, tokenizer and configuration
MODEL_PATH = BASE_DIR / "next_word_lstm.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
CONFIG_PATH = BASE_DIR / "config.json"

# Load the trained LSTM model
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("LSTM model loaded successfully!")

# Load the original tokenizer
with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
    tokenizer = tokenizer_from_json(f.read())

print("Tokenizer loaded successfully!")


# Load model configuration
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

INPUT_LENGTH = config["input_length"]
TOP_K = config.get("top_k", 5)

print("Configuration loaded successfully!")
print("Input length:", INPUT_LENGTH)
print("Top predictions:", TOP_K)


def predict_next_words(text):

    # 1. Check the user's input
    if not text or not text.strip():
        return "Please enter a sentence."

    # 2. Convert the sentence into numerical token IDs
    sequence = tokenizer.texts_to_sequences([text])[0]

    if len(sequence) == 0:
        return "Please enter some recognizable words."

    # 3. Pad the sequence to match training input length
    padded_sequence = pad_sequences(
        [sequence],
        maxlen=INPUT_LENGTH,
        padding="pre",
        truncating="pre"
    )

    # 4. Get the predicted probabilities from the LSTM
    predictions = model.predict(
        padded_sequence,
        verbose=0
    )[0]

    # 5. Sort token IDs by predicted probability
    top_indices = np.argsort(predictions)[::-1]

    # 6. Identify the OOV token ID
    oov_id = tokenizer.word_index.get(tokenizer.oov_token)

    results = []

    # 7. Convert token IDs back into words
    for index in top_indices:

        index = int(index)

        # Ignore padding and OOV predictions
        if index == 0 or index == oov_id:
            continue

        word = tokenizer.index_word.get(index)

        if word is None:
            continue

        score = float(predictions[index])

        results.append(
            f"{len(results) + 1}. **{word}** — {score:.2%}"
        )

        if len(results) == TOP_K:
            break

    if not results:
        return "No suitable predictions found."

    return "### Top next-word suggestions\n\n" + "\n\n".join(results)

demo = gr.Interface(

    # Function that Gradio will execute
    fn=predict_next_words,

    # User input
    inputs=gr.Textbox(
        lines=2,
        label="Enter your sentence",
        placeholder="Example: I love..."
    ),

    # Prediction output
    outputs=gr.Markdown(),

    # Application title
    title="LSTM Next-Word Predictor",

    description=(
        "Enter a sentence and let our LSTM model "
        "suggest the five highest-scoring next words."
    ),

    # Example inputs
    examples=[
        ["I love"],
        ["What are you"],
        ["I don't know"],
        ["You are so"]
    ]
)

if __name__ == "__main__":
    demo.launch()`~`