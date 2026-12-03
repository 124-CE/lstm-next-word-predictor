
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import streamlit as st

from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.utils import pad_sequences


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LSTM Next-Word Predictor",
    page_icon="💬",
    layout="centered"
)


# ==========================================
# 2. LOCATE PROJECT FILES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "next_word_lstm.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
CONFIG_PATH = BASE_DIR / "config.json"


# ==========================================
# 3. LOAD MODEL AND TOKENIZER
# ==========================================

@st.cache_resource(show_spinner="Loading your LSTM model...")
def load_artifacts():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    input_length = int(config["input_length"])
    vocab_size = int(config["vocab_size"])
    top_k = int(config.get("top_k", 5))

    if model.input_shape[1] != input_length:
        raise ValueError("Model input length does not match config.json")

    if model.output_shape[-1] != vocab_size:
        raise ValueError("Model vocabulary size does not match config.json")

    return model, tokenizer, input_length, top_k


try:

    model, tokenizer, INPUT_LENGTH, TOP_K = load_artifacts()

except Exception as e:

    st.error("Unable to load the trained model or tokenizer.")
    st.exception(e)
    st.stop()


# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================

def predict_next_words(text):

    if not text or not text.strip():
        return []

    sequence = tokenizer.texts_to_sequences([text])[0]

    if not sequence:
        return []

    padded_sequence = pad_sequences(
        [sequence],
        maxlen=INPUT_LENGTH,
        padding="pre",
        truncating="pre"
    )

    probabilities = model(
        padded_sequence,
        training=False
    ).numpy()[0]

    top_indices = np.argsort(probabilities)[::-1]

    oov_id = tokenizer.word_index.get(tokenizer.oov_token)

    results = []

    for index in top_indices:

        index = int(index)

        if index == 0 or index == oov_id:
            continue

        word = tokenizer.index_word.get(index)

        if word is None:
            continue

        score = float(probabilities[index])

        results.append({
            "Rank": len(results) + 1,
            "Next word": word,
            "Model score": score
        })

        if len(results) == TOP_K:
            break

    return results


# ==========================================
# 5. STREAMLIT INTERFACE
# ==========================================

st.title("💬 LSTM Next-Word Predictor")

st.markdown(
    """
    ### Predict the next word in a sentence

    Enter a partial sentence and let our trained LSTM
    model suggest the five highest-scoring next words.
    """
)

st.divider()


# Model information
with st.expander("About this model"):

    st.write(
        """
        This application uses a Long Short-Term Memory
        (LSTM) neural network trained on a sample of the
        Cornell Movie-Dialogs Corpus.
        """
    )

    st.write("**Model architecture:**")
    st.write("- Embedding dimension: 100")
    st.write("- LSTM units: 128")
    st.write("- Vocabulary size: 10,000")
    st.write("- Input sequence length: 29")

    st.write("**Framework:** TensorFlow / Keras")


# User input
with st.form("prediction_form"):

    user_text = st.text_area(
        "Enter your sentence",
        placeholder="Example: I love...",
        value="I love",
        height=100
    )

    submitted = st.form_submit_button(
        "Predict next words",
        type="primary",
        width="stretch"
    )


# Prediction output
if submitted:

    if not user_text.strip():

        st.warning("Please enter a sentence.")

    else:

        with st.spinner("Predicting next words..."):

            results = predict_next_words(user_text)

        if results:

            st.subheader("Top 5 next-word suggestions")

            st.caption(
                "Scores are the model's softmax outputs, "
                "not calibrated probabilities of correctness."
            )

            for result in results:

                st.markdown(
                    f"**{result['Rank']}. {result['Next word']}**"
                )

                st.progress(
                    result["Model score"],
                    text=f"Model score: {result['Model score']:.2%}"
                )

        else:

            st.warning(
                "The input could not be converted into "
                "a suitable sequence. Try another sentence."
            )


st.divider()

st.caption(
    "Built using Python, TensorFlow, Keras and Streamlit."
)
