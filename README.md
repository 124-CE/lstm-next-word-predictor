
---
title: LSTM Next-Word Predictor
emoji: 💬
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
python_version: "3.13"
app_file: app.py
pinned: false
---
# LSTM Next-Word Predictor

An interactive next-word prediction application built using
an LSTM neural network with TensorFlow/Keras and Gradio.

## Project Overview

This project implements a next-word prediction model trained
on a sample of the Cornell Movie-Dialogs Corpus.

Given a partial sentence, the model predicts the five
highest-scoring candidate words that could follow it.

## Model Architecture

- Embedding Layer: 100-dimensional word embeddings
- LSTM Layer: 128 units
- Dense Output Layer: Softmax activation
- Vocabulary limit: 10,000
- Maximum context length: 29 tokens

## Dataset

Cornell Movie-Dialogs Corpus.

Original dataset:
https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html

Reference:
Danescu-Niculescu-Mizil, C. and Lee, L. (2011).
Chameleons in imagined conversations: A new approach
to understanding coordination of linguistic style in dialogs.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Gradio
- Hugging Face Spaces

## Project Structure

```text
next-word-predictor/
|
|-- app.py
|-- next_word_lstm.keras
|-- tokenizer.json
|-- config.json
|-- requirements.txt
|-- README.md
```

## How It Works

1. User enters a partial sentence.
2. The saved tokenizer converts words into token IDs.
3. Input is padded to the required sequence length.
4. The trained LSTM generates vocabulary scores.
5. The application returns the top five predictions.

## Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

## Limitations

This is an educational next-word prediction model.
Its predictions are based on a limited training sample
and may not always be contextually appropriate.

The displayed scores are softmax scores, not calibrated
probabilities of correctness.
