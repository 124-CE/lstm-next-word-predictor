# LSTM Next-Word Predictor

A word-level next-word prediction application built with **TensorFlow/Keras** and deployed with **Streamlit Community Cloud**.

<p align="left">
  <a href="https://lstm-next-word-predictor-hwz5hz2vjhvvmskipvkqjm.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live Streamlit app" />
  </a>
</p>

**[Launch the live application](https://lstm-next-word-predictor-hwz5hz2vjhvvmskipvkqjm.streamlit.app/)** · **[View source code](https://github.com/124-CE/lstm-next-word-predictor)**

---

## Overview

This project explores **word-level language modelling** by training an LSTM network to predict a likely next word from a user-provided text context.

The model was trained on a sample of the **Cornell Movie-Dialogs Corpus**. The repository includes the trained Keras model, the tokenizer fitted during training, the model configuration, and two lightweight interfaces:

- **Streamlit** — the deployed interactive application.
- **Gradio** — an alternative interface that can be run locally.

The application returns the five highest-scoring candidate words for the supplied context.

## Live demo

Try the deployed application:

**[LSTM Next-Word Predictor — Streamlit Community Cloud](https://lstm-next-word-predictor-hwz5hz2vjhvvmskipvkqjm.streamlit.app/)**

Enter a partial sentence, select **Predict next words**, and inspect the model's top-five suggestions and softmax scores.

## Model architecture

| Component | Configuration |
|---|---|
| Input | Token sequence of length 29 |
| Tokenization | Keras Tokenizer with an OOV token |
| Embedding | 100-dimensional word embeddings |
| Recurrent layer | LSTM with 128 units |
| Output layer | Dense layer with 10,000 outputs and softmax activation |
| Prediction | Top 5 vocabulary candidates |

The tokenizer and sequence preparation used for inference are the same artifacts and conventions used during training. The input is converted to token IDs, pre-padded/truncated to the expected length, passed through the model, and mapped back to words using the tokenizer's reverse index.

## Inference workflow

1. **Text input:** The user enters a partial sentence.
2. **Tokenization:** The saved tokenizer converts words into integer IDs.
3. **Sequence preparation:** The sequence is pre-padded or truncated to 29 positions.
4. **Model inference:** The Embedding–LSTM network produces a softmax score for each output vocabulary item.
5. **Ranking:** Candidate token IDs are sorted by score.
6. **Word mapping:** The tokenizer's reverse vocabulary maps the selected IDs back to words.
7. **Display:** The interface presents the five highest-scoring candidates.

The model's displayed softmax scores are ranking scores; they should not be interpreted as calibrated probabilities that a suggestion is correct.

## Project structure

```text
lstm-next-word-predictor/
├── streamlit_app.py       # Deployed Streamlit interface
├── app.py                 # Alternative Gradio interface
├── next_word_lstm.keras   # Trained TensorFlow/Keras model
├── tokenizer.json         # Tokenizer and vocabulary from training
├── config.json            # Input length, vocabulary size and top-k setting
├── requirements.txt       # Pinned Python dependencies
├── README.md              # Project documentation
└── .gitignore
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/124-CE/lstm-next-word-predictor.git
cd lstm-next-word-predictor
```

### 2. Create and activate an environment

The application was developed with Python 3.13.

Using Conda:

```bash
conda create -n lstm-app python=3.13 -y
conda activate lstm-app
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the Streamlit application

```bash
streamlit run streamlit_app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

### Alternative: run the Gradio interface

The repository also contains a Gradio interface:

```bash
python app.py
```

Open the local URL printed by Gradio (usually `http://127.0.0.1:7860`).

## Tech stack

- **Language:** Python
- **Deep learning:** TensorFlow, Keras
- **Numerical computing:** NumPy
- **App interfaces:** Streamlit and Gradio
- **Deployment:** Streamlit Community Cloud
- **Version control:** Git and GitHub

## Dataset and reference

The model was trained on a sample of the **Cornell Movie-Dialogs Corpus**.

- [Cornell Movie-Dialogs Corpus — source and dataset information](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html)
- Danescu-Niculescu-Mizil, C. and Lee, L. (2011). [*Chameleons in Imagined Conversations: A New Approach to Understanding Coordination of Linguistic Style in Dialogs*](https://aclanthology.org/W11-0609/). Proceedings of the 2nd Workshop on Cognitive Modeling and Computational Linguistics, pp. 76–87.

The raw dataset is not included in this repository. Please consult the original dataset source for its access and usage terms before reusing or redistributing the data or derived artifacts.

## Limitations

- This is an educational, word-level next-word predictor, not a general-purpose language model.
- Predictions are restricted to the model's learned output vocabulary.
- Unseen words may be mapped to the tokenizer's OOV token.
- The training corpus consists of movie dialogue, so suggestions may reflect that domain and may not fit every writing context.
- Softmax scores are not calibrated measures of correctness.
- The project predicts one next word at a time; it does not generate or evaluate complete sentences.

## Future improvements

Potential extensions include comparing LSTM and GRU models under the same data split, evaluating top-k accuracy and perplexity on a held-out test set, improving the evaluation split, and exploring attention-based or transformer language models.

---

**Author:** [Krishna Keshav](https://github.com/124-CE) · [GitHub profile](https://github.com/124-CE)
