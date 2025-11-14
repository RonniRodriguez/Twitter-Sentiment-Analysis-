

An interactive demo that trains several classic machine-learning models on A Kaggle dataset, serves the best performer, and lets you explore predictions in a tweet-themed UI.

## Setup

```bash
cd "/Users/ronnirodriguez/cursor/Twitter Sentiment Analysis"
python3 -m venv .venv
source .venv/bin/activate
.venv/bin/pip install -r requirements.txt
```

If you already created the virtual environment earlier, simply activate it and install the requirements.

## Usage

- **CLI summary:**  
  ```bash
  source .venv/bin/activate
  python main.py
  ```  
  Downloads the dataset (via `kagglehub`), trains the candidate models, prints their validation accuracy, shows sample predictions, and emits example generated tweets.

- **Interactive UI:**  
  ```bash
  source .venv/bin/activate
  streamlit run app.py
  ```  
  Loads one tweet at a time, displays it with Twitter-like styling, and offers:
  - `Analyze Sentiment` – predict the tweet’s sentiment.
  - `Next Tweet` – move to another sample from the validation set.
  - `Generate Similar Tweet` – craft a new tweet with a similar sentiment using a simple Markov model derived from the training data.

## Requirements

The project depends on:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `nltk`
- `scikit-learn`
- `joblib`
- `kagglehub`
- `streamlit`

See `requirements.txt` for pinned versions. The first run will also download the necessary NLTK corpora automatically.


