# IMDB Sentiment Analysis Web App

A Django web application and NLP notebook for preprocessing movie reviews, visualizing word frequencies with a word cloud, and predicting review sentiment using a pre-trained TF-IDF + machine learning model.

## Features

- **Text Preprocessing Pipeline (`processor/text_processor.py`)**:
  - Lowercasing, HTML tag removal, URL removal, punctuation & digit stripping, and whitespace normalization
  - Tokenization (`nltk.word_tokenize`) and English stopword removal
  - Stemming (`PorterStemmer`) and Lemmatization (`WordNetLemmatizer`)
  - Bag-of-Words (`CountVectorizer`), TF-IDF (`TfidfVectorizer`), and Top-20 word frequency extraction
- **Sentiment Prediction (`processor/sentiment.py`)**:
  - Loads pre-trained `sentiment_model.pkl` and `tfidf_vectorizer.pkl` from `processor/ml_models/`
- **Word Cloud & Analysis View (`/analysis/`)**:
  - Generates a word cloud image (`wordcloud.png`) from filtered review tokens and displays top word frequencies

## Project Structure

```text
IMDBwebapplication/
├── imdb_project/                          # Django project configuration (settings, urls, wsgi/asgi)
├── processor/                             # Main Django app
│   ├── ml_models/                         # Pre-trained sentiment_model.pkl & tfidf_vectorizer.pkl
│   ├── static/processor/                  # CSS and generated wordcloud.png
│   ├── templates/processor/               # home.html, result.html, analysis.html, base.html
│   ├── sentiment.py                       # Model loading and predict_sentiment()
│   ├── text_processor.py                  # NLP preprocessing, BoW, TF-IDF, word frequencies
│   ├── urls.py                            # App routes ('/' and '/analysis/')
│   └── views.py                           # Request handling and word cloud generation
├── text_processing&sentimental_analysis.ipynb  # Exploratory NLP & model training notebook
├── manage.py
└── requirements.txt
```

## Tech Stack

- **Backend**: Python 3.10+, Django 5.2
- **NLP & ML**: NLTK, scikit-learn, joblib, pandas, numpy
- **Visualization**: WordCloud, matplotlib, seaborn, Pillow

## Local Setup & Run Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/Kadingela-Ramya/IMDB-Sentiment-Analysis-Webapp.git
   cd IMDB-Sentiment-Analysis-Webapp
   ```

2. **Create and activate a virtual environment**
   - **Windows (Command Prompt):**
     ```bat
     python -m venv venv
     venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download required NLTK data**
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
   ```

5. **Apply database migrations** *(required for Django sessions)*
   ```bash
   python manage.py migrate
   ```

6. **Run the development server**
   ```bash
   python manage.py runserver
   ```
   Open `http://127.0.0.1:8000/` in your browser to submit a review and view sentiment & NLP analysis, or visit `http://127.0.0.1:8000/analysis/` for the word cloud and top-word breakdown.

## Dataset (Optional — For Running the Notebook)

The raw `IMDB Dataset.csv` file is excluded from the repository due to its file size (~63 MB). If you want to re-run `text_processing&sentimental_analysis.ipynb`, download the IMDB 50K Movie Reviews dataset (e.g., from Kaggle) and place `IMDB Dataset.csv` inside an `IMDB Dataset.csv/` directory in the project root.
