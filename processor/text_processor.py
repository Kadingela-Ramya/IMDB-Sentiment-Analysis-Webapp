
import re
import string
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from collections import Counter


def process_text(review):

    # 1. Convert text to lowercase
    lowercase_text = review.lower()

    # 2. Remove HTML tags
    cleaned_text = re.sub(r'<.*?>', '', lowercase_text)

    # 3. Remove URLs
    cleaned_text = re.sub(r'http\S+|www\S+', '', cleaned_text)

    # 4. Remove punctuation
    cleaned_text = cleaned_text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # 5. Remove numbers
    cleaned_text = re.sub(r'\d+', '', cleaned_text)

    # 6. Remove extra spaces
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

    # 7. Tokenization
    tokens = word_tokenize(cleaned_text)

    # 8. Stopword removal
    stop_words = set(stopwords.words('english'))

    filtered_words = [
        word for word in tokens
        if word not in stop_words
    ]

    # 9. Stemming
    stemmer = PorterStemmer()

    stemmed_words = [
        stemmer.stem(word)
        for word in filtered_words
    ]

    # 10. Lemmatization
    lemmatizer = WordNetLemmatizer()

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in filtered_words
    ]

        # 11. Bag of Words
    final_text = ' '.join(lemmatized_words)

    bow_vectorizer = CountVectorizer()
    bow_matrix = bow_vectorizer.fit_transform([final_text])

    bow_features = bow_vectorizer.get_feature_names_out()
    bow_values = bow_matrix.toarray()[0]

    bow_results = list(zip(bow_features, bow_values))

    # 12. TF-IDF
    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform([final_text])

    tfidf_features = tfidf_vectorizer.get_feature_names_out()
    tfidf_values = tfidf_matrix.toarray()[0]

    tfidf_results = list(zip(tfidf_features, tfidf_values))

        # 13. Word Frequency Analysis
    word_frequency = Counter(filtered_words)

    top_words = word_frequency.most_common(20)

    return {
        'cleaned_text': cleaned_text,
        'tokens': tokens,
        'filtered_words': filtered_words,
        'stemmed_words': stemmed_words,
        'lemmatized_words': lemmatized_words,
        'bow_results': bow_results,
        'tfidf_results': tfidf_results,
        'top_words': top_words
    }
