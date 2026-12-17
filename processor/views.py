
from django.shortcuts import render
from django.conf import settings
from django.templatetags.static import static
from wordcloud import WordCloud
from .sentiment import predict_sentiment
import os

from .text_processor import process_text


def home(request):
    if request.method == 'POST':
        review = request.POST.get('review', '')

        if review.strip():
            results = process_text(review)
            sentiment = predict_sentiment(review)

            # Generate Word Cloud
            wordcloud_text = ' '.join(results['filtered_words'])

            if wordcloud_text.strip():
                wordcloud = WordCloud(
                    width=1000,
                    height=500,
                    background_color='white',
                    colormap='viridis'
                ).generate(wordcloud_text)

                image_path = os.path.join(
                    settings.BASE_DIR,
                    'processor',
                    'static',
                    'processor',
                    'images',
                    'wordcloud.png'
                )

                wordcloud.to_file(image_path)

            context = {
                'review': review,
                'cleaned_text': results['cleaned_text'],
                'tokens': results['tokens'],
                'filtered_words': results['filtered_words'],
                'stemmed_words': results['stemmed_words'],
                'lemmatized_words': results['lemmatized_words'],
                'bow_results': results['bow_results'],
                'tfidf_results': results['tfidf_results'],
                'top_words': results['top_words'],
                'sentiment': sentiment,
            }

            # Store word frequency results in the session
            request.session['top_words'] = results['top_words']

            return render(request, 'processor/result.html', context)

    return render(request, 'processor/home.html')


def analysis(request):
    # Retrieve word frequency results from the session
    top_words = request.session.get('top_words', [])

    context = {
        'top_words': top_words,
        'wordcloud_image': static('processor/images/wordcloud.png')
    }

    return render(request, 'processor/analysis.html', context)
