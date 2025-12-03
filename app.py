"""
Sentiment Analyzer - Flask Web Application
Інтеграція з Google Cloud Natural Language API
"""

from flask import Flask, render_template, request, jsonify
from google.cloud import language_v1
import os

app = Flask(__name__)

# Налаштування Google Cloud
from dotenv import load_dotenv
load_dotenv()

# Спроба використати API Key з .env файлу
api_key = os.getenv('GOOGLE_API_KEY')


def analyze_sentiment(text):
    """
    Аналізує емоційний тон тексту за допомогою Google Cloud NLP API

    Args:
        text (str): Текст для аналізу

    Returns:
        dict: Результати аналізу
    """
    try:
        # Створення клієнта
        api_key = os.getenv('GOOGLE_API_KEY')
        if api_key:
            # Використання API Key
            from google.api_core import client_options
            client = language_v1.LanguageServiceClient(
                client_options=client_options.ClientOptions(
                    api_key=api_key
                )
            )
        else:
            # Використання Service Account
            client = language_v1.LanguageServiceClient()

        # Підготовка документа
        # API автоматично визначить мову
        document = language_v1.Document(
            content=text,
            type_=language_v1.Document.Type.PLAIN_TEXT
        )

        # Виклик API для аналізу тону
        sentiment = client.analyze_sentiment(
            request={'document': document}
        ).document_sentiment

        # Визначення типу тону
        score = sentiment.score
        if score > 0.25:
            sentiment_type = 'positive'
            sentiment_label = 'Позитивний'
            color = 'success'
        elif score < -0.25:
            sentiment_type = 'negative'
            sentiment_label = 'Негативний'
            color = 'danger'
        else:
            sentiment_type = 'neutral'
            sentiment_label = 'Нейтральний'
            color = 'secondary'

        return {
            'success': True,
            'score': round(score, 2),
            'magnitude': round(sentiment.magnitude, 2),
            'type': sentiment_type,
            'label': sentiment_label,
            'color': color
        }

    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


def analyze_entities(text):
    """
    Виділяє сутності з тексту (люди, місця, організації)

    Args:
        text (str): Текст для аналізу

    Returns:
        list: Список знайдених сутностей
    """
    try:
        api_key = os.getenv('GOOGLE_API_KEY')
        if api_key:
            from google.api_core import client_options
            client = language_v1.LanguageServiceClient(
                client_options=client_options.ClientOptions(
                    api_key=api_key
                )
            )
        else:
            client = language_v1.LanguageServiceClient()

        document = language_v1.Document(
            content=text,
            type_=language_v1.Document.Type.PLAIN_TEXT,
        )

        entities = client.analyze_entities(
            request={'document': document}
        ).entities

        entity_list = []
        for entity in entities[:10]:  #Top 10 сутностей
            entity_type_map = {
                1: 'Персона',
                2: 'Місце',
                3: 'Організація',
                4: 'Подія',
                5: 'Твір мистецтва',
                6: 'Товар'
            }

            entity_list.append({
                'name': entity.name,
                'type': entity_type_map.get(entity.type_, 'Інше'),
                'salience': round(entity.salience, 3),
                'mentions': len(entity.mentions)
            })

        return entity_list

    except Exception as e:
        return []


@app.route('/')
def index():
    """Головна сторінка"""
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """API endpoint для аналізу тексту"""
    data = request.get_json()
    text = data.get('text', '')

    if not text:
        return jsonify({'error': 'Текст не надано'}), 400

    # Аналіз тону
    sentiment_result = analyze_sentiment(text)

    if not sentiment_result['success']:
        return jsonify(sentiment_result), 500

    # Аналіз сутностей (опціонально)
    entities = []
    if data.get('analyze_entities', False):
        entities = analyze_entities(text)

    return jsonify({
        'sentiment': sentiment_result,
        'entities': entities
    })


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'OK',
        'message': 'Sentiment Analyzer is running'
    })


if __name__ == '__main__':
    print("🚀 Запуск Sentiment Analyzer...")
    print("📊 Відкрийте http://localhost:5000 в браузері")
    app.run(debug=True, host='0.0.0.0', port=5000)