from transformers import pipeline
import pandas as pd

# ─────────────────────────────────────────
# 1. LOAD PRETRAINED MODEL
# ─────────────────────────────────────────
def load_model():
    print("Loading sentiment model... please wait ⏳")
    model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    print("✅ Model loaded successfully!")
    return model

# ─────────────────────────────────────────
# 2. PREDICT SINGLE TEXT
# ─────────────────────────────────────────
def predict_sentiment(text, model):
    result = model(text[:512])[0]  # limit to 512 tokens

    label_map = {
        'positive': {'label': 'Positive 😊', 'color': 'green'},
        'negative': {'label': 'Negative 😠', 'color': 'red'},
        'neutral':  {'label': 'Neutral 😐',  'color': 'gray'}
    }

    label = result['label'].lower()
    score = round(result['score'] * 100, 2)

    return {
        'sentiment': label_map[label]['label'],
        'color':     label_map[label]['color'],
        'confidence': score,
        'raw_label': label
    }

# ─────────────────────────────────────────
# 3. ANALYZE MULTIPLE TEXTS
# ─────────────────────────────────────────
def analyze_batch(texts, model):
    results = []
    for text in texts:
        result = predict_sentiment(text, model)
        results.append({
            'Text': text[:60] + '...' if len(text) > 60 else text,
            'Sentiment': result['sentiment'],
            'Confidence': f"{result['confidence']}%"
        })
    return pd.DataFrame(results)

# ─────────────────────────────────────────
# 4. TEST
# ─────────────────────────────────────────
if __name__ == '__main__':
    model = load_model()

    test_texts = [
        "This product is absolutely amazing! I love it!",
        "Worst experience ever. Total waste of money.",
        "The item arrived on time. It is okay.",
        "I am so happy with this purchase!",
        "Very disappointing. Would not recommend."
    ]

    print("\n🧪 Testing Sentiment Analysis:")
    print("=" * 60)
    for text in test_texts:
        result = predict_sentiment(text, model)
        print(f"\nText      : {text}")
        print(f"Sentiment : {result['sentiment']}")
        print(f"Confidence: {result['confidence']}%")
