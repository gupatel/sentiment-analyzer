# ─────────────────────────────────────────
# ALL IMPORTS
# ─────────────────────────────────────────
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import re
from transformers import pipeline

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎭",
    layout="wide"
)

# ─────────────────────────────────────────
# LOAD MODEL — directly here, no import
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    return model

model = load_model()

# ─────────────────────────────────────────
# PREDICT FUNCTION
# ─────────────────────────────────────────
def predict_sentiment(text, model):
    result = model(text[:512])[0]
    label_map = {
        'positive': {'label': 'Positive 😊', 'color': 'green'},
        'negative': {'label': 'Negative 😠', 'color': 'red'},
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
# ANALYZE BATCH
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
# HEADER
# ─────────────────────────────────────────
st.title("🎭 AI Sentiment Analysis Tool")
st.markdown("Analyze the emotion in any text instantly")
st.markdown("---")

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔍 Single Analysis",
    "📋 Batch Analysis",
    "📊 Demo Dashboard"
])

# ─────────────────────────────────────────
# TAB 1 — SINGLE TEXT
# ─────────────────────────────────────────
with tab1:
    st.subheader("Analyze a Single Text")
    col1, col2 = st.columns([2, 1])

    with col1:
        user_text = st.text_area(
            "Enter any text:",
            height=150,
            placeholder="Type something here..."
        )
        if st.button("🚀 Analyze Sentiment", use_container_width=True):
            if user_text.strip() == "":
                st.warning("Please enter some text first!")
            else:
                with st.spinner("Analyzing..."):
                    result = predict_sentiment(user_text, model)

                if result['color'] == 'green':
                    st.success(f"## {result['sentiment']}")
                else:
                    st.error(f"## {result['sentiment']}")

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result['confidence'],
                    title={'text': "Confidence Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': result['color']},
                        'steps': [
                            {'range': [0, 50],   'color': '#ffcccc'},
                            {'range': [50, 100], 'color': '#ccffcc'}
                        ]
                    },
                    number={'suffix': "%"}
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📋 Try Samples")
        samples = {
            "😊 Positive 1": "This is the best app I have ever used!",
            "😊 Positive 2": "Amazing service, very helpful staff!",
            "😠 Negative 1": "Terrible product, broke after one day!",
            "😠 Negative 2": "Worst experience ever. Never again.",
        }
        for label, sample in samples.items():
            if st.button(label, use_container_width=True):
                result = predict_sentiment(sample, model)
                st.info(f"**Text:** {sample}")
                st.write(f"**Result:** {result['sentiment']}")
                st.write(f"**Confidence:** {result['confidence']}%")

# ─────────────────────────────────────────
# TAB 2 — BATCH ANALYSIS
# ─────────────────────────────────────────
with tab2:
    st.subheader("Analyze Multiple Texts at Once")
    batch_input = st.text_area(
        "Enter multiple texts (one per line):",
        height=200,
        placeholder="""I love this product!
Terrible quality, very disappointed.
Best purchase I have made this year!"""
    )
    if st.button("🚀 Analyze All", use_container_width=True):
        if batch_input.strip() == "":
            st.warning("Please enter some texts first!")
        else:
            texts = [t.strip() for t in batch_input.split('\n') if t.strip()]
            with st.spinner(f"Analyzing {len(texts)} texts..."):
                df = analyze_batch(texts, model)
            st.dataframe(df, use_container_width=True)

            counts = df['Sentiment'].value_counts().reset_index()
            counts.columns = ['Sentiment', 'Count']
            fig = px.bar(counts, x='Sentiment', y='Count',
                        color='Sentiment',
                        color_discrete_map={
                            'Positive 😊': 'green',
                            'Negative 😠': 'red'
                        },
                        title='Sentiment Distribution')
            st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# TAB 3 — DEMO DASHBOARD
# ─────────────────────────────────────────
with tab3:
    st.subheader("📊 Product Review Dashboard Demo")
    reviews = [
        "Absolutely love this product!",
        "Great quality and fast shipping",
        "Best purchase I made this year",
        "Very happy with this item",
        "Good product for the price",
        "Not worth the price at all",
        "Quality could be much better",
        "Disappointed with the product",
        "Broke after one week of use",
        "Terrible customer service received"
    ]
    if st.button("▶️ Run Demo Analysis", use_container_width=True):
        with st.spinner("Analyzing reviews..."):
            df = analyze_batch(reviews, model)

        positive = len(df[df['Sentiment'].str.contains('Positive')])
        negative = len(df[df['Sentiment'].str.contains('Negative')])

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Reviews", len(df))
        col2.metric("Positive 😊", positive)
        col3.metric("Negative 😠", negative)

        fig = px.pie(
            values=[positive, negative],
            names=['Positive', 'Negative'],
            color_discrete_sequence=['green', 'red'],
            title='Overall Sentiment'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df, use_container_width=True)

st.markdown("---")
st.markdown("Built with ❤️ using Python, Hugging Face & Streamlit")