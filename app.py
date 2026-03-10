import streamlit as st
import joblib
import re

# --- 1. LOAD THE TRAINED BRAINS ---
# Ensure these filenames match exactly what you downloaded from Kaggle
try:
    model = joblib.load('temu_sentiment_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    st.error("Model files not found! Make sure .pkl files are in the same folder as this script.")

# --- 2. THE CLEANING FUNCTION ---
# This MUST be the same logic used during training
def clean_review(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    # Basic list of words to filter (matching our training)
    stop_words = {'the', 'is', 'at', 'which', 'on', 'and', 'a', 'to', 'in', 'of', 'for', 'with', 'it'}
    words = text.split()
    cleaned_words = [w for w in words if w not in stop_words]
    return " ".join(cleaned_words)

# --- 3. STREAMLIT INTERFACE ---
st.set_page_config(page_title="Temu Sentiment AI", page_icon="📦")

# Custom CSS for a clean look
st.markdown("""
    <style>
    .main { background-color: #f5f5f5; }
    .stTextArea textarea { font-size: 1.1rem; }
    </style>
    """, unsafe_allow_html=True)

st.title("🛍️ Temu Nigeria: Review Sentiment Analyzer")
st.info("This AI predicts if a customer review is Positive, Neutral, or Negative based on 2026 Kaggle training data.")

# User Input
user_review = st.text_area("Paste a Temu Customer Review here:", height=150, placeholder="e.g., The delivery was fast but the quality is just okay...")

if st.button("Analyze Sentiment ✨"):
    if user_review.strip() != "":
        # Process input
        cleaned_text = clean_review(user_review)
        vectorized_text = tfidf.transform([cleaned_text])
        
        # Get Prediction and Probabilities
        prediction = model.predict(vectorized_text)[0]
        probs = model.predict_proba(vectorized_text)[0]
        confidence = max(probs) * 100
        
        # Display Results
        st.write("---")
        if prediction == 'Positive':
            st.success(f"### Predicted Sentiment: **{prediction}** ✅")
        elif prediction == 'Neutral':
            st.warning(f"### Predicted Sentiment: **{prediction}** ⚖️")
        else:
            st.error(f"### Predicted Sentiment: **{prediction}** ❌")
            
        st.write(f"**Confidence Score:** {confidence:.2f}%")
        
        # Show a small bar chart of the breakdown
        st.bar_chart({
            "Sentiment": ["Negative", "Neutral", "Positive"],
            "Probability": [probs[0], probs[1], probs[2]]
        }, x="Sentiment", y="Probability")
        
    else:
        st.warning("Please enter a review before clicking analyze.")

st.sidebar.markdown("### About the Project")
st.sidebar.info("This project uses a Random Forest Classifier trained on augmented Nigerian e-commerce data to solve class imbalance issues.")