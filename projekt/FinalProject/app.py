import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="Movie Success Predictor", page_icon="🎬", layout="centered")

st.title("🎬 Movie Success & Rating Predictor")
st.markdown("Predict IMDb user ratings and box-office Hit/Flop probabilities using Machine Learning.")

# Load models
try:
    lin_reg = joblib.load('lin_reg_model.pkl')
    log_reg = joblib.load('log_reg_model.pkl')
    scaler_clf = joblib.load('scaler_clf.pkl')
    model_features = joblib.load('model_features.pkl')
except Exception as e:
    st.error("Please run the training script first to update and export the .pkl files.")
    st.stop()

# Layout
col1, col2 = st.columns(2)

with col1:
    budget = st.number_input("Production Budget ($ USD)", min_value=100_000, max_value=400_000_000, value=40_000_000, step=1_000_000)
    marketing = st.number_input("Marketing & Promo Budget ($ USD)", min_value=50_000, max_value=250_000_000, value=25_000_000, step=500_000)
    runtime = st.slider("Runtime (Minutes)", min_value=60, max_value=240, value=115)
    release_month = st.selectbox("Release Month", range(1, 13), index=6, format_func=lambda m: f"Month {m}")

with col2:
    genres = ['Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Drama', 'Fantasy', 'Horror', 'Romance', 'Science Fiction', 'Thriller']
    genre = st.selectbox("Primary Genre", genres, index=5)
    
    # 1. Director Bar
    director_score = st.slider("Director Popularity Score", min_value=1.0, max_value=100.0, value=30.0)
    
    # 2. Lead Actor Bar (beneath Director)
    actor_score = st.slider("Lead Actor Star Power Score", min_value=1.0, max_value=100.0, value=40.0)

# Prediction Button
if st.button("🚀 Predict Movie Success", use_container_width=True):
    input_data = {
        'log_budget': np.log1p(budget),
        'log_marketing_budget': np.log1p(marketing),
        'runtime': runtime,
        'popularity': 20.0,
        'director_pop_score': director_score,
        'lead_actor_pop_score': actor_score,
        'release_month': release_month
    }
    input_df = pd.DataFrame([input_data])
    
    for col in model_features:
        if col.startswith('genre_'):
            input_df[col] = 1 if col == f"genre_{genre}" else 0
            
    input_df = input_df[model_features]
    
    pred_rating = lin_reg.predict(input_df)[0]
    pred_rating = np.clip(pred_rating, 1.0, 10.0)
    
    input_scaled = scaler_clf.transform(input_df)
    hit_prob = log_reg.predict_proba(input_scaled)[0][1] * 100
    
    st.divider()
    res1, res2 = st.columns(2)
    
    with res1:
        st.metric(label="⭐ Predicted IMDb Rating", value=f"{pred_rating:.1f} / 10")
    
    with res2:
        status = "HIT 🚀" if hit_prob >= 50 else "FLOP 📉"
        st.metric(label="💰 Hit Probability (ROI > 2.5x)", value=f"{hit_prob:.1f} %", delta=status)
    
    if hit_prob >= 50:
        st.success("Great potential! Strong combination of cast, budget, and marketing.")
    else:
        st.warning("Higher risk: Lower projected ROI based on current parameters.")
