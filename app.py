import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import time

# Page Setup
st.set_page_config(page_title="Customer Analytics AI", page_icon="💎", layout="wide")

# Advanced Custom CSS for Glassmorphism
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #ffffff;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 20px;
    }
    
    /* Customizing Headers */
    h1, h2, h3 {
        color: #00d2ff !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Metrics Styling */
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.8rem !important;
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 12px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 0 15px rgba(0, 210, 255, 0.5);
    }
    </style>
    """, unsafe_allow_html=True)

# 1. Load Assets with Caching
@st.cache_resource
def load_assets():
    # Loading the scaler which expects 3 features 
    scaler = joblib.load('scaler.pkl') 
    model = load_model('ecommerce_ann_segmentation_model.h5')
    return scaler, model

scaler, model = load_assets()

# 2. Sidebar Navigation
st.title("💎 Customer Segmentation Intelligence")
st.markdown("---")

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📡 Data Ingestion")
    
    recency = st.slider("Days Since Last Activity", 0, 365, 45)
    frequency = st.number_input("Total Purchase Count", min_value=1, value=12)
    monetary = st.number_input("Lifetime Value ($)", min_value=0.0, value=1500.0)
    
    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("EXECUTE ANALYSIS")
    st.markdown('</div>', unsafe_allow_html=True)

# 3. Prediction Output
with col2:
    if predict_btn:
        with st.spinner('Calculating behavior patterns...'):
            time.sleep(1) # Realistic delay for UX
            
            # FIXED: Input exactly 3 features as required by the scaler 
            input_data = np.array([[recency, frequency, monetary]])
            
            # Transform and Predict
            scaled_data = scaler.transform(input_data)
            prediction = model.predict(scaled_data)
            segment_id = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # Segment Intelligence Map
            segments = {
                0: {"label": "PLATINUM", "color": "#00FFC2", "strategy": "Exclusive loyalty rewards."},
                1: {"label": "GOLD", "color": "#FFD700", "strategy": "Upsell via personalized bundles."},
                2: {"label": "SILVER", "color": "#FF4B4B", "strategy": "Immediate re-engagement required."}
            }
            
            active_seg = segments[segment_id]
            
            # Advanced Result Display
            st.markdown(f"""
                <div class="glass-card" style="border-left: 5px solid {active_seg['color']};">
                    <p style="text-transform: uppercase; letter-spacing: 2px; color: {active_seg['color']}; font-weight: bold;">
                        Prediction Confirmed
                    </p>
                    <h1 style="margin-top: -10px;">{active_seg['label']} CUSTOMER</h1>
                    <p style="font-size: 1.1rem; opacity: 0.8;">
                        Model Confidence: <b>{confidence:.2%}</b>
                    </p>
                    <hr style="opacity: 0.1;">
                    <h3 style="color: white !important;">Strategic Recommendation:</h3>
                    <p style="font-size: 1.2rem;">{active_seg['strategy']}</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Probability Visualization
            st.subheader("Model Probability Distribution")
            st.progress(int(confidence * 100))
    else:
        st.markdown("""
            <div class="glass-card" style="text-align: center; padding: 60px;">
                <h2 style="color: rgba(255,255,255,0.3) !important;">Waiting for Input...</h2>
                <p style="opacity: 0.5;">Adjust parameters and execute analysis to see results.</p>
            </div>
        """, unsafe_allow_html=True)