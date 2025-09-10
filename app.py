import streamlit as st
import pandas as pd
import numpy as np
import joblib
import google.generativeai as genai
import time
import io

# ========================
# Load Model Pipeline
# ========================
try:
    pipeline = joblib.load("roi_pipeline.joblib")
    model = pipeline["model"]
    scaler = pipeline["scaler"]
    model_columns = pipeline["model_columns"]
except FileNotFoundError:
    st.error("Model file ('roi_pipeline.joblib') not found. Please ensure the model file is in the same directory.")
    st.stop()

# ========================
# Configure Gemini API
# ========================
API_KEY = "AIzaSyDRiaxDHuP4CNExcFapeqgSsc6eE4YD47k"

if API_KEY:
    try:
        genai.configure(api_key=API_KEY)
    except Exception as e:
        st.error(f"API Key configuration failed. Please check your key. Error: {e}")
        st.stop()
else:
    st.error("Gemini API Key not found. Please add it to the script.")
    st.stop()

# ========================
# Prediction Function
# ========================
def predict_campaign_revenue(user_input: dict, model, scaler, model_columns):
    one_hot_cols = ["Channel", "Objective", "Audience", "Geo", "Creative_Type"]
    binary_cols = ["Status"]
    numerical_cols = [
        col for col in model_columns
        if col not in binary_cols and not any(col.startswith(prefix + "_") for prefix in one_hot_cols)
    ]
    input_df = pd.DataFrame([user_input])
    for col in binary_cols:
        input_df[col] = input_df[col].map({"Completed": 1, "Active": 0})
    for col in numerical_cols:
        if col not in input_df.columns:
            input_df[col] = np.nan
    for col in one_hot_cols:
        if col not in input_df.columns:
            input_df[col] = "__MISSING__"
    input_encoded = pd.get_dummies(input_df, columns=one_hot_cols, drop_first=True, dtype='int')
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
    input_scaled = pd.DataFrame(scaler.transform(input_encoded), columns=input_encoded.columns)
    prediction = model.predict(input_scaled)
    return prediction[0]

# --- Helper function for Excel download ---
def to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Prediction_Output')
    return output.getvalue()

# ========================
# Streamlit UI
# ========================
st.set_page_config(page_title="Revenue Predictor", layout="wide", page_icon="📊")

# --- Custom CSS ---
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #00A3FF;
        font-weight: 600;
        text-align: center;
    }

    /* Center Align Predict Button */
    .stButton {
        display: flex;
        justify-content: center;
        margin: 1rem 0;
    }
    .stButton > button {
        border-radius: 0.75rem;
        border: 2px solid #00A3FF;
        background-color: transparent;
        color: #00A3FF;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease-in-out;
        padding: 0.8rem 2rem;
        cursor: pointer;
    }
    .stButton > button:hover {
        background-color: #00A3FF;
        color: white;
        box-shadow: 0 0 25px rgba(0, 163, 255, 0.7);
        transform: scale(1.05);
    }

    /* Input Container Light Blue Border */
    .stContainer {
        border: 1px solid #D6EAF8 !important;
        border-radius: 0.8rem;
        padding: 1rem;
    }

    /* Metric Box Styling with Hover Animation */
    .result-box {
        text-align: center;
        padding: 2rem;
        margin: 1.5rem auto;
        border-radius: 1rem;
        background-color: #F0F8FF;
        border: 1px solid #D6EAF8;
        max-width: 600px;
        transition: all 0.4s ease-in-out;
    }
    .result-box h1 {
        font-size: 3rem;
        margin: 0.5rem 0;
        color: #005A8C;
    }
    .result-box:hover {
        box-shadow: 0 0 30px rgba(0, 163, 255, 0.9);
        transform: translateY(-5px) scale(1.02);
    }

    /* Suggestion Box with Light Blue */
    .suggestion-box {
        width: 100%;
        background-color: #F8FBFF;
        border: 1px solid #D6EAF8;
        padding: 2rem;
        border-radius: 1rem;
        margin-top: 1rem;
        font-size: 1rem;
        line-height: 1.6;
    }

    /* Summary Box */
    .summary-box {
        width: 100%;
        background-color: #FAFAFA;
        border: 1px solid #E0E0E0;
        padding: 2rem;
        border-radius: 1rem;
        margin-top: 1.5rem;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("📊 Marketing Analytics Prediction")
st.markdown("<p style='text-align: center; color: grey;'>Enter your campaign's details to forecast revenue and receive AI-powered optimization strategies.</p>", unsafe_allow_html=True)
st.markdown("---")

# --- Input Form ---
st.header("Campaign Input Parameters")
with st.container():
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("Categorical Features")
        status = st.selectbox("Campaign Status 🚦", ["Active", "Completed"])
        channel = st.selectbox("Marketing Channel 📺", ["Facebook", "Google", "Instagram", "LinkedIn", "You Tube"])
        objective = st.selectbox("Campaign Objective 🎯", ["Awareness", "Leads", "Sales", "Traffic"])
        audience = st.selectbox("Target Audience 👥", ["Adults", "Professionals", "Seniors", "Youth"])
        geo = st.selectbox("Geographical Target 🌍", ["India", "SEA", "UK", "US"])
        creative_type = st.selectbox("Creative Type 🎨", ["Craousel", "Image", "Video"])
    with col2:
        st.subheader("Numerical Features")
        budget = st.number_input("Total Budget ($) 💰", min_value=100, max_value=1000000, value=5000, step=100)
        spend = st.number_input("Spend Till Date ($) 💸", min_value=0, max_value=1000000, value=1000, step=50)
        impressions = st.number_input("Impressions Till Date 👀", min_value=0, max_value=1000000, value=5000, step=100)
        clicks = st.number_input("Clicks Till Date 🖱️", min_value=0, max_value=100000, value=100, step=10)
        conversions = st.number_input("Conversions Till Date 📈", min_value=0, max_value=10000, value=10, step=1)
        duration = st.number_input("Total Campaign Duration (days) ⏳", min_value=1, max_value=365, value=30)
        duration_till_date = st.number_input("Duration Till Date (days) 🗓️", min_value=0, max_value=365, value=10)

st.markdown("<br>", unsafe_allow_html=True)

# --- Prediction Button ---
if st.button("🚀 Predict Revenue & Generate Suggestions"):
    user_input = {
        "Status": status, "Channel": channel, "Objective": objective,
        "Audience": audience, "Geo": geo, "Creative_Type": creative_type,
        "Budget": budget, "Spend_Till_Date": spend, "Impressions_Till_Date": impressions,
        "Clicks_Till_Date": clicks, "Conversions_Till_Date": conversions,
        "Campaign_Duration": duration, "Duration_Till_Date": duration_till_date,
    }
    st.markdown("---")
    st.header("Prediction Results & AI Analysis")
    progress_bar = st.progress(0, text="Analyzing inputs...")
    time.sleep(0.5)

    predicted_revenue = predict_campaign_revenue(user_input, model, scaler, model_columns)
    progress_bar.progress(50, text="Forecasting revenue...")

    # Revenue Box
    st.markdown(f"""
        <div class="result-box">
            <h2>Predicted Total Revenue</h2>
            <h1>${predicted_revenue:,.2f}</h1>
        </div>
    """, unsafe_allow_html=True)

    # Gemini Suggestions Full Width
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("💡 AI Optimization Report")
    with st.spinner("🤖 Consulting with AI for optimization strategies..."):
        try:
            model_gemini = genai.GenerativeModel("gemini-1.5-flash")
            prompt = f"""
            You are an expert marketing campaign analyst. Based on the following campaign data and its predicted revenue, provide actionable advice.
            Campaign Data: {pd.Series(user_input).to_string()}
            Predicted Final Revenue: ${predicted_revenue:,.2f}
            Your tasks are:
            1. Executive Summary: 2-3 sentence overview of campaign's potential.
            2. Actionable Suggestions: 3 practical bullet-point suggestions.
            3. Issues & Improvements Table: Markdown table with Potential Issue and Recommended Improvement.
            """
            response = model_gemini.generate_content(prompt)
            progress_bar.progress(100, text="Analysis complete!")

            st.markdown(f"""
                <div class="suggestion-box">{response.text}</div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"An error occurred while generating AI suggestions: {e}")
            progress_bar.progress(100, text="Error during AI analysis.")

    # --- Summary Section ---
    st.subheader("📋 Campaign Summary")
    summary_df = pd.DataFrame([user_input])
    summary_df["Predicted_Revenue"] = predicted_revenue
    st.markdown("<div class='summary-box'>", unsafe_allow_html=True)
    st.dataframe(summary_df, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # --- Final Download Button ---
    excel_data = to_excel(summary_df)
    st.download_button(
        label="📥 Download Results",
        data=excel_data,
        file_name="campaign_prediction.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )
    progress_bar.empty()
