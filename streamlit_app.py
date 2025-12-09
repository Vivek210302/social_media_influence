import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Page Config
st.set_page_config(page_title="Social Media Buying Influence", page_icon="🛍️", layout="wide")

# Load Model and Assets
@st.cache_resource
def load_model():
    model_path = os.path.join('social_media_influence', 'social_media_model.joblib')
    features_path = os.path.join('social_media_influence', 'model_features.joblib')
    
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first.")
        return None, None
    
    model = joblib.load(model_path)
    features = joblib.load(features_path)
    return model, features

model, model_features = load_model()

# Mappings (Must match training script)
likert_map_rev = {
    'Strongly Disagree': 1,
    'Partially Disagree': 2,
    'Slightly Disagree': 3,
    'Slightly Agree': 4,
    'Partially Agree': 5,
    'Strongly Agree': 6
}
freq_map_rev = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Frequently': 3, 'Very frequently': 4, 'Always': 5}
time_map_rev = {'Less than 1 hour': 0, 'Between 1 and 3 hours': 1, 'Between 3 and 5 hours': 2, 'More than 5 hours': 3}

# Header
st.title("🛍️ Social Media Purchase Predictor")
st.markdown("""
This app predicts whether a user is likely to make a purchase after seeing an ad on social media.
Based on demographics, usage habits, and psychographic factors.
""")

if model:
    # Input Form
    with st.form("prediction_form"):
        st.subheader("User Profile")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.selectbox("Age Group", ['18 to 29 years', '30 to 39 years', 'Under 18 years', '40 to 49 years', 'Over 50 years'])
            sex = st.selectbox("Sex", ['Female', 'Male'])
            education = st.selectbox("Education Level", ['Higher Education', 'High School', 'Elementary School'])
            occupation = st.selectbox("Occupation", ['Student', 'Salaried Worker', 'Unemployed', 'Entrepreneur'])
            income = st.selectbox("Monthly Income", ['Up to 1 minimum wage', '1 to 2 minimum wages', '2 to 3 minimum wages', 'Above 3 minimum wages'])

        with col2:
            time_spent = st.selectbox("Daily Usage Time", list(time_map_rev.keys()))
            ad_freq = st.selectbox("Ad Frequency", list(freq_map_rev.keys()))
            st.markdown("**Platforms Used:**")
            platforms = ['Instagram', 'TikTok', 'Facebook', 'YouTube', 'WhatsApp', 'X (formerly Twitter)', 'LinkedIn', 'Pinterest', 'Kwai']
            selected_platforms = []
            for p in platforms:
                if st.checkbox(p, key=f"check_{p}"):
                    selected_platforms.append(p)

        st.subheader("Psychographics (Attitudes)")
        st.info("Please rate your agreement with the following statements:")

        # Key Likert Questions (as identified in training)
        q12 = st.select_slider("Algorithms show me products that spark interest", options=list(likert_map_rev.keys()), value="Slightly Agree")
        q15 = st.select_slider("Personalized ads increase my probability of buying", options=list(likert_map_rev.keys()), value="Slightly Agree")
        q14 = st.select_slider("Social media content influences my decisions", options=list(likert_map_rev.keys()), value="Slightly Agree")
        q19 = st.select_slider("I have bought products based on influencer recommendations", options=list(likert_map_rev.keys()), value="Slightly Disagree")
        q13 = st.select_slider("I feel algorithms 'know' my tastes", options=list(likert_map_rev.keys()), value="Partially Agree")
        q17 = st.select_slider("Influencer recommendations affect my decisions", options=list(likert_map_rev.keys()), value="Slightly Disagree")
        q24 = st.select_slider("I've stopped buying in physical stores for online deals", options=list(likert_map_rev.keys()), value="Slightly Disagree")

        submitted = st.form_submit_button("Predict Purchase Behavior")

    if submitted:
        # Prepare Input Data
        input_data = {}
        
        # Demographics
        input_data['Sociodemographic Characterization'] = age
        input_data['2- Sex'] = sex
        input_data['3- Education Level'] = education
        input_data['4- Main Occupation'] = occupation
        input_data['5- Approximate Monthly Personal Income'] = income
        
        # Ordinal
        input_data['7- Average Daily Social Media Usage Time'] = time_map_rev[time_spent]
        input_data['8- How often do you see ads on social media?'] = freq_map_rev[ad_freq]
        
        # Platforms
        for p in platforms:
            input_data[f'Uses_{p}'] = 1 if p in selected_platforms else 0

        # Likert & Propensity
        # We need to fill ALL features expected by the model. 
        # We will iterate through model_features and fill them.
        
        # User values
        user_likert = {
            '12- Algorithms make me see products that spark my buying interest.': likert_map_rev[q12],
            '15- Personalized ads increase my probability of buying products.': likert_map_rev[q15],
            '14- Does social media content influence my purchasing decisions.': likert_map_rev[q14],
            '19- I have bought products based on influencer recommendations on social media.': likert_map_rev[q19],
            '13- I feel that algorithms "know" my tastes and preferences.': likert_map_rev[q13],
            '17- Recommendations from influencers affect my purchasing decisions.': likert_map_rev[q17],
            '24- I have stopped buying in a physical store because I found a better offer on social media.': likert_map_rev[q24]
        }

        # Calculate Propensity
        propensity_vals = list(user_likert.values())
        input_data['Purchase_Propensity'] = np.mean(propensity_vals)

        # Fill input_df
        input_df = pd.DataFrame([input_data])

        # Ensure all columns exist
        for col in model_features:
            if col not in input_df.columns:
                # Check if it's one of the other Likert columns we didn't ask
                # If so, fill with neutral (3.5)
                # Else (maybe a missing platform?), fill with 0
                input_df[col] = 3.5 
            elif col in user_likert: # Update with user value if it's a likert col we have
                 input_df[col] = user_likert[col]
        
        # Reorder to match model
        input_df = input_df[model_features]

        # Predict
        prediction = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

        st.divider()
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            if prediction == 1:
                st.success("## Likely to Buy! 🛒")
                st.metric("Confidence", f"{proba[1]*100:.1f}%")
            else:
                st.error("## Unlikely to Buy 🛑")
                st.metric("Confidence", f"{proba[0]*100:.1f}%")
        
        with col_res2:
            st.progress(proba[1], text="Purchase Probability")
            if prediction == 1:
                st.caption("This user shows strong signals of being influenced by social media ads.")
            else:
                st.caption("This user seems resistant to social media advertising influence.")

else:
    st.warning("Model file missing. Please contact administrator.")
