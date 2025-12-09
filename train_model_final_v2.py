import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
import joblib

# Load Data
data_path = 'social_media_influence/social_media_influence_english.csv'
df = pd.read_csv(data_path)

# Target
target_col = '9- Have you ever made a purchase after seeing an ad on social media?'
df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})
df = df.drop(columns=['Timestamp'])

# Likert Map
likert_map = {
    'Strongly Disagree': 1, 'Partially Disagree': 2, 'Slightly Disagree': 3,
    'Slightly Agree': 4, 'Partially Agree': 5, 'Strongly Agree': 6
}
# Map all object cols that fit
for col in df.columns:
    if df[col].dtype == 'object':
        unique_vals = df[col].unique()
        if 'Strongly Agree' in unique_vals:
             df[col] = df[col].map(likert_map).fillna(3.5)

# Ordinal / Num encoding
freq_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Frequently': 3, 'Very frequently': 4, 'Always': 5}
if df['8- How often do you see ads on social media?'].dtype == 'object':
    df['8- How often do you see ads on social media?'] = df['8- How often do you see ads on social media?'].map(freq_map).fillna(2)

time_map = {'Less than 1 hour': 0, 'Between 1 and 3 hours': 1, 'Between 3 and 5 hours': 2, 'More than 5 hours': 3}
if df['7- Average Daily Social Media Usage Time'].dtype == 'object':
    df['7- Average Daily Social Media Usage Time'] = df['7- Average Daily Social Media Usage Time'].map(time_map).fillna(1)

# Usage
platforms = ['Instagram', 'TikTok', 'Facebook', 'YouTube', 'WhatsApp', 'X (formerly Twitter)', 'LinkedIn', 'Pinterest', 'Kwai']
if 'Social Media Usage' in df.columns:
    for platform in platforms:
        df[f'Uses_{platform}'] = df['Social Media Usage'].apply(lambda x: 1 if isinstance(x, str) and platform in x else 0)
    df = df.drop(columns=['Social Media Usage'])

X = df.drop(columns=[target_col])
y = df[target_col]

# Identify cat cols again
cat_cols = [c for c in X.columns if X[c].dtype == 'object']

# Pipeline
# Use SelectKBest to pick top 10 features
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ],
    remainder='passthrough'
)

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('scaler', StandardScaler(with_mean=False)), # Sparse matrix from OneHot
    ('selector', SelectKBest(f_classif, k=15)),
    ('classifier', LogisticRegression(random_state=42, class_weight='balanced', C=0.5))
])

cv_scores = cross_val_score(pipeline, X, y, cv=10, scoring='accuracy')
print(f"Mean CV Accuracy: {cv_scores.mean() * 100:.2f}%")

# Fit and Save
pipeline.fit(X, y)
joblib.dump(pipeline, 'social_media_influence/social_media_model_optimized.joblib')
joblib.dump(list(X.columns), 'social_media_influence/model_features.joblib')
print("Model saved.")
