import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load Data
data_path = 'social_media_influence/social_media_influence_english.csv'
df = pd.read_csv(data_path)

# 1. Target Encoding
target_col = '9- Have you ever made a purchase after seeing an ad on social media?'
df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})

# 2. Preprocessing

# Drop Timestamp
df = df.drop(columns=['Timestamp'])

# Likert Scale Mapping
likert_map = {
    'Strongly Disagree': 1,
    'Partially Disagree': 2,
    'Slightly Disagree': 3,
    'Slightly Agree': 4,
    'Partially Agree': 5,
    'Strongly Agree': 6
}

# Identify Likert Columns (Columns starting with numbers 11-28 or containing specific text)
# Based on inspection, these are the columns with agreement values
likert_cols = [
    'Influence of Algorithms and Personalized Ads', # This seems to be a header in original csv but treated as col? Check inspect output.
    '11- I perceive that ads are adapted to my browsing behavior.',
    '12- Algorithms make me see products that spark my buying interest.',
    '13- I feel that algorithms "know" my tastes and preferences.',
    '14- Does social media content influence my purchasing decisions?',
    '15- Personalized ads increase my probability of buying products.',
    'Influence of Digital Influencers', # Header?
    '17- Recommendations from influencers affect my purchasing decisions.',
    '18- I trust products recommended by influencers more than traditional advertisements.',
    '19- I have bought products based on influencer recommendations on social media.',
    'Online Consumption Behavior', # Header?
    '21- Price is the main factor that leads me to choose online shopping.',
    '22- The convenience of online shopping makes me buy more frequently.',
    '23- I consider reviews and comments from other consumers before buying.',
    '24- I have stopped buying in a physical store because I found a better offer on social media.',
    'Local Commerce and Final Perceptions', # Header?
    '26- I would like local stores to use social media more to promote their products.',
    '27- If local stores advertised in a personalized way, I would buy from them.',
    '28- Social media can be used positively to strengthen local commerce.'
]

# Verify if "Header" columns actually contain data or are just artifacts. 
# Looking at previous read_file output, "Influence of Algorithms..." has values like "Concordo totalmente" (Strongly Agree).
# So they are valid columns.

for col in likert_cols:
    if col in df.columns:
        # Fill NaNs with a neutral value or mode if necessary, but here we expect data.
        # Map values. If value not in map, keep as is (handle later) or assume 3.5
        df[col] = df[col].map(likert_map).fillna(3.5) # Default to center if unknown

# Ordinal Encoding for Frequency and Time
freq_map = {
    'Never': 0,
    'Rarely': 1,
    'Sometimes': 2,
    'Frequently': 3,
    'Very frequently': 4,
    'Always': 5
}
df['8- How often do you see ads on social media?'] = df['8- How often do you see ads on social media?'].map(freq_map).fillna(2)

time_map = {
    'Less than 1 hour': 0,
    'Between 1 and 3 hours': 1,
    'Between 3 and 5 hours': 2,
    'More than 5 hours': 3
}
df['7- Average Daily Social Media Usage Time'] = df['7- Average Daily Social Media Usage Time'].map(time_map).fillna(1)

# Categorical Columns for OneHot
cat_cols = [
    'Sociodemographic Characterization', # Age group
    '2- Sex',
    '3- Education Level',
    '4- Main Occupation',
    '5- Approximate Monthly Personal Income'
]

# Social Media Usage (Multi-label)
# We will create binary columns for each platform
platforms = ['Instagram', 'TikTok', 'Facebook', 'YouTube', 'WhatsApp', 'X (formerly Twitter)', 'LinkedIn', 'Pinterest', 'Kwai']

for platform in platforms:
    # Check if platform string is in the column value
    df[f'Uses_{platform}'] = df['Social Media Usage'].apply(lambda x: 1 if isinstance(x, str) and platform in x else 0)

df = df.drop(columns=['Social Media Usage'])

# Define Features X and Target y
X = df.drop(columns=[target_col])
y = df[target_col]

# Preprocessing Pipeline
# We need to OneHotEncode the 'cat_cols' and keep the rest (Ordinal/Numerical) as is.
# The Likert cols are now numerical.

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ],
    remainder='passthrough'
)

# Model Pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

# Hyperparameter Tuning
param_grid = {
    'classifier__n_estimators': [50, 100, 200],
    'classifier__max_depth': [None, 5, 10, 20],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__class_weight': ['balanced', None]
}

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Grid Search
grid_search = GridSearchCV(pipeline, param_grid, cv=StratifiedKFold(n_splits=5), scoring='accuracy', verbose=1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Save Model
joblib.dump(best_model, 'social_media_influence/social_media_model.joblib')
print("Model saved to social_media_influence/social_media_model.joblib")

# Save the feature names (important for the app)
# We need to know the columns expected by the model
feature_names = list(X.columns)
joblib.dump(feature_names, 'social_media_influence/model_features.joblib')
