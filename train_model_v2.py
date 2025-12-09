import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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

likert_cols = [
    'Influence of Algorithms and Personalized Ads', 
    '11- I perceive that ads are adapted to my browsing behavior.',
    '12- Algorithms make me see products that spark my buying interest.',
    '13- I feel that algorithms "know" my tastes and preferences.',
    '14- Does social media content influence my purchasing decisions?',
    '15- Personalized ads increase my probability of buying products.',
    'Influence of Digital Influencers', 
    '17- Recommendations from influencers affect my purchasing decisions.',
    '18- I trust products recommended by influencers more than traditional advertisements.',
    '19- I have bought products based on influencer recommendations on social media.',
    'Online Consumption Behavior', 
    '21- Price is the main factor that leads me to choose online shopping.',
    '22- The convenience of online shopping makes me buy more frequently.',
    '23- I consider reviews and comments from other consumers before buying.',
    '24- I have stopped buying in a physical store because I found a better offer on social media.',
    'Local Commerce and Final Perceptions', 
    '26- I would like local stores to use social media more to promote their products.',
    '27- If local stores advertised in a personalized way, I would buy from them.',
    '28- Social media can be used positively to strengthen local commerce.'
]

for col in likert_cols:
    if col in df.columns:
        df[col] = df[col].map(likert_map).fillna(3.5)

# Ordinal Encoding
freq_map = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Frequently': 3, 'Very frequently': 4, 'Always': 5}
df['8- How often do you see ads on social media?'] = df['8- How often do you see ads on social media?'].map(freq_map).fillna(2)

time_map = {'Less than 1 hour': 0, 'Between 1 and 3 hours': 1, 'Between 3 and 5 hours': 2, 'More than 5 hours': 3}
df['7- Average Daily Social Media Usage Time'] = df['7- Average Daily Social Media Usage Time'].map(time_map).fillna(1)

# Categorical Columns for OneHot
cat_cols = [
    'Sociodemographic Characterization', 
    '2- Sex',
    '3- Education Level',
    '4- Main Occupation',
    '5- Approximate Monthly Personal Income'
]

# Social Media Usage (Multi-label)
platforms = ['Instagram', 'TikTok', 'Facebook', 'YouTube', 'WhatsApp', 'X (formerly Twitter)', 'LinkedIn', 'Pinterest', 'Kwai']
for platform in platforms:
    df[f'Uses_{platform}'] = df['Social Media Usage'].apply(lambda x: 1 if isinstance(x, str) and platform in x else 0)
df = df.drop(columns=['Social Media Usage'])

# Define Features X and Target y
X = df.drop(columns=[target_col])
y = df[target_col]

# Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ],
    remainder='passthrough'
)

# Try Gradient Boosting with Feature Selection
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('feature_selection', SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))),
    ('classifier', GradientBoostingClassifier(random_state=42))
])

# Hyperparameter Tuning
param_grid = {
    'classifier__n_estimators': [50, 100, 200],
    'classifier__learning_rate': [0.01, 0.1, 0.2],
    'classifier__max_depth': [3, 5, 7],
    'classifier__subsample': [0.8, 1.0]
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

grid_search = GridSearchCV(pipeline, param_grid, cv=StratifiedKFold(n_splits=5), scoring='accuracy', verbose=0)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(conf_matrix)

# Cross Validation Score (More robust)
cv_scores = cross_val_score(best_model, X, y, cv=10, scoring='accuracy')
print(f"Mean CV Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 2 * 100:.2f}%)")

# Save Model if good
if cv_scores.mean() > 0.80:
    joblib.dump(best_model, 'social_media_influence/social_media_model.joblib')
    joblib.dump(list(X.columns), 'social_media_influence/model_features.joblib')
    print("Model saved.")
else:
    print("Model not saved, accuracy too low.")
