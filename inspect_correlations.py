import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Data
data_path = 'social_media_influence/social_media_influence_english.csv'
df = pd.read_csv(data_path)

target_col = '9- Have you ever made a purchase after seeing an ad on social media?'
df['Target'] = df[target_col].map({'Yes': 1, 'No': 0})

likert_map = {
    'Strongly Disagree': 1,
    'Partially Disagree': 2,
    'Slightly Disagree': 3,
    'Slightly Agree': 4,
    'Partially Agree': 5,
    'Strongly Agree': 6
}

likert_cols = [
    '11- I perceive that ads are adapted to my browsing behavior.',
    '12- Algorithms make me see products that spark my buying interest.',
    '13- I feel that algorithms "know" my tastes and preferences.',
    '14- Does social media content influence my purchasing decisions?',
    '15- Personalized ads increase my probability of buying products.',
    '17- Recommendations from influencers affect my purchasing decisions.',
    '18- I trust products recommended by influencers more than traditional advertisements.',
    '19- I have bought products based on influencer recommendations on social media.',
    '21- Price is the main factor that leads me to choose online shopping.',
    '22- The convenience of online shopping makes me buy more frequently.',
    '23- I consider reviews and comments from other consumers before buying.',
    '24- I have stopped buying in a physical store because I found a better offer on social media.',
    '26- I would like local stores to use social media more to promote their products.',
    '27- If local stores advertised in a personalized way, I would buy from them.',
    '28- Social media can be used positively to strengthen local commerce.'
]

print("Correlation with Target:")
for col in likert_cols:
    if col in df.columns:
        # Map temporarily for corr calculation
        temp_series = df[col].map(likert_map).fillna(3.5)
        corr = temp_series.corr(df['Target'])
        print(f"{col[:50]}... : {corr:.4f}")
