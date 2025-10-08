import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns

# Download VADER lexicon
nltk.download("vader_lexicon")

# Load tweets
df = pd.read_csv("data/tweets.csv")

# Initialize sentiment analyzer
sid = SentimentIntensityAnalyzer()

# Compute sentiment scores
def get_sentiment(text):
    score = sid.polarity_scores(text)['compound']
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['Sentiment'] = df['tweet'].apply(get_sentiment)

# Output results
print(df[['tweet', 'Sentiment']])

# Visualize sentiment distribution
sns.countplot(data=df, x='Sentiment', palette='coolwarm')
plt.title("Tweet Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Tweet Count")
plt.tight_layout()
plt.show()
