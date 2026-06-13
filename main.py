import pandas as pd
import random
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake['label'] = 'fake'
true['label'] = 'real'

data = pd.concat([fake, true])
data = data.sample(frac=1).reset_index(drop=True)



def assign_source(label):
    if label == 'real':
        return random.choice(["bbc.com", "cnn.com", "reuters.com"])
    else:
        return random.choice(["viralnow.xyz", "clickbaitnews.fake", "unknownblog.xyz"])

data['source'] = data['label'].apply(assign_source)


source_score = {}

for source in data['source'].unique():
    subset = data[data['source'] == source]
    real = len(subset[subset['label'] == 'real'])
    total = len(subset)
    
    source_score[source] = real / total



def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', '', text)
    return text

data['clean_text'] = data['text'].apply(clean)

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(data['clean_text'])
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = MultinomialNB()
model.fit(X_train, y_train)

def predict_news(text, source):
    cleaned = clean(text)
    vector = vectorizer.transform([cleaned])
    
    prob = model.predict_proba(vector)[0]
    real_prob = prob[list(model.classes_).index('real')]
    
    # Handle unknown source
    if source in source_score:
        source_prob = source_score[source]
    else:
        source_prob = 0.5
    
    final_score = 0.7 * real_prob + 0.3 * source_prob
    
    if final_score > 0.5:
        label = "REAL "
    else:
        label = "FAKE "
    
    explanation = []
    
    if source not in source_score:
        explanation.append("Unknown source (neutral credibility)")
    elif source_prob < 0.4:
        explanation.append("Low credibility source")
    elif source_prob > 0.7:
        explanation.append("Trusted source")
    
    if real_prob < 0.4:
        explanation.append("Text looks suspicious")
    elif real_prob > 0.7:
        explanation.append("Text looks reliable")
    
    return label, final_score, explanation

news = input("Enter news text: ")
source = input("Enter source: ")

result, score, explanation = predict_news(news, source)

print("\nPrediction:", result)
print("Score:", round(score, 2))
print("Reason:", explanation)