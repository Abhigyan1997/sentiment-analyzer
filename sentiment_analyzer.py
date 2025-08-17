import re
import nltk
from nltk.corpus import twitter_samples, stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from pymongo import MongoClient

# Download required datasets (only needed first time)
nltk.download('twitter_samples')
nltk.download('punkt_tab')
nltk.download('stopwords')

# -------------------
# 1. Load dataset (Twitter samples)
# -------------------
positive = twitter_samples.strings('positive_tweets.json')
negative = twitter_samples.strings('negative_tweets.json')

texts = positive + negative
labels = [1] * len(positive) + [0] * len(negative)

# -------------------
# 2. Preprocessing
# -------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|[^a-z\s]', '', text)  # remove links, symbols
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords.words('english')]
    return " ".join(tokens)

texts = [preprocess(t) for t in texts]

# -------------------
# 3. Convert text -> numbers (TF-IDF)
# -------------------
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(texts)
y = labels

# -------------------
# 4. Train-test split
# -------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------
# 5. Train model
# -------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------
# 6. Evaluate
# -------------------
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))

# -------------------
# 7. Connect to MongoDB
# -------------------
MONGO_URI = ""  # change to your Atlas URI if cloud
DB_NAME = "BookMyLawyer"
COLLECTION = "reviews"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
reviews_collection = db[COLLECTION]

# -------------------
# 8. Fetch reviews
# -------------------
reviews = list(reviews_collection.find({}))

for review in reviews:
    text = review.get("comment", "")
    if not text.strip():
        continue

    # preprocess and predict
    clean_text = preprocess(text)
    X_sample = vectorizer.transform([clean_text])
    prediction = model.predict(X_sample)[0]

    sentiment = "Positive" if prediction == 1 else "Negative"

    # print result
    print(f"{text} → {sentiment}")

    # -------------------
    # 9. Update MongoDB
    # -------------------
    reviews_collection.update_one(
        {"_id": review["_id"]},
        {"$set": {"sentiment": sentiment}}
    )

print("🎉 Sentiment analysis completed and saved to MongoDB.")
