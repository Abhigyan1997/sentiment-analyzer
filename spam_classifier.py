import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -------------------
# Download NLTK data (only first time)
# -------------------
nltk.download('punkt')
nltk.download('stopwords')

# -------------------
# 1. Sample dataset (SMS Spam Collection)
# -------------------
# Format: (message, label) 1=spam, 0=ham
data = [
    ("Free entry in 2 a wkly comp to win FA Cup! Text WIN to 12345", 1),
    ("Hey, are we meeting today?", 0),
    ("Congratulations! You've won a free ticket. Call now!", 1),
    ("Can we have lunch together tomorrow?", 0),
    ("URGENT! Your account has been compromised. Reply ASAP!", 1),
    ("Don't forget the meeting at 10 AM", 0)
]

texts = [item[0] for item in data]
labels = [item[1] for item in data]

# -------------------
# 2. Preprocessing
# -------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|[^a-z\s]', '', text)  # remove links/symbols
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords.words('english')]
    return " ".join(tokens)

texts_clean = [preprocess(t) for t in texts]

# -------------------
# 3. Convert text -> numbers (TF-IDF)
# -------------------
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(texts_clean)
y = labels

# -------------------
# 4. Train-test split
# -------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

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
# 7. Test predictions
# -------------------
samples = [
    "Win a free iPhone now!",
    "Hey, are you coming to the party tonight?",
    "URGENT! Your account will be closed!"
    "Let's catch up over coffee tomorrow.",
    "Congratulations! You've been selected for a special offer.",
    "Reminder: Your appointment is scheduled for next week.",
    "Claim your free gift now! Click here.",
    "Can you send me the report by EOD?",

]

samples_clean = [preprocess(s) for s in samples]
X_samples = vectorizer.transform(samples_clean)
predictions = model.predict(X_samples)

for text, pred in zip(samples, predictions):
    label = "Spam ⚠️" if pred == 1 else "Ham ✅"
    print(f"{text} → {label}")
