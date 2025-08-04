# Install dependencies (only once):
# pip install pandas scikit-learn nltk kagglehub

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import string
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Download NLTK stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords

print("📥 Loading dataset...")
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "uciml/sms-spam-collection-dataset",
    "spam.csv",
    pandas_kwargs={"encoding": "ISO-8859-1"}  # 👈 Add encoding fix here
)



print("✅ Dataset loaded.")

# Step 1: Rename columns
df = df.rename(columns={'v1': 'label', 'v2': 'message'})

# Step 2: Convert label to binary (ham = 0, spam = 1)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Step 3: Clean text
def clean_text(text):
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    words = text.split()
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

df['cleaned_message'] = df['message'].apply(clean_text)

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_message'], df['label'], test_size=0.2, random_state=42
)

# Step 5: Convert text to numbers using TF-IDF
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 6: Train model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Step 7: Evaluate
y_pred = model.predict(X_test_tfidf)

print("\n🎯 Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 8: Predict on new SMS messages
def predict_spam(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    return "Spam ❌" if prediction == 1 else "Not Spam ✅"

# Test predictions
print("\n🔍 Test Examples:")
print(predict_spam("Congratulations! You've won a free iPhone. Call now!"))
print(predict_spam("Hey bro, are you coming today?"))
