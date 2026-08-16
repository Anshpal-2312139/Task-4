import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import string
import nltk
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

def load_data():
    print("[1/5] 📥 Loading dataset...")
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "uciml/sms-spam-collection-dataset",
        "spam.csv",
        pandas_kwargs={"encoding": "ISO-8859-1"}
    )
    
    # Rename columns and map labels
    df = df.rename(columns={'v1': 'label', 'v2': 'message'})
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    print("✅ Dataset loaded successfully.")
    return df

def get_text_cleaner():
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    
    def clean_text(text):
        # Lowercase
        text = str(text).lower()
        # Remove punctuation
        text = "".join(char for char in text if char not in string.punctuation)
        # Tokenize and stem
        words = text.split()
        filtered_stemmed = [stemmer.stem(word) for word in words if word not in stop_words]
        return " ".join(filtered_stemmed)
        
    return clean_text

def build_pipeline():
    print("[2/5] ⚙️ Building the ML Pipeline...")
    # Using TF-IDF with bigrams to catch phrases like "free iphone"
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        stop_words='english'
    )
    
    # Logistic Regression with balanced class weights handles imbalanced datasets perfectly
    classifier = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    
    # Combine into a pipeline
    return Pipeline([
        ('tfidf', vectorizer),
        ('clf', classifier)
    ])

def evaluate_model(y_true, y_pred):
    print("\n🎯 Model Evaluation:")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

def main():
    # 1. Load data
    df = load_data()
    
    # 2. Clean text
    print("[3/5] 🧹 Preprocessing text data (Stemming & Cleaning)...")
    clean_text_func = get_text_cleaner()
    df['cleaned_message'] = df['message'].apply(clean_text_func)
    
    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_message'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    
    # 4. Build and Train pipeline
    pipeline = build_pipeline()
    print("[4/5] 🧠 Training the model (Logistic Regression with Balanced Weights)...")
    pipeline.fit(X_train, y_train)
    
    # Save the model
    model_filename = 'spam_detector_model.pkl'
    joblib.dump(pipeline, model_filename)
    print(f"💾 Model saved successfully as {model_filename}")
    
    # 5. Evaluate
    print("[5/5] 📊 Evaluating performance...")
    y_pred = pipeline.predict(X_test)
    evaluate_model(y_test, y_pred)
    
    # 6. Test with real examples
    print("\n🔍 Real-world Test Examples:")
    
    test_messages = [
        "Congratulations! You've won a free iPhone. Call now!",
        "Hey bro, are you coming today?",
        "URGENT! Your account has been suspended. Please click here to verify.",
        "Can we reschedule our meeting to 3 PM?",
        "Get 50% off your next purchase. Reply STOP to opt out.",
        "Hi mom, can you pick me up after school?"
    ]
    
    for msg in test_messages:
        cleaned_msg = clean_text_func(msg)
        prediction = pipeline.predict([cleaned_msg])[0]
        label_str = "Spam ❌" if prediction == 1 else "Not Spam ✅"
        print(f"Message: '{msg}'\nPrediction: {label_str}\n")

if __name__ == "__main__":
    main()
