# Spam SMS Detection

An enterprise-grade, highly robust Machine Learning pipeline for detecting Spam SMS messages.

## Overview
This project classifies SMS messages as either **Spam** or **Not Spam (Ham)**. It has been extensively upgraded to handle dataset class imbalances and uses robust Natural Language Processing (NLP) techniques, resulting in a high detection recall for spam messages (92%+) and an overall accuracy of 97.8%.

## Key Features
- **Data Source**: Fetches the `uciml/sms-spam-collection-dataset` directly using `kagglehub`.
- **Advanced Preprocessing**: Utilizes NLTK's `PorterStemmer` to reduce words to their root forms, generalizing the vocabulary.
- **Robust Feature Engineering**: Leverages `TfidfVectorizer` with Bigrams (`ngram_range=(1, 2)`) to capture contextual phrases like "free iphone" rather than just isolated words.
- **Class Imbalance Handling**: Built using `LogisticRegression` with `class_weight='balanced'`, which forces the model to prioritize catching spam over standard messages.
- **Production Pipeline**: Uses scikit-learn's `Pipeline` to seamlessly chain vectorization and prediction, avoiding data leakage and simplifying inference.
- **Model Persistence**: Automatically saves the trained model pipeline to a `spam_detector_model.pkl` file using `joblib` so it can be deployed or re-used without retraining.

## Project Structure
```text
Spam-Sms-Detection/
├── spam_sms_detection/
│   ├── main.py              # Main pipeline script (data loading, training, testing)
│   ├── requirements.txt     # Python dependencies
│   └── spam_detector_model.pkl # Saved model (generated after running main.py)
├── .gitignore
└── README.md
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Anshpal-2312139/Spam-Sms-Detection.git
   cd Spam-Sms-Detection/spam_sms_detection
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

To train the model, evaluate its performance, and save the model file, run:
```bash
# On Windows, it is recommended to set UTF-8 encoding to avoid emoji printing errors:
$env:PYTHONIOENCODING="utf-8"
python main.py
```

### Example Output
The script automatically tests the model against real-world examples to verify its accuracy:

```text
🔍 Real-world Test Examples:
Message: 'Congratulations! You've won a free iPhone. Call now!'
Prediction: Spam ❌

Message: 'Hey bro, are you coming today?'
Prediction: Not Spam ✅

Message: 'URGENT! Your account has been suspended. Please click here to verify.'
Prediction: Spam ❌
```

## Performance Metrics
- **Overall Accuracy**: ~97.8%
- **Spam Recall**: ~92% (Identifies 92% of all actual spam)
- **Spam Precision**: ~92%
- **Spam F1-Score**: 0.92
