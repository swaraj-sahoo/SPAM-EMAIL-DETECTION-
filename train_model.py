# Import libraries
import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

import pickle

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only useful columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Convert labels into numbers
# spam = 1
# ham = 0
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Initialize stemmer
ps = PorterStemmer()

# Function for cleaning text
def transform_text(text):

    # Lowercase
    text = text.lower()

    # Tokenization
    words = text.split()

    cleaned_words = []

    for word in words:

        # Remove punctuation
        word = word.strip(string.punctuation)

        # Remove stopwords
        if word not in stopwords.words('english'):

            # Stemming
            word = ps.stem(word)

            cleaned_words.append(word)

    return " ".join(cleaned_words)

# Apply cleaning
df['transformed_message'] = df['message'].apply(transform_text)

# Input and output
X = df['transformed_message']
y = df['label']

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(X).toarray()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# Save vectorizer
pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model Saved Successfully")