import streamlit as st
import pickle
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# stopwords
nltk.download('stopwords')

# Load model and vectorizer
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))


ps = PorterStemmer()

# Text cleaning function
def transform_text(text):

    text = text.lower()

    words = text.split()

    cleaned_words = []

    for word in words:

        word = word.strip(string.punctuation)

        if word not in stopwords.words('english'):

            word = ps.stem(word)

            cleaned_words.append(word)

    return " ".join(cleaned_words)

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)


st.title("📧 Spam Email Detector")

st.write("Paste your email/message below and detect whether it is SPAM or SAFE.")

input_sms = st.text_area(
    "Enter Email or Message",
    height=200
)


if st.button('Detect Spam'):


    transformed_sms = transform_text(input_sms)


    vector_input = tfidf.transform([transformed_sms])

 
    result = model.predict(vector_input)[0]


    probability = model.predict_proba(vector_input)[0]

    spam_probability = probability[1] * 100

   
    if result == 1:

        st.error("🚨 HIGH ALERT: SPAM EMAIL DETECTED")

        st.metric(
            label="Spam Confidence",
            value=f"{spam_probability:.2f}%"
        )

        st.warning("Do NOT click suspicious links or share personal information.")

    else:

        st.success("✅ SAFE EMAIL")

        st.metric(
            label="Safety Confidence",
            value=f"{100 - spam_probability:.2f}%"
        )

        st.info("This email appears to be legitimate.")