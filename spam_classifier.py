import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Download NLP resources
nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("dataset.csv")

# Encode labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Clean text function
def clean_text(text):
    text = text.lower()
    words = word_tokenize(text)
    words = [w for w in words if w.isalpha()]
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

data['cleaned_message'] = data['message'].apply(clean_text)

# Vectorization
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['cleaned_message'])
y = data['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy}\n")

# ================= USER INTERACTION =================
print("=== SPAM EMAIL CLASSIFIER ===")
while True:
    user_input = input("Enter an email (or type 'exit' to quit): ")

    if user_input.lower() == 'exit':
        print("Thank you for using Spam Email Classifier!")
        break

    cleaned_input = clean_text(user_input)
    vector_input = vectorizer.transform([cleaned_input])
    prediction = model.predict(vector_input)

    if prediction[0] == 1:
        print("Result: SPAM 🚫\n")
    else:
        print("Result: NOT SPAM ✅\n")