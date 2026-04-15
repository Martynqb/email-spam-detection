import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("spam_data.csv")

print("Dataset Preview:")
print(df.head())

# Convert labels to numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Features & Target
X = df['email_text']
y = df['label']

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test with new email
sample = ["Congratulations! You won a free gift"]
sample_vec = vectorizer.transform(sample)
prediction = model.predict(sample_vec)

if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam")