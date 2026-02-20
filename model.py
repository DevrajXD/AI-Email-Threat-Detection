import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("spam.tsv", sep="\t", header=None, names=["label", "message"])

df["label"] = df["label"].map({"ham": 0, "spam": 1})

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["message"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

test_email = ["Congratulations! You won a free prize. Click here now!"]
test_vector = vectorizer.transform(test_email)
prediction = model.predict(test_vector)

if prediction[0] == 1:
    print("Prediction: Malicious (Spam)")
else:
    print("Prediction: Legitimate (Ham)")