import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Load dataset
df = pd.read_csv('/content/dataset.csv', on_bad_lines='skip', encoding='latin1')

# Show first 5 rows
print(df.head())

print("dataset shape:", df.shape)

print(df['label'].value_counts())

print("missing values: ")
print(df.isnull().sum())

# convert the label into binary 0 --> ham and 1-->spam
df['label'] = df['label'].map({'Ham': 0, 'Spam': 1})

df.head()

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

# train and test split
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

from numpy import vectorize
# text vectorization
# why --> machine didn't understand text they only understand no. which is binary

vectorizer = TfidfVectorizer(stop_words='english')
X_train_vectorized = vectorizer.fit_transform(X_train.fillna(''))
X_test_vectorized = vectorizer.transform(X_test.fillna(''))

# model training
model = MultinomialNB()

# Filter out NaN values from y_train and corresponding rows from X_train_vectorized
non_nan_mask = y_train.notna()
X_train_vectorized_cleaned = X_train_vectorized[non_nan_mask.values]
y_train_cleaned = y_train[non_nan_mask]

model.fit(X_train_vectorized_cleaned, y_train_cleaned)

# predict
y_pred = model.predict(X_test_vectorized)

# Filter out NaN values from y_test and corresponding rows from X_test_vectorized
non_nan_mask_test = y_test.notna()
y_test_cleaned = y_test[non_nan_mask_test]
y_pred_cleaned = y_pred[non_nan_mask_test.values]

print("accuracy:", accuracy_score(y_test_cleaned, y_pred_cleaned))
print("classificationreport: ", classification_report(y_test_cleaned, y_pred_cleaned))

# example predict
example_email = ["Your meeting is schedule at 3pm"]
example_vec = vectorizer.transform(example_email)
prediction = model.predict(example_vec)

print("prediction: ", "Spam" if prediction[0] == 1 else "Not Spam")
