import pandas as pd
import re
import pickle
import warnings

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

warnings.filterwarnings("ignore")

dataframe = pd.read_csv("amazon_alexa.tsv", sep="\t")

dataframe = dataframe.drop(["rating", "date"], axis=1)

dataframe["verified_reviews"] = dataframe["verified_reviews"].fillna("")
dataframe["feedback"] = dataframe["feedback"].fillna(
    dataframe["feedback"].mode()[0]
)

print("Feedback values:")
print(dataframe["feedback"].value_counts())

cleanup_re = re.compile(r"[^a-z]+")

def cleanup(sentence):
    sentence = str(sentence)
    sentence = sentence.lower()
    sentence = cleanup_re.sub(" ", sentence).strip()
    return sentence

dataframe["summary_clean"] = dataframe["verified_reviews"].apply(cleanup)

X_text = dataframe["summary_clean"]
y = dataframe["feedback"]

X_text_train, X_text_test, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.3,
    random_state=0,
    stratify=y
)

print("Total input data:", dataframe.shape[0])
print("Total train data:", X_text_train.shape[0])
print("Total test data:", X_text_test.shape[0])

vector = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.98,
    sublinear_tf=True,
    max_features=10000
)

X_train = vector.fit_transform(X_text_train)
X_test = vector.transform(X_text_test)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

rf = LogisticRegression(
    max_iter=2000,
    random_state=0,
    class_weight="balanced"
)

rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

acc_rf = metrics.accuracy_score(
    y_test,
    pred_rf
) * 100

print("Accuracy:", acc_rf, "%")
print("Model classes:", rf.classes_)

print(metrics.classification_report(
    y_test,
    pred_rf
))

with open("model.pickle", "wb") as f:
    pickle.dump(rf, f)

with open("vector.pickle", "wb") as f:
    pickle.dump(vector, f)

with open("model.pickle", "rb") as f:
    model = pickle.load(f)

with open("vector.pickle", "rb") as f:
    vector = pickle.load(f)

review = input("Enter your review: ").strip()

clean_review = cleanup(review)

review_features = vector.transform([clean_review])

prediction = model.predict(review_features)

predicted_value = prediction[0]

if str(predicted_value).lower() in ["1", "positive", "pos"]:
    sentiment = "Positive"
elif str(predicted_value).lower() in ["0", "negative", "neg"]:
    sentiment = "Negative"
else:
    sentiment = str(predicted_value)

print("Review:", review)
print("Prediction:", predicted_value)
print("Predicted Sentiment:", sentiment)