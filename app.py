from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import pickle
import pandas as pd
import re
import os
from functools import wraps

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

DATABASE = "sentiment.db"

with open("model.pickle", "rb") as f:
    model = pickle.load(f)

with open("vector.pickle", "rb") as f:
    vector = pickle.load(f)

dataframe = pd.read_csv("amazon_alexa.tsv", sep="\t")

dataframe["verified_reviews"] = dataframe["verified_reviews"].fillna("")
dataframe["variation"] = dataframe["variation"].fillna("Unknown")
dataframe["feedback"] = dataframe["feedback"].fillna(
    dataframe["feedback"].mode()[0]
)

cleanup_re = re.compile(r"[^a-z]+")

def cleanup(sentence):
    sentence = str(sentence)
    sentence = sentence.lower()
    sentence = cleanup_re.sub(" ", sentence).strip()
    return sentence

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            review TEXT NOT NULL,
            prediction TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()

def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first.", "warning")
            return redirect(url_for("login"))
        return function(*args, **kwargs)

    return wrapper

def get_sentiment(value):
    value = str(value).lower()

    if value in ["1", "positive", "pos"]:
        return "Positive"

    if value in ["0", "negative", "neg"]:
        return "Negative"

    return value.capitalize()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("register"))

        if len(password) < 6:
            flash("Password must contain at least 6 characters.", "danger")
            return redirect(url_for("register"))

        conn = get_db()

        existing_user = conn.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (username, email)
        ).fetchone()

        if existing_user:
            conn.close()
            flash("Username or email already exists.", "danger")
            return redirect(url_for("register"))

        password_hash = generate_password_hash(password)

        conn.execute(
            """
            INSERT INTO users (username, email, password)
            VALUES (?, ?, ?)
            """,
            (username, email, password_hash)
        )

        conn.commit()
        conn.close()

        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_db()

        user = conn.execute(
            """
            SELECT * FROM users
            WHERE username = ? OR email = ?
            """,
            (username, username)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session["user_id"] = user["id"]
            session["username"] = user["username"]

            flash("Login successful.", "success")
            return redirect(url_for("predict"))

        flash("Invalid username/email or password.", "danger")

    return render_template("login.html")

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("index"))

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():

    result = None
    review = ""

    if request.method == "POST":

        review = request.form.get("review", "").strip()

        if not review:
            flash("Please enter a review.", "warning")
            return render_template(
                "predict.html",
                result=None,
                review=""
            )

        clean_review = cleanup(review)

        review_features = vector.transform([clean_review])

        prediction = model.predict(review_features)

        predicted_value = prediction[0]

        sentiment = get_sentiment(predicted_value)

        if sentiment.lower() == "positive":
            result = "Positive"
        elif sentiment.lower() == "negative":
            result = "Negative"
        else:
            result = sentiment

        conn = get_db()

        conn.execute(
            """
            INSERT INTO predictions
            (user_id, review, prediction)
            VALUES (?, ?, ?)
            """,
            (
                session["user_id"],
                review,
                result
            )
        )

        conn.commit()
        conn.close()

    return render_template(
        "predict.html",
        result=result,
        review=review
    )

@app.route("/analytics")
@login_required
def analytics():

    total_reviews = len(dataframe)

    positive_count = int(
        (dataframe["feedback"].astype(str).str.lower() == "1").sum()
    )

    negative_count = int(
        (dataframe["feedback"].astype(str).str.lower() == "0").sum()
    )

    if positive_count + negative_count != total_reviews:

        positive_count = int(
            dataframe["feedback"].value_counts().iloc[0]
        )

        negative_count = total_reviews - positive_count

    variation_counts = (
        dataframe["variation"]
        .value_counts()
        .head(10)
        .to_dict()
    )

    dataframe["review_length"] = dataframe[
        "verified_reviews"
    ].astype(str).apply(len)

    histogram = {
        "0-20": int(
            ((dataframe["review_length"] >= 0) &
             (dataframe["review_length"] <= 20)).sum()
        ),
        "21-50": int(
            ((dataframe["review_length"] >= 21) &
             (dataframe["review_length"] <= 50)).sum()
        ),
        "51-100": int(
            ((dataframe["review_length"] >= 51) &
             (dataframe["review_length"] <= 100)).sum()
        ),
        "101-200": int(
            ((dataframe["review_length"] >= 101) &
             (dataframe["review_length"] <= 200)).sum()
        ),
        "201+": int(
            (dataframe["review_length"] >= 201).sum()
        )
    }

    conn = get_db()

    user_predictions = conn.execute(
        """
        SELECT COUNT(*) AS total
        FROM predictions
        WHERE user_id = ?
        """,
        (session["user_id"],)
    ).fetchone()["total"]

    user_positive = conn.execute(
        """
        SELECT COUNT(*) AS total
        FROM predictions
        WHERE user_id = ?
        AND prediction = 'Positive'
        """,
        (session["user_id"],)
    ).fetchone()["total"]

    user_negative = conn.execute(
        """
        SELECT COUNT(*) AS total
        FROM predictions
        WHERE user_id = ?
        AND prediction = 'Negative'
        """,
        (session["user_id"],)
    ).fetchone()["total"]

    conn.close()

    return render_template(
        "analytics.html",
        total_reviews=total_reviews,
        positive_count=positive_count,
        negative_count=negative_count,
        variation_labels=list(variation_counts.keys()),
        variation_values=list(variation_counts.values()),
        histogram_labels=list(histogram.keys()),
        histogram_values=list(histogram.values()),
        user_predictions=user_predictions,
        user_positive=user_positive,
        user_negative=user_negative
    )

if __name__ == "__main__":
    init_db()
    app.run(debug=True)