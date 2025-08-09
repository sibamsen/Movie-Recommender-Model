# Movie-Recommender-Model
🎬 Movie Recommendation System

📌 Overview
This project is a Content-Based Movie Recommendation System built using Machine Learning (TF-IDF & Cosine Similarity).
It suggests similar movies based on the textual information from genres, keywords, and overviews.

🛠️ Technologies Used
Python,
Pandas, NumPy,
Scikit-learn,
NLTK

📊 Methodology
Data Cleaning
Extract relevant columns: genres, keywords, overview, title
Remove missing values
Text preprocessing (lowercasing, removing punctuation, stopwords removal)
Feature Engineering
Combine text fields into one
Convert text to numerical vectors using TF-IDF Vectorizer
Similarity Calculation
Use Cosine Similarity to find movies with similar content

Recommendation Function
Takes a movie name and returns the top N most similar movies
