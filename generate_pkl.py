import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("movies.csv")

# Combine text fields (adjust to your dataset)
df['combined'] = df['overview'].fillna('') + " " + df['genres'].fillna('') + " " + df['keywords'].fillna('')

# TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['combined'])

# Similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Save
with open("movie_recommender.pkl", "wb") as f:
    pickle.dump((df[['title', 'combined']], cosine_sim), f)

print("movie_recommender.pkl created!")
