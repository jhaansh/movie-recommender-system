import ast
import heapq
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent


def names(text, limit=None):
    """Turn a JSON-like string into a list of names without spaces."""
    return [item["name"].replace(" ", "") for item in ast.literal_eval(text)[:limit]]


def directors(text):
    return [p["name"].replace(" ", "") for p in ast.literal_eval(text) if p["job"] == "Director"]


@st.cache_resource(show_spinner="Preparing movie data (first run only)...")
def load_data():
    movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
    credits = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv").drop(columns="title")

    # Merge on the movie ID, so movies that share a title are not duplicated
    df = movies.merge(credits, left_on="id", right_on="movie_id")
    df = df.dropna(subset=["overview"]).reset_index(drop=True)

    # One string of tags per movie
    tags = [
        " ".join(
            row.overview.split()
            + names(row.genres)
            + names(row.keywords)
            + names(row.cast, 3)
            + directors(row.crew)
        )
        for row in df.itertuples()
    ]
    vectors = CountVectorizer(max_features=5000, stop_words="english").fit_transform(tags)

    year = df["release_date"].fillna("").str[:4]
    df["label"] = df["title"] + year.map(lambda y: f" ({y})" if y else "")
    return df, vectors


def recommend(index, vectors, k=5):
    """Return (movie index, score) for the k most similar movies."""
    scores = cosine_similarity(vectors[index], vectors)[0]
    others = (i for i in range(len(scores)) if i != index)
    # A heap finds the top k in O(n log k), without sorting every score
    best = heapq.nlargest(k, others, key=scores.__getitem__)
    return [(i, scores[i]) for i in best]


def get_api_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.environ.get("TMDB_API_KEY")


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_poster(movie_id, api_key):
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}",
        params={"api_key": api_key},
        timeout=5,
    )
    response.raise_for_status()
    path = response.json().get("poster_path")
    return f"https://image.tmdb.org/t/p/w500{path}" if path else None


def poster_or_none(movie_id, api_key):
    if not api_key:
        return None
    try:
        return fetch_poster(int(movie_id), api_key)
    except requests.RequestException:
        return None


st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")
st.write("Pick a movie you like and get five similar ones.")

df, vectors = load_data()
api_key = get_api_key()

choice = st.selectbox(
    "Movie",
    range(len(df)),
    index=None,
    format_func=lambda i: df.at[i, "label"],
    placeholder="Type to search...",
)

if st.button("Recommend", type="primary", disabled=choice is None):
    for column, (i, score) in zip(st.columns(5), recommend(choice, vectors)):
        movie = df.loc[i]
        with column:
            poster = poster_or_none(movie["id"], api_key)
            if poster:
                st.image(poster)
            st.subheader(movie["label"])
            st.caption(f"⭐ {movie['vote_average']}/10  |  similarity {score:.2f}")
            with st.expander("Overview"):
                st.write(movie["overview"])
