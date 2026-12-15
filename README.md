# 🎬 Movie Recommender System

A content-based movie recommender. Pick a movie and get five similar ones, with ratings, overviews and posters.

## Features
- Searchable list of about 4,800 movies
- Top 5 recommendations with similarity scores
- Posters from TMDB (optional, needs an API key)

## How it works
1. Merges the TMDB movies and credits datasets on the movie ID.
2. Builds one tag string per movie from its overview, genres, keywords, top 3 cast members and director.
3. Converts the tags into bag-of-words vectors with `CountVectorizer` (5,000 features, English stop words removed).
4. Compares the chosen movie with all others using cosine similarity.
5. Picks the top 5 with a heap, in O(n log 5) instead of sorting all scores.

## Tech stack
Python, Pandas, Scikit-learn, Streamlit, Requests

## Project structure
```
app.py                          Streamlit web app
movie-recommender-system.ipynb  Data exploration and model building
requirements.txt                Dependencies
tmdb_5000_movies.csv            Movie data
tmdb_5000_credits.csv           Cast and crew data
```

## Run locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

### Posters (optional)
Get an API key from [TMDB](https://www.themoviedb.org/) and create `.streamlit/secrets.toml`:

```toml
TMDB_API_KEY = "your_api_key"
```

Keep this file out of version control.

## Data
[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Limitations
- Recommendations use only movie metadata, not user ratings or watch history.
- Bag-of-words ignores word order and meaning.
