from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

movies = pd.read_csv("movies.csv")
total_movies = len(movies)
cv = CountVectorizer()
matrix = cv.fit_transform(movies["genre"])
similarity = cosine_similarity(matrix)
kannada_movies = {
    "kgf chapter 1",
    "kgf chapter 2",
    "kantara",
    "kantara chapter 1",
    "777 charlie",
    "dia",
    "love mocktail",
    "love mocktail 2",
    "avane srimannarayana",
    "vikrant rona",
    "garuda gamana vrishabha vahana",
    "kirik party",
    "u turn",
    "rangitaranga",
    "lucia",
    "mungaru male",
    "milana",
    "googly",
    "raajakumara",
    "yuvarathnaa",
    "james",
    "kaatera",
    "max",
    "sse side a",
    "sse side b",
    "su from so",
    "ekka",
    "maadeva"
}
def recommend(movie_name):
    movie_list = movies["title"].str.lower().tolist()
    movie_name = movie_name.lower()

    if movie_name not in movie_list:
        return ["Movie not found"]

    index = movie_list.index(movie_name)

    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    result = []

    for i, score in scores:
        if i != index:
            result.append(movies.iloc[i]["title"])

        if len(result) == 5:
            break

    return result
@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []

    if request.method == "POST":
        movie = request.form["movie"]
        category = request.form.get("category", "All")

        recommendations = recommend(movie)

        if category == "Kannada":
            recommendations = [
                m for m in recommendations
                if m.lower() in kannada_movies
            ]

        elif category != "All" and recommendations != ["Movie not found"]:
            recommendations = [
                m for m in recommendations
                if category.lower() in
                movies.loc[movies["title"] == m, "genre"].iloc[0].lower()
            ]

    return render_template(
        "index.html",
        recommendations=recommendations,
        total_movies=total_movies
    )


if __name__ == "__main__":
    app.run(debug=True)