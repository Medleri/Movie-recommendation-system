from flask import Flask, request, render_template_string
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load movie dataset
movies = pd.read_csv("movies.csv")

# Prepare movie genres
movies["features"] = movies["genre"].fillna("")

# Convert genres into numerical data
cv = CountVectorizer()
matrix = cv.fit_transform(movies["features"])

# Calculate similarity
similarity = cosine_similarity(matrix)

# Recommendation function
def recommend(movie_name):
    movie_name = movie_name.lower()
    movie_list = movies["title"].str.lower().tolist()

    if movie_name not in movie_list:
        return None

    index = movie_list.index(movie_name)
    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for i, score in scores:
        if i != index:
            recommendations.append(movies.iloc[i]["title"])

        if len(recommendations) == 5:
            break

    return recommendations


# Website
@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    error = ""

    if request.method == "POST":
        movie = request.form.get("movie", "").strip()

        if movie:
            results = recommend(movie)

            if results is None:
                error = "Movie not found! Try another movie."
        else:
            error = "Please enter a movie name."

    return render_template_string("""
    <html>
    <head>
        <title>Movie Recommendation System</title>
        <style>
            body {
                font-family: Arial;
                background: #e8eaf6;
                text-align: center;
                padding: 40px;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 15px;
                max-width: 500px;
                margin: auto;
            }
            input {
                padding: 12px;
                width: 80%;
            }
            button {
                padding: 12px 25px;
                background: #3949ab;
                color: white;
                border: none;
                cursor: pointer;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Movie Recommendation System</h1>
            <p>Enter your favourite movie</p>

            <form method="POST">
                <input name="movie"
                       placeholder="Enter movie name"
                       required>
                <br><br>
                <button type="submit">Recommend</button>
            </form>

            <h2>Recommended Movies</h2>

            {% if error %}
                <p>{{ error }}</p>
            {% endif %}

            {% for movie in results %}
                <p>{{ movie }}</p>
            {% endfor %}
        </div>
    </body>
    </html>
    """, results=results, error=error)


if __name__ == "__main__":
    app.run(debug=True)
