import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load movie dataset
movies = pd.read_csv("movies.csv")

# Combine movie genres
movies["features"] = movies["genre"]

# Convert genres into numerical data
cv = CountVectorizer()
matrix = cv.fit_transform(movies["features"])

# Calculate similarity
similarity = cosine_similarity(matrix)

# Movie recommendation function
def recommend(movie_name):
    movie_name = movie_name.lower()

    movie_list = movies["title"].str.lower().tolist()

    if movie_name not in movie_list:
        print("Movie not found!")
        return

    index = movie_list.index(movie_name)

    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nRecommended Movies:")

    count = 0

    for i, score in scores:
        if i != index:
            print(movies.iloc[i]["title"])
            count += 1

        if count == 5:
            break


print("WELCOME TO MOVIE RECOMMENDATION SYSTEM")

movie = input("Enter your favourite movie: ")

recommend(movie)