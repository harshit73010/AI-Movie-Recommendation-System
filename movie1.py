import streamlit as st
import tensorflow as tf
import numpy as np
#movies recommending apps
st.set_page_config(page_title="Movie Recommendation AI", page_icon="🎬")

st.title("🎬 AI Movie Recommendation System")
st.write("Select your movie preference and get an AI recommendation!")

# dataset
X = np.array([
    [9,3],
    [10,1],
    [2,9],
    [1,10],
    [2,3],
    [1,2]
])

y = np.array([0,0,1,1,2,2])

# movie categories
movies = {
0: ["Avengers", "John Wick", "Mad Max"],
1: ["Hangover", "Mr Bean", "Rush Hour"],
2: ["Titanic", "The Notebook", "La La Land"]
}

# build neural network
model = tf.keras.Sequential([
    tf.keras.layers.Dense(6, activation='relu', input_shape=(2,)),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# train model
model.fit(X, y, epochs=100, verbose=0)

st.subheader("Choose Your Preferences")

action = st.slider("Action Level", 1, 10, 5)
comedy = st.slider("Comedy Level", 1, 10, 5)

if st.button("Recommend Movie 🎥"):

    prediction = model.predict(np.array([[action, comedy]]))
    category = np.argmax(prediction)

    recommended_movie = movies[category][0]

    st.success(f"🍿 You should watch **{recommended_movie}**!")

    st.write("### Other movies you may like:")
    for movie in movies[category]:
        st.write("•", movie)