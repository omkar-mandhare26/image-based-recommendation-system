from utils.get_embedding import get_embedding
import tensorflow as tf
import streamlit as st
from PIL import Image
import numpy as np
import faiss

@st.cache_resource
def load_resources():
    index = faiss.read_index("faiss.index")
    image_paths = np.load("image_paths.npy", allow_pickle=True)
    model = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, pooling="avg")
    return index, image_paths, model

index, image_paths, model = load_resources()

st.title("Visual Product Similarity Search")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    query_image = Image.open(uploaded_file)
    query_vector = get_embedding(query_image, model)

    st.image(uploaded_file, caption="Query Image", width=300)
    top_k = st.slider("Number of similar products", 1, 20, 7)

    scores, indices = index.search(query_vector, top_k)
    similarity_scores = scores[0]
    st.write(scores)

    threshold = 0.7
    relevant = np.sum(similarity_scores >= threshold)
    precision_at_k = relevant / top_k

    st.subheader("Evaluation Metric")
    st.write(f"Precision@{top_k}: {precision_at_k:.4f}")
    st.write(f"Average Precision: {np.mean(similarity_scores):.4f}")

    st.subheader("Top Similar Products")
    step = 3
    for i in range(0, top_k, step):
        cols = st.columns(step)
        for j in range(step):
            if i + j < top_k:
                idx = indices[0][i + j]
                img_path = image_paths[idx]
                similar_image = Image.open(img_path)

                cols[j].image(similar_image, width='stretch')
                cols[j].write(f"Similarity Score: {scores[0][i + j]:.4f}")
                cols[j].caption(f"Path: {img_path}")