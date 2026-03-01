import tensorflow as tf
import numpy as np
import faiss

def get_embedding(img, model):
    image = tf.keras.preprocessing.image
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

    embedding = model.predict(img_array)
    embedding = embedding.flatten().astype("float32")

    faiss.normalize_L2(embedding.reshape(1, -1))

    return embedding.reshape(1, -1)
