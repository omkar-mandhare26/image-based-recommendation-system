# Visual Product Similarity System

## Objective

* Extract high-quality visual embeddings using a pretrained CNN (ResNet50).
* Build a fast similarity search engine using FAISS.
* Retrieve and rank Top-K visually similar products using cosine similarity.
* Store and reuse embeddings for scalable retrieval.
* Deploy an interactive Streamlit-based recommendation interface.

---

## Dataset

**Dataset Used:**
Stanford Online Products Dataset

Official Dataset Link:
[https://www.tensorflow.org/datasets/catalog/stanford_online_products](https://www.tensorflow.org/datasets/catalog/stanford_online_products)

Project Assets (Dataset + Precomputed Files):
[https://drive.google.com/file/d/18hGGJXBmJ3n230zOvRurlxR407PyvY3A/view?usp=sharing](https://drive.google.com/file/d/18hGGJXBmJ3n230zOvRurlxR407PyvY3A/view?usp=sharing)

Drive folder includes:

* `dataset/`
* `dataset_test/`
* `faiss.index`
* `image_embeddings.npy`
* `image_paths.npy`

---

## Repository

GitHub Repository:
[https://github.com/omkar-mandhare26/image-based-recommendation-system](https://github.com/omkar-mandhare26/image-based-recommendation-system)

---

# Project Setup & Execution

## Step 1: Clone the Repository

```bash
git clone https://github.com/omkar-mandhare26/image-based-recommendation-system.git
cd image-based-recommendation-system
```

---

## Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate     # macOS/Linux
venv\Scripts\activate        # Windows
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4: Dataset Placement

After downloading from the Drive link, place the files inside the project directory:

```
./dataset/
./dataset_test/
faiss.index
image_embeddings.npy
image_paths.npy
```

---

# Project Execution Flow

This project contains **2 main components**.

---

## 1️⃣ Feature Extraction & Index Building

File:

```
feature_extraction.ipynb
```

This notebook:

* Loads product images
* Uses pretrained ResNet50
* Extracts embedding vectors & Saves embeddings to `image_embeddings.npy`
* Saves image paths to `image_paths.npy`
* Builds FAISS index & Saves index as `faiss.index`

Run this notebook first if embeddings/index are not already available.

---

## 2️⃣ Streamlit Application

File:

```
app.py
```

Launch the application:

```bash
streamlit run app.py
```

---

## Access the App

Open in browser:

```
http://localhost:8501
```