Duplicate Question Detection using Sentence Transformers
🚀 Overview

This project detects whether two questions are semantically duplicate using modern NLP techniques.

We use:

Sentence Embeddings

Feature Engineering

XGBoost Classifier

🧠 Model

Embedding model used:

all-mpnet-base-v2 from Sentence Transformers.

Feature Engineering:

Cosine similarity

Absolute difference of embeddings

Element-wise multiplication

Classifier:

XGBoost

Final Accuracy:
84.15%

📂 Project Structure

src/
    data_loader.py
    embedding.py
    similarity.py
    train.py
    evaluate.py

tests/
    test_similarity.py

⚙ Installation

git clone https://github.com/siddesh-thotam/duplicate-questions-detection.git
cd duplicate-questions-detection

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

▶ Run Project

python app.py

🧪 Run Tests

python -m pytest

📊 Results

Accuracy: 84.15%

