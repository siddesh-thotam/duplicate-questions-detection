from src.data_loader import load_data
from src.embedding import load_model, generate_embeddings
from src.similarity import create_features
from src.train import train_model
from src.evaluate import evaluate_model
from src.similarity import create_features

def main():

    print("Loading data...")
    df = load_data("data/train.csv")

    print("Loading model...")
    model = load_model()

    print("Generating embeddings...")
    emb1 = generate_embeddings(model, df['question1'].tolist())
    emb2 = generate_embeddings(model, df['question2'].tolist())

    print("Computing features...")
    features = create_features(emb1, emb2)

    print("Training classifier...")
    clf, X_test, y_test = train_model(features, df['is_duplicate'])

    print("Evaluating...")
    evaluate_model(clf, X_test, y_test)


if __name__ == "__main__":
    main()