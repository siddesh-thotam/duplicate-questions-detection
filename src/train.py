from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from .config import TEST_SIZE, RANDOM_STATE

def train_model(features, labels):

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    clf = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        use_label_encoder=False
    )

    clf.fit(X_train, y_train)

    return clf, X_test, y_test