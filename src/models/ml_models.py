from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def create_logistic_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                C=0.1,
                max_iter=1000,
                random_state=42
            )
        )
    ])


def create_gradient_boosting_model():

    return GradientBoostingClassifier(
        n_estimators=50,
        learning_rate=0.03,
        max_depth=2,
        min_samples_leaf=15,
        random_state=42
    )


def get_models():

    return {
        "Logistic Regression":
            create_logistic_model(),

        "Gradient Boosting":
            create_gradient_boosting_model()
    }
