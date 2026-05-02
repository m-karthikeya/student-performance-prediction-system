#preprocessing
from sklearn.model_selection import train_test_split

def preprocess_data(df):
    # Select relevant columns
    df = df[[
        "studytime", "failures", "absences",
        "G1", "G2", "G3"
    ]]

    # Drop missing values if any
    df = df.dropna()

    # Features & target
    X = df.drop("G3", axis=1)
    y = df["G3"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, X.columns