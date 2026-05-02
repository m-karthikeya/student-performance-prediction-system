#main
import os
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import train_model, evaluate_model, save_model
from src.predict import batch_predict
from src.visualize import generate_plots

def main():
    print("Starting Student Performance Prediction System...\n")

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Load Data
    df = load_data("data/student-mat.csv")
    print("Data Loaded Successfully")

    # Preprocess
    X_train, X_test, y_train, y_test, feature_columns = preprocess_data(df)
    print("Preprocessing Completed")

    # Train Model
    model = train_model(X_train, y_train)
    print("Model Training Completed")

    # Evaluate Model
    evaluate_model(model, X_test, y_test)

    # Save Model
    save_model(model, "models/model.pkl")

    # Generate predictions (not saved as CSV anymore)
    results_df = batch_predict(model, X_test, y_test)

    print("\nGenerating Visual Insights...")

    # Visualizations (cleaned + improved naming)
    generate_plots(df, model, feature_columns, results_df)

if __name__ == "__main__":
    main()