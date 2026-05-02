#visualize
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_plots(df, model, feature_columns, results_df):
    os.makedirs("outputs", exist_ok=True)

    numeric_df = df.select_dtypes(include=["int64", "float64"])

    # -------------------------------
    # 1. MODEL PERFORMANCE VISUAL (MOST IMPORTANT)
    # -------------------------------
    plt.figure(figsize=(8, 6))
    plt.scatter(results_df["Actual_G3"], results_df["Predicted_G3"])
    plt.xlabel("Actual Final Grade (G3)")
    plt.ylabel("Predicted Final Grade")
    plt.title("Model Performance: Actual vs Predicted Grades")
    plt.tight_layout()
    plt.savefig("outputs/model_performance.png")
    plt.show()
    plt.close()

    # -------------------------------
    # 2. FEATURE IMPORTANCE (WHAT DRIVES PERFORMANCE)
    # -------------------------------
    importances = model.feature_importances_

    plt.figure(figsize=(8, 5))
    plt.barh(feature_columns, importances)
    plt.xlabel("Importance Score")
    plt.title("Key Factors Affecting Student Performance")
    plt.tight_layout()
    plt.savefig("outputs/key_factors.png")
    plt.show()
    plt.close()

    # -------------------------------
    # 3. COMBINED SHOWCASE IMAGE
    # -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Performance
    axes[0].scatter(results_df["Actual_G3"], results_df["Predicted_G3"])
    axes[0].set_title("Prediction Accuracy")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")

    # Importance
    axes[1].barh(feature_columns, importances)
    axes[1].set_title("Influencing Factors")

    plt.tight_layout()
    plt.savefig("outputs/final_report.png")
    plt.close()