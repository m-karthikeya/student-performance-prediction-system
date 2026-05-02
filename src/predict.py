#predict
import pandas as pd

def batch_predict(model, X_test, y_test):
    preds = model.predict(X_test)

    results = X_test.copy()
    results["Actual_G3"] = y_test.values
    results["Predicted_G3"] = preds

    results["Error"] = results["Actual_G3"] - results["Predicted_G3"]

    return results