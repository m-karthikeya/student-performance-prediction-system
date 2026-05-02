# Student Performance Prediction System

---

## Overview

This project builds a machine learning system that predicts student academic performance (final grade) using structured academic data such as study time, past grades, attendance proxy, and failure history.

It represents a practical education analytics workflow where historical data is used to forecast outcomes and support decision-making.

---

## Business Problem

Educational institutions often lack early visibility into student performance outcomes.

This system helps:

* Identify students at risk of underperforming
* Support targeted academic interventions
* Improve overall student success rates
* Enable data-driven academic decision-making

---

## Model / Project Summary

* Problem Type: Regression
* Target Variable: Final Grade (G3)
* Algorithm: Random Forest Regressor

Pipeline:

* Data loading
* Preprocessing
* Model training
* Evaluation
* Prediction
* Visualization

---

## Results

| Metric           | Value         |
| ---------------- | ------------- |
| RMSE             | ~1.6          |
| Model            | Random Forest |
| Prediction Range | 0–20          |

The model predicts student final grades with an average error of approximately 1.6 marks.

---

## Visual Results

System demonstration:

<img src="images/Animation.gif" width="700"><br>

Final combined report:

<img src="images/final_report.png" width="700"><br>

---

## Project Structure

Student-Performance-Prediction/<br>
│<br>
├── data/<br>
│    └── student-mat.csv<br>
│<br>
├── images/<br>
│    ├── Animation.gif<br>
│    └── final_report.png<br>
│<br>
├── models/<br>
│    └── model.pkl<br>
│<br>
├── outputs/<br>
│    └── (generated visual outputs)<br>
│<br>
├── src/<br>
│    ├── \_\_init\_\_.py<br>
│    ├── data_loader.py<br>
│    ├── preprocessing.py<br>
│    ├── model.py<br>
│    ├── predict.py<br>
│    └── visualize.py<br>
│<br>
├── main.py<br>
├── requirements.txt<br>
├── README.md<br>
└── .gitignore<br>

---

## Setup

1. Create a virtual environment
2. Activate the environment
3. Install dependencies
4. Run the project

Command:
python main.py

---

## Dataset

* Source: UCI Machine Learning Repository
* File: student-mat.csv

Features used:

* studytime: weekly study time
* failures: past academic failures
* absences: attendance proxy
* G1: first period grade
* G2: second period grade
* G3: final grade

---

## Insights

* Previous grades (G1, G2) are the strongest predictors of final performance
* Study time positively influences results
* Past failures negatively impact outcomes
* The model captures meaningful academic performance patterns

---

## Limitations

* Relies on prior grades, limiting early-stage prediction
* Dataset scope is limited
* No deployment interface
* Does not include behavioral or external influencing factors

---

## Future Improvements

* Add classification (pass/fail, grade categories)
* Build an interactive dashboard
* Expand dataset with additional features
* Enable prediction without prior grades
* Compare with other machine learning models

---

## Conclusion

This project demonstrates a complete and interpretable machine learning pipeline for predicting student performance.

It highlights how structured academic data can be used to generate insights, evaluate outcomes, and support education analytics systems.
