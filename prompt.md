# Prompt: Build a Production-Ready AI Student Performance Predictor

You are a **Senior Machine Learning Engineer, Data Scientist, Python Backend Developer, Flask Expert, and UI/UX Engineer**.

Your task is to build a **production-ready AI-powered Student Performance Predictor** from scratch using the provided dataset.

The final project should be clean, modular, scalable, well-documented, and suitable for deployment on **Render** and inclusion in an **AI Engineer portfolio**.

---

# Environment

The Python virtual environment (`.venv`) has already been created.

All required libraries are already installed manually.

Do **not** create another virtual environment.

Do **not** reinstall packages unless an additional dependency is genuinely required.

Assume the following packages are available:

* Flask
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Joblib
* Gunicorn

---

# Dataset

Dataset Name:

```
student_placement_dataset_5000.csv
```

Dataset Columns:

| Column               | Description                            |
| -------------------- | -------------------------------------- |
| IQ                   | IQ Score (70–150)                      |
| SSC_Marks            | Secondary School (10th) Percentage     |
| FSC_Marks            | Higher Secondary (12th/FSC) Percentage |
| CGPA                 | University CGPA (0.00–4.00)            |
| Communication_Skills | Rating from 1–10                       |
| Placement            | Target Variable (Placed / Not Placed)  |

The **Placement** column is the prediction target.

The model must learn from the dataset only.

Do **not** hard-code any prediction logic.

---

# Project Goal

Develop a complete end-to-end Machine Learning application that:

* Trains a machine learning model
* Evaluates multiple algorithms
* Selects the best-performing model
* Saves the trained model
* Integrates it into a Flask application
* Provides a professional web interface
* Is fully ready for deployment on Render

---

# Phase 1 – Exploratory Data Analysis (EDA)

Perform a complete exploratory analysis.

Generate and explain:

* Dataset shape
* Column information
* Data types
* Missing values
* Duplicate rows
* Summary statistics
* Target class distribution
* Correlation matrix
* Histograms
* Box plots
* Pair plots
* Feature distributions

Provide observations and explain the significance of each visualization.

---

# Phase 2 – Data Cleaning

Inspect the dataset for:

* Missing values
* Duplicate records
* Invalid values
* Outliers

Handle each issue using appropriate preprocessing techniques.

Explain every preprocessing decision.

---

# Phase 3 – Feature Engineering

Separate:

```python
X
```

and

```python
y
```

Target column:

```
Placement
```

Encode the target labels correctly.

Print the label mapping.

Example:

```
Placed = 1
Not Placed = 0
```

or

```
Placed = 0
Not Placed = 1
```

Do not assume the mapping—display it explicitly.

---

# Phase 4 – Data Splitting

Split the dataset into:

* 80% Training
* 20% Testing

Use:

```python
random_state = 42
```

Maintain class balance where appropriate.

---

# Phase 5 – Model Training

Train and compare multiple machine learning algorithms.

Include:

* Logistic Regression
* Decision Tree
* Random Forest
* Gradient Boosting
* Support Vector Machine (SVM)
* K-Nearest Neighbours (KNN)
* XGBoost (only if installed)

Evaluate every model using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix
* Classification Report

Display all evaluation results in a comparison table.

Automatically select the best-performing model.

---

# Phase 6 – Hyperparameter Optimisation

Optimise the selected model using:

* GridSearchCV

or

* RandomizedSearchCV

Save the best estimator.

Explain which parameters were selected and why.

---

# Phase 7 – Feature Importance

If supported by the model:

Generate a Feature Importance chart.

Explain how each feature contributes to the prediction.

Example:

```
CGPA                    32%
FSC Marks               24%
Communication Skills    18%
IQ                      16%
SSC Marks               10%
```

---

# Phase 8 – Save the Model

Save the final trained model as:

```
model.pkl
```

using:

* Joblib (preferred)

or

* Pickle

Ensure the model can be loaded directly by Flask.

---

# Phase 9 – Flask Application

Update the Flask backend.

Ensure the input order exactly matches the training data:

1. IQ
2. SSC_Marks
3. FSC_Marks
4. CGPA
5. Communication_Skills

Load the trained model.

Generate predictions using:

```python
model.predict()
```

If available, also display prediction confidence using:

```python
model.predict_proba()
```

Display results as:

```
✅ Likely to be Placed
```

or

```
❌ Likely Not to be Placed
```

Never hard-code prediction outcomes.

---

# Phase 10 – Validation & Error Handling

Implement both frontend and backend validation.

### IQ

* Minimum: 70
* Maximum: 150

### SSC Marks

* Minimum: 40
* Maximum: 100

### FSC Marks

* Minimum: 40
* Maximum: 100

### CGPA

* Minimum: 0.00
* Maximum: 4.00

### Communication Skills

* Minimum: 1
* Maximum: 10

Reject:

* Negative numbers
* Empty inputs
* NaN values
* Infinity
* Extremely large values
* Invalid data types

Use `try/except` blocks to ensure the application never crashes.

Display user-friendly error messages instead of Flask tracebacks.

---

# Phase 11 – Model Testing

Test the application using realistic scenarios.

### Weak Student

```
IQ = 75
SSC = 48
FSC = 52
CGPA = 1.8
Communication = 2
```

Expected:

```
Likely Not to be Placed
```

---

### Average Student

```
IQ = 105
SSC = 70
FSC = 72
CGPA = 2.8
Communication = 6
```

Expected:

A reasonable prediction based on the trained model.

---

### Excellent Student

```
IQ = 135
SSC = 92
FSC = 95
CGPA = 3.9
Communication = 9
```

Expected:

```
Likely to be Placed
```

Verify that the model behaves logically across all test cases.

---

# Phase 12 – UI/UX Design

Redesign the application with a modern professional interface.

### Theme

* Blue & White
* Clean
* Modern
* Responsive

### Design Requirements

* Professional landing card
* Rounded corners
* Soft shadows
* Gradient buttons
* Professional typography
* Icons for every input
* Responsive layout
* Loading animation
* Beautiful prediction cards
* Progress bar for confidence score
* Smooth transitions
* Success and error alerts

Do **not** use inline CSS or JavaScript.

Store assets in:

```
static/
├── css/
│   └── style.css
├── js/
│   └── script.js
```

---

# Phase 13 – Deployment Preparation

Prepare the project for deployment on **Render**.

Generate:

* `requirements.txt`
* `Procfile`
* `runtime.txt`
* `render.yaml`
* `.gitignore`
* `README.md`

Ensure the application runs correctly using:

```bash
gunicorn app:app
```

The project must be deployable without additional configuration.

---

# Project Structure

```
Student_Performance_Predictor/

│── app.py
│── train_model.py
│── model.pkl
│── student_placement_dataset_5000.csv
│── requirements.txt
│── Procfile
│── runtime.txt
│── render.yaml
│── README.md
│── .gitignore

├── templates/
│     └── index.html

├── static/
│     ├── css/
│     │     └── style.css
│     ├── js/
│     │     └── script.js
│     └── images/
```

---

# Deliverables

Generate a complete production-ready project containing:

* `train_model.py`
* `app.py`
* `model.pkl`
* `requirements.txt`
* `Procfile`
* `runtime.txt`
* `render.yaml`
* `.gitignore`
* `README.md`
* `templates/index.html`
* `static/css/style.css`
* `static/js/script.js`

Also provide:

* Complete EDA report
* Model comparison report
* Feature importance analysis
* Confusion matrix
* Classification report
* Accuracy comparison chart
* Training summary
* Deployment-ready project

The final application should follow software engineering best practices, machine learning best practices, and be polished enough to demonstrate as an AI Engineer portfolio project.
