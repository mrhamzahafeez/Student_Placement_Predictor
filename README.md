# Student Performance Predictor

AI-powered student placement prediction using machine learning. Built with Flask, scikit-learn, and a modern responsive UI.

## Features

- Trains and compares 7 ML models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM, KNN, XGBoost)
- Automatic model selection and hyperparameter tuning
- Feature importance analysis
- Real-time prediction with confidence scores
- Frontend and backend validation
- Professional blue & white responsive UI
- Deployment-ready for Render

## Project Structure

```
Student_Performance_Predictor/
├── app.py                        # Flask application
├── train_model.py                # ML training pipeline
├── model.pkl                     # Serialized trained model
├── student_placement_dataset.csv # Dataset (5000 records)
├── requirements.txt              # Python dependencies
├── Procfile                      # Render deployment
├── runtime.txt                   # Python version
├── render.yaml                   # Render config
├── .env                          # Environment variables
├── templates/
│   └── index.html                # Web interface
└── static/
    ├── css/
    │   └── style.css             # Stylesheet
    └── js/
        └── script.js             # Frontend logic
```

## Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Run the application
python app.py
```

## Usage

Open `http://localhost:5000` in your browser and fill in the student details:

| Field                | Range   |
|----------------------|---------|
| IQ Score             | 70-150  |
| SSC Marks            | 40-100  |
| FSC Marks            | 40-100  |
| CGPA                 | 0-4     |
| Communication Skills | 1-10    |

## Deployment on Render

1. Push to GitHub
2. Connect repository on [Render](https://render.com)
3. Render auto-detects `render.yaml` and deploys

## Tech Stack

- **Backend**: Flask, Python 3.11
- **ML**: scikit-learn, pandas, numpy, matplotlib, seaborn
- **Frontend**: HTML5, CSS3, Vanilla JS
- **Deployment**: Gunicorn, Render
