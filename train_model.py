"""
Student Performance Predictor - Model Training Pipeline
=======================================================
Complete ML pipeline: EDA, Cleaning, Feature Engineering, Training, Evaluation, Tuning.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "student_placement_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

FEATURE_NAMES = ["IQ", "SSC_Marks", "FSC_Marks", "CGPA", "Communication_Skills"]

# =============================================================================
# PHASE 1 - Exploratory Data Analysis
# =============================================================================

def perform_eda(df):
    print("=" * 70)
    print("PHASE 1: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    print(f"\nDataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\nColumn Names: {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nFirst 5 Rows:\n{df.head()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nDuplicate Rows: {df.duplicated().sum()}")
    print(f"\nSummary Statistics:\n{df.describe()}")
    print(f"\nTarget Distribution:\n{df['Placement'].value_counts()}")
    print(f"\nTarget Proportions:\n{df['Placement'].value_counts(normalize=True)}")

    corr = df[FEATURE_NAMES].corr()
    print(f"\nCorrelation Matrix:\n{corr}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold")
    for idx, col in enumerate(FEATURE_NAMES):
        ax = axes[idx // 3, idx % 3]
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(f"Distribution of {col}", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    axes[1, 2].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(REPORT_DIR, "feature_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("\n[SAVED] feature_distributions.png")

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    fig.suptitle("Box Plots", fontsize=16, fontweight="bold")
    for idx, col in enumerate(FEATURE_NAMES):
        sns.boxplot(y=df[col], ax=axes[idx], color="steelblue")
        axes[idx].set_title(col, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(REPORT_DIR, "box_plots.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] box_plots.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", square=True, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "correlation_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] correlation_matrix.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    df["Placement"].value_counts().plot(kind="bar", color=["steelblue", "coral"], edgecolor="white", ax=ax)
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Placement")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] class_distribution.png")

    pair_df = df[FEATURE_NAMES + ["Placement"]].copy()
    g = sns.pairplot(pair_df, hue="Placement", palette={"Placed": "steelblue", "Not Placed": "coral"},
                     diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20})
    g.fig.suptitle("Pair Plot of Features", y=1.02, fontsize=16, fontweight="bold")
    g.savefig(os.path.join(REPORT_DIR, "pair_plot.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] pair_plot.png")

    print("\nEDA Complete.")
    return df


# =============================================================================
# PHASE 2 - Data Cleaning
# =============================================================================

def clean_data(df):
    print("\n" + "=" * 70)
    print("PHASE 2: DATA CLEANING")
    print("=" * 70)

    print(f"Shape before cleaning: {df.shape}")

    missing = df.isnull().sum().sum()
    print(f"Missing values total: {missing}")
    if missing > 0:
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in ["float64", "int64"]:
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"  Filled '{col}' missing values with median: {median_val}")
                else:
                    mode_val = df[col].mode()[0]
                    df[col].fillna(mode_val, inplace=True)
                    print(f"  Filled '{col}' missing values with mode: {mode_val}")

    dup_count = df.duplicated().sum()
    print(f"Duplicate rows: {dup_count}")
    if dup_count > 0:
        df.drop_duplicates(inplace=True)
        print(f"  Removed {dup_count} duplicate rows")

    for col in FEATURE_NAMES:
        if col == "CGPA":
            invalid = ((df[col] < 0) | (df[col] > 4.0)).sum()
        elif col in ["SSC_Marks", "FSC_Marks"]:
            invalid = ((df[col] < 0) | (df[col] > 100)).sum()
        elif col == "IQ":
            invalid = ((df[col] < 50) | (df[col] > 200)).sum()
        elif col == "Communication_Skills":
            invalid = ((df[col] < 1) | (df[col] > 10)).sum()
        else:
            invalid = 0
        if invalid > 0:
            print(f"  Found {invalid} invalid values in '{col}'")

    for col in FEATURE_NAMES:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if outliers > 0:
            df[col] = df[col].clip(lower, upper)
            print(f"  Clipped {outliers} outliers in '{col}' to [{lower:.1f}, {upper:.1f}]")

    print(f"Shape after cleaning: {df.shape}")
    print("Data Cleaning Complete.")
    return df


# =============================================================================
# PHASE 3 - Feature Engineering
# =============================================================================

def engineer_features(df):
    print("\n" + "=" * 70)
    print("PHASE 3: FEATURE ENGINEERING")
    print("=" * 70)

    X = df[FEATURE_NAMES].copy()
    y = df["Placement"].copy()

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    print("\nLabel Mapping:")
    for idx, label in enumerate(le.classes_):
        print(f"  {label} = {idx}")

    print(f"\nX shape: {X.shape}")
    print(f"y shape: {y_encoded.shape}")
    print(f"Encoded y sample: {y_encoded[:10]}")

    return X, y_encoded, le


# =============================================================================
# PHASE 4 - Train/Test Split
# =============================================================================

def split_data(X, y):
    print("\n" + "=" * 70)
    print("PHASE 4: TRAIN/TEST SPLIT")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set:  {X_test.shape[0]} samples")
    print(f"Training class distribution: {np.bincount(y_train)}")
    print(f"Testing class distribution:  {np.bincount(y_test)}")

    return X_train, X_test, y_train, y_test


# =============================================================================
# PHASE 5 - Model Training & Evaluation
# =============================================================================

def train_and_evaluate(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 70)
    print("PHASE 5: MODEL TRAINING & EVALUATION")
    print("=" * 70)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, use_label_encoder=False,
            eval_metric="logloss", random_state=42
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}
    best_score = -1
    best_model_name = None
    best_model = None

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC AUC": roc,
            "Confusion Matrix": cm,
            "Model": model,
        }

        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  ROC AUC:   {roc:.4f}")
        print(f"  Confusion Matrix:\n{cm}")

        if acc > best_score:
            best_score = acc
            best_model_name = name
            best_model = model

    print("\n" + "-" * 70)
    print("MODEL COMPARISON TABLE")
    print("-" * 70)
    comparison_data = []
    for name, res in results.items():
        comparison_data.append({
            "Model": name,
            "Accuracy": f"{res['Accuracy']:.4f}",
            "Precision": f"{res['Precision']:.4f}",
            "Recall": f"{res['Recall']:.4f}",
            "F1 Score": f"{res['F1 Score']:.4f}",
            "ROC AUC": f"{res['ROC AUC']:.4f}",
        })
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))

    print(f"\nBest Model: {best_model_name} (Accuracy: {best_score:.4f})")

    fig, ax = plt.subplots(figsize=(12, 6))
    model_names = list(results.keys())
    accuracies = [results[m]["Accuracy"] for m in model_names]
    f1_scores = [results[m]["F1 Score"] for m in model_names]
    roc_scores = [results[m]["ROC AUC"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25
    bars1 = ax.bar(x - width, accuracies, width, label="Accuracy", color="steelblue")
    bars2 = ax.bar(x, f1_scores, width, label="F1 Score", color="coral")
    bars3 = ax.bar(x + width, roc_scores, width, label="ROC AUC", color="seagreen")

    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=30, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("\n[SAVED] model_comparison.png")

    best_cm = results[best_model_name]["Confusion Matrix"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Placed", "Placed"],
                yticklabels=["Not Placed", "Placed"], ax=ax)
    ax.set_title(f"Confusion Matrix - {best_model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[SAVED] confusion_matrix.png")

    print(f"\nClassification Report ({best_model_name}):")
    print(classification_report(y_test, best_model.predict(X_test_scaled),
                                target_names=["Not Placed", "Placed"]))

    return best_model, best_model_name, scaler, results


# =============================================================================
# PHASE 6 - Hyperparameter Tuning
# =============================================================================

def tune_model(best_model, best_model_name, X_train, X_test, y_train, y_test, scaler):
    print("\n" + "=" * 70)
    print("PHASE 6: HYPERPARAMETER TUNING")
    print("=" * 70)

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    param_grids = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10, 100],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
        },
        "Decision Tree": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        "Random Forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
        },
        "Gradient Boosting": {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "max_depth": [3, 5, 7],
        },
        "SVM": {
            "C": [0.1, 1, 10],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
    }

    if HAS_XGBOOST and best_model_name == "XGBoost":
        param_grids["XGBoost"] = {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 5, 7],
        }

    param_grid = param_grids.get(best_model_name, None)
    if param_grid is None:
        print(f"No param grid defined for {best_model_name}. Skipping tuning.")
        return best_model

    print(f"Tuning {best_model_name} with GridSearchCV...")
    print(f"Parameter grid: {param_grid}")

    grid_search = GridSearchCV(
        best_model, param_grid, cv=5, scoring="accuracy",
        n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train_scaled, y_train)

    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best CV Score:   {grid_search.best_score_:.4f}")

    tuned_model = grid_search.best_estimator_
    y_pred = tuned_model.predict(X_test_scaled)
    tuned_acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy (Tuned): {tuned_acc:.4f}")

    return tuned_model


# =============================================================================
# PHASE 7 - Feature Importance
# =============================================================================

def show_feature_importance(model, model_name):
    print("\n" + "=" * 70)
    print("PHASE 7: FEATURE IMPORTANCE")
    print("=" * 70)

    importance = None
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_[0])
    else:
        print(f"Model '{model_name}' does not support feature importance extraction.")
        return

    importance_normalized = importance / importance.sum() * 100
    sorted_idx = np.argsort(importance_normalized)[::-1]

    print(f"\nFeature Importance ({model_name}):")
    for idx in sorted_idx:
        print(f"  {FEATURE_NAMES[idx]:<25s} {importance_normalized[idx]:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 5))
    sorted_features = [FEATURE_NAMES[i] for i in sorted_idx]
    sorted_importance = importance_normalized[sorted_idx]
    colors = ["steelblue", "coral", "seagreen", "gold", "mediumpurple"]
    bars = ax.barh(sorted_features[::-1], sorted_importance[::-1], color=colors[:len(sorted_features)])
    ax.set_xlabel("Importance (%)", fontweight="bold")
    ax.set_title(f"Feature Importance ({model_name})", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, sorted_importance[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("\n[SAVED] feature_importance.png")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("STUDENT PERFORMANCE PREDICTOR - MODEL TRAINING PIPELINE")
    print("=" * 70)

    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        return

    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    df = perform_eda(df)
    df = clean_data(df)
    X, y, label_encoder = engineer_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    best_model, best_model_name, scaler, results = train_and_evaluate(X_train, X_test, y_train, y_test)

    tuned_model = tune_model(best_model, best_model_name, X_train, X_test, y_train, y_test, scaler)

    show_feature_importance(tuned_model, best_model_name)

    print("\n" + "=" * 70)
    print("PHASE 8: SAVING MODEL")
    print("=" * 70)

    artifact = {
        "model": tuned_model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_names": FEATURE_NAMES,
        "model_name": best_model_name,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    print("\n" + "=" * 70)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 70)

    print("\nTest Cases:")
    test_cases = [
        ("Weak Student", [75, 48, 52, 1.8, 2]),
        ("Average Student", [105, 70, 72, 2.8, 6]),
        ("Excellent Student", [135, 92, 95, 3.9, 9]),
    ]
    for name, values in test_cases:
        input_df = pd.DataFrame([values], columns=FEATURE_NAMES)
        input_scaled = scaler.transform(input_df)
        pred = tuned_model.predict(input_scaled)[0]
        proba = tuned_model.predict_proba(input_scaled)[0]
        label = label_encoder.inverse_transform([pred])[0]
        confidence = max(proba) * 100
        print(f"\n  {name}:")
        print(f"    Input: IQ={values[0]}, SSC={values[1]}, FSC={values[2]}, CGPA={values[3]}, Comm={values[4]}")
        print(f"    Prediction: {label} (Confidence: {confidence:.1f}%)")


if __name__ == "__main__":
    main()
