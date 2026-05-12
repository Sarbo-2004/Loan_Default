 
import pandas as pd
import numpy as np

 
df = pd.read_csv(r"D:\OneDrive - Coforge Limited\Desktop\capstone1\data\Loan_Default.csv")
 
df = df.dropna(subset=["approv_in_adv", "loan_purpose","term","Neg_ammortization"])

 
df["rate_of_interest"].replace(0, np.nan, inplace=True)


 
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df.select_dtypes(include=["object"]).columns



 
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

 
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

 
def cap_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[column] = df[column].clip(lower, upper)
    return df

 
outlier_cols = ["ApplicantIncome", "LoanAmount", "Credit_History"]

for col in outlier_cols:
    if col in df.columns:
        df = cap_outliers_iqr(df, col)

important_features = [
    "loan_amount",
    "rate_of_interest",
    "Interest_rate_spread",
    "Upfront_charges",
    "property_value",
    "income",
    "Credit_Score",
    "LTV",
    "dtir1"
]

 
def cap_outliers_iqr(df, col, factor=1.5):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - factor * IQR
    upper_bound = Q3 + factor * IQR

    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    return df


 
outlier_cols = [
    "loan_amount",
    "rate_of_interest",
    "Interest_rate_spread",
    "Upfront_charges",
    "property_value",
    "income",
    "LTV",
    "dtir1"
]

 
for col in outlier_cols:
    df = cap_outliers_iqr(df, col)


leakage_cols = [
    "dtir1",
    "Interest_rate_spread",
    "rate_of_interest"
]

df_clean = df.drop(columns=leakage_cols)

 
# Target
y = df_clean["Status"]

# Features (drop target and ID-like columns)
X = df_clean.drop(columns=["Status", "ID","year"])


 
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

 
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = X.select_dtypes(include=["object"]).columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))
    ]), categorical_cols)
])


 
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


 
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {
            "model__C": [0.01, 0.1, 1, 10]
        }
    ),

    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {
            "model__max_depth": [5, 10, 20],
            "model__min_samples_split": [5, 10]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [10, 20],
            "model__min_samples_split": [5, 10]
        }
    ),

    "Naive Bayes": (
        GaussianNB(),
        {}   # no hyperparameters
    ),

    "KNN": (
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [5, 7, 9]
        }
    )
}


 
from sklearn.model_selection import GridSearchCV
import pandas as pd

results = []

for name, (model, param_grid) in models.items():

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("model", model)
    ])

    gs = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=5,
        n_jobs=-1
    )

    gs.fit(X_train, y_train)

    results.append({
        "Model": name,
        "Best CV F1": gs.best_score_
    })

results_df = pd.DataFrame(results).sort_values("Best CV F1", ascending=False)

final_model = gs.best_estimator_

 
import joblib
import os

# Create models directory if not exists
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(final_model, "models/loan_default_model.pkl")

 
from sklearn.metrics import classification_report
import joblib

# Load final saved model
final_model = joblib.load("D:\OneDrive - Coforge Limited\Desktop\capstone1\models\loan_default_model.pkl")

# Predict on test set
y_pred = final_model.predict(X_test)

# Classification report
print(classification_report(y_test, y_pred))

 
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

# Load final saved model
final_model = joblib.load("models/loan_default_model.pkl")