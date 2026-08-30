# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# ============================================================
# 2. LOAD DATA
# ============================================================

data = pd.read_csv("./data/india_housing_prices.csv")

df = pd.DataFrame(data)

# print("Original Shape:", df.shape)
# print(df.head())


# ============================================================
# 3. FUTURE PRICE CALCULATION
# ============================================================

growth_rate = 0.08
years = 5

df["Future_Price_5Y"] = (
    df["Price_in_Lakhs"] * (1 + growth_rate) ** years
)


# ============================================================
# 4. VALUE SCORE
# ============================================================

median_ppsf = df["Price_per_SqFt"].median()

df["Value_Score"] = (
    df["Price_per_SqFt"] <= median_ppsf
).astype(int)


# ============================================================
# 5. TRANSPORT SCORE
# ============================================================

transport_score = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}

df["Transport_Score"] = (
    df["Public_Transport_Accessibility"]
    .map(transport_score)
)


# ============================================================
# 6. SECURITY SCORE
# ============================================================

security_score = {
    "Yes": 1,
    "No": 0
}

df["Security_Score"] = (
    df["Security"].map(security_score)
)


# ============================================================
# 7. INFRASTRUCTURE SCORE
# ============================================================

df["Infrastructure_Score"] = (
    df["Nearby_Schools"]
    + df["Nearby_Hospitals"]
    + df["Transport_Score"]
    + df["Security_Score"]
)

median_infrastructure = df["Infrastructure_Score"].median()

df["Infrastructure_Good"] = (
    df["Infrastructure_Score"] >= median_infrastructure
).astype(int)


# ============================================================
# 8. AMENITIES COUNT
# ============================================================

df["Amenities_Count"] = (
    df["Amenities"]
    .fillna("")
    .apply(lambda x: len(x.split(",")))
)

median_amenities = df["Amenities_Count"].median()

df["Amenities_Good"] = (
    df["Amenities_Count"] >= median_amenities
).astype(int)


# ============================================================
# 9. FLOOR RATIO
# ============================================================

df["Floor_Ratio"] = (
    df["Floor_No"] / df["Total_Floors"]
)


# ============================================================
# 10. INVESTMENT SCORE
# ============================================================

# Use the three binary indicators.
# Each contributes either 0 or 1.

df["Investment_Score"] = (
    df["Value_Score"]
    + df["Infrastructure_Good"]
    + df["Amenities_Good"]
)

# ============================================================
# 11. GOOD INVESTMENT TARGET
# ============================================================

# Score >= 2 means Good Investment

df["Good_Investment"] = (
    df["Investment_Score"] >= 2
).astype(int)


# ============================================================
# 12. CLASSIFICATION
# ============================================================

target_classification = "Good_Investment"

Y_classification = df[target_classification]


# Remove target and columns that directly/indirectly
# created the target.

X_classification = df.drop(
    columns=[
        "ID",
        "Good_Investment",

        # These columns were used to create the target
        "Investment_Score",
        "Value_Score",
        "Infrastructure_Good",
        "Infrastructure_Score",
        "Amenities_Good",

        # Future price belongs to regression
        "Future_Price_5Y"
    ]
)

# ============================================================
# 13. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_classification,
    Y_classification,
    test_size=0.20,
    random_state=42,
    stratify=Y_classification
)

# ============================================================
# 14. NUMERICAL FEATURES
# ============================================================

numerical_features = [
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Year_Built",
    "Floor_No",
    "Total_Floors",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals",    
    "Amenities_Count",
    "Transport_Score",
    "Security_Score",
    "Floor_Ratio"
]


# ============================================================
# 15. CATEGORICAL FEATURES
# ============================================================

categorical_features = [
    "State",
    "City",
    "Locality",
    "Property_Type",
    "Furnished_Status",
    "Public_Transport_Accessibility",
    "Parking_Space",
    "Security",
    "Amenities",
    "Facing",
    "Owner_Type",
    "Availability_Status"
]


# ============================================================
# 16. COLUMN TRANSFORMER
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),

        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)

# ============================================================
# 17. LOGISTIC REGRESSION PIPELINE
# ============================================================

classification_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),

        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)

# ============================================================
# 18. TRAIN MODEL
# ============================================================

classification_pipeline.fit(
    X_train,
    y_train
)

# ============================================================
# 19. PREDICTION
# ============================================================

y_pred = classification_pipeline.predict(X_test)


# ============================================================
# 20. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

# ################################
# Regression #####################
# ################################
y = df["Good_Investment"]
X = df.drop(
    columns=[
        "Good_Investment",
        "Future_Price_5Y",
        "ID"
    ],
    errors="ignore"
)

# Numerical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# print(numerical_features)

# Categorical columns
categorical_features = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

# print(categorical_features)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)

def evaluate_classification_model(
    model_name,
    y_true,
    y_pred,
    y_prob
):
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    print(f"\n===== {model_name} =====")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))
    
    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc
    }

# ##############################
# Logistic Regression ##########
################################
logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)

logistic_model.fit(
    X_train,
    y_train
)

y_pred_lr = logistic_model.predict(X_test)

y_prob_lr = logistic_model.predict_proba(X_test)[:, 1]

# Logistic Regression
lr_result = evaluate_classification_model(
    "Logistic Regression",
    y_test,
    y_pred_lr,
    y_prob_lr
)

# ########################
# Decision Tree ##########
##########################

decision_tree_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            DecisionTreeClassifier(
                random_state=42,
                max_depth=10
            )
        )
    ]
)

decision_tree_model.fit(
    X_train,
    y_train
)

y_pred_dt = decision_tree_model.predict(X_test)
y_prob_dt = decision_tree_model.predict_proba(X_test)[:, 1]

# Descision Tree
dt_result = evaluate_classification_model(
    "Decision Tree",
    y_test,
    y_pred_dt,
    y_prob_dt
)

# #################################
# Random Forest ###################
# #################################
random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

random_forest_model.fit(
    X_train,
    y_train
)

y_pred_rf = random_forest_model.predict(X_test)
y_prob_rf = random_forest_model.predict_proba(X_test)[:, 1]

# Random Forest
rf_result = evaluate_classification_model(
    "Random Forest",
    y_test,
    y_pred_rf,
    y_prob_rf
)

# ##################################
# Gradient Boosting ################
# ##################################

gradient_boosting_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            GradientBoostingClassifier(
                random_state=42
            )
        )
    ]
)

gradient_boosting_model.fit(
    X_train,
    y_train
)

y_pred_gb = gradient_boosting_model.predict(X_test)
y_prob_gb = gradient_boosting_model.predict_proba(X_test)[:, 1]

# Gradient Boosting
gb_result = evaluate_classification_model(
    "Gradient Boosting",
    y_test,
    y_pred_gb,
    y_prob_gb
)

# ############################
# xgboost ####################
# ############################
xgb_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                eval_metric="logloss"
            )
        )
    ]
)

xgb_model.fit(
    X_train,
    y_train
)

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

# XG Boost
xgb_result = evaluate_classification_model(
    "XGBoost",
    y_test,
    y_pred_xgb,
    y_prob_xgb
)