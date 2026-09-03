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
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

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
    
    # print(f"\n===== {model_name} =====")
    # print("Accuracy :", round(accuracy, 4))
    # print("Precision:", round(precision, 4))
    # print("Recall   :", round(recall, 4))
    # print("F1 Score :", round(f1, 4))
    # print("ROC AUC  :", round(roc_auc, 4))
    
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
'''lr_result = evaluate_classification_model(
    "Logistic Regression",
    y_test,
    y_pred_lr,
    y_prob_lr
)'''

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
'''dt_result = evaluate_classification_model(
    "Decision Tree",
    y_test,
    y_pred_dt,
    y_prob_dt
)'''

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
'''rf_result = evaluate_classification_model(
    "Random Forest",
    y_test,
    y_pred_rf,
    y_prob_rf
)'''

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
'''gb_result = evaluate_classification_model(
    "Gradient Boosting",
    y_test,
    y_pred_gb,
    y_prob_gb
)'''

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
'''xgb_result = evaluate_classification_model(
    "XGBoost",
    y_test,
    y_pred_xgb,
    y_prob_xgb
)'''

results = pd.DataFrame([
    lr_result,
    dt_result,
    rf_result,
    gb_result,
    xgb_result
])

results = results.sort_values(
    "F1",
    ascending=False
)

# print(results)

# ###############################
# Regression ####################
# ###############################
def evaluate_regression_model(
    model_name,
    y_true,
    y_pred,
    num_features
):
    
    mae = mean_absolute_error(
        y_true,
        y_pred
    )
    
    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )
    
    r2 = r2_score(
        y_true,
        y_pred
    )
    
    n = len(y_true)
    p = num_features
    
    adjusted_r2 = (
        1 -
        ((1 - r2) * (n - 1))
        / (n - p - 1)
    )
    
    # print(f"\n===== {model_name} =====")
    # print("MAE        :", round(mae, 4))
    # print("RMSE       :", round(rmse, 4))
    # print("R²         :", round(r2, 4))
    # print("Adjusted R²:", round(adjusted_r2, 4))
    
    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Adjusted_R2": adjusted_r2
    }

X_reg = df.drop(
    columns=[
        "Future_Price_5Y",
        "Good_Investment",
        "ID"
    ],
    errors="ignore"
)

y_reg = df["Future_Price_5Y"]

numerical_features_reg = X_reg.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features_reg = X_reg.select_dtypes(
    include=["object"]
).columns.tolist()

# print("Numerical:")
# print(numerical_features_reg)

# print("\nCategorical:")
# print(categorical_features_reg)

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

# print(X_train_reg.shape)
# print(X_test_reg.shape)

reg_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features_reg
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features_reg
        )
    ]
)

linear_model = Pipeline(
    steps=[
        ("preprocessor", reg_preprocessor),
        ("model", LinearRegression())
    ]
)

linear_model.fit(
    X_train_reg,
    y_train_reg
)

y_pred_linear = linear_model.predict(
    X_test_reg
)

# Ridge
ridge_model = Pipeline(
    steps=[
        ("preprocessor", reg_preprocessor),
        (
            "model",
            Ridge(alpha=1.0)
        )
    ]
)

ridge_model.fit(
    X_train_reg,
    y_train_reg
)

y_pred_ridge = ridge_model.predict(
    X_test_reg
)

# Decision Tree Regressor
dt_reg_model = Pipeline(
    steps=[
        ("preprocessor", reg_preprocessor),
        (
            "model",
            DecisionTreeRegressor(
                max_depth=10,
                random_state=42
            )
        )
    ]
)

dt_reg_model.fit(
    X_train_reg,
    y_train_reg
)

y_pred_dt_reg = dt_reg_model.predict(
    X_test_reg
)

# Random Forest Regressor
rf_reg_model = Pipeline(
    steps=[
        ("preprocessor", reg_preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

rf_reg_model.fit(
    X_train_reg,
    y_train_reg
)

y_pred_rf_reg = rf_reg_model.predict(
    X_test_reg
)

# Gradient Boosting Regres
gb_reg_model = Pipeline(
    steps=[
        ("preprocessor", reg_preprocessor),
        (
            "model",
            GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42
            )
        )
    ]
)

gb_reg_model.fit(
    X_train_reg,
    y_train_reg
)

y_pred_gb_reg = gb_reg_model.predict(
    X_test_reg
)

# XGBoost Regressor
xgb_reg_model = Pipeline(
    steps=[
        ("preprocessor", reg_preprocessor),
        (
            "model",
            XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                objective="reg:squarederror"
            )
        )
    ]
)

xgb_reg_model.fit(
    X_train_reg,
    y_train_reg
)

y_pred_xgb_reg = xgb_reg_model.predict(
    X_test_reg
)

# RMSE Error
rmse = np.sqrt(
    mean_squared_error(
        y_test_reg,
        y_pred
    )
)

# Linear Regression
'''linear_result = evaluate_regression_model(
    "Linear Regression",
    y_test_reg,
    y_pred_linear,
    len(numerical_features_reg)
)'''

# Ridge Regression
'''ridge_result = evaluate_regression_model(
    "Ridge Regression",
    y_test_reg,
    y_pred_ridge,
    len(numerical_features_reg)
)'''

# Decision Tree
'''ridge_result = evaluate_regression_model(
    "Ridge Regression",
    y_test_reg,
    y_pred_ridge,
    len(numerical_features_reg)
)'''

# Gradient Boosting
'''gb_result = evaluate_regression_model(
    "Gradient Boosting",
    y_test_reg,
    y_pred_gb_reg,
    len(numerical_features_reg)
)'''

# XGBoost 
'''xgb_result = evaluate_regression_model(
    "XGBoost",
    y_test_reg,
    y_pred_xgb_reg,
    len(numerical_features_reg)
)'''

########################################
# Classification Cross Validation ######
########################################

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    random_forest_model,
    X_train,
    y_train,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

# print("CV Scores:", cv_scores)
# print("Mean F1:", cv_scores.mean())

# Hyperparameter Tuning
from sklearn.model_selection import GridSearchCV

param_grid_rf = {
    "model__n_estimators": [100, 150],
    "model__max_depth": [10, 15, 20],
    "model__min_samples_split": [2, 5]
}

grid_search_rf = GridSearchCV(
    estimator=random_forest_model,
    param_grid=param_grid_rf,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

grid_search_rf.fit(
    X_train,
    y_train
)

# print(
#     grid_search_rf.best_params_
# )

# print(
#     grid_search_rf.best_score_
# )

from sklearn.model_selection import RandomizedSearchCV

random_search_rf = RandomizedSearchCV(
    estimator=random_forest_model,
    param_distributions=param_grid_rf,
    n_iter=5,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1
)

random_search_rf.fit(
    X_train,
    y_train
)

print(
    random_search_rf.best_params_
)