# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    best_rf_model
)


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


# Check target distribution

# print("\nGood Investment Distribution:")
# print(df["Good_Investment"].value_counts())

# print("\nGood Investment Percentage:")
# print(
#     df["Good_Investment"]
#     .value_counts(normalize=True) * 100
# )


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


print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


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


print("\nModel training completed successfully!")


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

'''print("\nAccuracy:", accuracy)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)


print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred
    )
)'''

y_pred = best_rf_model.predict(X_test)

y_prob = (
    best_rf_model
    .predict_proba(X_test)[:, 1]
)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1       :", f1_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))