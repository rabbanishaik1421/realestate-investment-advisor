# ============================================================
# REAL ESTATE INVESTMENT ADVISOR
# GUVI PROJECT - NO PKL VERSION
# ============================================================

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

# MLflow
import mlflow

# Scikit-learn
from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

# Classification models
from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier,
    RidgeClassifier,
    PassiveAggressiveClassifier
)

from sklearn.tree import DecisionTreeClassifier

# Regression models
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.ensemble import (
    RandomForestRegressor
)

# Metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("🏠 Real Estate Investment Advisor")

st.write(
    """
    **Predicting Property Investment Potential & Future Value**

    This application uses Machine Learning classification and
    regression techniques to analyze residential properties.
    """
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/india_housing_prices.csv"

RANDOM_STATE = 42

TEST_SIZE = 0.20

GROWTH_RATE = 0.08

CURRENT_YEAR = 2026


# ============================================================
# REQUIRED DATASET COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "ID",
    "State",
    "City",
    "Locality",
    "Property_Type",
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Year_Built",
    "Furnished_Status",
    "Floor_No",
    "Total_Floors",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals",
    "Public_Transport_Accessibility",
    "Parking_Space",
    "Security",
    "Amenities",
    "Facing",
    "Owner_Type",
    "Availability_Status"
]


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    # Remove completely empty columns
    df = df.dropna(
        axis=1,
        how="all"
    )

    # Remove duplicate records
    df = df.drop_duplicates()

    return df


# ============================================================
# LOAD DATA SAFELY
# ============================================================

try:

    df = load_data()

except Exception as e:

    st.error(
        f"Unable to load dataset: {e}"
    )

    st.stop()


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]


if missing_columns:

    st.error(
        "The following required columns are missing:"
    )

    st.write(
        missing_columns
    )

    st.stop()


# ============================================================
# CONVERT NUMERIC COLUMNS
# ============================================================

NUMERIC_COLUMNS = [
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Year_Built",
    "Floor_No",
    "Total_Floors",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals"
]


for column in NUMERIC_COLUMNS:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

@st.cache_data
def create_features(data):

    data = data.copy()

    # ========================================================
    # AGE OF PROPERTY
    # ========================================================

    data["Age_of_Property"] = (
        CURRENT_YEAR
        -
        data["Year_Built"]
    )

    data["Age_of_Property"] = (
        data["Age_of_Property"]
        .clip(lower=0)
    )


    # ========================================================
    # PRICE PER SQFT
    # ========================================================

    calculated_price_sqft = np.where(

        data["Size_in_SqFt"] > 0,

        (
            data["Price_in_Lakhs"]
            * 100000
            /
            data["Size_in_SqFt"]
        ),

        np.nan
    )


    # If existing Price_per_SqFt is invalid,
    # use calculated value.

    existing_price_sqft = pd.to_numeric(
        data["Price_per_SqFt"],
        errors="coerce"
    )


    data["Price_per_SqFt"] = (
        existing_price_sqft
        .fillna(
            pd.Series(
                calculated_price_sqft,
                index=data.index
            )
        )
    )


    # ========================================================
    # PRICE PER SQFT DIFFERENCE
    # ========================================================

    data["Price_per_SqFt_Calculated"] = (
        calculated_price_sqft
    )


    data["Price_per_SqFt_Difference"] = (
        data["Price_per_SqFt"]
        -
        data["Price_per_SqFt_Calculated"]
    )


    # ========================================================
    # FLOOR RATIO
    # ========================================================

    data["Floor_Ratio"] = np.where(

        data["Total_Floors"] > 0,

        data["Floor_No"]
        /
        data["Total_Floors"],

        0
    )


    # ========================================================
    # TRANSPORT SCORE
    # ========================================================

    transport_text = (
        data["Public_Transport_Accessibility"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.lower()
    )


    transport_mapping = {

        "excellent": 5,
        "very good": 5,

        "good": 4,

        "average": 3,
        "moderate": 3,
        "medium": 3,

        "poor": 2,

        "very poor": 1,

        "low": 1,

        "high": 5
    }


    data["Transport_Score"] = (
        transport_text
        .map(transport_mapping)
    )


    # If mapping does not match dataset values,
    # assign median.

    transport_median = (
        data["Transport_Score"]
        .median()
    )


    if pd.isna(transport_median):

        transport_median = 3


    data["Transport_Score"] = (
        data["Transport_Score"]
        .fillna(transport_median)
    )


    # ========================================================
    # SECURITY SCORE
    # ========================================================

    security_text = (
        data["Security"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.lower()
    )


    security_mapping = {

        "high": 3,
        "excellent": 3,
        "good": 3,

        "medium": 2,
        "moderate": 2,
        "average": 2,

        "low": 1,
        "poor": 1
    }


    data["Security_Score"] = (
        security_text
        .map(security_mapping)
    )


    security_median = (
        data["Security_Score"]
        .median()
    )


    if pd.isna(security_median):

        security_median = 2


    data["Security_Score"] = (
        data["Security_Score"]
        .fillna(security_median)
    )


    # ========================================================
    # INFRASTRUCTURE SCORE
    # ========================================================

    data["Infrastructure_Score"] = (

        data["Nearby_Schools"].fillna(0)

        +

        data["Nearby_Hospitals"].fillna(0)
    )


    # ========================================================
    # AMENITIES COUNT
    # ========================================================

    def count_amenities(value):

        if pd.isna(value):

            return 0

        value = str(value).strip()

        if value == "":

            return 0

        # Handle comma-separated amenities
        if "," in value:

            return len([
                item
                for item in value.split(",")
                if item.strip()
            ])

        # Handle semicolon-separated amenities
        if ";" in value:

            return len([
                item
                for item in value.split(";")
                if item.strip()
            ])

        return 1


    data["Amenities_Count"] = (
        data["Amenities"]
        .apply(count_amenities)
    )


    # ========================================================
    # VALUE SCORE
    # ========================================================

    median_price_sqft = (
        data["Price_per_SqFt"]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .median()
    )


    if (
        pd.isna(median_price_sqft)
        or
        median_price_sqft == 0
    ):

        median_price_sqft = 1


    data["Value_Score"] = (

        data["Price_per_SqFt"]
        /
        median_price_sqft
    )


    # ========================================================
    # AMENITIES GOOD
    # ========================================================

    amenities_median = (
        data["Amenities_Count"]
        .median()
    )


    data["Amenities_Good"] = (
        data["Amenities_Count"]
        >=
        amenities_median
    ).astype(int)


    # ========================================================
    # INFRASTRUCTURE GOOD
    # ========================================================

    infrastructure_median = (
        data["Infrastructure_Score"]
        .median()
    )


    data["Infrastructure_Good"] = (
        data["Infrastructure_Score"]
        >=
        infrastructure_median
    ).astype(int)


    # ========================================================
    # VALUE PERCENTILE
    # ========================================================

    # Lower price per sqft is better.
    # Therefore we reverse the percentile.

    price_percentile = (
        data["Price_per_SqFt"]
        .rank(
            pct=True,
            ascending=True
        )
    )


    value_investment_component = (
        1
        -
        price_percentile
        +
        (1 / len(data))
    )


    # ========================================================
    # TRANSPORT COMPONENT
    # ========================================================

    transport_component = (
        data["Transport_Score"]
        .rank(pct=True)
    )


    # ========================================================
    # SECURITY COMPONENT
    # ========================================================

    security_component = (
        data["Security_Score"]
        .rank(pct=True)
    )


    # ========================================================
    # INFRASTRUCTURE COMPONENT
    # ========================================================

    infrastructure_component = (
        data["Infrastructure_Score"]
        .rank(pct=True)
    )


    # ========================================================
    # AMENITIES COMPONENT
    # ========================================================

    amenities_component = (
        data["Amenities_Count"]
        .rank(pct=True)
    )


    # ========================================================
    # INVESTMENT SCORE
    # ========================================================

    data["Investment_Score"] = (

        value_investment_component
        * 0.30

        +

        transport_component
        * 0.15

        +

        security_component
        * 0.15

        +

        infrastructure_component
        * 0.20

        +

        amenities_component
        * 0.20
    )


    # ========================================================
    # GOOD INVESTMENT TARGET
    # ========================================================

    # IMPORTANT:
    #
    # We do NOT use Investment_Score directly as the target.
    #
    # We use several domain rules.
    #
    # This prevents the previous one-class problem and
    # avoids direct target leakage.


    median_property_price = (
        data["Price_in_Lakhs"]
        .median()
    )


    median_price_per_sqft = (
        data["Price_per_SqFt"]
        .median()
    )


    # Rule 1:
    # Property price <= median price

    rule_price = (
        data["Price_in_Lakhs"]
        <=
        median_property_price
    )


    # Rule 2:
    # Price per sqft <= median price per sqft

    rule_price_sqft = (
        data["Price_per_SqFt"]
        <=
        median_price_per_sqft
    )


    # Rule 3:
    # Good infrastructure

    rule_infrastructure = (
        data["Infrastructure_Good"] == 1
    )


    # Rule 4:
    # Good amenities

    rule_amenities = (
        data["Amenities_Good"] == 1
    )


    # Rule 5:
    # Good transport

    transport_rule_threshold = (
        data["Transport_Score"]
        >=
        data["Transport_Score"].median()
    )


    # Count positive rules

    investment_rule_count = (

        rule_price.astype(int)

        +

        rule_price_sqft.astype(int)

        +

        rule_infrastructure.astype(int)

        +

        rule_amenities.astype(int)

        +

        transport_rule_threshold.astype(int)
    )


    # At least 3 out of 5 rules = Good Investment

    data["Good_Investment"] = (
        investment_rule_count >= 3
    ).astype(int)


    # ========================================================
    # SAFETY CHECK
    # ========================================================

    class_count = (
        data["Good_Investment"]
        .nunique()
    )


    # In the unlikely event that the rules produce
    # one class, use Investment_Score percentile.

    if class_count < 2:

        score_threshold = (
            data["Investment_Score"]
            .median()
        )


        data["Good_Investment"] = (
            data["Investment_Score"]
            >=
            score_threshold
        ).astype(int)


    # ========================================================
    # FUTURE PRICE - 5 YEARS
    # ========================================================

    data["Future_Price_5Y"] = (

        data["Price_in_Lakhs"]

        *

        (
            1
            +
            GROWTH_RATE
        )
        ** 5
    )


    # ========================================================
    # FINAL NUMERIC CLEANUP
    # ========================================================

    for column in data.columns:

        if pd.api.types.is_numeric_dtype(
            data[column]
        ):

            data[column] = (
                data[column]
                .replace(
                    [np.inf, -np.inf],
                    np.nan
                )
            )


    return data


# ============================================================
# CREATE FEATURES
# ============================================================

df = create_features(df)


# ============================================================
# VERIFY TARGET
# ============================================================

if df["Good_Investment"].nunique() < 2:

    st.error(
        "Classification target contains only one class. "
        "Please check the dataset."
    )

    st.stop()


# ============================================================
# SIDEBAR DATASET INFO
# ============================================================

with st.sidebar:

    st.header("📊 Dataset Information")

    st.metric(
        "Records",
        f"{len(df):,}"
    )

    st.metric(
        "Columns",
        len(df.columns)
    )

    st.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

    st.metric(
        "Duplicates",
        f"{df.duplicated().sum():,}"
    )

    st.divider()

    st.subheader(
        "Classification Target"
    )

    class_counts = (
        df["Good_Investment"]
        .value_counts()
        .sort_index()
    )

    st.write(
        f"Not Good: "
        f"{class_counts.get(0, 0):,}"
    )

    st.write(
        f"Good: "
        f"{class_counts.get(1, 0):,}"
    )


# ============================================================
# CREATE FEATURES FOR MODELING
# ============================================================

FEATURE_COLUMNS = [

    "State",
    "City",
    "Locality",
    "Property_Type",

    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",

    "Year_Built",
    "Age_of_Property",

    "Furnished_Status",

    "Floor_No",
    "Total_Floors",
    "Floor_Ratio",

    "Nearby_Schools",
    "Nearby_Hospitals",

    "Public_Transport_Accessibility",
    "Transport_Score",

    "Parking_Space",

    "Security",
    "Security_Score",

    "Amenities",
    "Amenities_Count",

    "Facing",

    "Owner_Type",

    "Availability_Status",

    "Infrastructure_Score",
    "Infrastructure_Good",

    "Amenities_Good",

    "Value_Score"
]


# Keep only columns that actually exist

FEATURE_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column in df.columns
]


X = df[FEATURE_COLUMNS].copy()

y_classification = (
    df["Good_Investment"]
    .copy()
)

y_regression = (
    df["Future_Price_5Y"]
    .copy()
)


# ============================================================
# FEATURE TYPES
# ============================================================

numerical_features = (
    X
    .select_dtypes(
        include=[
            "int64",
            "int32",
            "int16",
            "float64",
            "float32"
        ]
    )
    .columns
    .tolist()
)


categorical_features = (
    X
    .select_dtypes(
        include=[
            "object",
            "string",
            "category"
        ]
    )
    .columns
    .tolist()
)


# ============================================================
# PREPROCESSOR
# ============================================================

numeric_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[

        (
            "numeric",
            numeric_transformer,
            numerical_features
        ),

        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ============================================================
# CLASSIFICATION TRAINING
# ============================================================

@st.cache_resource
def train_classification_models(
    X,
    y
):

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y
    )


    # ========================================================
    # 5 CLASSIFICATION MODELS
    # ========================================================

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),

        "SGD Classifier":
            SGDClassifier(
                loss="log_loss",
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),

        "Ridge Classifier":
            RidgeClassifier(
                class_weight="balanced"
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_split=20,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),

        "Passive Aggressive":
            PassiveAggressiveClassifier(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
    }


    results = []

    trained_models = {}


    # ========================================================
    # MLFLOW EXPERIMENT
    # ========================================================

    try:

        mlflow.set_experiment(
            "Real_Estate_Classification"
        )

    except Exception:

        pass


    # ========================================================
    # TRAIN MODELS
    # ========================================================

    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[

                (
                    "preprocessor",
                    preprocessor
                ),

                (
                    "model",
                    model
                )
            ]
        )


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        pipeline.fit(
            X_train,
            y_train
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        predictions = (
            pipeline.predict(
                X_test
            )
        )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )


        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )


        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )


        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )


        # ----------------------------------------------------
        # ROC-AUC
        # ----------------------------------------------------

        try:

            if hasattr(
                pipeline,
                "predict_proba"
            ):

                probabilities = (
                    pipeline
                    .predict_proba(
                        X_test
                    )[:, 1]
                )

                roc_auc = roc_auc_score(
                    y_test,
                    probabilities
                )

            elif hasattr(
                pipeline,
                "decision_function"
            ):

                decision_scores = (
                    pipeline
                    .decision_function(
                        X_test
                    )
                )

                roc_auc = roc_auc_score(
                    y_test,
                    decision_scores
                )

            else:

                roc_auc = np.nan

        except Exception:

            roc_auc = np.nan


        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        cm = confusion_matrix(
            y_test,
            predictions
        )


        # ----------------------------------------------------
        # SAVE RESULTS
        # ----------------------------------------------------

        results.append({

            "Model": model_name,

            "Accuracy": accuracy,

            "Precision": precision,

            "Recall": recall,

            "F1": f1,

            "ROC_AUC": roc_auc
        })


        trained_models[
            model_name
        ] = pipeline


        # ----------------------------------------------------
        # MLFLOW
        # ----------------------------------------------------

        try:

            with mlflow.start_run(
                run_name=model_name
            ):

                mlflow.log_param(
                    "model",
                    model_name
                )

                mlflow.log_param(
                    "test_size",
                    TEST_SIZE
                )

                mlflow.log_metric(
                    "accuracy",
                    accuracy
                )

                mlflow.log_metric(
                    "precision",
                    precision
                )

                mlflow.log_metric(
                    "recall",
                    recall
                )

                mlflow.log_metric(
                    "f1",
                    f1
                )

                if not np.isnan(roc_auc):

                    mlflow.log_metric(
                        "roc_auc",
                        roc_auc
                    )

        except Exception:

            pass


    # ========================================================
    # RESULTS DATAFRAME
    # ========================================================

    results_df = pd.DataFrame(
        results
    )


    # Sort by F1 score

    results_df = (
        results_df
        .sort_values(
            "F1",
            ascending=False
        )
        .reset_index(drop=True)
    )


    best_model_name = (
        results_df
        .iloc[0]["Model"]
    )


    best_model = (
        trained_models[
            best_model_name
        ]
    )


    return (
        results_df,
        trained_models,
        best_model_name,
        best_model,
        X_test,
        y_test
    )


# ============================================================
# REGRESSION TRAINING
# ============================================================

@st.cache_resource
def train_regression_models(
    X,
    y
):

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE
    )


    # ========================================================
    # 5 REGRESSION MODELS
    # ========================================================

    models = {

        "Linear Regression":
            LinearRegression(),

        "Ridge Regression":
            Ridge(
                alpha=1.0
            ),

        "Lasso Regression":
            Lasso(
                alpha=0.01,
                max_iter=5000
            ),

        "ElasticNet":
            ElasticNet(
                alpha=0.01,
                l1_ratio=0.5,
                max_iter=5000
            ),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=50,
                max_depth=15,
                min_samples_split=10,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
    }


    results = []

    trained_models = {}


    # ========================================================
    # MLFLOW
    # ========================================================

    try:

        mlflow.set_experiment(
            "Real_Estate_Regression"
        )

    except Exception:

        pass


    # ========================================================
    # TRAIN
    # ========================================================

    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[

                (
                    "preprocessor",
                    preprocessor
                ),

                (
                    "model",
                    model
                )
            ]
        )


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        pipeline.fit(
            X_train,
            y_train
        )


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        predictions = (
            pipeline.predict(
                X_test
            )
        )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        mae = mean_absolute_error(
            y_test,
            predictions
        )


        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )


        r2 = r2_score(
            y_test,
            predictions
        )


        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        results.append({

            "Model": model_name,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2
        })


        trained_models[
            model_name
        ] = pipeline


        # ----------------------------------------------------
        # MLFLOW
        # ----------------------------------------------------

        try:

            with mlflow.start_run(
                run_name=model_name
            ):

                mlflow.log_param(
                    "model",
                    model_name
                )

                mlflow.log_param(
                    "test_size",
                    TEST_SIZE
                )

                mlflow.log_metric(
                    "MAE",
                    mae
                )

                mlflow.log_metric(
                    "RMSE",
                    rmse
                )

                mlflow.log_metric(
                    "R2",
                    r2
                )

        except Exception:

            pass


    # ========================================================
    # RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        results
    )


    # Highest R2 = best model

    results_df = (
        results_df
        .sort_values(
            "R2",
            ascending=False
        )
        .reset_index(drop=True)
    )


    best_model_name = (
        results_df
        .iloc[0]["Model"]
    )


    best_model = (
        trained_models[
            best_model_name
        ]
    )


    return (
        results_df,
        trained_models,
        best_model_name,
        best_model,
        X_test,
        y_test
    )




# ============================================================
# TRAIN MODELS
# ============================================================

with st.spinner(
    "Training classification models..."
):

    (
        classification_results,
        classification_models,
        best_classification_name,
        classification_model,
        classification_X_test,
        classification_y_test
    ) = train_classification_models(
        X,
        y_classification
    )


with st.spinner(
    "Training regression models..."
):

    (
        regression_results,
        regression_models,
        best_regression_name,
        regression_model,
        regression_X_test,
        regression_y_test
    ) = train_regression_models(
        X,
        y_regression
    )


# ============================================================
# SIDEBAR MODEL STATUS
# ============================================================

with st.sidebar:

    st.divider()

    st.header("🤖 Models")

    st.write(
        "Best Classification:"
    )

    st.success(
        best_classification_name
    )


    st.write(
        "Best Regression:"
    )

    st.success(
        best_regression_name
    )


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🏠 Property Advisor",
        "📊 Model Performance",
        "🔍 Dataset & EDA",
        "ℹ️ Project"
    ]
)


# ============================================================
# TAB 1
# PROPERTY ADVISOR
# ============================================================

with tab1:

    st.header(
        "🏠 Property Investment Advisor"
    )

    st.write(
        "Enter property details to estimate investment "
        "potential and 5-year future value."
    )


    # ========================================================
    # LOCATION
    # ========================================================

    st.subheader(
        "📍 Location"
    )


    col1, col2, col3 = st.columns(3)


    # --------------------------------------------------------
    # STATE
    # --------------------------------------------------------

    with col1:

        states = sorted(
            df["State"]
            .dropna()
            .astype(str)
            .unique()
        )


        state = st.selectbox(
            "State",
            states
        )


    # --------------------------------------------------------
    # CITY
    # --------------------------------------------------------

    with col2:

        city_data = df[
            df["State"].astype(str)
            == str(state)
        ]


        cities = sorted(
            city_data["City"]
            .dropna()
            .astype(str)
            .unique()
        )


        if len(cities) == 0:

            cities = ["Unknown"]


        city = st.selectbox(
            "City",
            cities
        )


    # --------------------------------------------------------
    # LOCALITY
    # --------------------------------------------------------

    with col3:

        locality_data = city_data[
            city_data["City"].astype(str)
            == str(city)
        ]


        localities = sorted(
            locality_data["Locality"]
            .dropna()
            .astype(str)
            .unique()
        )


        if len(localities) == 0:

            localities = ["Unknown"]


        locality = st.selectbox(
            "Locality",
            localities
        )


    # ========================================================
    # PROPERTY INFORMATION
    # ========================================================

    st.subheader(
        "🏠 Property Information"
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        property_types = sorted(
            df["Property_Type"]
            .dropna()
            .astype(str)
            .unique()
        )


        property_type = st.selectbox(
            "Property Type",
            property_types
        )


    with col2:

        bhk = st.number_input(
            "BHK",
            min_value=1,
            max_value=20,
            value=2,
            step=1
        )


    with col3:

        size = st.number_input(
            "Size (SqFt)",
            min_value=100.0,
            max_value=50000.0,
            value=1200.0,
            step=50.0
        )


    with col4:

        price = st.number_input(
            "Price (Lakhs)",
            min_value=1.0,
            max_value=100000.0,
            value=50.0,
            step=1.0
        )


    # ========================================================
    # CONSTRUCTION
    # ========================================================

    st.subheader(
        "🏢 Construction Details"
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        year_built = st.number_input(
            "Year Built",
            min_value=1900,
            max_value=CURRENT_YEAR,
            value=2020,
            step=1
        )


    with col2:

        total_floors = st.number_input(
            "Total Floors",
            min_value=1,
            max_value=200,
            value=10,
            step=1
        )


    with col3:

        floor_no = st.number_input(
            "Floor Number",
            min_value=0,
            max_value=200,
            value=5,
            step=1
        )


    with col4:

        age = max(
            0,
            CURRENT_YEAR
            -
            year_built
        )


        st.metric(
            "Property Age",
            f"{age} years"
        )


    # ========================================================
    # PROPERTY STATUS
    # ========================================================

    st.subheader(
        "🛋️ Property Status"
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        furnished_options = sorted(
            df["Furnished_Status"]
            .dropna()
            .astype(str)
            .unique()
        )


        furnished_status = st.selectbox(
            "Furnished Status",
            furnished_options
        )


    with col2:

        facing_options = sorted(
            df["Facing"]
            .dropna()
            .astype(str)
            .unique()
        )


        facing = st.selectbox(
            "Facing",
            facing_options
        )


    with col3:

        owner_options = sorted(
            df["Owner_Type"]
            .dropna()
            .astype(str)
            .unique()
        )


        owner_type = st.selectbox(
            "Owner Type",
            owner_options
        )


    with col4:

        availability_options = sorted(
            df["Availability_Status"]
            .dropna()
            .astype(str)
            .unique()
        )


        availability_status = st.selectbox(
            "Availability Status",
            availability_options
        )


    # ========================================================
    # FACILITIES
    # ========================================================

    st.subheader(
        "🏢 Facilities & Accessibility"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        nearby_schools = st.number_input(
            "Nearby Schools",
            min_value=0,
            max_value=500,
            value=5,
            step=1
        )


    with col2:

        nearby_hospitals = st.number_input(
            "Nearby Hospitals",
            min_value=0,
            max_value=500,
            value=3,
            step=1
        )


    with col3:

        transport_options = sorted(
            df[
                "Public_Transport_Accessibility"
            ]
            .dropna()
            .astype(str)
            .unique()
        )


        public_transport = st.selectbox(
            "Public Transport",
            transport_options
        )


    col1, col2, col3 = st.columns(3)


    with col1:

        parking_options = sorted(
            df["Parking_Space"]
            .dropna()
            .astype(str)
            .unique()
        )


        parking_space = st.selectbox(
            "Parking Space",
            parking_options
        )


    with col2:

        security_options = sorted(
            df["Security"]
            .dropna()
            .astype(str)
            .unique()
        )


        security = st.selectbox(
            "Security",
            security_options
        )


    with col3:

        amenities_options = sorted(
            df["Amenities"]
            .dropna()
            .astype(str)
            .unique()
        )


        amenities = st.selectbox(
            "Amenities",
            amenities_options
        )


    # ========================================================
    # PREDICTION
    # ========================================================

    st.divider()


    analyze = st.button(
        "🔮 Analyze Property",
        type="primary",
        use_container_width=True
    )


    if analyze:

        # ====================================================
        # DERIVED FEATURES
        # ====================================================

        price_per_sqft = (

            price
            *
            100000
            /
            size
        )


        # ----------------------------------------------------
        # VALUE SCORE
        # ----------------------------------------------------

        value_score = (

            price_per_sqft
            /
            median_price_per_sqft
        )


        # ----------------------------------------------------
        # TRANSPORT SCORE
        # ----------------------------------------------------

        transport_text = (
            str(public_transport)
            .strip()
            .lower()
        )


        transport_score = (
            transport_mapping.get(
                transport_text,
                transport_median
            )
        )


        # ----------------------------------------------------
        # SECURITY SCORE
        # ----------------------------------------------------

        security_text = (
            str(security)
            .strip()
            .lower()
        )


        security_score = (
            security_mapping.get(
                security_text,
                security_median
            )
        )


        # ----------------------------------------------------
        # INFRASTRUCTURE
        # ----------------------------------------------------

        infrastructure_score = (

            nearby_schools
            +
            nearby_hospitals
        )


        infrastructure_good = int(

            infrastructure_score
            >=
            infrastructure_median
        )


        # ----------------------------------------------------
        # AMENITIES
        # ----------------------------------------------------

        amenities_count = count_amenities(
            amenities
        )


        amenities_good = int(

            amenities_count
            >=
            amenities_median
        )


        # ----------------------------------------------------
        # FLOOR RATIO
        # ----------------------------------------------------

        floor_ratio = (

            floor_no
            /
            total_floors

            if total_floors > 0

            else 0
        )


        # ====================================================
        # USER INPUT DATAFRAME
        # ====================================================

        input_data = pd.DataFrame({

            "State": [state],

            "City": [city],

            "Locality": [locality],

            "Property_Type": [
                property_type
            ],

            "BHK": [bhk],

            "Size_in_SqFt": [
                size
            ],

            "Price_in_Lakhs": [
                price
            ],

            "Price_per_SqFt": [
                price_per_sqft
            ],

            "Year_Built": [
                year_built
            ],

            "Age_of_Property": [
                age
            ],

            "Furnished_Status": [
                furnished_status
            ],

            "Floor_No": [
                floor_no
            ],

            "Total_Floors": [
                total_floors
            ],

            "Floor_Ratio": [
                floor_ratio
            ],

            "Nearby_Schools": [
                nearby_schools
            ],

            "Nearby_Hospitals": [
                nearby_hospitals
            ],

            "Public_Transport_Accessibility": [
                public_transport
            ],

            "Transport_Score": [
                transport_score
            ],

            "Parking_Space": [
                parking_space
            ],

            "Security": [
                security
            ],

            "Security_Score": [
                security_score
            ],

            "Amenities": [
                amenities
            ],

            "Amenities_Count": [
                amenities_count
            ],

            "Facing": [
                facing
            ],

            "Owner_Type": [
                owner_type
            ],

            "Availability_Status": [
                availability_status
            ],

            "Infrastructure_Score": [
                infrastructure_score
            ],

            "Infrastructure_Good": [
                infrastructure_good
            ],

            "Amenities_Good": [
                amenities_good
            ],

            "Value_Score": [
                value_score
            ]
        })


        # ====================================================
        # CLASSIFICATION
        # ====================================================

        prediction = (
            classification_model
            .predict(
                input_data
            )[0]
        )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        confidence = None


        try:

            if hasattr(
                classification_model,
                "predict_proba"
            ):

                probabilities = (
                    classification_model
                    .predict_proba(
                        input_data
                    )[0]
                )


                confidence = (
                    np.max(
                        probabilities
                    )
                )

        except Exception:

            confidence = None


        # ====================================================
        # REGRESSION
        # ====================================================

        future_price = (
            regression_model
            .predict(
                input_data
            )[0]
        )


        # ====================================================
        # APPRECIATION
        # ====================================================

        appreciation = (

            (
                future_price
                -
                price
            )
            /
            price
        ) * 100


        # ====================================================
        # DISPLAY
        # ====================================================

        st.divider()

        st.header(
            "📊 Investment Analysis"
        )


        # ----------------------------------------------------
        # CLASSIFICATION RESULT
        # ----------------------------------------------------

        if prediction == 1:

            st.success(
                "🏆 GOOD INVESTMENT"
            )

        else:

            st.warning(
                "⚠️ NOT RECOMMENDED"
            )


        # ----------------------------------------------------
        # KPIs
        # ----------------------------------------------------

        col1, col2, col3, col4 = st.columns(4)


        with col1:

            st.metric(
                "Current Price",
                f"₹{price:.2f} L"
            )


        with col2:

            st.metric(
                "5-Year Estimated Price",
                f"₹{future_price:.2f} L"
            )


        with col3:

            st.metric(
                "Expected Appreciation",
                f"{appreciation:.2f}%"
            )


        with col4:

            if confidence is not None:

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2%}"
                )

            else:

                st.metric(
                    "Model Confidence",
                    "N/A"
                )


        # ----------------------------------------------------
        # OTHER METRICS
        # ----------------------------------------------------

        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Price / SqFt",
                f"₹{price_per_sqft:,.2f}"
            )


        with col2:

            st.metric(
                "Investment Score",
                f"{value_score:.2f}"
            )


        with col3:

            st.metric(
                "Infrastructure Score",
                f"{infrastructure_score}"
            )


        # ====================================================
        # PRICE CHART
        # ====================================================

        st.subheader(
            "📈 Current vs 5-Year Price"
        )


        chart_data = pd.DataFrame({

            "Price": [

                price,

                future_price
            ]

        }, index=[

            "Current",

            "After 5 Years"
        ])


        st.bar_chart(
            chart_data
        )


        # ====================================================
        # PROPERTY DETAILS
        # ====================================================

        st.subheader(
            "🏠 Property Details Used for Prediction"
        )


        st.dataframe(
            input_data,
            use_container_width=True
        )


# ============================================================
# TAB 2
# MODEL PERFORMANCE
# ============================================================

with tab2:

    st.header(
        "📊 Model Performance"
    )


    # ========================================================
    # CLASSIFICATION
    # ========================================================

    st.subheader(
        "Classification Models"
    )


    st.write(
        "Target: `Good_Investment`"
    )


    st.dataframe(
        classification_results.style.format({

            "Accuracy": "{:.4f}",

            "Precision": "{:.4f}",

            "Recall": "{:.4f}",

            "F1": "{:.4f}",

            "ROC_AUC": "{:.4f}"
        }),
        use_container_width=True
    )


    st.success(
        f"Best Classification Model: "
        f"{best_classification_name}"
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.subheader(
        "Confusion Matrix"
    )


    best_predictions = (
        classification_model
        .predict(
            classification_X_test
        )
    )


    best_cm = confusion_matrix(
        classification_y_test,
        best_predictions
    )


    cm_df = pd.DataFrame(

        best_cm,

        index=[
            "Actual 0",
            "Actual 1"
        ],

        columns=[
            "Predicted 0",
            "Predicted 1"
        ]
    )


    st.dataframe(
        cm_df,
        use_container_width=True
    )


    # ========================================================
    # REGRESSION
    # ========================================================

    st.subheader(
        "Regression Models"
    )


    st.write(
        "Target: `Future_Price_5Y`"
    )


    st.dataframe(
        regression_results.style.format({

            "MAE": "{:.4f}",

            "RMSE": "{:.4f}",

            "R2": "{:.4f}"
        }),
        use_container_width=True
    )


    st.success(
        f"Best Regression Model: "
        f"{best_regression_name}"
    )


# ============================================================
# TAB 3
# DATASET & EDA
# ============================================================

with tab3:

    st.header(
        "🔍 Dataset & Exploratory Analysis"
    )


    # ========================================================
    # DATASET KPIs
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Records",
            f"{len(df):,}"
        )


    with col2:

        st.metric(
            "Features",
            len(FEATURE_COLUMNS)
        )


    with col3:

        st.metric(
            "Missing Values",
            f"{df.isnull().sum().sum():,}"
        )


    with col4:

        st.metric(
            "Duplicate Records",
            f"{df.duplicated().sum():,}"
        )


    # ========================================================
    # TARGET DISTRIBUTION
    # ========================================================

    st.subheader(
        "Good Investment Distribution"
    )


    target_data = (
        df["Good_Investment"]
        .value_counts()
        .sort_index()
    )


    target_display = pd.DataFrame({

        "Properties": target_data.values

    }, index=[

        "Not Good Investment"
        if index == 0
        else "Good Investment"

        for index in target_data.index
    ])


    st.bar_chart(
        target_display
    )


    # ========================================================
    # PRICE DISTRIBUTION
    # ========================================================

    st.subheader(
        "Property Price Distribution"
    )


    price_chart = (
        df["Price_in_Lakhs"]
        .dropna()
        .clip(
            upper=df["Price_in_Lakhs"]
            .quantile(0.99)
        )
    )


    st.line_chart(
        price_chart
        .reset_index(
            drop=True
        )
        .head(500)
    )


    # ========================================================
    # CITY ANALYSIS
    # ========================================================

    st.subheader(
        "Average Price by City"
    )


    city_price = (

        df
        .groupby("City")[
            "Price_in_Lakhs"
        ]

        .mean()

        .sort_values(
            ascending=False
        )

        .head(15)
    )


    st.bar_chart(
        city_price
    )


    # ========================================================
    # PROPERTY TYPE
    # ========================================================

    st.subheader(
        "Average Price per SqFt by Property Type"
    )


    property_type_price = (

        df
        .groupby("Property_Type")[
            "Price_per_SqFt"
        ]

        .mean()

        .sort_values(
            ascending=False
        )
    )


    st.bar_chart(
        property_type_price
    )


    # ========================================================
    # CORRELATION
    # ========================================================

    st.subheader(
        "Numeric Feature Correlation"
    )


    correlation_columns = [

        "BHK",

        "Size_in_SqFt",

        "Price_in_Lakhs",

        "Price_per_SqFt",

        "Year_Built",

        "Age_of_Property",

        "Nearby_Schools",

        "Nearby_Hospitals",

        "Transport_Score",

        "Security_Score",

        "Infrastructure_Score",

        "Amenities_Count",

        "Floor_Ratio",

        "Investment_Score"
    ]


    correlation_columns = [

        column
        for column in correlation_columns
        if column in df.columns
    ]


    correlation = (
        df[correlation_columns]
        .corr()
    )


    st.dataframe(
        correlation.style.format(
            "{:.2f}"
        ),
        use_container_width=True
    )


    # ========================================================
    # DATA SAMPLE
    # ========================================================

    st.subheader(
        "Dataset Sample"
    )


    st.dataframe(
        df.head(100),
        use_container_width=True
    )


# ============================================================
# TAB 4
# PROJECT INFORMATION
# ============================================================

with tab4:

    st.header(
        "ℹ️ Project Information"
    )


    st.markdown(
        """
        ## Real Estate Investment Advisor

        ### Problem Statement

        This application helps potential investors analyze
        residential properties using Machine Learning.

        The system performs two prediction tasks:

        **Classification**

        Predict whether a property is a good investment.

        **Regression**

        Estimate the property price after five years.

        ---

        ### Classification

        Target:

        `Good_Investment`

        Domain rules are used to create the target from:

        - Current property price
        - Price per square foot
        - Infrastructure
        - Amenities
        - Public transport

        A property satisfying enough positive rules is
        classified as a good investment.

        ---

        ### Regression

        Target:

        `Future_Price_5Y`

        Future value is calculated using:

        `Future Price = Current Price × (1 + Growth Rate)^5`

        Growth rate:

        `8%`

        ---

        ### Classification Algorithms

        1. Logistic Regression
        2. SGD Classifier
        3. Ridge Classifier
        4. Decision Tree
        5. Passive Aggressive Classifier

        ### Classification Metrics

        - Accuracy
        - Precision
        - Recall
        - F1 Score
        - ROC-AUC
        - Confusion Matrix

        ---

        ### Regression Algorithms

        1. Linear Regression
        2. Ridge Regression
        3. Lasso Regression
        4. ElasticNet
        5. Random Forest Regressor

        ### Regression Metrics

        - MAE
        - RMSE
        - R² Score

        ---

        ### Technologies

        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - Streamlit
        - MLflow

        ---

        ### Model Deployment

        This version intentionally does not use `.pkl` files.

        Models are trained when the Streamlit application
        starts and cached using Streamlit's
        `@st.cache_resource`.

        In production, the models can be separated from
        the application and stored in a model registry.
        """
    )


    st.info(
        "This application provides analytical estimates "
        "and should not be treated as financial advice."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Real Estate Investment Advisor | GUVI Machine Learning Project"
)