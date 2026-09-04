
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Real Estate Project Advisor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CONSTANTS
# ============================================================

CURRENT_YEAR = 2026
ANNUAL_GROWTH_RATE = 0.08
FORECAST_YEARS = 5
RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# PAGE CSS
# ============================================================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 38px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .sub-title {
            color: #666;
            font-size: 16px;
            margin-bottom: 25px;
        }

        .result-good {
            padding: 18px;
            border-radius: 10px;
            background-color: #e8f7ee;
            border: 1px solid #9bd6af;
            color: #166534;
            font-size: 21px;
            font-weight: 700;
        }

        .result-bad {
            padding: 18px;
            border-radius: 10px;
            background-color: #fff4e5;
            border: 1px solid #f2c078;
            color: #9a5b00;
            font-size: 21px;
            font-weight: 700;
        }

        .info-box {
            padding: 15px;
            border-radius: 10px;
            background-color: #f5f7fa;
            border: 1px solid #e2e8f0;
        }

        div[data-testid="stMetricValue"] {
            font-size: 25px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">Real Estate Project Advisor</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    "Property investment classification and 5-year price forecasting using Machine Learning"
    "</div>",
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

def find_dataset():
    """
    Looks for common CSV names in the project folder.
    If the exact name is different, the Streamlit uploader
    in the sidebar can be used.
    """

    candidates = [
        "india_housing_prices.csv",
        "India_Housing_Prices.csv",
        "real_estate.csv",
        "real_estate_data.csv",
        "housing.csv",
        "housing_data.csv",
        "dataset.csv",
    ]

    folders = [
        ".",
        "data",
        "dataset",
    ]

    for folder in folders:
        for filename in candidates:
            path = os.path.join(folder, filename)

            if os.path.exists(path):
                return path

    return None


@st.cache_data
def read_csv_file(path):
    data = pd.read_csv(path)

    data = data.dropna(axis=1, how="all")
    data = data.drop_duplicates()

    return data


# ============================================================
# SIDEBAR - DATASET
# ============================================================

with st.sidebar:

    st.header("Navigation")

    page = st.radio(
        "Go to",
        [
            "Introduction",
            "EDA Evaluation",
            "Prediction",
            # "Model Evaluation",
        ],
    )

    # st.divider()

    uploaded_file = None
    # st.subheader("Dataset")

    # uploaded_file = st.file_uploader(
    #     "Upload CSV if required",
    #     type=["csv"],
    # )


# ============================================================
# LOAD DATA
# ============================================================

if uploaded_file is not None:

    @st.cache_data
    def read_uploaded_file(file):
        data = pd.read_csv(file)
        data = data.dropna(axis=1, how="all")
        data = data.drop_duplicates()
        return data

    df = read_uploaded_file(uploaded_file)

else:

    dataset_path = find_dataset()

    if dataset_path is None:

        st.warning(
            "CSV dataset was not found automatically. "
            "Upload your CSV from the sidebar."
        )

        st.stop()

    df = read_csv_file(dataset_path)


# ============================================================
# COLUMN CHECK
# ============================================================

required_columns = [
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
    "Availability_Status",
]

missing_required = [
    c for c in required_columns if c not in df.columns
]

if missing_required:

    st.error(
        "The uploaded dataset is missing these required columns:"
    )

    st.write(missing_required)

    st.stop()


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def convert_numeric(data):

    data = data.copy()

    numeric_columns = [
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
    ]

    for col in numeric_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

    return data


def map_transport(value):

    # Dataset may contain either numeric accessibility
    # (for example 1–10) or text categories.
    numeric_value = pd.to_numeric(
        pd.Series([value]),
        errors="coerce"
    ).iloc[0]

    if pd.notna(numeric_value):
        return float(np.clip(numeric_value, 1, 10))

    mapping = {
        "excellent": 10,
        "very good": 9,
        "high": 8,
        "good": 7,
        "above average": 7,
        "average": 5,
        "moderate": 5,
        "medium": 5,
        "poor": 3,
        "low": 2,
        "very poor": 1,
    }

    return mapping.get(
        str(value).strip().lower(),
        np.nan,
    )


def map_security(value):

    mapping = {
        "excellent": 3,
        "high": 3,
        "good": 3,
        "average": 2,
        "medium": 2,
        "moderate": 2,
        "low": 1,
        "poor": 1,
    }

    return mapping.get(
        str(value).strip().lower(),
        np.nan,
    )


def count_amenities(value):

    if pd.isna(value):
        return 0

    text = str(value).strip()

    if not text:
        return 0

    if "," in text:

        return len(
            [
                x for x in text.split(",")
                if x.strip()
            ]
        )

    if ";" in text:

        return len(
            [
                x for x in text.split(";")
                if x.strip()
            ]
        )

    return 1


@st.cache_data
def _percentile_lower_is_better(series):
    """
    Converts a value into a percentile where LOWER values
    receive a HIGHER score.
    Example: a low price/sqft gets a high investment score.
    """
    return series.rank(
        method="average",
        pct=True,
        ascending=False
    )


def _percentile_higher_is_better(series):
    """
    Converts a value into a percentile where HIGHER values
    receive a HIGHER score.
    """
    return series.rank(
        method="average",
        pct=True,
        ascending=True
    )


@st.cache_data
def engineer_features(data):

    data = convert_numeric(data)

    # --------------------------------------------------------
    # Basic derived features
    # --------------------------------------------------------

    data["Age_of_Property"] = (
        CURRENT_YEAR - data["Year_Built"]
    ).clip(lower=0)

    data["Price_per_SqFt_Calculated"] = np.where(
        data["Size_in_SqFt"] > 0,
        data["Price_in_Lakhs"] * 100000
        / data["Size_in_SqFt"],
        np.nan,
    )

    data["Price_per_SqFt"] = (
        data["Price_per_SqFt"]
        .fillna(data["Price_per_SqFt_Calculated"])
    )

    data["Price_per_SqFt_Difference"] = (
        data["Price_per_SqFt"]
        - data["Price_per_SqFt_Calculated"]
    )

    data["Floor_Ratio"] = np.where(
        data["Total_Floors"] > 0,
        data["Floor_No"] / data["Total_Floors"],
        0,
    )

    # --------------------------------------------------------
    # Transport
    # --------------------------------------------------------

    data["Transport_Score"] = (
        data["Public_Transport_Accessibility"]
        .apply(map_transport)
    )

    transport_median = data["Transport_Score"].median()

    if pd.isna(transport_median):
        transport_median = 5

    data["Transport_Score"] = (
        data["Transport_Score"]
        .fillna(transport_median)
    )

    # --------------------------------------------------------
    # Security
    # --------------------------------------------------------

    data["Security_Score"] = (
        data["Security"]
        .apply(map_security)
    )

    security_median = data["Security_Score"].median()

    if pd.isna(security_median):
        security_median = 2

    data["Security_Score"] = (
        data["Security_Score"]
        .fillna(security_median)
    )

    # --------------------------------------------------------
    # Infrastructure
    # --------------------------------------------------------

    data["Infrastructure_Score"] = (
        data["Nearby_Schools"].fillna(0)
        + data["Nearby_Hospitals"].fillna(0)
    )

    infrastructure_median = (
        data["Infrastructure_Score"].median()
    )

    data["Infrastructure_Good"] = (
        data["Infrastructure_Score"]
        >= infrastructure_median
    ).astype(int)

    # --------------------------------------------------------
    # Amenities
    # --------------------------------------------------------

    data["Amenities_Count"] = (
        data["Amenities"]
        .apply(count_amenities)
    )

    amenities_median = (
        data["Amenities_Count"].median()
    )

    data["Amenities_Good"] = (
        data["Amenities_Count"]
        >= amenities_median
    ).astype(int)

    # --------------------------------------------------------
    # Value score
    # Lower price/sqft = better value.
    # Score is kept in the same 0–100 scale used by the
    # investment target.
    # --------------------------------------------------------

    ppsf_percentile = (
        _percentile_lower_is_better(
            data["Price_per_SqFt"]
        )
    )

    data["Value_Score"] = (
        ppsf_percentile * 100
    )

    # --------------------------------------------------------
    # Investment Score
    #
    # Lower price/sqft       -> better
    # Lower current price    -> better
    # Higher transport       -> better
    # Higher security        -> better
    # Higher infrastructure  -> better
    # Higher amenities       -> better
    #
    # This is the BUSINESS RULE used to create the
    # Good_Investment classification target.
    # --------------------------------------------------------

    price_score = (
        _percentile_lower_is_better(
            data["Price_in_Lakhs"]
        )
    )

    transport_score = (
        _percentile_higher_is_better(
            data["Transport_Score"]
        )
    )

    security_score = (
        _percentile_higher_is_better(
            data["Security_Score"]
        )
    )

    infrastructure_score = (
        _percentile_higher_is_better(
            data["Infrastructure_Score"]
        )
    )

    amenities_score = (
        _percentile_higher_is_better(
            data["Amenities_Count"]
        )
    )

    data["Investment_Score"] = (
        ppsf_percentile * 0.30
        + price_score * 0.15
        + transport_score * 0.15
        + security_score * 0.10
        + infrastructure_score * 0.15
        + amenities_score * 0.15
    ) * 100

    # Top 40% are classified as good investments.
    investment_threshold = (
        data["Investment_Score"]
        .quantile(0.60)
    )

    data["Good_Investment"] = (
        data["Investment_Score"]
        >= investment_threshold
    ).astype(int)

    # Safety fallback if the target somehow contains one class.
    if data["Good_Investment"].nunique() < 2:

        price_threshold = (
            data["Price_per_SqFt"].median()
        )

        data["Good_Investment"] = (
            data["Price_per_SqFt"]
            <= price_threshold
        ).astype(int)

    # --------------------------------------------------------
    # Regression target
    # --------------------------------------------------------

    data["Future_Price_5Y"] = (
        data["Price_in_Lakhs"]
        * (1 + ANNUAL_GROWTH_RATE)
        ** FORECAST_YEARS
    )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return data


# ============================================================
# APPLY FEATURE ENGINEERING
# ============================================================
# This line is essential: it creates Good_Investment,
# Investment_Score, Future_Price_5Y and all other derived columns.

try:
    engineer_features.clear()
except Exception:
    pass

df = engineer_features(df)


# ============================================================
# SAFETY CHECK FOR TARGET COLUMNS
# ============================================================

if "Good_Investment" not in df.columns:
    st.error(
        "Good_Investment was not created during feature engineering. "
        "Please restart Streamlit and run this latest app.py."
    )
    st.stop()

if "Future_Price_5Y" not in df.columns:
    st.error(
        "Future_Price_5Y was not created during feature engineering."
    )
    st.stop()


# ============================================================
# MODEL FEATURES
# ============================================================

MODEL_FEATURES = [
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
    "Value_Score",
]

MODEL_FEATURES = [
    c for c in MODEL_FEATURES
    if c in df.columns
]


# ============================================================
# PREPROCESSOR
# ============================================================

def create_preprocessor(X):

    numerical_features = (
        X.select_dtypes(
            include=[
                "int64",
                "int32",
                "float64",
                "float32",
            ]
        )
        .columns
        .tolist()
    )

    categorical_features = (
        X.select_dtypes(
            include=[
                "object",
                "string",
                "category",
            ]
        )
        .columns
        .tolist()
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numerical_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ]
    )

    return preprocessor


# ============================================================
# TRAIN ALL MODELS
# ============================================================

@st.cache_resource
def train_all_models(data):

    X = data[MODEL_FEATURES].copy()

    y_cls = data["Good_Investment"].copy()

    y_reg = data["Future_Price_5Y"].copy()

    # --------------------------------------------------------
    # Classification split
    # --------------------------------------------------------

    (
        X_train_cls,
        X_test_cls,
        y_train_cls,
        y_test_cls,
    ) = train_test_split(
        X,
        y_cls,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )

    # --------------------------------------------------------
    # Classification models
    # --------------------------------------------------------

    classification_models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_split=20,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=60,
                max_depth=15,
                min_samples_split=10,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),

        "Extra Trees":
            ExtraTreesClassifier(
                n_estimators=60,
                max_depth=15,
                min_samples_split=10,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
    }

    classification_results = []

    trained_classification_models = {}

    for name, model in classification_models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(X),
                ),
                (
                    "model",
                    model,
                ),
            ]
        )

        pipeline.fit(
            X_train_cls,
            y_train_cls,
        )

        prediction = pipeline.predict(
            X_test_cls
        )

        accuracy = accuracy_score(
            y_test_cls,
            prediction,
        )

        precision = precision_score(
            y_test_cls,
            prediction,
            zero_division=0,
        )

        recall = recall_score(
            y_test_cls,
            prediction,
            zero_division=0,
        )

        f1 = f1_score(
            y_test_cls,
            prediction,
            zero_division=0,
        )

        try:

            probability = (
                pipeline
                .predict_proba(
                    X_test_cls
                )[:, 1]
            )

            roc_auc = roc_auc_score(
                y_test_cls,
                probability,
            )

        except Exception:

            roc_auc = np.nan

        classification_results.append(
            {
                "Model": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "ROC_AUC": roc_auc,
            }
        )

        trained_classification_models[name] = pipeline

    classification_results_df = (
        pd.DataFrame(
            classification_results
        )
        .sort_values(
            "F1",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    best_classification_name = (
        classification_results_df.iloc[0]["Model"]
    )

    best_classification_model = (
        trained_classification_models[
            best_classification_name
        ]
    )

    best_classification_prediction = (
        best_classification_model.predict(
            X_test_cls
        )
    )

    classification_cm = confusion_matrix(
        y_test_cls,
        best_classification_prediction,
    )

    # --------------------------------------------------------
    # Regression split
    # --------------------------------------------------------

    (
        X_train_reg,
        X_test_reg,
        y_train_reg,
        y_test_reg,
    ) = train_test_split(
        X,
        y_reg,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # --------------------------------------------------------
    # Regression models
    # --------------------------------------------------------

    regression_models = {

        "Linear Regression":
            LinearRegression(),

        "Ridge Regression":
            Ridge(
                alpha=1.0
            ),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=60,
                max_depth=15,
                min_samples_split=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
    }

    regression_results = []

    trained_regression_models = {}

    for name, model in regression_models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(X),
                ),
                (
                    "model",
                    model,
                ),
            ]
        )

        pipeline.fit(
            X_train_reg,
            y_train_reg,
        )

        prediction = pipeline.predict(
            X_test_reg
        )

        mae = mean_absolute_error(
            y_test_reg,
            prediction,
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test_reg,
                prediction,
            )
        )

        r2 = r2_score(
            y_test_reg,
            prediction,
        )

        regression_results.append(
            {
                "Model": name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            }
        )

        trained_regression_models[name] = pipeline

    regression_results_df = (
        pd.DataFrame(
            regression_results
        )
        .sort_values(
            "R2",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    best_regression_name = (
        regression_results_df.iloc[0]["Model"]
    )

    best_regression_model = (
        trained_regression_models[
            best_regression_name
        ]
    )

    return {
        "classification_models":
            trained_classification_models,

        "classification_results":
            classification_results_df,

        "classification_best_name":
            best_classification_name,

        "classification_best_model":
            best_classification_model,

        "classification_cm":
            classification_cm,

        "regression_models":
            trained_regression_models,

        "regression_results":
            regression_results_df,

        "regression_best_name":
            best_regression_name,

        "regression_best_model":
            best_regression_model,

        "X_test_cls":
            X_test_cls,

        "y_test_cls":
            y_test_cls,

        "X_test_reg":
            X_test_reg,

        "y_test_reg":
            y_test_reg,
    }


# ============================================================
# TRAIN
# ============================================================

if df["Good_Investment"].nunique() < 2:

    st.error(
        "Classification target contains only one class. "
        "The application cannot train a binary classifier."
    )

    st.stop()


with st.spinner(
    "Training classification and regression models..."
):

    models = train_all_models(df)


# ============================================================
# SIDEBAR MODEL STATUS
# ============================================================

with st.sidebar:

    st.divider()

    st.subheader("Best Models")

    st.write(
        "Classification:",
        models["classification_best_name"],
    )

    st.write(
        "Regression:",
        models["regression_best_name"],
    )

    # st.divider()

    # st.caption(
    #     "Models are trained at application runtime. "
    #     "No .pkl files are required."
    # )


# ============================================================
# INTRODUCTION PAGE
# ============================================================

if page == "Introduction":

    st.subheader("Overview")

    st.write(
        """
        This Real Estate Project Advisor uses Machine Learning
        to answer two business questions:

        **Classifying** whether a property is a Good Investment

        **Predicting** the Estimated Property  Price After 5 Years

        Providing **interactive EDA visualizations**

        Supporting **intelligent decision-making** for buyers, sellers, and investors        
        """
    )

    # st.divider()

    # col1, col2, col3, col4 = st.columns(4)

    # with col1:
    #     st.metric(
    #         "Dataset Rows",
    #         f"{len(df):,}",
    #     )

    # with col2:
    #     st.metric(
    #         "Dataset Columns",
    #         len(df.columns),
    #     )

    # with col3:
    #     st.metric(
    #         "Good Investments",
    #         f"{int(df['Good_Investment'].sum()):,}",
    #     )

    # with col4:
    #     st.metric(
    #         "Missing Values",
    #         int(df.isna().sum().sum()),
    #     )

    # st.divider()

    
    st.subheader("Skills Used")

    st.markdown(
        """
        **Python, EDA, Machine Learning, Streamlit, Feature Engineering, ML Flow**
        """
    )

# ============================================================
# EDA EVALUATION PAGE
# ============================================================

elif page == "EDA Evaluation":

    st.header("📊 EDA Evaluation")

    st.write(
        "Explore the major visualizations used during "
        "Exploratory Data Analysis."
    )

    # --------------------------------------------------------
    # Dataset overview
    # --------------------------------------------------------

    st.subheader("1. Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Rows",
            f"{len(df):,}",
        )

    with col2:
        st.metric(
            "Columns",
            len(df.columns),
        )

    with col3:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum()),
        )

    with col4:
        st.metric(
            "Missing Values",
            int(df.isna().sum().sum()),
        )

    # --------------------------------------------------------
    # Classification target
    # --------------------------------------------------------

    st.subheader(
        "2. Investment Classification Distribution"
    )

    target_counts = (
        df["Good_Investment"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots()

    labels = [
        "Not Good Investment",
        "Good Investment",
    ]

    values = [
        int(target_counts.get(0, 0)),
        int(target_counts.get(1, 0)),
    ]

    ax.bar(
        labels,
        values,
    )

    ax.set_title(
        "Good Investment Target Distribution"
    )

    ax.set_ylabel("Number of Properties")

    ax.tick_params(
        axis="x",
        rotation=10,
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Price distribution
    # --------------------------------------------------------

    st.subheader(
        "3. Property Price Distribution"
    )

    fig, ax = plt.subplots()

    ax.hist(
        df["Price_in_Lakhs"].dropna(),
        bins=40,
    )

    ax.set_title(
        "Distribution of Property Prices"
    )

    ax.set_xlabel(
        "Price in Lakhs"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Size distribution
    # --------------------------------------------------------

    st.subheader(
        "4. Property Size Distribution"
    )

    fig, ax = plt.subplots()

    ax.hist(
        df["Size_in_SqFt"].dropna(),
        bins=40,
    )

    ax.set_title(
        "Distribution of Property Size"
    )

    ax.set_xlabel(
        "Size in SqFt"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Size vs price
    # --------------------------------------------------------

    st.subheader(
        "5. Property Size vs Price"
    )

    sample = df[
        [
            "Size_in_SqFt",
            "Price_in_Lakhs",
        ]
    ].dropna()

    if len(sample) > 5000:

        sample = sample.sample(
            5000,
            random_state=RANDOM_STATE,
        )

    fig, ax = plt.subplots()

    ax.scatter(
        sample["Size_in_SqFt"],
        sample["Price_in_Lakhs"],
        alpha=0.35,
        s=12,
    )

    ax.set_title(
        "Property Size vs Price"
    )

    ax.set_xlabel(
        "Size in SqFt"
    )

    ax.set_ylabel(
        "Price in Lakhs"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Price per SqFt distribution
    # --------------------------------------------------------

    st.subheader(
        "6. Price per SqFt Distribution"
    )

    fig, ax = plt.subplots()

    ax.hist(
        df["Price_per_SqFt"].dropna(),
        bins=40,
    )

    ax.set_title(
        "Price per SqFt Distribution"
    )

    ax.set_xlabel(
        "Price per SqFt"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Property type
    # --------------------------------------------------------

    st.subheader(
        "7. Properties by Property Type"
    )

    property_type_counts = (
        df["Property_Type"]
        .value_counts()
        .head(15)
    )

    fig, ax = plt.subplots()

    property_type_counts.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Property Type Distribution"
    )

    ax.set_xlabel(
        "Property Type"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    ax.tick_params(
        axis="x",
        rotation=45,
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Average price by city
    # --------------------------------------------------------

    st.subheader(
        "8. Average Price by City"
    )

    city_price = (
        df.groupby("City")[
            "Price_in_Lakhs"
        ]
        .mean()
        .sort_values(
            ascending=False
        )
        .head(15)
    )

    fig, ax = plt.subplots()

    city_price.sort_values().plot(
        kind="barh",
        ax=ax,
    )

    ax.set_title(
        "Top Cities by Average Property Price"
    )

    ax.set_xlabel(
        "Average Price in Lakhs"
    )

    ax.set_ylabel(
        "City"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # BHK vs price
    # --------------------------------------------------------

    st.subheader(
        "9. Average Price by BHK"
    )

    bhk_price = (
        df.groupby("BHK")[
            "Price_in_Lakhs"
        ]
        .mean()
        .sort_index()
        .head(15)
    )

    fig, ax = plt.subplots()

    bhk_price.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Average Price by BHK"
    )

    ax.set_xlabel(
        "BHK"
    )

    ax.set_ylabel(
        "Average Price in Lakhs"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Furnished status
    # --------------------------------------------------------

    st.subheader(
        "10. Furnished Status Distribution"
    )

    furnished_counts = (
        df["Furnished_Status"]
        .value_counts()
    )

    fig, ax = plt.subplots()

    furnished_counts.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Furnished Status"
    )

    ax.set_xlabel(
        "Furnished Status"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    ax.tick_params(
        axis="x",
        rotation=30,
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Owner type
    # --------------------------------------------------------

    st.subheader(
        "11. Owner Type Distribution"
    )

    owner_counts = (
        df["Owner_Type"]
        .value_counts()
    )

    fig, ax = plt.subplots()

    owner_counts.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Owner Type Distribution"
    )

    ax.set_xlabel(
        "Owner Type"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Availability
    # --------------------------------------------------------

    st.subheader(
        "12. Availability Status"
    )

    availability_counts = (
        df["Availability_Status"]
        .value_counts()
    )

    fig, ax = plt.subplots()

    availability_counts.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Availability Status Distribution"
    )

    ax.set_xlabel(
        "Availability Status"
    )

    ax.set_ylabel(
        "Number of Properties"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Transport vs price
    # --------------------------------------------------------

    st.subheader(
        "13. Public Transport Accessibility vs Price"
    )

    transport_price = (
        df.groupby("Transport_Score")[
            "Price_in_Lakhs"
        ]
        .mean()
        .sort_index()
    )

    fig, ax = plt.subplots()

    transport_price.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Average Price by Transport Score"
    )

    ax.set_xlabel(
        "Transport Score"
    )

    ax.set_ylabel(
        "Average Price in Lakhs"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Infrastructure vs price
    # --------------------------------------------------------

    st.subheader(
        "14. Infrastructure Score vs Price"
    )

    infrastructure_price = (
        df.groupby("Infrastructure_Good")[
            "Price_in_Lakhs"
        ]
        .mean()
    )

    fig, ax = plt.subplots()

    labels = [
        "Lower Infrastructure",
        "Good Infrastructure",
    ]

    values = [
        infrastructure_price.get(0, 0),
        infrastructure_price.get(1, 0),
    ]

    ax.bar(
        labels,
        values,
    )

    ax.set_title(
        "Average Price by Infrastructure Quality"
    )

    ax.set_ylabel(
        "Average Price in Lakhs"
    )

    ax.tick_params(
        axis="x",
        rotation=10,
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Correlation heatmap
    # --------------------------------------------------------

    st.subheader(
        "15. Correlation Heatmap"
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
        "Value_Score",
        "Investment_Score",
    ]

    correlation_columns = [
        c for c in correlation_columns
        if c in df.columns
    ]

    corr = df[
        correlation_columns
    ].corr()

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    image = ax.imshow(
        corr,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(corr.columns))
    )

    ax.set_yticks(
        range(len(corr.columns))
    )

    ax.set_xticklabels(
        corr.columns,
        rotation=75,
        ha="right",
        fontsize=8,
    )

    ax.set_yticklabels(
        corr.columns,
        fontsize=8,
    )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    ax.set_title(
        "Numerical Feature Correlation"
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Numeric descriptive statistics
    # --------------------------------------------------------

    st.subheader(
        "16. Descriptive Statistics"
    )

    st.dataframe(
        df.describe().T,
        use_container_width=True,
    )


# ============================================================
# PREDICTION PAGE
# ============================================================

elif page == "Prediction":

    st.subheader(
        "Property Investment Prediction"
    )

    st.write(
        "Fill out the form below to view the ML investment "
        "classification and the estimated 5-year price."
    )

    st.info(
        "The investment decision is based on a classification model "
        "trained from the project's Investment Score business rule. "
        "Lower price per SqFt is treated as better value, while stronger "
        "transport, security, infrastructure and amenities improve the score."
    )

    # --------------------------------------------------------
    # INPUT FORM
    # --------------------------------------------------------

    with st.form(
        "prediction_form"
    ):

        # ----------------------------------------------
        # Row 1
        # ----------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            city_options = sorted(
                df["City"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            city = st.selectbox(
                "City",
                city_options,
            )

        with col2:

            size = st.number_input(
                "Size (Sq Ft)",
                min_value=100.0,
                max_value=100000.0,
                value=1200.0,
                step=50.0,
            )

        with col3:

            nearby_hospitals = st.number_input(
                "Nearby Hospitals",
                min_value=0,
                max_value=500,
                value=2,
                step=1,
            )

        # ----------------------------------------------
        # Row 2
        # ----------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            property_options = sorted(
                df["Property_Type"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            property_type = st.selectbox(
                "Property Type",
                property_options,
            )

        with col2:

            current_price = st.number_input(
                "Current Price (Lakhs)",
                min_value=1.0,
                max_value=100000.0,
                value=50.0,
                step=1.0,
            )

        with col3:

            transport_values = sorted(
                [
                    int(x)
                    for x in
                    df["Transport_Score"]
                    .dropna()
                    .unique()
                ]
            )

            transport_score = st.slider(
                "Public Transport Accessibility (1-10)",
                min_value=1,
                max_value=10,
                value=5,
            )

        # ----------------------------------------------
        # Row 3
        # ----------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            bhk = st.number_input(
                "BHK",
                min_value=1,
                max_value=20,
                value=2,
                step=1,
            )

        with col2:

            nearby_schools = st.number_input(
                "Nearby Schools",
                min_value=0,
                max_value=500,
                value=3,
                step=1,
            )

        with col3:

            parking_options = sorted(
                df["Parking_Space"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            parking_space = st.selectbox(
                "Parking Space",
                parking_options,
            )

        # ----------------------------------------------
        # Additional details
        # ----------------------------------------------

        with st.expander(
            "Advanced Property Details"
        ):

            col1, col2, col3 = st.columns(3)

            with col1:

                state_options = sorted(
                    df["State"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                state = st.selectbox(
                    "State",
                    state_options,
                )

            with col2:

                furnished_options = sorted(
                    df["Furnished_Status"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                furnished_status = st.selectbox(
                    "Furnished Status",
                    furnished_options,
                )

            with col3:

                facing_options = sorted(
                    df["Facing"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                facing = st.selectbox(
                    "Facing",
                    facing_options,
                )

            col1, col2, col3 = st.columns(3)

            with col1:

                year_built = st.number_input(
                    "Year Built",
                    min_value=1900,
                    max_value=CURRENT_YEAR,
                    value=2020,
                    step=1,
                )

            with col2:

                floor_no = st.number_input(
                    "Floor Number",
                    min_value=0,
                    max_value=200,
                    value=5,
                    step=1,
                )

            with col3:

                total_floors = st.number_input(
                    "Total Floors",
                    min_value=1,
                    max_value=200,
                    value=10,
                    step=1,
                )

            col1, col2, col3 = st.columns(3)

            with col1:

                security_options = sorted(
                    df["Security"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                security = st.selectbox(
                    "Security",
                    security_options,
                )

            with col2:

                owner_options = sorted(
                    df["Owner_Type"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                owner_type = st.selectbox(
                    "Owner Type",
                    owner_options,
                )

            with col3:

                availability_options = sorted(
                    df["Availability_Status"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                availability_status = st.selectbox(
                    "Availability Status",
                    availability_options,
                )

            amenities_options = sorted(
                df["Amenities"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            amenities = st.selectbox(
                "Amenities",
                amenities_options,
            )

            public_transport_options = sorted(
                df[
                    "Public_Transport_Accessibility"
                ]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            public_transport = st.selectbox(
                "Public Transport Category",
                public_transport_options,
            )

            locality_options = sorted(
                df[
                    "Locality"
                ]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            locality = st.selectbox(
                "Locality",
                locality_options,
            )

        predict = st.form_submit_button(
            "🔮 Predict",
            use_container_width=True,
        )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    if predict:

        # ----------------------------------------------------
        # Derived features
        # ----------------------------------------------------

        age = max(
            0,
            CURRENT_YEAR - year_built,
        )

        if size <= 0:
            st.error("Size must be greater than zero.")
            st.stop()

        price_per_sqft = (
            current_price
            * 100000
            / size
        )

        # Use the same direction as training:
        # LOWER price/sqft = BETTER investment value.
        price_ppsf_series = (
            df["Price_per_SqFt"]
            .dropna()
        )

        value_score = (
            (price_ppsf_series >= price_per_sqft).mean()
            * 100
        )

        security_score = map_security(
            security
        )

        if pd.isna(security_score):
            security_score = (
                df["Security_Score"].median()
            )

        # Numeric accessibility is preserved.
        prediction_transport_score = float(
            np.clip(
                transport_score,
                1,
                10
            )
        )

        infrastructure_score = (
            nearby_schools
            + nearby_hospitals
        )

        infrastructure_good = int(
            infrastructure_score
            >= df["Infrastructure_Score"].median()
        )

        amenities_count = count_amenities(
            amenities
        )

        amenities_good = int(
            amenities_count
            >= df["Amenities_Count"].median()
        )

        floor_ratio = (
            floor_no / total_floors
            if total_floors > 0
            else 0
        )

        # ----------------------------------------------------
        # Calculate an explainable investment score for the
        # property entered by the user.
        #
        # These directions MUST match engineer_features().
        # ----------------------------------------------------

        current_price_series = (
            df["Price_in_Lakhs"]
            .dropna()
        )

        transport_series = (
            df["Transport_Score"]
            .dropna()
        )

        security_series = (
            df["Security_Score"]
            .dropna()
        )

        infrastructure_series = (
            df["Infrastructure_Score"]
            .dropna()
        )

        amenities_series = (
            df["Amenities_Count"]
            .dropna()
        )

        price_score = (
            (current_price_series >= current_price).mean()
            * 100
        )

        transport_percentile = (
            (transport_series <= prediction_transport_score).mean()
            * 100
        )

        security_percentile = (
            (security_series <= security_score).mean()
            * 100
        )

        infrastructure_percentile = (
            (infrastructure_series <= infrastructure_score).mean()
            * 100
        )

        amenities_percentile = (
            (amenities_series <= amenities_count).mean()
            * 100
        )

        investment_score = (
            value_score * 0.30
            + price_score * 0.15
            + transport_percentile * 0.15
            + security_percentile * 0.10
            + infrastructure_percentile * 0.15
            + amenities_percentile * 0.15
        )

        # Create input row
        #
        # IMPORTANT:
        # The prediction row MUST contain exactly the same columns
        # used during model training. Locality was present in
        # MODEL_FEATURES but was missing from this dictionary, which
        # caused:
        # KeyError: "['Locality'] not in index"
        #
        # Public_Transport_Accessibility also needs to keep the same
        # data type as the training dataset. If the source column is
        # numeric, use the numeric slider value; otherwise use the
        # selected category.
        if pd.api.types.is_numeric_dtype(
            df["Public_Transport_Accessibility"]
        ):
            prediction_public_transport = (
                prediction_transport_score
            )
        else:
            prediction_public_transport = public_transport

        input_data = pd.DataFrame(
            {
                "State": [state],
                "City": [city],
                "Locality": [locality],
                "Property_Type": [property_type],
                "BHK": [bhk],
                "Size_in_SqFt": [size],
                "Price_in_Lakhs": [current_price],
                "Price_per_SqFt": [price_per_sqft],
                "Year_Built": [year_built],
                "Age_of_Property": [age],
                "Furnished_Status": [
                    furnished_status
                ],
                "Floor_No": [floor_no],
                "Total_Floors": [
                    total_floors
                ],
                "Floor_Ratio": [floor_ratio],
                "Nearby_Schools": [
                    nearby_schools
                ],
                "Nearby_Hospitals": [
                    nearby_hospitals
                ],
                "Public_Transport_Accessibility": [
                    prediction_public_transport
                ],
                "Transport_Score": [
                    prediction_transport_score
                ],
                "Parking_Space": [
                    parking_space
                ],
                "Security": [security],
                "Security_Score": [
                    security_score
                ],
                "Amenities": [amenities],
                "Amenities_Count": [
                    amenities_count
                ],
                "Facing": [facing],
                "Owner_Type": [owner_type],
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
                ],
            }
        )

        # ----------------------------------------------------
        # Validate prediction input before selecting features
        # ----------------------------------------------------
        missing_input_features = [
            feature
            for feature in MODEL_FEATURES
            if feature not in input_data.columns
        ]

        if missing_input_features:
            st.error(
                "Prediction input is missing required model features: "
                + ", ".join(missing_input_features)
            )
            st.stop()

        # Ensure exact feature order
        input_data = input_data[
            MODEL_FEATURES
        ]

        # ----------------------------------------------------
        # Classification prediction
        # ----------------------------------------------------

        classification_prediction = (
            models[
                "classification_best_model"
            ]
            .predict(input_data)[0]
        )

        try:

            classification_probability = (
                models[
                    "classification_best_model"
                ]
                .predict_proba(
                    input_data
                )[0][1]
            )

        except Exception:

            classification_probability = np.nan

        # ----------------------------------------------------
        # Regression prediction
        # ----------------------------------------------------

        future_price = float(
            models[
                "regression_best_model"
            ]
            .predict(input_data)[0]
        )

        # Prevent impossible negative forecast
        future_price = max(
            0,
            future_price,
        )

        price_growth = (
            (
                future_price
                - current_price
            )
            / current_price
        ) * 100

        # ----------------------------------------------------
        # Result
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "📊 Prediction Result"
        )

        col1, col2 = st.columns(2)

        with col1:

            if classification_prediction == 1:

                st.markdown(
                    '<div class="result-good">'
                    "Investment Decision: GOOD INVESTMENT ✅"
                    "</div>",
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    '<div class="result-bad">'
                    "Investment Decision: NOT A GOOD INVESTMENT ⚠️"
                    "</div>",
                    unsafe_allow_html=True,
                )

        with col2:

            if not np.isnan(
                classification_probability
            ):

                confidence = (
                    classification_probability
                    if classification_prediction == 1
                    else 1 - classification_probability
                )

                st.info(
                    f"Model Confidence: {confidence:.1%}"
                )

            else:

                st.info(
                    "Model Confidence: N/A"
                )

        st.divider()

        # ----------------------------------------------------
        # Investment score explanation
        # ----------------------------------------------------

        score_col1, score_col2, score_col3, score_col4 = st.columns(4)

        with score_col1:
            st.metric(
                "Investment Score",
                f"{investment_score:.1f}/100",
            )

        with score_col2:
            st.metric(
                "Transport Score",
                f"{prediction_transport_score:.1f}/10",
            )

        with score_col3:
            st.metric(
                "Infrastructure",
                f"{infrastructure_score:.0f}",
            )

        with score_col4:
            st.metric(
                "Amenities",
                f"{amenities_count:.0f}",
            )

        if investment_score >= 60:
            st.success(
                "Investment Score indicates a strong investment profile "
                "based on price/value, accessibility, security, "
                "infrastructure and amenities."
            )
        else:
            st.warning(
                "Investment Score is below the project threshold. "
                "The property may need a better price, location/accessibility, "
                "security, infrastructure or amenities to become more attractive."
            )

        st.caption(
            "Investment Score is a project-defined business score; "
            "the ML classifier uses the same engineered features and "
            "Good_Investment target created from this scoring rule."
        )

        st.divider()

        # ----------------------------------------------------
        # Regression output
        # ----------------------------------------------------

        st.subheader(
            "Estimated Future Price (5 Years)"
        )

        st.metric(
            "Estimated Future Price",
            f"₹ {future_price:,.2f} Lakhs",
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Current Price",
                f"₹ {current_price:,.2f} Lakhs",
            )

        with col2:

            st.metric(
                "Price Growth",
                f"{price_growth:.2f}%",
            )

        with col3:

            st.metric(
                "Price per SqFt",
                f"₹ {price_per_sqft:,.2f}",
            )

        # ----------------------------------------------------
        # Current vs future chart
        # ----------------------------------------------------

        st.subheader(
            "Current Price vs Estimated 5-Year Price"
        )

        chart_data = pd.DataFrame(
            {
                "Price (Lakhs)": [
                    current_price,
                    future_price,
                ]
            },
            index=[
                "Current",
                "5 Years",
            ],
        )

        st.bar_chart(
            chart_data
        )

# ============================================================
# MODEL EVALUATION PAGE
# ============================================================

elif page == "Model Evaluation":

    st.subheader(
        "Model Evaluation"
    )

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    st.subheader(
        "Classification Model Comparison"
    )

    classification_results = (
        models[
            "classification_results"
        ]
        .copy()
    )

    st.dataframe(
        classification_results.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "ROC_AUC": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.success(
        "Best Classification Model: "
        + models[
            "classification_best_name"
        ]
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    st.subheader(
        "Classification Confusion Matrix"
    )

    cm = models[
        "classification_cm"
    ]

    fig, ax = plt.subplots()

    image = ax.imshow(
        cm
    )

    ax.set_title(
        "Confusion Matrix"
    )

    ax.set_xlabel(
        "Predicted"
    )

    ax.set_ylabel(
        "Actual"
    )

    ax.set_xticks(
        [0, 1]
    )

    ax.set_yticks(
        [0, 1]
    )

    ax.set_xticklabels(
        ["Not Good", "Good"]
    )

    ax.set_yticklabels(
        ["Not Good", "Good"]
    )

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    fig.colorbar(
        image,
        ax=ax,
    )

    st.pyplot(
        fig,
        clear_figure=True,
    )

    # --------------------------------------------------------
    # Regression
    # --------------------------------------------------------

    st.subheader(
        "Regression Model Comparison"
    )

    regression_results = (
        models[
            "regression_results"
        ]
        .copy()
    )

    st.dataframe(
        regression_results.style.format(
            {
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "R2": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.success(
        "Best Regression Model: "
        + models[
            "regression_best_name"
        ]
    )

    # --------------------------------------------------------
    # Regression comparison chart
    # --------------------------------------------------------

    st.subheader(
        "Regression R² Comparison"
    )

    r2_chart = (
        regression_results
        .set_index("Model")[
            ["R2"]
        ]
    )

    st.bar_chart(
        r2_chart
    )

    # --------------------------------------------------------
    # Metrics explanation
    # --------------------------------------------------------

    st.subheader(
        "📚 Interview Explanation of Metrics"
    )

    metric_explanation = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
                "MAE",
                "RMSE",
                "R²",
            ],
            "Meaning": [
                "Overall percentage of correct classifications.",
                "Of predicted positive properties, how many are actually positive.",
                "Of actual positive properties, how many were detected.",
                "Harmonic mean of precision and recall.",
                "Measures how well the classifier separates two classes.",
                "Average absolute prediction error.",
                "Square root of average squared prediction error.",
                "Explains the proportion of target variance captured by the model.",
            ],
        }
    )

    st.dataframe(
        metric_explanation,
        use_container_width=True,
        hide_index=True,
    )
