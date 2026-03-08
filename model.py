import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

df = pd.read_csv("listings.csv")

df.columns = [c.strip() for c in df.columns]

if "price" not in df.columns:
    raise ValueError("The dataset must contain a 'price' column.")

def parse_price(series):
    return (
        series.astype(str)
        .str.replace(r"[$,]", "", regex=True)
        .replace("nan", np.nan)
        .astype(float)
    )

df["price"] = parse_price(df["price"])
df = df[df["price"].notna()].copy()
df = df[(df["price"] > 10) & (df["price"] < 2000)].copy()

for col in ["weekly_price", "monthly_price", "security_deposit", "cleaning_fee", "extra_people"]:
    if col in df.columns:
        df[col] = parse_price(df[col])

if "amenities" in df.columns:
    cleaned = df["amenities"].fillna("").astype(str).str.strip("{}")
    df["amenities_count"] = cleaned.str.count(",") + np.where(cleaned.eq(""), 0, 1)
    df.loc[cleaned.eq(""), "amenities_count"] = 0

for col in ["host_since", "first_review", "last_review"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

if "host_since" in df.columns:
    df["host_tenure_days"] = (pd.Timestamp.today().normalize() - df["host_since"]).dt.days

if "first_review" in df.columns and "last_review" in df.columns:
    df["review_active_days"] = (df["last_review"] - df["first_review"]).dt.days

boolean_like_cols = [
    "host_is_superhost",
    "host_has_profile_pic",
    "host_identity_verified",
    "instant_bookable",
    "is_business_travel_ready"
]

for col in boolean_like_cols:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.lower()
            .map({"t": 1, "f": 0, "true": 1, "false": 0})
        )

candidate_features = [
    "host_response_rate",
    "host_acceptance_rate",
    "host_is_superhost",
    "host_listings_count",
    "host_total_listings_count",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "zipcode",
    "latitude",
    "longitude",
    "property_type",
    "room_type",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "bed_type",
    "amenities_count",
    "square_feet",
    "guests_included",
    "minimum_nights",
    "maximum_nights",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
    "instant_bookable",
    "cancellation_policy",
    "cleaning_fee",
    "extra_people",
    "host_tenure_days",
    "review_active_days"
]

existing_features = [c for c in candidate_features if c in df.columns]

if len(existing_features) == 0:
    raise ValueError("None of the expected feature columns were found in the dataset.")

X = df[existing_features].copy()
y = np.log1p(df["price"])

for col in ["host_response_rate", "host_acceptance_rate"]:
    if col in X.columns:
        X[col] = (
            X[col].astype(str)
            .str.replace("%", "", regex=False)
            .replace("nan", np.nan)
            .astype(float)
        )

numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

numeric_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_preprocessor, numeric_cols),
        ("cat", categorical_preprocessor, categorical_cols)
    ]
)

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

hgb_numeric_cols = numeric_cols.copy()
X_hgb = X[hgb_numeric_cols].copy()

X_train_hgb, X_test_hgb, y_train_hgb, y_test_hgb = train_test_split(
    X_hgb, y, test_size=0.2, random_state=42
)

hgb_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=8,
            random_state=42
        ))
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf_model.fit(X_train, y_train)
rf_pred_log = rf_model.predict(X_test)
rf_pred = np.expm1(rf_pred_log)
y_test_actual = np.expm1(y_test)

print("Random Forest Results")
print("MAE:", round(mean_absolute_error(y_test_actual, rf_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test_actual, rf_pred)), 2))
print("R2:", round(r2_score(y_test_actual, rf_pred), 4))

if len(hgb_numeric_cols) >= 3:
    hgb_pipeline.fit(X_train_hgb, y_train_hgb)
    hgb_pred_log = hgb_pipeline.predict(X_test_hgb)
    hgb_pred = np.expm1(hgb_pred_log)
    y_test_hgb_actual = np.expm1(y_test_hgb)

    print("\nHistGradientBoosting Results")
    print("MAE:", round(mean_absolute_error(y_test_hgb_actual, hgb_pred), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test_hgb_actual, hgb_pred)), 2))
    print("R2:", round(r2_score(y_test_hgb_actual, hgb_pred), 4))

rf_fitted_model = rf_model.named_steps["model"]
rf_feature_names = rf_model.named_steps["preprocessor"].get_feature_names_out()
feature_importance = pd.DataFrame({
    "feature": rf_feature_names,
    "importance": rf_fitted_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 20 Random Forest Features")
print(feature_importance.head(20).to_string(index=False))
