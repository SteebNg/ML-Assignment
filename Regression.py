import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings("ignore")

# Set style for visualizations
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")

print("=" * 70)
print("SALARY PREDICTION REGRESSION PROJECT")
print("=" * 70)

# ============================================================================
# 1. LOAD AND EXPLORE DATA
# ============================================================================
print("\n1. LOADING DATA...")
print("-" * 70)

# Load the data
df = pd.read_csv("Salary_Data.csv")

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nData types:")
print(df.dtypes)
print(f"\nBasic statistics:")
print(df.describe())

# ============================================================================
# 2. DATA CLEANING
# ============================================================================
print("\n" + "=" * 70)
print("2. DATA CLEANING")
print("=" * 70)

# Check for missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Handle missing values by replacing with median (for numeric) or mode (for categorical)
for column in df.columns:
    if df[column].dtype in ["int64", "float64"]:
        # For numeric columns, fill with median
        median_value = df[column].median()
        df[column].fillna(median_value, inplace=True)
        print(f"Filled {column} missing values with median: {median_value}")
    else:
        # For categorical columns, fill with mode
        if df[column].isnull().any():
            mode_value = df[column].mode()[0] if not df[column].mode().empty else "Unknown"
            df[column].fillna(mode_value, inplace=True)
            print(f"Filled {column} missing values with mode: {mode_value}")

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ============================================================================
# 3. HANDLE OUTLIERS (Without removing data)
# ============================================================================
print("\n" + "=" * 70)
print("3. OUTLIER MANAGEMENT (Winsorization)")
print("=" * 70)


# Identify outliers using IQR method and apply Winsorization
def winsorize_outliers(df, column, limits=(0.05, 0.05)):
    """Replace outliers with threshold values instead of removing them"""
    lower_limit = df[column].quantile(limits[0])
    upper_limit = df[column].quantile(1 - limits[1])

    outliers_count = ((df[column] < lower_limit) | (df[column] > upper_limit)).sum()

    # Cap outliers at the limits
    df[column] = df[column].clip(lower=lower_limit, upper=upper_limit)

    return outliers_count


# Apply winsorization to numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns
print("\nApplying Winsorization (capping outliers at 5th and 95th percentiles):")

for col in numeric_cols:
    outliers = winsorize_outliers(df, col)
    if outliers > 0:
        print(f"  {col}: {outliers} outliers capped")

# ============================================================================
# 4. FEATURE ENGINEERING
# ============================================================================
print("\n" + "=" * 70)
print("4. FEATURE ENGINEERING")
print("=" * 70)

# Create a copy for modeling
df_model = df.copy()

# Encode categorical variables
label_encoders = {}
categorical_cols = df_model.select_dtypes(include=["object"]).columns

print("\nEncoding categorical variables:")
for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    label_encoders[col] = le
    print(f"  {col}: {len(le.classes_)} unique categories")

# Create interaction features
df_model["Experience_Age_Ratio"] = df_model["Years of Experience"] / (df_model["Age"] + 1)
df_model["Education_Experience"] = df_model["Education Level"] * df_model["Years of Experience"]

print("\nCreated interaction features:")
print("  - Experience_Age_Ratio")
print("  - Education_Experience")

# ============================================================================
# 5. HANDLE IMBALANCED DATA
# ============================================================================
print("\n" + "=" * 70)
print("5. MANAGING DATA IMBALANCE")
print("=" * 70)

# Check salary distribution
salary_bins = pd.cut(df_model["Salary"], bins=5)
print("\nSalary distribution across bins:")
print(salary_bins.value_counts().sort_index())

# Calculate imbalance ratio
bin_counts = salary_bins.value_counts()
imbalance_ratio = bin_counts.max() / bin_counts.min()
print(f"\nImbalance ratio: {imbalance_ratio:.2f}")

# Prepare features and target
X = df_model.drop("Salary", axis=1)
y = df_model["Salary"]

# Create salary bins for stratification
y_binned = pd.cut(y, bins=5, labels=False)

# Use stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y_binned
)

print(f"\nTrain set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Check distribution in train and test sets
train_bins = pd.cut(y_train, bins=5).value_counts().sort_index()
test_bins = pd.cut(y_test, bins=5).value_counts().sort_index()

print("\nTrain set distribution:")
print(train_bins)
print("\nTest set distribution:")
print(test_bins)

# ============================================================================
# 6. FEATURE SCALING
# ============================================================================
print("\n" + "=" * 70)
print("6. FEATURE SCALING")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Features scaled using StandardScaler")
print(f"Feature means after scaling (train): {X_train_scaled.mean(axis=0)[:5]}")
print(f"Feature std after scaling (train): {X_train_scaled.std(axis=0)[:5]}")

# ============================================================================
# 7. MODEL 1: LINEAR REGRESSION
# ============================================================================
print("\n" + "=" * 70)
print("7. MODEL 1: LINEAR REGRESSION")
print("=" * 70)

# Train baseline linear regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Predictions
y_pred_lr_train = lr_model.predict(X_train_scaled)
y_pred_lr_test = lr_model.predict(X_test_scaled)

# Evaluation
lr_train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_lr_train))
lr_test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr_test))
lr_train_r2 = r2_score(y_train, y_pred_lr_train)
lr_test_r2 = r2_score(y_test, y_pred_lr_test)
lr_test_mae = mean_absolute_error(y_test, y_pred_lr_test)

print("\nBaseline Performance:")
print(f"  Train RMSE: {lr_train_rmse:,.2f}")
print(f"  Test RMSE: {lr_test_rmse:,.2f}")
print(f"  Train R²: {lr_train_r2:.4f}")
print(f"  Test R²: {lr_test_r2:.4f}")
print(f"  Test MAE: {lr_test_mae:,.2f}")

# Cross-validation
cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train,
                               cv=5, scoring="r2")
print(f"\n5-Fold CV R² Score: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})")

# ============================================================================
# 8. MODEL 2: RIDGE REGRESSION (Regularized Linear Regression)
# ============================================================================
print("\n" + "=" * 70)
print("8. MODEL 2: RIDGE REGRESSION")
print("=" * 70)

# Train baseline Ridge regression
ridge_model = Ridge(random_state=42)
ridge_model.fit(X_train_scaled, y_train)

# Predictions
y_pred_ridge_train = ridge_model.predict(X_train_scaled)
y_pred_ridge_test = ridge_model.predict(X_test_scaled)

# Evaluation
ridge_train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_ridge_train))
ridge_test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_ridge_test))
ridge_train_r2 = r2_score(y_train, y_pred_ridge_train)
ridge_test_r2 = r2_score(y_test, y_pred_ridge_test)
ridge_test_mae = mean_absolute_error(y_test, y_pred_ridge_test)

print("\nBaseline Performance:")
print(f"  Train RMSE: {ridge_train_rmse:,.2f}")
print(f"  Test RMSE: {ridge_test_rmse:,.2f}")
print(f"  Train R²: {ridge_train_r2:.4f}")
print(f"  Test R²: {ridge_test_r2:.4f}")
print(f"  Test MAE: {ridge_test_mae:,.2f}")

# Cross-validation
cv_scores_ridge = cross_val_score(ridge_model, X_train_scaled, y_train,
                                  cv=5, scoring="r2")
print(f"\n5-Fold CV R² Score: {cv_scores_ridge.mean():.4f} (+/- {cv_scores_ridge.std():.4f})")

# ============================================================================
# 9. Tuning - Linear Regression (Polynomial Features)
# ============================================================================
print("\n" + "=" * 70)
print("9. TUNING MODEL 1: LINEAR REGRESSION")
print("=" * 70)

# Create polynomial features pipeline
poly_pipeline = Pipeline([
    ("poly", PolynomialFeatures()),
    ("linear", LinearRegression())
])

# grid
param_grid_poly = {
    "poly__degree": [1, 2],
    "poly__include_bias": [True, False]
}

# Grid search
print("\nPerforming Grid Search...")
grid_search_lr = GridSearchCV(
    poly_pipeline, param_grid_poly, cv=5,
    scoring="r2", n_jobs=-1, verbose=0
)
grid_search_lr.fit(X_train_scaled, y_train)

print(f"\nBest parameters: {grid_search_lr.best_params_}")
print(f"Best CV R² score: {grid_search_lr.best_score_:.4f}")

y_pred_lr_tuned_train = grid_search_lr.predict(X_train_scaled)
y_pred_lr_tuned_test = grid_search_lr.predict(X_test_scaled)

# Evaluation
lr_tuned_train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_lr_tuned_train))
lr_tuned_test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr_tuned_test))
lr_tuned_train_r2 = r2_score(y_train, y_pred_lr_tuned_train)
lr_tuned_test_r2 = r2_score(y_test, y_pred_lr_tuned_test)
lr_tuned_test_mae = mean_absolute_error(y_test, y_pred_lr_tuned_test)

print("\nTuned Model Performance:")
print(f"  Train RMSE: {lr_tuned_train_rmse:,.2f}")
print(f"  Test RMSE: {lr_tuned_test_rmse:,.2f}")
print(f"  Train R²: {lr_tuned_train_r2:.4f}")
print(f"  Test R²: {lr_tuned_test_r2:.4f}")
print(f"  Test MAE: {lr_tuned_test_mae:,.2f}")

# ============================================================================
# 10. TUNING - Ridge Regression
# ============================================================================
print("\n" + "=" * 70)
print("10. TUNING MODEL 2: RIDGE REGRESSION")
print("=" * 70)

# grid
param_grid_ridge = {
    "alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
    "solver": ["auto", "svd", "cholesky"]
}

# Grid search
print("\nPerforming Grid Search...")
grid_search_ridge = GridSearchCV(
    Ridge(random_state=42), param_grid_ridge, cv=5,
    scoring="r2", n_jobs=-1, verbose=0
)
grid_search_ridge.fit(X_train_scaled, y_train)

print(f"\nBest parameters: {grid_search_ridge.best_params_}")
print(f"Best CV R² score: {grid_search_ridge.best_score_:.4f}")

# Best model predictions
y_pred_ridge_tuned_train = grid_search_ridge.predict(X_train_scaled)
y_pred_ridge_tuned_test = grid_search_ridge.predict(X_test_scaled)

# Evaluation
ridge_tuned_train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_ridge_tuned_train))
ridge_tuned_test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_ridge_tuned_test))
ridge_tuned_train_r2 = r2_score(y_train, y_pred_ridge_tuned_train)
ridge_tuned_test_r2 = r2_score(y_test, y_pred_ridge_tuned_test)
ridge_tuned_test_mae = mean_absolute_error(y_test, y_pred_ridge_tuned_test)

print("\nTuned Model Performance:")
print(f"  Train RMSE: {ridge_tuned_train_rmse:,.2f}")
print(f"  Test RMSE: {ridge_tuned_test_rmse:,.2f}")
print(f"  Train R²: {ridge_tuned_train_r2:.4f}")
print(f"  Test R²: {ridge_tuned_test_r2:.4f}")
print(f"  Test MAE: {ridge_tuned_test_mae:,.2f}")

# ============================================================================
# 11. MODEL COMPARISON
# ============================================================================
print("\n" + "=" * 70)
print("11. FINAL MODEL COMPARISON")
print("=" * 70)

# Create comparison dataframe
comparison_data = {
    "Model": [
        "Linear Regression (Baseline)",
        "Linear Regression (Tuned)",
        "Ridge Regression (Baseline)",
        "Ridge Regression (Tuned)"
    ],
    "Test RMSE": [
        lr_test_rmse,
        lr_tuned_test_rmse,
        ridge_test_rmse,
        ridge_tuned_test_rmse
    ],
    "Test R²": [
        lr_test_r2,
        lr_tuned_test_r2,
        ridge_test_r2,
        ridge_tuned_test_r2
    ],
    "Test MAE": [
        lr_test_mae,
        lr_tuned_test_mae,
        ridge_test_mae,
        ridge_tuned_test_mae
    ]
}

comparison_df = pd.DataFrame(comparison_data)
print("\n" + comparison_df.to_string(index=False))

# Find best model
best_model_idx = comparison_df["Test R²"].idxmax()
best_model_name = comparison_df.loc[best_model_idx, "Model"]

print(f"\n{"=" * 70}")
print(f"BEST MODEL: {best_model_name}")
print(f"{"=" * 70}")
print(f"Test R²: {comparison_df.loc[best_model_idx, "Test R²"]:.4f}")
print(f"Test RMSE: {comparison_df.loc[best_model_idx, "Test RMSE"]:,.2f}")
print(f"Test MAE: {comparison_df.loc[best_model_idx, "Test MAE"]:,.2f}")

# ============================================================================
# 12. VISUALIZATIONS
# ============================================================================
print("\n" + "=" * 70)
print("12. GENERATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Salary Prediction Model Analysis", fontsize=16, fontweight="bold")

# Plot 1: Actual vs Predicted (Best Model)
ax1 = axes[0, 0]
if best_model_idx <= 1:
    y_pred_best = y_pred_lr_tuned_test if best_model_idx == 1 else y_pred_lr_test
else:
    y_pred_best = y_pred_ridge_tuned_test if best_model_idx == 3 else y_pred_ridge_test

ax1.scatter(y_test, y_pred_best, alpha=0.5, edgecolors="k")
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         "r--", lw=2, label="Perfect Prediction")
ax1.set_xlabel("Actual Salary")
ax1.set_ylabel("Predicted Salary")
ax1.set_title(f"Actual vs Predicted: {best_model_name}")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Residuals Plot
ax2 = axes[0, 1]
residuals = y_test - y_pred_best
ax2.scatter(y_pred_best, residuals, alpha=0.5, edgecolors="k")
ax2.axhline(y=0, color="r", linestyle="--", lw=2)
ax2.set_xlabel("Predicted Salary")
ax2.set_ylabel("Difference between Y and Y^")
ax2.set_title("Difference Plot")
ax2.grid(True, alpha=0.3)

# Plot 3: Model Comparison (R²)
ax3 = axes[0, 2]
bars = ax3.bar(range(len(comparison_df)), comparison_df["Test R²"],
               color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
ax3.set_xticks(range(len(comparison_df)))
ax3.set_xticklabels(["LR", "LR-Tuned", "Ridge", "Ridge-Tuned"], rotation=45)
ax3.set_ylabel("R² Score")
ax3.set_title("Model Comparison (R²)")
ax3.set_ylim([min(comparison_df["Test R²"]) * 0.95, max(comparison_df["Test R²"]) * 1.02])
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2., height,
             f"{height:.3f}", ha="center", va="bottom", fontsize=9)
ax3.grid(True, alpha=0.3, axis="y")

# Plot 4: Model Comparison (RMSE)
ax4 = axes[1, 0]
bars = ax4.bar(range(len(comparison_df)), comparison_df["Test RMSE"],
               color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
ax4.set_xticks(range(len(comparison_df)))
ax4.set_xticklabels(["LR", "LR-Tuned", "Ridge", "Ridge-Tuned"], rotation=45)
ax4.set_ylabel("RMSE ()")
ax4.set_title("Model Comparison (RMSE)")
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width() / 2., height,
             f"{height:,.0f}", ha="center", va="bottom", fontsize=9)
ax4.grid(True, alpha=0.3, axis="y")

# Plot 5: Distribution of Residuals
ax5 = axes[1, 1]
ax5.hist(residuals, bins=30, edgecolor="black", alpha=0.7)
ax5.axvline(x=0, color="r", linestyle="--", lw=2)
ax5.set_xlabel("Residuals")
ax5.set_ylabel("Frequency")
ax5.set_title("Distribution of Errors (Between Y and Y^)")
ax5.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)
