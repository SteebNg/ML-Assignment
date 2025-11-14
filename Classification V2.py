import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import warnings

warnings.filterwarnings("ignore")

# Set style for visualizations
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 70)
print("GYM MEMBERS FITNESS PERFORMANCE CLASSIFICATION PROJECT")
print("=" * 70)

# ============================================================================
# 1. LOAD AND EXPLORE DATA
# ============================================================================
print("\n1. LOADING DATA...")
print("-" * 70)

# Load the data
df = pd.read_csv("gym_members_exercise_tracking.csv")

print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nData types:")
print(df.dtypes)
print(f"\nBasic statistics:")
print(df.describe())

# ============================================================================
# 2. CREATE TARGET VARIABLE
# ============================================================================
print("\n" + "=" * 70)
print("2. CREATING TARGET VARIABLE")
print("=" * 70)

# Create a performance score based on multiple factors
df["Performance_Score"] = (
        (df["Calories_Burned"] / df["Session_Duration (hours)"]) * 0.4 +
        (df["Workout_Frequency (days/week)"] / 5) * 100 * 0.3 +
        (df["Experience_Level"] / 3) * 100 * 0.3
)

# Classify into 3 categories based on performance score
df["Performance_Category"] = pd.cut(df["Performance_Score"],
                                    bins=3,
                                    labels=["Low", "Medium", "High"])

print("\nPerformance Category Distribution:")
print(df["Performance_Category"].value_counts())
print(f"\nPercentage distribution:")
print(df["Performance_Category"].value_counts(normalize=True) * 100)

# ============================================================================
# 3. DATA CLEANING
# ============================================================================
print("\n" + "=" * 70)
print("3. DATA CLEANING")
print("=" * 70)

# Check for missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Handle missing values
for column in df.columns:
    if df[column].dtype in ["int64", "float64"]:
        median_value = df[column].median()
        df[column].fillna(median_value, inplace=True)
    else:
        if df[column].isnull().any():
            mode_value = df[column].mode()[0] if not df[column].mode().empty else "Unknown"
            df[column].fillna(mode_value, inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ============================================================================
# 4. HANDLE OUTLIERS
# ============================================================================
print("\n" + "=" * 70)
print("4. OUTLIER MANAGEMENT")
print("=" * 70)


def winsorize_outliers(df, column, limits=(0.05, 0.05)):
    lower_limit = df[column].quantile(limits[0])
    upper_limit = df[column].quantile(1 - limits[1])

    outliers_count = ((df[column] < lower_limit) | (df[column] > upper_limit)).sum()

    df[column] = df[column].clip(lower=lower_limit, upper=upper_limit)

    return outliers_count


# Apply winsorization to numeric columns (excluding target)
numeric_cols = df.select_dtypes(include=[np.number]).columns
numeric_cols = [col for col in numeric_cols if col not in ["Performance_Score"]]

print("\nApplying Winsorization (capping outliers at 5th and 95th percentiles):")
for col in numeric_cols:
    outliers = winsorize_outliers(df, col)
    if outliers > 0:
        print(f"  {col}: {outliers} outliers capped")

# ============================================================================
# 5. FEATURE ENGINEERING
# ============================================================================
print("\n" + "=" * 70)
print("5. FEATURE ENGINEERING")
print("=" * 70)

# Create a copy for modeling
df_model = df.copy()

# Encode categorical variables
label_encoders = {}
categorical_cols = ["Gender", "Workout_Type"]

print("\nEncoding categorical variables:")
for col in categorical_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    label_encoders[col] = le
    print(f"  {col}: {len(le.classes_)} unique categories - {le.classes_}")

# Create interaction features
df_model["Calories_Per_Hour"] = df_model["Calories_Burned"] / df_model["Session_Duration (hours)"]
df_model["Experience_Frequency"] = df_model["Experience_Level"] * df_model["Workout_Frequency (days/week)"]
df_model["Intensity_Score"] = (df_model["Max_BPM"] + df_model["Avg_BPM"]) / 2
df_model["BMI_Category"] = pd.cut(df_model["BMI"], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3])

print("\nCreated interaction features:")
print("  - Calories_Per_Hour")
print("  - Experience_Frequency")
print("  - Intensity_Score")
print("  - BMI_Category")

# Encode target variable
target_encoder = LabelEncoder()
df_model["Performance_Category_Encoded"] = target_encoder.fit_transform(df_model["Performance_Category"])

print(f"\nTarget encoding: {dict(enumerate(target_encoder.classes_))}")

# ============================================================================
# 6. PREPARE DATA FOR MODELING
# ============================================================================
print("\n" + "=" * 70)
print("6. PREPARING DATA FOR MODELING")
print("=" * 70)

# Select features for modeling
features_to_drop = ["Performance_Score", "Performance_Category",
                    "Performance_Category_Encoded"]
X = df_model.drop(features_to_drop, axis=1)
y = df_model["Performance_Category_Encoded"]

print(f"\nFeatures used for modeling: {list(X.columns)}")
print(f"Number of features: {X.shape[1]}")

# Stratified split to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

print("\nClass distribution in train set:")
print(pd.Series(y_train).value_counts().sort_index())
print("\nClass distribution in test set:")
print(pd.Series(y_test).value_counts().sort_index())

# ============================================================================
# 7. FEATURE SCALING
# ============================================================================
print("\n" + "=" * 70)
print("7. FEATURE SCALING")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Features scaled using StandardScaler")
print(f"Feature means after scaling (train): {X_train_scaled.mean(axis=0)[:5]}")
print(f"Feature std after scaling (train): {X_train_scaled.std(axis=0)[:5]}")

# ============================================================================
# 8. MODEL 1: MLP (DEEP LEARNING)
# ============================================================================
print("\n" + "=" * 70)
print("8. MODEL 1: MLP (DEEP LEARNING)")
print("=" * 70)


# Build baseline MLP
def create_baseline_nn(input_dim, num_classes):
    model = keras.Sequential([
        layers.Dense(64, activation="relu", input_shape=(input_dim,)),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Create and train baseline model
nn_baseline = create_baseline_nn(X_train_scaled.shape[1], len(np.unique(y_train)))

print("\nBaseline MLP Architecture:")
nn_baseline.summary()

# Train with early stopping
early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

print("\nTraining baseline MLP...")
history_baseline = nn_baseline.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0
)

# Predictions
y_pred_nn_train = np.argmax(nn_baseline.predict(X_train_scaled, verbose=0), axis=1)
y_pred_nn_test = np.argmax(nn_baseline.predict(X_test_scaled, verbose=0), axis=1)

# Evaluation
nn_train_acc = accuracy_score(y_train, y_pred_nn_train)
nn_test_acc = accuracy_score(y_test, y_pred_nn_test)
nn_test_precision = precision_score(y_test, y_pred_nn_test, average="weighted")
nn_test_recall = recall_score(y_test, y_pred_nn_test, average="weighted")
nn_test_f1 = f1_score(y_test, y_pred_nn_test, average="weighted")

print("\nBaseline Performance:")
print(f"  Train Accuracy: {nn_train_acc:.4f}")
print(f"  Test Accuracy: {nn_test_acc:.4f}")
print(f"  Test Precision: {nn_test_precision:.4f}")
print(f"  Test Recall: {nn_test_recall:.4f}")
print(f"  Test F1-Score: {nn_test_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_nn_test,
                            target_names=target_encoder.classes_))

# ============================================================================
# 9. MODEL 2: LOGISTIC REGRESSION
# ============================================================================
print("\n" + "=" * 70)
print("9. MODEL 2: LOGISTIC REGRESSION")
print("=" * 70)

# Train baseline logistic regression
lr_model = LogisticRegression(random_state=42, max_iter=1000, multi_class="ovr")
lr_model.fit(X_train_scaled, y_train)

# Predictions
y_pred_lr_train = lr_model.predict(X_train_scaled)
y_pred_lr_test = lr_model.predict(X_test_scaled)

# Evaluation
lr_train_acc = accuracy_score(y_train, y_pred_lr_train)
lr_test_acc = accuracy_score(y_test, y_pred_lr_test)
lr_test_precision = precision_score(y_test, y_pred_lr_test, average="weighted")
lr_test_recall = recall_score(y_test, y_pred_lr_test, average="weighted")
lr_test_f1 = f1_score(y_test, y_pred_lr_test, average="weighted")

print("\nBaseline Performance:")
print(f"  Train Accuracy: {lr_train_acc:.4f}")
print(f"  Test Accuracy: {lr_test_acc:.4f}")
print(f"  Test Precision: {lr_test_precision:.4f}")
print(f"  Test Recall: {lr_test_recall:.4f}")
print(f"  Test F1-Score: {lr_test_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr_test,
                            target_names=target_encoder.classes_))

# Cross-validation
cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train,
                               cv=5, scoring="accuracy")
print(f"\n5-Fold CV Accuracy: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})")

# ============================================================================
# 10. TUNING - MLP
# ============================================================================
print("\n" + "=" * 70)
print("10. TUNING MODEL 1: MLP")
print("=" * 70)


# Build improved MLP
def create_tuned_nn(input_dim, num_classes):
    model = keras.Sequential([
        layers.Dense(128, activation="relu", input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Create and train tuned model
nn_tuned = create_tuned_nn(X_train_scaled.shape[1], len(np.unique(y_train)))

print("\nTuned MLP Architecture:")
nn_tuned.summary()

# Train with callbacks
early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.00001)

print("\nTraining tuned MLP...")
history_tuned = nn_tuned.fit(
    X_train_scaled, y_train,
    epochs=150,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=0
)

# Predictions
y_pred_nn_tuned_train = np.argmax(nn_tuned.predict(X_train_scaled, verbose=0), axis=1)
y_pred_nn_tuned_test = np.argmax(nn_tuned.predict(X_test_scaled, verbose=0), axis=1)

# Evaluation
nn_tuned_train_acc = accuracy_score(y_train, y_pred_nn_tuned_train)
nn_tuned_test_acc = accuracy_score(y_test, y_pred_nn_tuned_test)
nn_tuned_test_precision = precision_score(y_test, y_pred_nn_tuned_test, average="weighted")
nn_tuned_test_recall = recall_score(y_test, y_pred_nn_tuned_test, average="weighted")
nn_tuned_test_f1 = f1_score(y_test, y_pred_nn_tuned_test, average="weighted")

print("\nTuned Model Performance:")
print(f"  Train Accuracy: {nn_tuned_train_acc:.4f}")
print(f"  Test Accuracy: {nn_tuned_test_acc:.4f}")
print(f"  Test Precision: {nn_tuned_test_precision:.4f}")
print(f"  Test Recall: {nn_tuned_test_recall:.4f}")
print(f"  Test F1-Score: {nn_tuned_test_f1:.4f}")

# ============================================================================
# 11. TUNING - LOGISTIC REGRESSION
# ============================================================================
print("\n" + "=" * 70)
print("11. TUNING MODEL 2: LOGISTIC REGRESSION")
print("=" * 70)

# Parameter grid
param_grid_lr = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "penalty": ["l2"],
    "solver": ["lbfgs", "liblinear"]
}

# Grid search
print("\nPerforming Grid Search...")
grid_search_lr = GridSearchCV(
    LogisticRegression(random_state=42, max_iter=1000, multi_class="ovr"),
    param_grid_lr, cv=5, scoring="accuracy", n_jobs=-1, verbose=0
)
grid_search_lr.fit(X_train_scaled, y_train)

print(f"\nBest parameters: {grid_search_lr.best_params_}")
print(f"Best CV Accuracy: {grid_search_lr.best_score_:.4f}")

# Best model predictions
y_pred_lr_tuned_train = grid_search_lr.predict(X_train_scaled)
y_pred_lr_tuned_test = grid_search_lr.predict(X_test_scaled)

# Evaluation
lr_tuned_train_acc = accuracy_score(y_train, y_pred_lr_tuned_train)
lr_tuned_test_acc = accuracy_score(y_test, y_pred_lr_tuned_test)
lr_tuned_test_precision = precision_score(y_test, y_pred_lr_tuned_test, average="weighted")
lr_tuned_test_recall = recall_score(y_test, y_pred_lr_tuned_test, average="weighted")
lr_tuned_test_f1 = f1_score(y_test, y_pred_lr_tuned_test, average="weighted")

print("\nTuned Model Performance:")
print(f"  Train Accuracy: {lr_tuned_train_acc:.4f}")
print(f"  Test Accuracy: {lr_tuned_test_acc:.4f}")
print(f"  Test Precision: {lr_tuned_test_precision:.4f}")
print(f"  Test Recall: {lr_tuned_test_recall:.4f}")
print(f"  Test F1-Score: {lr_tuned_test_f1:.4f}")

# ============================================================================
# 12. MODEL COMPARISON
# ============================================================================
print("\n" + "=" * 70)
print("12. FINAL MODEL COMPARISON")
print("=" * 70)

# Create comparison dataframe
comparison_data = {
    "Model": [
        "MLP (Baseline)",
        "MLP (Tuned)",
        "Logistic Regression (Baseline)",
        "Logistic Regression (Tuned)"
    ],
    "Test Accuracy": [
        nn_test_acc,
        nn_tuned_test_acc,
        lr_test_acc,
        lr_tuned_test_acc
    ],
    "Test Precision": [
        nn_test_precision,
        nn_tuned_test_precision,
        lr_test_precision,
        lr_tuned_test_precision
    ],
    "Test Recall": [
        nn_test_recall,
        nn_tuned_test_recall,
        lr_test_recall,
        lr_tuned_test_recall
    ],
    "Test F1-Score": [
        nn_test_f1,
        nn_tuned_test_f1,
        lr_test_f1,
        lr_tuned_test_f1
    ]
}

comparison_df = pd.DataFrame(comparison_data)
print("\n" + comparison_df.to_string(index=False))

# Find best model
best_model_idx = comparison_df["Test Accuracy"].idxmax()
best_model_name = comparison_df.loc[best_model_idx, "Model"]

print(f"\n{"=" * 70}")
print(f"BEST MODEL: {best_model_name}")
print(f"{"=" * 70}")
print(f"Test Accuracy: {comparison_df.loc[best_model_idx, "Test Accuracy"]:.4f}")
print(f"Test Precision: {comparison_df.loc[best_model_idx, "Test Precision"]:.4f}")
print(f"Test Recall: {comparison_df.loc[best_model_idx, "Test Recall"]:.4f}")
print(f"Test F1-Score: {comparison_df.loc[best_model_idx, "Test F1-Score"]:.4f}")

# ============================================================================
# 13. VISUALIZATIONS
# ============================================================================
print("\n" + "=" * 70)
print("13. GENERATING VISUALIZATIONS")
print("=" * 70)

fig = plt.figure(figsize=(20, 12))

# Get best model predictions
if best_model_idx <= 1:
    y_pred_best = y_pred_nn_tuned_test if best_model_idx == 1 else y_pred_nn_test
else:
    y_pred_best = y_pred_lr_tuned_test if best_model_idx == 3 else y_pred_lr_test

# Plot 1: Confusion Matrix
ax1 = plt.subplot(2, 3, 1)
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_encoder.classes_,
            yticklabels=target_encoder.classes_)
ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")
ax1.set_title(f"Confusion Matrix: {best_model_name}")

# Plot 2: Model Comparison (Accuracy)
ax2 = plt.subplot(2, 3, 2)
bars = ax2.bar(range(len(comparison_df)), comparison_df["Test Accuracy"],
               color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
ax2.set_xticks(range(len(comparison_df)))
ax2.set_xticklabels(["NN", "NN-Tuned", "LR", "LR-Tuned"], rotation=45)
ax2.set_ylabel("Accuracy")
ax2.set_title("Model Comparison (Accuracy)")
ax2.set_ylim([min(comparison_df["Test Accuracy"]) * 0.95,
              max(comparison_df["Test Accuracy"]) * 1.02])
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2., height,
             f"{height:.3f}", ha="center", va="bottom", fontsize=9)
ax2.grid(True, alpha=0.3, axis="y")

# Plot 3: Model Comparison (F1-Score)
ax3 = plt.subplot(2, 3, 3)
bars = ax3.bar(range(len(comparison_df)), comparison_df["Test F1-Score"],
               color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
ax3.set_xticks(range(len(comparison_df)))
ax3.set_xticklabels(["NN", "NN-Tuned", "LR", "LR-Tuned"], rotation=45)
ax3.set_ylabel("F1-Score")
ax3.set_title("Model Comparison (F1-Score)")
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2., height,
             f"{height:.3f}", ha="center", va="bottom", fontsize=9)
ax3.grid(True, alpha=0.3, axis="y")

# Plot 4: Class Distribution
ax4 = plt.subplot(2, 3, 4)
class_counts = pd.Series(y_test).value_counts().sort_index()
ax4.bar(target_encoder.classes_, class_counts.values,
        color=["#1f77b4", "#ff7f0e", "#2ca02c"])
ax4.set_xlabel("Performance Category")
ax4.set_ylabel("Count")
ax4.set_title("Test Set Class Distribution")
for i, v in enumerate(class_counts.values):
    ax4.text(i, v, str(v), ha="center", va="bottom")
ax4.grid(True, alpha=0.3, axis="y")

# Plot 5: MLP Training History
ax5 = plt.subplot(2, 3, 5)
history = history_tuned if best_model_idx == 1 else history_baseline
ax5.plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
ax5.plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
ax5.set_xlabel("Epoch")
ax5.set_ylabel("Accuracy")
ax5.set_title("MLP Training History")
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 6: Precision-Recall-F1 Comparison
ax6 = plt.subplot(2, 3, 6)
metrics = ["Precision", "Recall", "F1-Score"]
best_model_metrics = [
    comparison_df.loc[best_model_idx, "Test Precision"],
    comparison_df.loc[best_model_idx, "Test Recall"],
    comparison_df.loc[best_model_idx, "Test F1-Score"]
]
bars = ax6.bar(metrics, best_model_metrics, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
ax6.set_ylabel("Score")
ax6.set_title(f"Best Model Metrics: {best_model_name}")
ax6.set_ylim([0, 1.1])
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width() / 2., height,
             f"{height:.3f}", ha="center", va="bottom")
ax6.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)