import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def run_ml_efficacy_test(real_csv_path, synthetic_csv_path, target_column):
    """
    Implements the Train-Synthetic, Test-Real (TSTR) evaluation plan!
    """
    logger.info("="*50)
    logger.info("🚀 STARTING ML EFFICACY TEST (TSTR)")
    logger.info("="*50)

    # 1. Load Data
    real_data = pd.read_csv(real_csv_path)
    synthetic_data = pd.read_csv(synthetic_csv_path)

    # 2. Properly encode numeric and categorical columns
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    
    # Identify feature columns
    features = [c for c in real_data.columns if c != target_column]
    
    # Separate numeric and categorical features
    numeric_features = real_data[features].select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = real_data[features].select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

    # Create a preprocessor that scales numbers and one-hot encodes categories
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    real_y = real_data[target_column]
    synth_y = synthetic_data[target_column]

    # Fit the preprocessor strictly on the REAL data to establish the baseline baseline encoding
    real_X_encoded = preprocessor.fit_transform(real_data[features])
    
    # Transform the SYNTHETIC data using the exact same mapping
    synth_X_encoded = preprocessor.transform(synthetic_data[features])

    # 3. Split REAL data into Train and Test (80% / 20%)
    X_train_real, X_test_real, y_train_real, y_test_real = train_test_split(
        real_X_encoded, real_y, test_size=0.2, random_state=42
    )

    # ==========================================
    # TEST 1: TRAIN ON REAL, TEST ON REAL
    # ==========================================
    logger.info("\n[Test 1] Training on REAL data...")
    clf_real = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_real.fit(X_train_real, y_train_real)
    
    real_preds = clf_real.predict(X_test_real)
    real_accuracy = accuracy_score(y_test_real, real_preds) * 100
    
    logger.info(f"   ✅ Real Model Accuracy: {real_accuracy:.2f}%")

    # ==========================================
    # TEST 2: TRAIN ON SYNTHETIC, TEST ON REAL
    # ==========================================
    logger.info("\n[Test 2] Training on SYNTHETIC data...")
    clf_synth = RandomForestClassifier(n_estimators=100, random_state=42)
    # Train entirely on the fake data!
    clf_synth.fit(synth_X_encoded, synth_y)
    
    # Predict on the exact same REAL test set as Test 1
    synth_preds = clf_synth.predict(X_test_real)
    synth_accuracy = accuracy_score(y_test_real, synth_preds) * 100

    logger.info(f"   🤖 Synthetic Model Accuracy: {synth_accuracy:.2f}%")

    # ==========================================
    # RESULTS
    # ==========================================
    logger.info("\n" + "="*50)
    logger.info("📊 ML EFFICACY RESULTS")
    logger.info("="*50)
    difference = real_accuracy - synth_accuracy
    
    logger.info(f"Real Baseline Accuracy:  {real_accuracy:.2f}%")
    logger.info(f"Synthetic Accuracy:      {synth_accuracy:.2f}%")
    logger.info(f"Performance Gap:         {difference:.2f}%")
    
    if difference <= 5.0:
        logger.info("\n🏆 OUTSTANDING! The synthetic data is practically identical to real data for ML training!")
    elif difference <= 15.0:
        logger.info("\n👍 GOOD! The synthetic data retains enough signal to train viable ML models.")
    else:
        logger.info("\n⚠️ WARNING: The synthetic data dropping too much ML signal. Consider increasing CTGAN epochs.")

if __name__ == "__main__":
    # Example Usage: Replace with your actual files and target column!
    run_ml_efficacy_test(
        real_csv_path="storage/uploads/Heart_Disease_Prediction.csv",
        synthetic_csv_path="storage/outputs/synthetic_Heart_Disease_Prediction.csv",
        target_column="Heart Disease"  # The column you want the ML model to predict
    )
    print("Please edit the script at the bottom to point to your specific CSV files and target column.")
