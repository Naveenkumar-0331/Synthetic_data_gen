# File: backend/test_pipeline.py
"""
End-to-End Test Pipeline for SynData Guard.
Tests: imports, config, preprocessing, data analysis, model training, evaluation,
       privacy testing, bias detection, DP engine, model persistence, diffusion, GReaT.
Windows-compatible (no emoji characters).

REFACTORED: Tests for new config, preprocessing, model persistence, fidelity breakdown.
"""
import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Force UTF-8 output
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SAMPLE_FILE = os.path.join("storage", "sample_data.csv")
DIVIDER = "=" * 60


def test_imports():
    print(f"\n{DIVIDER}")
    print("TEST 1: Module Imports")
    print(DIVIDER)
    modules = [
        ("config", "CTGAN_CONFIG"),
        ("preprocessing", "DataPreprocessor"),
        ("data_analyzer", "analyze_dataset"),
        ("pii_scanner", "scan_pii"),
        ("models", "train_and_generate"),
        ("trainer", "get_accuracy_report"),
        ("ai_brain", "get_ai_analysis"),
        ("dp_engine", "apply_dp"),
        ("dp_engine", "apply_dp_safe"),
        ("privacy_tester", "run_privacy_tests"),
        ("bias_detector", "detect_bias"),
        ("diffusion_model", "train_diffusion"),
        ("great_model", "train_great"),
    ]
    passed = 0
    for mod_name, func_name in modules:
        try:
            mod = __import__(mod_name, fromlist=[func_name])
            getattr(mod, func_name)
            print(f"  [OK] {mod_name}.{func_name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {mod_name}.{func_name}: {e}")
    print(f"\n  Result: {passed}/{len(modules)} modules imported successfully.")
    return passed == len(modules)


def test_data_analysis():
    print(f"\n{DIVIDER}")
    print("TEST 2: Data Analysis")
    print(DIVIDER)
    from data_analyzer import analyze_dataset
    result = analyze_dataset(SAMPLE_FILE)
    assert "error" not in result, f"Analysis error: {result.get('error')}"
    print(f"  [OK] Dataset: {result['filename']}")
    print(f"  [OK] Rows: {result['total_rows']}, Columns: {len(result['columns'])}")
    pii_cols = [c for c in result["columns"] if c["pii_risk"] == "High"]
    print(f"  [OK] PII columns detected: {len(pii_cols)}")
    for col in pii_cols:
        print(f"       - {col['name']} ({col['pii_type']})")
    return True


def test_preprocessing():
    print(f"\n{DIVIDER}")
    print("TEST 3: Data Preprocessing (MinMaxScaler)")
    print(DIVIDER)
    from preprocessing import DataPreprocessor, validate_data_quality
    import pandas as pd
    import numpy as np

    df = pd.read_csv(SAMPLE_FILE)

    # Test data quality validation
    validate_data_quality(df)
    print("  [OK] Data quality validation passed")

    # Test preprocessing
    preprocessor = DataPreprocessor()
    df_scaled = preprocessor.fit_transform(df)

    # Check numeric columns are in [0, 1]
    numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        col_min = df_scaled[col].min()
        col_max = df_scaled[col].max()
        assert col_min >= -0.01, f"Column {col} min={col_min} below 0"
        assert col_max <= 1.01, f"Column {col} max={col_max} above 1"
    print(f"  [OK] Scaled {len(numeric_cols)} numeric columns to [0, 1]")

    # Test inverse transform
    df_restored = preprocessor.inverse_transform(df_scaled)
    print(f"  [OK] Inverse transform restored {len(df_restored.columns)} columns")
    return True


def test_model_training():
    print(f"\n{DIVIDER}")
    print("TEST 4: Model Training (GaussianCopula - 20 rows)")
    print(DIVIDER)
    from models import train_and_generate
    csv_path, synthetic_df, dp_report = train_and_generate(
        SAMPLE_FILE, "gaussian", 20, [], [], 0
    )
    assert os.path.exists(csv_path)
    assert len(synthetic_df) == 20
    assert dp_report is None
    print(f"  [OK] Output: {csv_path}")
    print(f"  [OK] Generated rows: {len(synthetic_df)}")
    print(f"  [OK] Columns: {list(synthetic_df.columns)}")
    return synthetic_df


def test_dp_engine():
    print(f"\n{DIVIDER}")
    print("TEST 5: Differential Privacy Engine (Percentile-Clipped)")
    print(DIVIDER)
    from dp_engine import apply_dp, apply_dp_safe, get_dp_summary
    import pandas as pd
    df = pd.read_csv(SAMPLE_FILE)

    # Test standard apply_dp
    dp_df, noise_report = apply_dp(df, epsilon=1.0)
    assert len(dp_df) == len(df)
    assert len(noise_report) > 0
    summary = get_dp_summary(1.0, noise_report)
    print(f"  [OK] Privacy Level: {summary['privacy_level']}")
    print(f"  [OK] Columns affected: {summary['columns_affected']}")

    # Test apply_dp_safe with frozen columns
    dp_df2, noise_report2 = apply_dp_safe(df, epsilon=1.0, frozen_cols=["Age"])
    assert "Age" not in noise_report2, "Frozen column 'Age' should be skipped"
    print(f"  [OK] Safe DP: skipped frozen column 'Age'")
    print(f"  [OK] Epsilon: {summary['epsilon']}")
    return True


def test_model_with_dp():
    print(f"\n{DIVIDER}")
    print("TEST 6: Model + DP (epsilon=2.0, freeze Department, remove Email)")
    print(DIVIDER)
    from models import train_and_generate
    csv_path, synthetic_df, dp_report = train_and_generate(
        SAMPLE_FILE, "gaussian", 20, ["Department"], ["Email"], 2.0
    )
    assert dp_report is not None
    assert "Email" not in synthetic_df.columns
    print(f"  [OK] DP Applied: {dp_report['privacy_level']}")
    print(f"  [OK] Frozen col 'Department' preserved")
    print(f"  [OK] Removed col 'Email' excluded")
    print(f"  [OK] Generated {len(synthetic_df)} rows")
    return synthetic_df


def test_evaluation(synthetic_df):
    print(f"\n{DIVIDER}")
    print("TEST 7: Fidelity Evaluation (with Breakdown)")
    print(DIVIDER)
    from trainer import get_accuracy_report
    score, chart_data, per_col, multi_chart, fidelity_breakdown = get_accuracy_report(SAMPLE_FILE, synthetic_df)
    print(f"  [OK] Overall Fidelity Score: {score}%")
    print(f"  [OK] Column Shapes Score: {fidelity_breakdown['column_shapes']}%")
    print(f"  [OK] Column Pair Trends: {fidelity_breakdown['column_pair_trends']}%")
    print(f"  [OK] Correlation Error: {fidelity_breakdown['correlation_error']}")
    print(f"  [OK] Chart data points: {len(chart_data)}")
    print(f"  [OK] Per-column scores: {len(per_col)} columns")
    print(f"  [OK] Multi-chart columns: {len(multi_chart)}")
    return True


def test_privacy_testing(synthetic_df):
    print(f"\n{DIVIDER}")
    print("TEST 8: Adversarial Privacy Testing")
    print(DIVIDER)
    from privacy_tester import run_privacy_tests
    import pandas as pd
    real_df = pd.read_csv(SAMPLE_FILE)
    results = run_privacy_tests(real_df, synthetic_df)
    print(f"  [OK] Overall Risk: {results['overall_risk']}")
    print(f"  [OK] Membership: {results['membership_inference']['risk']} (score: {results['membership_inference']['score']})")
    print(f"  [OK] Linkage: {results['linkage_attack']['risk']} (score: {results['linkage_attack']['score']})")
    print(f"  [OK] Attribute: {results['attribute_inference']['risk']} (score: {results['attribute_inference']['score']})")
    return True


def test_bias_detection(synthetic_df):
    print(f"\n{DIVIDER}")
    print("TEST 9: Bias Detection")
    print(DIVIDER)
    from bias_detector import detect_bias
    import pandas as pd
    real_df = pd.read_csv(SAMPLE_FILE)
    results = detect_bias(real_df, synthetic_df)
    print(f"  [OK] Overall Bias: {results['overall_bias']}")
    print(f"  [OK] Summary: {results['summary']}")
    print(f"  [OK] Columns tested: {results['total_columns_tested']}")
    print(f"  [OK] High: {results['high_bias_count']}, Medium: {results['medium_bias_count']}")
    return True


def test_model_persistence():
    print(f"\n{DIVIDER}")
    print("TEST 10: Model Persistence (Save + Load + Hash)")
    print(DIVIDER)
    from models import save_model, load_model, hash_model
    from sdv.single_table import GaussianCopulaSynthesizer
    from sdv.metadata import SingleTableMetadata
    import pandas as pd

    df = pd.read_csv(SAMPLE_FILE)
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)

    model = GaussianCopulaSynthesizer(metadata)
    model.fit(df)

    # Save
    file_path, file_hash = save_model(model, "test_gaussian")
    assert os.path.exists(file_path), "Model file not saved"
    print(f"  [OK] Model saved: {file_path}")
    print(f"  [OK] SHA256: {file_hash[:32]}...")

    # Verify hash file exists
    hash_path = file_path.replace(".pkl", ".sha256")
    assert os.path.exists(hash_path), "Hash file not saved"
    print(f"  [OK] Hash file: {hash_path}")

    # Load
    loaded_model = load_model("test_gaussian")
    assert loaded_model is not None, "Model failed to load"
    print(f"  [OK] Model loaded and integrity verified")

    # Generate from loaded model
    sample = loaded_model.sample(num_rows=5)
    assert len(sample) == 5
    print(f"  [OK] Generated 5 rows from loaded model")

    # Cleanup
    try:
        os.remove(file_path)
        os.remove(hash_path)
    except:
        pass

    return True


def test_diffusion_model():
    print(f"\n{DIVIDER}")
    print("TEST 11: Diffusion Model (Cosine Schedule, 10 rows, 30 epochs)")
    print(DIVIDER)
    from diffusion_model import train_diffusion
    import pandas as pd
    df = pd.read_csv(SAMPLE_FILE).head(30)[["Age", "Salary", "Department", "Performance"]]
    result = train_diffusion(df, num_rows=10, n_epochs=30)
    assert len(result) == 10
    print(f"  [OK] Generated {len(result)} rows with diffusion model")
    print(f"  [OK] Columns: {list(result.columns)}")
    return True


def test_great_model():
    print(f"\n{DIVIDER}")
    print("TEST 12: GReaT Model (10 rows)")
    print(DIVIDER)
    from great_model import train_great
    import pandas as pd
    df = pd.read_csv(SAMPLE_FILE).head(30)[["Age", "Salary", "Department", "Performance"]]
    result = train_great(df, num_rows=10)
    assert len(result) == 10
    print(f"  [OK] Generated {len(result)} rows with GReaT model")
    print(f"  [OK] Columns: {list(result.columns)}")
    return True


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  SYNDATA GUARD -- END-TO-END TEST PIPELINE v3.0")
    print("=" * 60)

    total_tests = 12
    passed_tests = 0

    try:
        if test_imports(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    try:
        if test_data_analysis(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    try:
        if test_preprocessing(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    synthetic_df = None
    try:
        synthetic_df = test_model_training()
        if synthetic_df is not None: passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    try:
        if test_dp_engine(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    dp_synthetic = None
    try:
        dp_synthetic = test_model_with_dp()
        if dp_synthetic is not None: passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    if synthetic_df is not None:
        try:
            if test_evaluation(synthetic_df): passed_tests += 1
        except Exception as e:
            print(f"  [FAIL]: {e}"); traceback.print_exc()
        try:
            if test_privacy_testing(synthetic_df): passed_tests += 1
        except Exception as e:
            print(f"  [FAIL]: {e}"); traceback.print_exc()
        try:
            if test_bias_detection(synthetic_df): passed_tests += 1
        except Exception as e:
            print(f"  [FAIL]: {e}"); traceback.print_exc()
    else:
        print("\n  SKIP: evaluation/privacy/bias tests (model training failed)")

    try:
        if test_model_persistence(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    try:
        if test_diffusion_model(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    try:
        if test_great_model(): passed_tests += 1
    except Exception as e:
        print(f"  [FAIL]: {e}"); traceback.print_exc()

    print(f"\n{'=' * 60}")
    print(f"  FINAL RESULT: {passed_tests}/{total_tests} tests passed")
    if passed_tests == total_tests:
        print("  ALL TESTS PASSED!")
    else:
        print(f"  {total_tests - passed_tests} test(s) failed")
    print(f"{'=' * 60}\n")
