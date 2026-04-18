import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def get_real_dataset():
    """Loads the built-in breast cancer dataset into a Pandas DataFrame."""
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df

def train_and_evaluate(X_train, y_train, X_test, y_test, model_name="Model"):
    """Trains a Random Forest model and evaluates it on the provided test set."""
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    predictions = clf.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"--- {model_name} Results ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions))
    print("-" * 30 + "\n")
    return clf, accuracy

# ==========================================
# 1. LOAD AND STORE THE REAL DATA
# ==========================================

# Load real data
real_df = get_real_dataset()

# Store the real data to a CSV file for your synthetic generator
output_filename = 'real_training_data.csv'
real_df.to_csv(output_filename, index=False)
print(f"Successfully saved real dataset to: {output_filename}\n")

# ==========================================
# 2. ESTABLISH THE REAL DATA BASELINE (TRTR)
# ==========================================

# Split into Real Train and Real Test (Holdout)
X_real = real_df.drop('target', axis=1)
y_real = real_df['target']

X_train_real, X_test_real, y_train_real, y_test_real = train_test_split(
    X_real, y_real, test_size=0.2, random_state=42, stratify=y_real
)

print("Training Baseline Model on REAL Data...")
model_real, acc_real = train_and_evaluate(
    X_train_real, y_train_real, 
    X_test_real, y_test_real, 
    model_name="TRTR (Train Real, Test Real)"
)

# ==========================================
# 3. EVALUATE YOUR SYNTHETIC DATA (TSTR)
# ==========================================

try:
    # Once your system generates the synthetic data, load it here!
    # Make sure your system outputs a file named 'my_synthetic_data.csv' 
    # or change the filename below to match yours.
    
    synthetic_filepath = 'storage/outputs/synthetic_real_training_data.csv' 
    print(f"Attempting to load Synthetic Data from: {synthetic_filepath}...")
    
    synthetic_df = pd.read_csv(synthetic_filepath)
    
    X_train_synth = synthetic_df.drop('target', axis=1)
    y_train_synth = synthetic_df['target']
    
    # Train on SYNTHETIC, Test on REAL
    print("Training Evaluation Model on SYNTHETIC Data...")
    model_synth, acc_synth = train_and_evaluate(
        X_train_synth, y_train_synth, 
        X_test_real, y_test_real, # Testing on the REAL holdout set
        model_name="TSTR (Train Synthetic, Test Real)"
    )
    
    # Compare Results
    utility_score = (acc_synth / acc_real) * 100
    print(f"Synthetic Data ML Utility Score: {utility_score:.2f}%")
    print("(100% means the synthetic data trains a model exactly as well as the real data)")

except FileNotFoundError:
    print(f"\n[!] Could not find '{synthetic_filepath}'.")
    print("Please run your synthetic data generator on 'real_training_data.csv',")
    print(f"save the output as '{synthetic_filepath}', and run this script again.")