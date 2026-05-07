import os
import joblib
from sklearn.metrics import roc_auc_score # Ye import add karein
from src.ingestion import load_data
from src.preprocessing import split_data, preprocess_pipeline
from src.training import train_final_model

def run_pipeline():
    DATA_PATH = 'data/Telco_Customer_churn.csv'
    MODEL_PATH = 'models/best_model.pkl'
    

    df = load_data(DATA_PATH)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    X_train_proc, X_val_proc, X_test_proc , scaler = preprocess_pipeline(X_train, X_val, X_test)
    
    # Model Training and Saving
    model, val_auc = train_final_model(X_train_proc, y_train, X_val_proc, y_val)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, 'models/scaler.pkl')
    test_probs = model.predict_proba(X_test_proc)[:, 1]
    test_auc = roc_auc_score(y_test, test_probs)
    
    print(f" Pipeline Complete. Validation AUC: {val_auc:.4f}")
    print(f"Final Test AUC: {test_auc:.4f}")

if __name__ == "__main__":
    run_pipeline()

