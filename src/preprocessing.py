import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def split_data(df):
    X = df.drop('Churn', axis=1)
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    X_train_val, X_test,y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_pipeline(X_train, X_val, X_test):
    # Encoding
    X_train = pd.get_dummies(X_train, drop_first=True, dtype=int)
    X_val = pd.get_dummies(X_val, drop_first=True, dtype=int)
    X_test = pd.get_dummies(X_test, drop_first=True, dtype=int)
    
    # Scaling
    scaler = StandardScaler()
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols] = scaler.transform(X_val[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    
    return X_train, X_val, X_test,scaler
