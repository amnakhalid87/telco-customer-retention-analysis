import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df.drop('customerID', axis=1, inplace=True)
    df.drop(['gender', 'PhoneService'], axis=1, inplace=True) # Insignificant ones
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    return df
