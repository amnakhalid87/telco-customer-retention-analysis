from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Telco Churn Prediction API")

model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

class CustomerInput(BaseModel):
    SeniorCitizen: int
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    Partner_Yes: int
    Dependents_Yes: int
    MultipleLines_No_phone_service: int
    MultipleLines_Yes: int
    InternetService_Fiber_optic: int
    InternetService_No: int
    OnlineSecurity_No_internet_service: int
    OnlineSecurity_Yes: int
    OnlineBackup_No_internet_service: int
    OnlineBackup_Yes: int
    DeviceProtection_No_internet_service: int
    DeviceProtection_Yes: int
    TechSupport_No_internet_service: int
    TechSupport_Yes: int
    StreamingTV_No_internet_service: int
    StreamingTV_Yes: int
    StreamingMovies_No_internet_service: int
    StreamingMovies_Yes: int
    Contract_One_year: int
    Contract_Two_year: int
    PaperlessBilling_Yes: int
    PaymentMethod_Credit_card_automatic: int
    PaymentMethod_Electronic_check: int
    PaymentMethod_Mailed_check: int

@app.get("/")
def home():
    return {"message": "API is online"}

@app.post("/predict")
def predict(data: CustomerInput):
    input_dict = data.model_dump()    
    column_mapping = {
        "MultipleLines_No_phone_service": "MultipleLines_No phone service",
        "InternetService_Fiber_optic": "InternetService_Fiber optic",
        "OnlineSecurity_No_internet_service": "OnlineSecurity_No internet service",
        "OnlineBackup_No_internet_service": "OnlineBackup_No internet service",
        "DeviceProtection_No_internet_service": "DeviceProtection_No internet service",
        "TechSupport_No_internet_service": "TechSupport_No internet service",
        "StreamingTV_No_internet_service": "StreamingTV_No internet service",
        "StreamingMovies_No_internet_service": "StreamingMovies_No internet service",
        "Contract_One_year": "Contract_One year",
        "Contract_Two_year": "Contract_Two year",
        "PaymentMethod_Credit_card_automatic": "PaymentMethod_Credit card (automatic)",
        "PaymentMethod_Electronic_check": "PaymentMethod_Electronic check",
        "PaymentMethod_Mailed_check": "PaymentMethod_Mailed check"
    }
    
    final_input = {column_mapping.get(k, k): v for k, v in input_dict.items()}
    df_input = pd.DataFrame([final_input])
    
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df_input[num_cols] = scaler.transform(df_input[num_cols])
    
    df_input = df_input[model.feature_names_in_]
    
    prediction = int(model.predict(df_input)[0])
    probability = float(model.predict_proba(df_input)[0][1])
    
    return {
        "Churn": "Yes" if prediction == 1 else "No",
        "Churn_Probability": round(probability, 4)
    }
