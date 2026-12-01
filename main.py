import joblib
import numpy as np
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field

app=FastAPI(title='Customer churn API',description='API service powered by FastAPI',version='1.0.0')
try:
    model=joblib.load('churn_model.pkl')
except Exception:
    model=None

class CustomerInput(BaseModel):
    tenure:int=Field(...,ge=1,le=120,description='Months with company',example=12)
    monthly_charges:float=Field(...,gt=0,description='Monthly bill amount',example=85.50)
    total_charges:float=Field(...,gt=0,description='Total spend amount',example=1026.00)

class PredictionOutput(BaseModel):
    churn_probability:float
    churn_prediction:int
    risk_level:str

@app.get('/')
def home():
    return {'message':'Welcome to customer churn prediction api'}

@app.get('/health')
def health_check():
    if model is None:
        raise HTTPException(status_code=500,detail='Model is missing')
    return {'status':'healthy','model_loaded':True}

@app.post('/predict',response_model=PredictionOutput)
def predict_churn(data:CustomerInput):
    if model is None:
        raise HTTPException(status_code=500,detail='model is missing')
    features=np.array([[data.tenure,data.monthly_charges,data.total_charges]])
    pred_class=int(model.predict(features)[0])
    pred_prob=float(model.predict_proba(features)[0][1])

    risk='High risk' if pred_class==1 else 'Low risk'

    return PredictionOutput(churn_probability=pred_prob,churn_prediction=pred_class,risk_level=risk)