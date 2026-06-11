import joblib
import pandas as pd

model = joblib.load("models/credit_score_model.pkl")

sample = pd.DataFrame({
    "Income":[60000],
    "Debt":[12000],
    "Payment_History":[90],
    "Credit_Utilization":[35],
    "Debt_Income_Ratio":[0.20]
})

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Good Credit")
else:
    print("Bad Credit")