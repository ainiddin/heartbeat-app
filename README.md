# HeartBeat: Heart Disease Predictor (Team 55)

Streamlit app for our Introduction to Machine Learning project.
It predicts whether a patient has heart disease from the results of a heart check-up.

- Dataset: UCI Heart Disease, Cleveland (303 patients)
- Model: Logistic Regression (our best model by 5-fold CV)
- Test accuracy 0.8525, test F1 0.8475, 5-fold CV F1 0.8151 ± 0.0109

## Files
- `app.py`: the Streamlit app (loads the saved model, does not retrain)
- `model.joblib`: saved scikit-learn Pipeline (preprocessing + Logistic Regression)
- `features.py`: feature engineering used by the Pipeline (hr_reserve_ratio, log1p of oldpeak)
- `train.py`: retrains the model and saves `model.joblib`
- `data/processed.cleveland.data`: the dataset

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
