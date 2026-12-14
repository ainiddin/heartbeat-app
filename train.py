"""Train the final model (Logistic Regression baseline) and save it to model.joblib.

Same pipeline as 55_Week3_Modelling.ipynb: binary target, mode imputation,
one-hot (drop first), hr_reserve_ratio, log1p(oldpeak), stratified 80/20 split
(random_state=42), StandardScaler fitted on the training set only.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import RAW_COLS, CAT_COLS, CATEGORIES, NUM_COLS, add_features

# UCI Heart Disease, Cleveland (same rows as ucimlrepo id=45)
df = pd.read_csv("data/processed.cleveland.data", names=RAW_COLS + ["num"], na_values="?")
df["target"] = (df["num"] > 0).astype(int)
df = df.drop(columns="num")
df["ca"] = df["ca"].fillna(df["ca"].mode()[0])
df["thal"] = df["thal"].fillna(df["thal"].mode()[0])

X, y = df[RAW_COLS], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

preprocess = ColumnTransformer(
    [("onehot", OneHotEncoder(categories=CATEGORIES, drop="first", handle_unknown="ignore"), CAT_COLS),
     ("scale", StandardScaler(), NUM_COLS)],
    remainder="passthrough")

model = Pipeline([
    ("features", FunctionTransformer(add_features)),
    ("preprocess", preprocess),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
print("Test accuracy:", round(accuracy_score(y_test, pred), 4))
print("Test F1:      ", round(f1_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(f"5-fold CV F1:  {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib")
