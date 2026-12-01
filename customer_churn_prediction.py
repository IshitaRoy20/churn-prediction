
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
    accuracy_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import tensorflow
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

import shap


df = pd.read_csv('data/Churn_Modelling.csv')
print(df.head())


df.drop(columns=['RowNumber', 'CustomerId', 'Surname'], inplace=True)


df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)
df.info()


x = df.drop(columns='Exited')
y = df['Exited']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=1
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = Sequential()
model.add(Dense(11, activation='relu', input_dim=x_train_scaled.shape[1]))
model.add(Dense(11, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

print(model.summary())

model.compile(loss='binary_crossentropy', optimizer='Adam', metrics=['accuracy'])

es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    x_train_scaled, y_train,
    epochs=100,
    validation_split=0.2,
    callbacks=[es],
)

y_log = model.predict(x_test_scaled)
y_pred = np.where(y_log > 0.5, 1, 0)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_log))

RocCurveDisplay.from_predictions(y_test, y_log)
plt.title("ANN ROC Curve")
plt.show()


plt.plot(history.history['accuracy'], label='train accuracy')
plt.plot(history.history['val_accuracy'], label='validation accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('ANN Training vs Validation Accuracy')
plt.legend()
plt.show()


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=1),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=1),
}

results = {}
for name, m in models.items():
    m.fit(x_train_scaled, y_train)
    preds_proba = m.predict_proba(x_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, preds_proba)
    results[name] = auc
    print(f"{name}: ROC-AUC = {auc:.4f}")

explainer = shap.TreeExplainer(models["XGBoost"])
shap_values = explainer.shap_values(x_test)
shap.summary_plot(shap_values, x_test)

