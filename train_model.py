import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("financial_inclusion_preprocessed.csv")
print("Preprocessed dataset loaded.\n")

target_column = "bank_account"


df[target_column] = df[target_column].map({"Yes": 1, "No": 0})

X = df.drop(target_column, axis=1)
y = df[target_column]

print("Features and target separated.")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Data split into train and test sets.")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model training completed.")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

joblib.dump(model, "financial_model.pkl")
print("Trained model saved as 'financial_model.pkl'")
