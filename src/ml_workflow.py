import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/Bank Customer Churn Prediction.csv")

print("=" * 50)
print("BANK CUSTOMER CHURN DATASET")
print("=" * 50)

print("\nDataset Loaded Successfully!")

print(f"\nRows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

print("\nFirst 5 Records:")
print(df.head())



print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())


print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe())

target_column = "churn"

if target_column in df.columns:
    print(f"\nTarget Column '{target_column}' found.")
else:
    print(f"\nTarget Column '{target_column}' not found.")


# Removing the unnecessary column
df = df.drop("customer_id", axis=1)

# Converting the categorical columns into numerical values
df = pd.get_dummies(df, columns=["country", "gender"], drop_first=True)

print("\nData Preprocessing Completed Successfully!")

print(f"\nUpdated Dataset Shape: {df.shape}")

print("\nUpdated Columns:\n")
print(df.columns)


#Feature Selection 

print("Feature Selection :\n")

# Features (Independent Variables)
X = df.drop("churn", axis=1)

# Target (Dependent Variable)
y = df["churn"]

print("\nFeature Matrix (X) Shape:", X.shape)
print("Target Vector (y) Shape:", y.shape)

print("\nFeatures:")
print(X.columns)


#Train - test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Features Shape :", X_train.shape)
print("Testing Features Shape  :", X_test.shape)

print("\nTraining Target Shape   :", y_train.shape)
print("Testing Target Shape    :", y_test.shape)



# Model Training. 

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

# Train the model
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#Model Evaluation 

y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy:.2%}")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


import joblib

joblib.dump(model, "output/churn_model.pkl")

print("\nModel saved successfully!")



#Load the Saved Model
print("\n" + "=" * 50)
print("LOAD SAVED MODEL")
print("=" * 50)

loaded_model = joblib.load("output/churn_model.pkl")

# Predict using the loaded model
sample_prediction = loaded_model.predict(X_test[:5])

print("\nPredictions for first 5 test customers:")
print(sample_prediction)

print("\nActual Values:")
print(y_test.iloc[:5].values)