# diabetes_prediction.py

# Step 1: Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# Step 2: Load the dataset
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

print("✅ Dataset loaded successfully!")
print(df.head())
print("\n📊 Dataset Info:")
print(df.info())
print("\n📈 Summary Statistics:")
print(df.describe())

# Check for missing values
print("\n❓ Missing Values:")
print(df.isnull().sum())

# Visualizations
import seaborn as sns
import matplotlib.pyplot as plt

# Pairplot to visualize relationships
sns.pairplot(df, hue='Outcome')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,7))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()



# Step 4: Data Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Separate features (X) and target (y)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling (standardize values)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("✅ Data preprocessing complete!")
print("Training set shape:", X_train.shape)
print("Test set shape:", X_test.shape)


# Step 5: Model Training and Evaluation
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n🔹 {name}")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("Classification Report:\n", classification_report(y_test, y_pred))


# Step 6: Confusion Matrix Visualization

from sklearn.metrics import ConfusionMatrixDisplay

# Train the best model again (Random Forest)
best_model = RandomForestClassifier()
best_model.fit(X_train, y_train)

# Predict on test data
y_pred = best_model.predict(X_test)

# Show confusion matrix
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, cmap='Blues')
plt.title("Confusion Matrix - Random Forest")
plt.show()


# Step 7: Prediction on New Data
sample_data = [[6, 148, 72, 35, 0, 33.6, 0.627, 50]]  # example patient data

# Scale it using the same scaler
sample_scaled = scaler.transform(sample_data)

prediction = best_model.predict(sample_scaled)
print("\n🩺 Prediction for new sample:", "Diabetic" if prediction[0] == 1 else "Not Diabetic")


# Step 8: Save Model and Scaler
import pickle

# Save model and scaler
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model and scaler saved successfully!")
