# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- Step 2: Find (Load) the Dataset ---
try:
    data = pd.read_csv('heart.csv')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: 'heart.csv' not found.")
    print("Please download it from the Kaggle link and place it in the project folder.")
    exit()

# --- Pre-processing the Data ---

# 1. Create a binary target variablee
data['target'] = data['num'].apply(lambda x: 1 if x > 0 else 0)

# 2. Define our features (X) and the target (y)
X = data.drop(['id', 'dataset', 'num', 'target'], axis=1)
y = data['target']

# 3. Convert categorical (text) columns to numbers
X = pd.get_dummies(X, drop_first=True)

# 4. Handle any potential missing values (NaNs)
X = X.fillna(X.median())

# 5. Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Scale the features (important for many algorithms)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# --- Step 3: Apply Algorithms ---

print("\n--- Applying Algorithm 1: Logistic Regression ---")
# Create the model
# max_iter=1000 is added to help the model solve this more complex data
log_reg = LogisticRegression(max_iter=1000) 
# Train the model on the training data
log_reg.fit(X_train, y_train)
# Make predictions on the test data
y_pred_log_reg = log_reg.predict(X_test)


print("\n--- Applying Algorithm 2: Random Forest ---")
# Create the model
rand_forest = RandomForestClassifier(n_estimators=100, random_state=42)
# Train the model on the training data
rand_forest.fit(X_train, y_train)
# Make predictions on the test data
y_pred_rand_forest = rand_forest.predict(X_test)


# --- Step 4: Analyse the Results ---

print("\n\n=== ANALYSIS OF RESULTS ===")

print("\n--- Logistic Regression Model ---")
print("Accuracy:", accuracy_score(y_test, y_pred_log_reg))
print("Classification Report:")
print(classification_report(y_test, y_pred_log_reg))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_log_reg))

print("\n--- Random Forest Model ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rand_forest))
print("Classification Report:")
print(classification_report(y_test, y_pred_rand_forest))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rand_forest))