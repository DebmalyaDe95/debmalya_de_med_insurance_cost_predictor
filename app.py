import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# Load and preprocess dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Worksheet in Medical Insurance cost prediction.csv")
    df = df.dropna()  # drop missing charges row
    
    # Encode categorical variables
    for col in ['sex', 'smoker', 'region']:
        df[col] = LabelEncoder().fit_transform(df[col])
    
    return df

df = load_data()

# Features and target
X = df.drop('charges', axis=1)
y = df['charges']

# Scale numerical features
scaler = StandardScaler()
X[['age','bmi','children']] = scaler.fit_transform(X[['age','bmi','children']])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# Train Gradient Boosting Model
# -------------------------------
gb_model = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
gb_model.fit(X_train, y_train)

# Evaluate
train_pred = gb_model.predict(X_train)
test_pred = gb_model.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
train_r2 = r2_score(y_train, train_pred)
test_r2 = r2_score(y_test, test_pred)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("💊 Medical Insurance Cost Predictor")

st.write("Enter patient details to predict insurance charges:")

age = st.number_input("Age", 18, 100, 30)
sex = st.selectbox("Sex", ["female", "male"])
bmi = st.number_input("BMI", 10.0, 50.0, 25.0)
children = st.number_input("Children", 0, 5, 0)
smoker = st.selectbox("Smoker", ["no", "yes"])
region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

# Encode inputs
sex_val = 1 if sex == "male" else 0
smoker_val = 1 if smoker == "yes" else 0
region_map = {"northeast":0,"northwest":1,"southeast":2,"southwest":3}
region_val = region_map[region]

# Scale numerical inputs
scaled_input = scaler.transform([[age, bmi, children]])
final_input = np.concatenate([scaled_input[0], [sex_val, smoker_val, region_val]])

# Prediction
if st.button("Predict Insurance Cost"):
    prediction = gb_model.predict([final_input])
    st.success(f"Predicted Insurance Cost: ${prediction[0]:,.2f}")

# -------------------------------
# Model Performance Display
# -------------------------------
st.subheader("📊 Model Performance")
st.write(f"Train RMSE: {train_rmse:.2f}")
st.write(f"Test RMSE: {test_rmse:.2f}")
st.write(f"Train R²: {train_r2:.3f}")
st.write(f"Test R²: {test_r2:.3f}")
