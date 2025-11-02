House Price Prediction

This project builds a machine learning model to predict house prices based on features such as rooms, area, location, and other housing-related attributes. It covers data preprocessing, training, saving the model, and making real predictions.

Project Structure

House-Prediction/

data/housing.csv

models/rf_model.joblib

src/preprocess.py

src/train.py

src/predict.py

requirements.txt

README.md

Features

Handles missing values and outliers

Encodes categorical variables

Scales numerical features

Trains a Random Forest Regression model

Saves the model using joblib

Loads model and predicts house prices using user input

Technologies Used

Python
Pandas
NumPy
Scikit-Learn
joblib

Workflow

Data preprocessing

Handle missing values

Encode categorical features

Normalize or scale features

Save cleaned dataset

Model training

Train Random Forest regression model

Evaluate performance

Save model file inside models folder

Prediction

Load saved model

Take user input

Predict house price

How to Run

Step 1: Install dependencies using pip install -r requirements.txt
Step 2: Run preprocess.py to clean and prepare data
Step 3: Run train.py to train and save the model
Step 4: Run predict.py to get predictions from user input

Model Evaluation Metrics

Mean Squared Error (MSE)

R-squared Score

Train-test split performance

Sample Prediction Output

User enters housing details in the terminal
Model prints the estimated house price

Example:
Input: 3 bedrooms, 1450 sq ft, suburban
Output: Predicted price approximately around expected range

Future Enhancements

Add advanced features like crime rate, school rating, amenities, etc.

Deploy via Streamlit or Flask

Use hyperparameter tuning methods

Compare other algorithms like XGBoost and LightGBM

Acknowledgment

Dataset reference: Public housing dataset sources such as Kaggle
Libraries: Pandas, NumPy, Scikit-Learn