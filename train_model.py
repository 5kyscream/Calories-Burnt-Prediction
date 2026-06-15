import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics
import pickle

def main():
    print("Loading datasets...")
    # Load the data from csv files
    calories = pd.read_csv('calories.csv')
    exercise_data = pd.read_csv('exercise.csv')

    print("Merging datasets...")
    # Merge datasets on User_ID
    calories_data = pd.merge(exercise_data, calories, on='User_ID')

    # Convert text data in 'Gender' to numerical values
    # male -> 0, female -> 1
    calories_data['Gender'] = calories_data['Gender'].replace({'male': 0, 'female': 1}).astype(int)

    # Separate features and target
    X = calories_data.drop(columns=['User_ID', 'Calories'])
    Y = calories_data['Calories']

    print("Splitting datasets...")
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

    print("Training XGBoost Regressor model...")
    model = XGBRegressor()
    model.fit(X_train, Y_train)

    print("Evaluating model...")
    test_data_prediction = model.predict(X_test)
    mae = metrics.mean_absolute_error(Y_test, test_data_prediction)
    r2_score = metrics.r2_score(Y_test, test_data_prediction)

    print(f"Mean Absolute Error = {mae:.4f}")
    print(f"R2 Score = {r2_score:.4f}")

    # Save the model
    print("Saving model to model.pkl...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    print("Model training and saving completed successfully!")

if __name__ == '__main__':
    main()
