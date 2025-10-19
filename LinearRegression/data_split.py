from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

def split_data(FILENAME, TRAIN_SIZE=0.7, VAL_SIZE=0.15, TEST_SIZE=0.15, RANDOM_SEED=42):
    # Load dataset
    try:
        df = pd.read_csv(FILENAME)
    except FileNotFoundError:
        print("Error: File not found. Please ensure the CSV file is in the correct directory.")
        exit(1)

    # Create the features and target arrays
    TARGET_COLUMN = 'Median_House_Value'
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Check the shapes of the features and target arrays
    print(f"Features shape: {X.shape}, Target shape: {y.shape}")

    # Split the data into training, validation, and test sets
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=VAL_SIZE / (TRAIN_SIZE + VAL_SIZE), random_state=RANDOM_SEED)
    
    # Check on the sizes of the splits
    print(f"Train size: {len(X_train)}, percentage = {len(X_train) / len(X):.2f}%")
    print(f"Validation size: {len(X_val)}, percentage = {len(X_val) / len(X):.2f}%")
    print(f"Test size: {len(X_test)}, percentage = {len(X_test) / len(X):.2f}%")

    return X_train, X_val, X_test, y_train, y_val, y_test