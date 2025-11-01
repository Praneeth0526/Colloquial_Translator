import pandas as pd

# Check raw_data.csv structure
try:
    raw_df = pd.read_csv('data/raw_data.csv', nrows=5)
    print("=== raw_data.csv structure ===")
    print("Columns:", raw_df.columns.tolist())
    print("Shape:", raw_df.shape)
    print("First few rows:")
    print(raw_df.head())
    print()
except Exception as e:
    print(f"Error reading raw_data.csv: {e}")

# Check Train_Kanglish.csv structure
try:
    train_df = pd.read_csv('data/Train_Kanglish.csv', nrows=10)
    print("=== Train_Kanglish.csv structure ===")
    print("Columns:", train_df.columns.tolist())
    print("Shape:", train_df.shape)
    print("First few rows:")
    print(train_df.head(10))
except Exception as e:
    print(f"Error reading Train_Kanglish.csv: {e}")
