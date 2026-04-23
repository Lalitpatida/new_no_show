import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DATA_PATH, RANDOM_STATE, TEST_SIZE
from src.utils import print_section

def load_and_preprocess():
    print_section("DATA LOADING & INITIAL PREPROCESSING")
    
    data = pd.read_csv(DATA_PATH)
    data.columns = [col.upper() for col in data.columns]
    
    data_pre = data.drop(columns=['PATIENTID'])
    data_pre.set_index('APPOINTMENTID', inplace=True)
    
    data_pre['NO-SHOW'] = data_pre['NO-SHOW'].map({'No': 0, 'Yes': 1})
    
    data_pre['APPOINTMENTDAY'] = pd.to_datetime(data_pre['APPOINTMENTDAY'])
    data_pre['SCHEDULEDDAY'] = pd.to_datetime(data_pre['SCHEDULEDDAY'])
    
    # Remove invalid records
    data_pre = data_pre[(data_pre['APPOINTMENTDAY'] - data_pre['SCHEDULEDDAY']).dt.days + 1 >= 0]
    data_pre = data_pre[data_pre['AGE'] >= 0]
    
    print(f" Cleaned dataset shape: {data_pre.shape}")
    return data_pre

def split_data(data_pre):
    train_data, test_data = train_test_split(
        data_pre, 
        test_size=TEST_SIZE, 
        stratify=data_pre['NO-SHOW'], 
        random_state=RANDOM_STATE
    )
    print(f"Train shape: {train_data.shape} | Test shape: {test_data.shape}")
    return train_data, test_data