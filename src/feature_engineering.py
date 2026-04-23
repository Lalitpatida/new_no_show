import pandas as pd
import numpy as np
from category_encoders import TargetEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import pickle
import os
import matplotlib.pyplot as plt
from src.utils import save_plot, print_section
from src.config import PLOTS_DIR, FEATURES_DIR, RANDOM_STATE

def engineer_features(train_data, test_data):
    print_section("FEATURE ENGINEERING")
    
    bins = [0, 13, 18, 31, 51, np.inf]
    labels = ['0-12', '13-17', '18-30', '31-50', '50+']
    
    for df in [train_data, test_data]:
        df['AGE_BUCKET'] = pd.cut(df['AGE'], bins=bins, labels=labels, right=False)
        df['GENDER_AGE'] = df['GENDER'] + '_' + df['AGE_BUCKET'].astype(str)
        df.drop('AGE_BUCKET', axis=1, inplace=True)
        
        df['DAYS_TILL_APPOINTMENT'] = (df['APPOINTMENTDAY'] - df['SCHEDULEDDAY']).dt.days + 1
        
        # Extract date parts
        for col in ['SCHEDULEDDAY', 'APPOINTMENTDAY']:
            df[f'{col}_YEAR'] = df[col].dt.year
            df[f'{col}_MONTH'] = df[col].dt.month
            df[f'{col}_DAY'] = df[col].dt.day
        df.drop(['SCHEDULEDDAY', 'APPOINTMENTDAY'], axis=1, inplace=True)
    
    # Drop constant columns
    for df in [train_data, test_data]:
        for col in ['SCHEDULEDDAY_YEAR', 'APPOINTMENTDAY_YEAR']:
            if col in df.columns and df[col].nunique() == 1:
                df.drop(col, axis=1, inplace=True)
    
    # Encoding
    train_data['GENDER'] = train_data['GENDER'].map({'M': 1, 'F': 0})
    test_data['GENDER'] = test_data['GENDER'].map({'M': 1, 'F': 0})
    
    train_data = pd.get_dummies(train_data, columns=['GENDER_AGE'], drop_first=True, dtype=int)
    test_data = pd.get_dummies(test_data, columns=['GENDER_AGE'], drop_first=True, dtype=int)
    
    # Target Encoding for NEIGHBOURHOOD
    encoder = TargetEncoder()
    train_data['NEIGHBOURHOOD'] = encoder.fit_transform(train_data['NEIGHBOURHOOD'], train_data['NO-SHOW'])
    test_data['NEIGHBOURHOOD'] = encoder.transform(test_data['NEIGHBOURHOOD'])
    
    train_data.rename(columns={'NO-SHOW': 'NO_SHOW'}, inplace=True)
    test_data.rename(columns={'NO-SHOW': 'NO_SHOW'}, inplace=True)
    
    print("Feature Engineering Completed")
    return train_data, test_data


def select_important_features(train_data):
    print_section("FEATURE SELECTION")
    
    X = train_data.drop('NO_SHOW', axis=1)
    y = train_data['NO_SHOW']
    
    # Logistic Regression Importance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lr = LogisticRegression(class_weight='balanced', random_state=RANDOM_STATE)
    lr.fit(X_scaled, y)
    
    coef = pd.DataFrame({'Feature': X.columns, 'Coefficient': lr.coef_[0]})
    important_lr = coef[abs(coef['Coefficient']) >= 0.01]['Feature'].tolist()
    
    plt.figure(figsize=(12, 8))
    coef.sort_values('Coefficient')['Coefficient'].plot(kind='barh')
    save_plot('logistic_feature_importance.png', 'Logistic Regression Feature Importance')
    
    # Decision Tree Importance
    dt = DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_STATE)
    dt.fit(X, y)
    fi = pd.DataFrame({'Feature': X.columns, 'Importance': dt.feature_importances_})
    important_dt = fi[fi['Importance'] >= 0.01]['Feature'].tolist()
    
    plt.figure(figsize=(12, 8))
    fi.sort_values('Importance', ascending=False).plot(x='Feature', y='Importance', kind='barh')
    save_plot('tree_feature_importance.png', 'Decision Tree Feature Importance')
    
    # Union 
    important_features = list(set(important_lr + important_dt))
    important_features.append('NO_SHOW')
    
    # Save
    with open(os.path.join(FEATURES_DIR, 'important_features.pkl'), 'wb') as f:
        pickle.dump(important_features, f)
    
    print(f"Selected {len(important_features)-1} important features")
    return important_features


# # After target encoding NEIGHBOURHOOD
# import pickle
# encoder_path = os.path.join(FEATURES_DIR, "neighbourhood_encoder.pkl")
# with open(encoder_path, 'wb') as f:
#     pickle.dump(encoder, f)
# print(f"✅ TargetEncoder for NEIGHBOURHOOD saved to {encoder_path}")



# # SAVE THE FITTED ENCODER (This is the important part)
#     encoder_path = os.path.join(FEATURES_DIR, "neighbourhood_encoder.pkl")
#     with open(encoder_path, 'wb') as f:
#         pickle.dump(encoder, f)
#     print(f"✅ TargetEncoder for NEIGHBOURHOOD saved to: {encoder_path}")