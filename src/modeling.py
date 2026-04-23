import pickle
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.utils import resample
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from src.utils import save_plot, print_section
from src.config import MODELS_DIR, FEATURES_DIR, HYPERPARAMS_DIR, RANDOM_STATE

def train_final_model(X_train, y_train, X_test, y_test, use_balancing="none"):
    """
    use_balancing options: "none", "upsample", "smote"
    """
    print_section(f"MODEL TRAINING & HYPERPARAMETER TUNING ({use_balancing.upper()})")
    
    # Apply balancing if requested
    if use_balancing == "upsample":
        train_df = pd.concat([X_train, y_train], axis=1)
        majority = train_df[train_df['NO_SHOW'] == 0]
        minority = train_df[train_df['NO_SHOW'] == 1]
        minority_upsampled = resample(minority, replace=True, 
                                      n_samples=len(majority), 
                                      random_state=RANDOM_STATE)
        balanced_df = pd.concat([majority, minority_upsampled])
        X_train = balanced_df.drop('NO_SHOW', axis=1)
        y_train = balanced_df['NO_SHOW']
        print("→ Upsampling applied")
        
    elif use_balancing == "smote":
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print("→ SMOTE applied")
    
    # XGBoost for Feature Importance
    xgb_temp = XGBClassifier(scale_pos_weight=0.798/0.202, random_state=RANDOM_STATE)
    xgb_temp.fit(X_train, y_train)
    
    fi = pd.DataFrame({'Feature': X_train.columns, 'Importance': xgb_temp.feature_importances_})
    fi = fi.sort_values('Importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=fi.head(20))
    save_plot(f'xgboost_feature_importance_{use_balancing}.png', 
              f'XGBoost Feature Importance ({use_balancing.upper()})')
    
    # Keep important features
    final_features = fi[fi['Importance'] >= 0.01]['Feature'].tolist()
    X_train = X_train[final_features]
    X_test = X_test[final_features]
    
    # Save final features
    with open(os.path.join(FEATURES_DIR, f'final_features_{use_balancing}.pkl'), 'wb') as f:
        pickle.dump(final_features, f)
    
    # Hyperparameter Tuning (reduced evals for faster run)
    space = {
        'n_estimators': hp.quniform('n_estimators', 100, 600, 50),
        'max_depth': hp.quniform('max_depth', 3, 12, 1),
        'learning_rate': hp.uniform('learning_rate', 0.01, 0.2),
        'subsample': hp.uniform('subsample', 0.6, 1.0),
        'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
        'min_child_weight': hp.quniform('min_child_weight', 1, 10, 1),
    }
    
    def objective(params):
        clf = XGBClassifier(
            n_estimators=int(params['n_estimators']),
            max_depth=int(params['max_depth']),
            learning_rate=params['learning_rate'],
            subsample=params['subsample'],
            colsample_bytree=params['colsample_bytree'],
            min_child_weight=int(params['min_child_weight']),
            scale_pos_weight=0.798/0.202 if use_balancing == "none" else 1.0,
            random_state=RANDOM_STATE,
            eval_metric='auc'
        )
        score = cross_val_score(clf, X_train, y_train, cv=5, scoring='roc_auc', n_jobs=-1).mean()
        return {'loss': -score, 'status': STATUS_OK}
    
    trials = Trials()
    best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=40, trials=trials)
    
    best_params = {
        'n_estimators': int(best.get('n_estimators', 300)),
        'max_depth': int(best.get('max_depth', 6)),
        'learning_rate': best.get('learning_rate', 0.1),
        'subsample': best.get('subsample', 0.8),
        'colsample_bytree': best.get('colsample_bytree', 0.8),
        'min_child_weight': int(best.get('min_child_weight', 3)),
        'scale_pos_weight': 0.798/0.202 if use_balancing == "none" else 1.0,
        'random_state': RANDOM_STATE
    }
    
    with open(os.path.join(HYPERPARAMS_DIR, f'best_hyperparameters_{use_balancing}.pkl'), 'wb') as f:
        pickle.dump(best_params, f)
    
    # Train Final Model
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train, y_train)
    
    model_path = os.path.join(MODELS_DIR, f'xgb_model_{use_balancing}.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(final_model, f)
    
    print(f"✅ Model saved: {model_path}")
    return final_model, X_test, final_features


def load_model_for_inference(use_balancing="none"):
    """Load the trained model for Streamlit app"""
    model_path = os.path.join(MODELS_DIR, f'xgb_model_{use_balancing}.pkl')
    features_path = os.path.join(FEATURES_DIR, f'final_features_{use_balancing}.pkl')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(features_path, 'rb') as f:
        features = pickle.load(f)
    
    return model, features