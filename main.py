# from src.data_preprocessors import load_and_preprocess, split_data
# from src.eda import perform_eda
# from src.feature_engineering import engineer_features, select_important_features
# from src.modeling import train_final_model
# from src.evaluation import evaluate
# from src.utils import print_section

# if __name__ == "__main__":
#     print_section("NO-SHOW PREDICTION PROJECT STARTED")
    
#     # Step 1: Load and Preprocess
#     data_pre = load_and_preprocess()
#     train_data, test_data = split_data(data_pre)
    
#     # Step 2: EDA
#     perform_eda(train_data)
    
#     # Step 3: Feature Engineering
#     train_data, test_data = engineer_features(train_data, test_data)
    
#     # Step 4: Feature Selection
#     important_features = select_important_features(train_data)
#     train_data = train_data[important_features]
#     test_data = test_data[important_features]
    
#     # Step 5: Train Final Model
#     X_train = train_data.drop('NO_SHOW', axis=1)
#     y_train = train_data['NO_SHOW']
#     X_test = test_data.drop('NO_SHOW', axis=1)
#     y_test = test_data['NO_SHOW']
    
#     final_model, X_test_final = train_final_model(X_train, y_train, X_test, y_test)
    
#     # Step 6: Evaluation
#     evaluate(final_model, X_test_final, y_test)
    
#     print_section(" PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
#     print(" Check the 'results' folder for models, plots, and artifacts.")



from src.data_preprocessors import load_and_preprocess, split_data
from src.eda import perform_eda
from src.feature_engineering import engineer_features, select_important_features
from src.modeling import train_final_model
from src.evaluation import evaluate
from src.utils import print_section

if __name__ == "__main__":
    print_section("NO-SHOW PREDICTION PROJECT STARTED")
    
    # Choose balancing strategy: "none", "upsample", or "smote"
    BALANCING_MODE = "none"        
    
    # Step 1-2: Load & Split
    data_pre = load_and_preprocess()
    train_data, test_data = split_data(data_pre)
    
    # Step 3: EDA
    perform_eda(train_data)
    
    # Step 4: Feature Engineering
    train_data, test_data = engineer_features(train_data, test_data)
    
    # Step 5: Feature Selection
    important_features = select_important_features(train_data)
    train_data = train_data[important_features]
    test_data = test_data[important_features]
    
    # Step 6: Prepare data
    X_train = train_data.drop('NO_SHOW', axis=1)
    y_train = train_data['NO_SHOW']
    X_test = test_data.drop('NO_SHOW', axis=1)
    y_test = test_data['NO_SHOW']
    
    # Step 7: Train Model with chosen balancing
    final_model, X_test_final, final_features = train_final_model(
        X_train, y_train, X_test, y_test, use_balancing=BALANCING_MODE
    )
    
    # Step 8: Evaluation
    evaluate(final_model, X_test_final, y_test)
    
    print_section(" PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"Used balancing mode: {BALANCING_MODE}")
    print(" Check the 'results' folder for all outputs.")