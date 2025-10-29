import joblib
import pickle

def inspect_model(model_path, model_name):
    print(f"\n=== {model_name} Model ===")
    try:
        model = joblib.load(model_path)
        print(f"Loaded with joblib")
    except:
        try:
            model = pickle.load(open(model_path, 'rb'))
            print(f"Loaded with pickle")
        except Exception as e:
            print(f"Error loading model: {e}")
            return
    
    print(f"Model type: {type(model).__name__}")
    
    # Check for feature count
    if hasattr(model, 'n_features_in_'):
        print(f"Number of features: {model.n_features_in_}")
    
    # Check for feature names
    if hasattr(model, 'feature_names_in_'):
        print(f"Feature names: {model.feature_names_in_}")
    
    # Check for coef_ (for linear models)
    if hasattr(model, 'coef_'):
        print(f"Number of coefficients: {len(model.coef_)}")
    
    # Check for feature_importances_ (for tree-based models)
    if hasattr(model, 'feature_importances_'):
        print(f"Number of feature importances: {len(model.feature_importances_)}")

# Inspect all models
inspect_model('models/diabetes_model.pkl', 'Diabetes')
inspect_model('models/heart_disease_model.pkl', 'Heart Disease')
inspect_model('models/highbp_model.pkl', 'High Blood Pressure')
