try:
    import boruta
    print("Boruta: Available")
except ImportError:
    print("Boruta: Missing")

try:
    import optuna
    print("Optuna: Available")
except ImportError:
    print("Optuna: Missing")

try:
    import shap
    print("SHAP: Available")
except ImportError:
    print("SHAP: Missing")
