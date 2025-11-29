import importlib.util
import sys

packages = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scikit-learn", "sklearn"),
    ("xgboost", "xgboost"),
    ("tensorflow", "tensorflow"),
    ("yfinance", "yfinance"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("requests", "requests"),
    ("ta", "ta"),
    ("joblib", "joblib")
]

missing = []
print("Checking installed packages...")
for package_name, import_name in packages:
    spec = importlib.util.find_spec(import_name)
    if spec is None:
        missing.append(package_name)
        print(f"❌ {package_name} is missing")
    else:
        print(f"✅ {package_name} is installed")

if missing:
    print("\nMissing packages that need to be installed:")
    print(" ".join(missing))
    print("\nYou can install them using:")
    print(f"pip install {' '.join(missing)}")
else:
    print("\nAll required packages are installed!")
