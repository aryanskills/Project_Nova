"""
Check if all required packages can be imported successfully
"""

import sys

packages_to_check = [
    'pandas', 'numpy', 'sklearn', 'xgboost', 'lightgbm',
    'torch', 'torch_geometric', 'fairlearn', 'aif360',
    'shap', 'lime', 'fastapi', 'uvicorn', 'pydantic',
    'matplotlib', 'seaborn', 'plotly', 'yaml', 'joblib',
    'pytest', 'jupyter', 'streamlit', 'flask', 'networkx'
]

missing_packages = []
installed_packages = []

for package in packages_to_check:
    try:
        __import__(package)
        installed_packages.append(package)
        print(f"✅ {package}")
    except ImportError:
        missing_packages.append(package)
        print(f"❌ {package}")

print(f"\n📊 Summary:")
print(f"✅ Installed: {len(installed_packages)}")
print(f"❌ Missing: {len(missing_packages)}")

if missing_packages:
    print(f"\n🔴 Missing packages: {missing_packages}")
    print("Run: pip install " + " ".join(missing_packages))
else:
    print("\n🎉 All packages installed successfully!")
