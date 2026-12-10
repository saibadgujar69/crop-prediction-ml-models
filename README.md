# Crop & Market Price Prediction (Decision Tree, KNN, SVM)

Built a machine learning workflow in Python using soil, rainfall, state, and crop price data to predict suitable crops and compare classification models.

## Workflow Overview
- **Data Cleaning & Preprocessing:** Removed duplicate records, imputed missing values (`P_SOIL`, `RAINFALL`, `CROP_PRICE`) using column means, and encoded categorical features (`STATE`, `CROP`) with `LabelEncoder`.
- **Exploratory Visualization:** Plotted crop distribution across Indian states (`Rice`, `Maize`, `ChickPea`, `KidneyBeans`, `PigeonPeas`) using `matplotlib` with `ggplot` styling.
- **Models Trained & Evaluated:** Built and tested **Decision Tree Classifier**, **K-Nearest Neighbors (`KNeighborsClassifier`)**, and **Support Vector Machine (`SVC`)** models using `scikit-learn`.
