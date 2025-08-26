# World Population Prediction Project

A machine learning project that analyses world population data using linear regression and random forest regression models. The project focuses on predicting population figures based on historical demographic data from 1970-2020.

## Project Overview

This project trains machine learning models on one dataset of world population data and then tests their performance on a second, independent dataset to evaluate generalisation capabilities. The goal is to understand how well these models can predict 2022 population figures using historical data.

## Technical Architecture

### Data Processing Pipeline
- **Data Cleansing**: Two separate datasets are processed independently (`cleanse1.py`, `cleanse2.py`)
- **Feature Engineering**: Categorical country codes (cca3) are encoded using LabelEncoder
- **Data Concatenation**: Combined dataset creation for comprehensive analysis (`concat.py`)

### Machine Learning Models

#### Linear Regression (`lr_scikit.py`)
- Standard linear regression implementation using scikit-learn
- Features: Population data from 1970, 1980, 1990, 2000, 2010, 2015, 2020
- Target: 2022 population figures
- Training/Test split: 80/20 with random_state=42

#### Random Forest Regression (`rfr_scikit.py`)
- Ensemble method using 100 decision trees
- Hyperparameter tuning implementation (`rfr_hypertune_scikit.py`)
- Key parameters:
  - `n_estimators=100`: Number of trees
  - `criterion='squared_error'`: MSE-based splitting
  - `max_depth=None`: Unlimited tree depth
  - `min_samples_split=2`: Minimum samples to split nodes

### Model Evaluation

#### Performance Metrics
- **Mean Absolute Percentage Error (MAPE)**: Measures relative prediction accuracy
- **R-squared (R²)**: Indicates model fit quality

#### Cross-Dataset Testing
- Models trained on Dataset 1, tested on Dataset 2
- Evaluates generalisation and overfitting concerns
- Performance comparison across different data distributions

### Key Findings

#### Model Performance Comparison
| Model | Dataset 1 MAPE | Dataset 1 R² | Dataset 2 MAPE | Dataset 2 R² |
|-------|----------------|---------------|----------------|---------------|
| Linear Regression | 0.851 | 0.999969 | 1.380 | 0.999993 |
| Random Forest | 0.102 | 0.979 | 0.054 | 0.990 |
| Hyper-tuned RFR | 0.089 | 0.980 | 0.077 | 0.995 |

#### Critical Observations
- **Scale Sensitivity**: Smaller populations (e.g., Vatican City) show significantly higher percentage errors
- **Generalisation**: Random Forest models demonstrate better cross-dataset performance
- **Overfitting Detection**: Linear regression shows excellent training performance but poorer generalisation

## Project Structure

```
├── data_files/                 # Raw and processed datasets
├── data_manipulation/          # Data cleansing and preprocessing scripts
├── model_training/            # Model training implementations
├── model_testing/             # Cross-dataset evaluation scripts
├── trained_models/            # Serialised model files (.joblib)
├── analysis.py/               # Visualisation and analysis tools
└── docu.txt                   # Project documentation and findings
```

## Dependencies

- **Core ML**: scikit-learn, pandas, numpy
- **Visualisation**: matplotlib, plotly
- **Model Persistence**: joblib
- **Data Processing**: pandas, LabelEncoder

## Usage

1. **Data Preparation**: Run cleansing scripts to prepare datasets
2. **Model Training**: Execute training scripts to create models
3. **Evaluation**: Use testing scripts to assess cross-dataset performance
4. **Analysis**: Generate visualisations and performance metrics

## Technical Challenges

- **Data Consistency**: Ensuring compatibility between different population datasets
- **Scale Variance**: Managing prediction accuracy across vastly different population sizes
- **Hyperparameter Optimisation**: Balancing model complexity with generalisation
- **Overfitting Prevention**: Cross-dataset validation to ensure robust performance

## Future Improvements

- Implement cross-validation techniques
- Explore more into ensemble methods
- Consider time-series specific models

---

*This project highlights the trade-offs between model complexity and generalisation capabilities. Finding a perfect balance is key.*
