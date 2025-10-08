# Fish Weight Prediction App

A Streamlit application for predicting fish weight using Linear Regression.

## Features

- Upload CSV files or use the built-in sample dataset
- Exploratory Data Analysis (EDA) with data preview and summary statistics
- Train/Test split with configurable parameters
- Linear Regression model with optional feature scaling
- Model evaluation metrics (R², RMSE)
- Coefficient analysis and feature importance
- Visualization plots (True vs Predicted, Residuals histogram)
- Single-row prediction interface
- Download trained model and predictions

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
streamlit run fish_weight_app_streamlit.py
```

The app will open in your browser at `http://localhost:8501`.

## Data Format

The application expects CSV files with the following columns:
- `Species`: Fish species (string)
- `Weight`: Target variable (numeric)
- `Length1`, `Length2`, `Length3`: Length measurements (numeric)
- `Height`: Height measurement (numeric)
- `Width`: Width measurement (numeric)

## Recent Fixes Applied

- Fixed matplotlib import issues by setting proper backend
- Updated deprecated `squared` parameter in `mean_squared_error`
- Fixed PyArrow compatibility issues with Species column
- Updated deprecated `use_container_width` parameter
- Renamed file to match intended filename
- Added comprehensive requirements.txt

## Dependencies

- streamlit>=1.28.0
- pandas>=1.5.0
- numpy>=1.21.0
- scikit-learn>=1.1.0
- joblib>=1.2.0
- matplotlib>=3.5.0


