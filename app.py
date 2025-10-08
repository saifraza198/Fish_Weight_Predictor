# fish_weight_app_streamlit.py
# Streamlit app to predict fish weight using Linear Regression
# Features:
# - Upload CSV or use sample dataset
# - EDA (preview, summary)
# - Train/Test split and Linear Regression pipeline with optional scaling
# - Show metrics (R2, RMSE), coefficient table
# - Plot true vs predicted and residuals
# - Single-row prediction UI
# - Download trained model and predictions
# - Beautiful fish-themed background

import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import base64

st.set_page_config(page_title="Fish Weight Predictor", layout="wide")

# --- Styling with fish-themed background ---
# Background image (royalty-free fish wallpaper)
# You can replace the image URL with any other online image or a local static file.
background_image_url = "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?auto=format&fit=crop&w=1920&q=80"

st.markdown(f"""
    <style>
    .stApp {{
        background: url('{background_image_url}');
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    [data-testid="stSidebar"] {{
        background: rgba(240, 248, 255, 0.9);
        backdrop-filter: blur(5px);
    }}
    section.main {{
        background: rgba(255, 255, 255, 0.6);
        border-radius: 10px;
        padding: 20px;
    }}
    h1 {{color: #0b6e4f; text-shadow: 1px 1px 2px #ffffff;}}
    h2, h3, h4, h5, h6 {{color: #003366; text-shadow: 1px 1px 2px #ffffff;}}
    </style>
""", unsafe_allow_html=True)

# --- Helper functions ---

def generate_sample_data():
    # Very small sample inspired by the classic Fish Market dataset
    data = {
        'Species': ['Bream','Roach','Bream','Pike','Roach','Perch','Pike','Perch'],
        'Weight': [242.0, 160.0, 290.0, 1200.0, 150.0, 300.0, 900.0, 150.0],
        'Length1': [23.2, 11.5, 25.4, 36.0, 12.2, 15.3, 37.8, 14.6],
        'Length2': [25.4, 13.6, 26.3, 38.5, 13.4, 17.1, 39.2, 16.0],
        'Length3': [30.0, 15.0, 30.0, 46.0, 16.0, 18.0, 50.0, 18.0],
        'Height': [11.52, 6.3, 12.48, 20.0, 6.7, 8.4, 19.6, 7.2],
        'Width': [4.02, 2.5, 4.1, 6.0, 2.6, 3.1, 5.8, 2.9]
    }
    return pd.DataFrame(data)


def preprocess(df, target_col='Weight'):
    # Drop rows with missing target
    df = df.dropna(subset=[target_col])
    # Keep numeric features only (except species)
    X = df.select_dtypes(include=[np.number]).drop(columns=[target_col])
    y = df[target_col]
    return X, y


def build_pipeline(scale=True):
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("lr", LinearRegression()))
    return Pipeline(steps)


def to_bytes_io(obj):
    bio = BytesIO()
    joblib.dump(obj, bio)
    bio.seek(0)
    return bio

# --- App UI ---
st.title("🐟 Fish Weight Prediction — Linear Regression 🐠")
st.write("Upload a CSV with columns: Species, Weight, Length1, Length2, Length3, Height, Width. Or use the sample dataset.")

# Sidebar controls
st.sidebar.header("Controls")
use_sample = st.sidebar.checkbox("Use sample dataset", value=True)
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
scale_features = st.sidebar.checkbox("Scale numeric features (StandardScaler)", value=True)
train_size = st.sidebar.slider("Train fraction", min_value=0.5, max_value=0.95, value=0.8, step=0.05)

st.sidebar.markdown("---")
st.sidebar.write("Cursor integration (optional):")
cursor_local_url = st.sidebar.text_input("Cursor local URL", value="http://localhost:3000")
st.sidebar.caption("If you're using Cursor AI or a local dev environment, set the URL here.")

# Load data
if use_sample or uploaded_file is None:
    df = generate_sample_data()
    st.info("Using sample dataset. Upload your CSV to use real data.")
else:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("CSV loaded.")
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()

# Show dataset
with st.expander('Preview dataset'):
    df_display = df.copy()
    df_display['Species'] = df_display['Species'].astype(str)
    st.dataframe(df_display, width='stretch')

with st.expander("Dataset summary"):
    st.write(df.describe(include='all'))

# Ensure columns exist
required_cols = ['Weight','Length1','Length2','Length3','Height','Width']
missing = [c for c in required_cols if c not in df.columns]
if missing:
    st.warning(f"Missing columns: {missing}. The app needs these numeric columns to train a model.")

# Train model if possible
if not missing:
    X, y = preprocess(df, target_col='Weight')

    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size, random_state=int(random_state))

    pipeline = build_pipeline(scale=scale_features)
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    col1, col2, col3 = st.columns([1,1,1])
    col1.metric("R² on test set", f"{r2:.4f}")
    col2.metric("RMSE", f"{rmse:.3f} grams")
    col3.metric("Train size", f"{len(X_train)} rows")

    # Coefficients (if linear regression)
    if hasattr(pipeline.named_steps['lr'], 'coef_'):
        coef_vals = pipeline.named_steps['lr'].coef_
        coef_df = pd.DataFrame({'feature': X.columns, 'coefficient': coef_vals})
        coef_df = coef_df.sort_values(by='coefficient', key=abs, ascending=False)
        with st.expander('Model coefficients'):
            st.dataframe(coef_df.reset_index(drop=True), width='stretch')

    # Plots
    fig1, ax1 = plt.subplots()
    ax1.scatter(y_test, y_pred, color='navy', edgecolor='white')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle='--', color='orange')
    ax1.set_xlabel('True Weight')
    ax1.set_ylabel('Predicted Weight')
    ax1.set_title('True vs Predicted')
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    ax2.hist((y_test - y_pred), bins=20, color='skyblue', edgecolor='black')
    ax2.set_title('Residuals histogram')
    ax2.set_xlabel('Residual (true - pred)')
    st.pyplot(fig2)

    # Download trained model
    model_bytes = to_bytes_io(pipeline)
    st.download_button("Download trained model (joblib)", data=model_bytes, file_name="fish_weight_lr.joblib")

    # Download predictions
    pred_df = X_test.copy()
    pred_df['true_weight'] = y_test.values
    pred_df['predicted_weight'] = y_pred
    csv_preds = pred_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download test predictions (CSV)", data=csv_preds, file_name="fish_weight_predictions.csv")

    # Single prediction UI
    st.markdown("---")
    st.subheader("Predict weight for a new fish")
    with st.form("single_predict"):
        cols = st.columns(3)
        values = {}
        for i, feat in enumerate(X.columns):
            values[feat] = cols[i % 3].number_input(feat, value=float(round(float(X[feat].median()),3)))
        submitted = st.form_submit_button("Predict")
        if submitted:
            input_df = pd.DataFrame([values])
            pred = pipeline.predict(input_df)[0]
            st.success(f"Predicted weight: {pred:.2f} grams")

    st.markdown("**Notes:** Linear Regression coefficients show the expected change in weight (grams) per 1 unit change in the feature, holding other features constant. Scaling changes coefficient scale but not model predictions if an intercept is present.")

else:
    st.info("Upload or enable the sample dataset to train the model.")

# Footer: Cursor guidance
st.markdown("---")
st.header("Run with Cursor (optional)")
st.write("Cursor provides a dev environment to run and test Streamlit apps locally. To use Cursor's local preview, set your local Cursor URL in the sidebar and press the button below.")

if st.button("Open app in Cursor (instructions)"):
    st.info("If you run in Cursor, make sure your project has this file and run: `streamlit run fish_weight_app_streamlit.py` in a workspace terminal. Then point Cursor's browser/preview at http://localhost:8501 or the port Streamlit reports. If Cursor provides a different proxy URL, paste it in the sidebar above.")

st.caption("Made with ❤️ — enter your dataset and explore how fish length/height/width relate to weight.")
