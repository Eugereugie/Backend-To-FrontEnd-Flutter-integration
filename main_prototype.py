import streamlit as st
import pandas as pd
import numpy as np
import requests
import lightgbm as lgb
import pickle
from PIL import Image
import random
import matplotlib.pyplot as plt
import seaborn as sns

# Imports for charts and models
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms

# --------------------------------------------------------------------------
# DATA AND MODEL LOADING (CACHED FOR EFFICIENCY)
# --------------------------------------------------------------------------

@st.cache_data # Use cache_data for dataframes
def load_visualization_data():
    """Loads the dataframe and creates the summary table for charts."""
    st.write("Cache miss: Loading visualization data...")
    df = pd.read_csv("Crop_recommendation_cleaned.csv")
    summary = pd.pivot_table(df, index=['label'], aggfunc='mean')
    return df, summary

@st.cache_resource
def load_soil_model():
    """Loads the pre-trained soil classification model."""
    st.write("Cache miss: Loading soil classification model...")
    model = models.efficientnet_b0()
    try:
        with open('models/soil_classes.pkl', 'rb') as f:
            soil_classes = pickle.load(f)
    except FileNotFoundError:
        st.error("Error: 'soil_classes.pkl' not found. Ensure it's in the 'models' folder.")
        return None, None
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, len(soil_classes))
    try:
        model.load_state_dict(torch.load('models/efficientnet_b0_model.pth', map_location=torch.device('cpu')))
    except FileNotFoundError:
        st.error("Error: 'efficientnet_b0_model.pth' not found. Ensure it's in the 'models' folder.")
        return None, None
    model.eval()
    return model, soil_classes

@st.cache_resource
def load_crop_model():
    """Loads and trains the crop recommendation model."""
    st.write("Cache miss: Loading crop recommendation model...")
    try:
        df = pd.read_csv("Crop_recommendation_cleaned.csv")
        print(df['label'].value_counts())
    except FileNotFoundError:
        st.error("Error: 'Crop_recommendation_cleaned.csv' not found.")
        return None
    X = df.drop('label', axis=1)
    y = df['label']
    model = lgb.LGBMClassifier(verbose=-1)
    model.fit(X, y)
    return model

# --------------------------------------------------------------------------
# HELPER FUNCTIONS & STATIC DATA
# --------------------------------------------------------------------------

def predict_soil_type(image, model, class_names):
    """Processes an image and predicts the soil type using the loaded CNN model."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted_idx = torch.max(output, 1)
    return class_names[predicted_idx.item()]

def get_market_price(crop_name):
    """Fetches live market price using a name-mapping dictionary for accuracy."""

    # The complete mapping of your program's crop names to the official API commodity names.
    commodity_name_map = {
        'apple': 'Apple',
        'banana': 'Banana',
        'blackgram': 'Black Gram (Urd Beans)(Whole)',
        'chickpea': 'Bengal Gram(Gram)(Whole)',
        'coconut': 'Coconut',
        'coffee': 'Coffee',
        'cotton': 'Cotton',
        'grapes': 'Grapes',
        'jute': 'Jute',
        'kidneybeans': 'Rajmah(Kabulichana)(Whole)',
        'lentil': 'Lentil (Masur)(Whole)',
        'maize': 'Maize',
        'mango': 'Mango (Raw-Ripe)',
        'mungbean': 'Green Gram (Moong)(Whole)',
        'orange': 'Orange',
        'papaya': 'Papaya',
        'pigeonpeas': 'Arhar (Tur/Red Gram)(Whole)',
        'pomegranate': 'Pomegranate',
        'rice': 'Rice',
        'watermelon': 'Water Melon',

    }

    # Use the official name from the map if it exists, otherwise use the original name
    official_crop_name = commodity_name_map.get(crop_name.lower(), crop_name.title())

    API_KEY = "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b"
    BASE_URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
    params = {'api-key': API_KEY, 'format': 'json', 'limit': 5, 'filters[commodity]': official_crop_name}
    
    try:
        response = requests.get(BASE_URL, params=params, timeout=20)
        response.raise_for_status()
        data = response.json()
        
        if data['records']:
            for record in data['records']:
                price_str = record.get('modal_price', '0')
                if price_str.replace('.', '', 1).isdigit():
                    return float(price_str)
            return None
        else:
            return None

    except requests.exceptions.Timeout:
        st.error("API Error: The request timed out. The server is not responding.")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"API Request Error: {e}")
        return None
    except Exception as e:
        st.error(f"An error occurred while processing the data: {e}")
        return None

# NPK estimates and profit data dictionaries
npk_estimates = {
    'Alluvial soil': {'N': 85, 'P': 45, 'K': 45},
    'Black Soil': {'N': 50, 'P': 55, 'K': 65},
    'Clay soil': {'N': 60, 'P': 65, 'K': 70},
    'Red soil': {'N': 40, 'P': 40, 'K': 40},
    'laterite soil' : {'N':100, 'P': 80, 'K':50},
    'micaceous soil' : {'N':70, 'P': 60, 'K':40}
}
profit_data = {
    'rice': {'yield_kg_per_hectare': 4000, 'cost_per_hectare': 17000},
    'maize': {'yield_kg_per_hectare': 2500, 'cost_per_hectare': 15000},
    'jute': {'yield_kg_per_hectare': 2000, 'cost_per_hectare': 12000},
    'cotton': {'yield_kg_per_hectare': 500, 'cost_per_hectare': 30000},
    'coconut': {'yield_kg_per_hectare': 8000, 'cost_per_hectare': 40000},
    'papaya': {'yield_kg_per_hectare': 30000, 'cost_per_hectare': 50000},
    'orange': {'yield_kg_per_hectare': 15000, 'cost_per_hectare': 50000},
    'apple': {'yield_kg_per_hectare': 20000, 'cost_per_hectare': 120000},
    'muskmelon': {'yield_kg_per_hectare': 20000, 'cost_per_hectare': 25000},
    'watermelon': {'yield_kg_per_hectare': 25000, 'cost_per_hectare': 30000},
    'grapes': {'yield_kg_per_hectare': 15000, 'cost_per_hectare': 90000},
    'mango': {'yield_kg_per_hectare': 10000, 'cost_per_hectare': 70000},
    'banana': {'yield_kg_per_hectare': 40000, 'cost_per_hectare': 60000},
    'pomegranate': {'yield_kg_per_hectare': 10000, 'cost_per_hectare': 80000},
    'lentil': {'yield_kg_per_hectare': 1200, 'cost_per_hectare': 10000},
    'blackgram': {'yield_kg_per_hectare': 900, 'cost_per_hectare': 8000},
    'mungbean': {'yield_kg_per_hectare': 1000, 'cost_per_hectare': 9000},
    'mothbeans': {'yield_kg_per_hectare': 800, 'cost_per_hectare': 7500},
    'pigeonpeas': {'yield_kg_per_hectare': 1500, 'cost_per_hectare': 11000},
    'kidneybeans': {'yield_kg_per_hectare': 1300, 'cost_per_hectare': 10500},
    'chickpea': {'yield_kg_per_hectare': 1600, 'cost_per_hectare': 12000},
    'coffee': {'yield_kg_per_hectare': 750, 'cost_per_hectare': 80000}
}


# --------------------------------------------------------------------------
# INITIALIZE MODELS AND DATA
# --------------------------------------------------------------------------

soil_model, soil_classes = load_soil_model()
crop_model = load_crop_model()
cropdf, crop_summary = load_visualization_data()

# --------------------------------------------------------------------------
# STREAMLIT APP LAYOUT
# --------------------------------------------------------------------------

st.set_page_config(page_title="AgroSense", page_icon="🌾", layout="wide")
st.title("🌾 AgroSense: Crop Recommendation & Analysis")

tab1, tab2 = st.tabs(["📊 Data Exploration", "🧑‍🌾 Crop Recommender Tool"])

# --- TAB 1: DATA EXPLORATION (YOUR CHARTS) ---
with tab1:
    st.header("Analysis of Crop and Nutrient Data")
    st.write("This section shows an overview of the nutrient and climate requirements for various crops based on the dataset.")
    
    colorarr = ['#0592D0','#Cd7f32', '#E97451', '#Bdb76b', '#954535', '#C2b280', '#808000','#C2b280', '#E4d008', '#9acd32', '#Eedc82', '#E4d96f']

    # Nitrogen Chart
    crop_summary_N = crop_summary.sort_values(by='N', ascending=False)
    fig = make_subplots(rows=1, cols=2)
    top = {'y' : crop_summary_N['N'][0:10].sort_values().index, 'x' : crop_summary_N['N'][0:10].sort_values()}
    last = {'y' : crop_summary_N['N'][-10:].index, 'x' : crop_summary_N['N'][-10:]}
    fig.add_trace(go.Bar(top, name="Most nitrogen required", marker_color=random.choice(colorarr), orientation='h', text=top['x']), row=1, col=1)
    fig.add_trace(go.Bar(last, name="Least nitrogen required", marker_color=random.choice(colorarr), orientation='h', text=last['x']), row=1, col=2)
    fig.update_traces(texttemplate='%{text}', textposition='inside')
    fig.update_layout(title_text="Nitrogen (N) Requirement", plot_bgcolor='white', font_size=12, font_color='black', height=500)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

    # Phosphorus Chart
    crop_summary_P = crop_summary.sort_values(by='P', ascending=False)
    fig = make_subplots(rows=1, cols=2)
    top = {'y' : crop_summary_P['P'][0:10].sort_values().index, 'x' : crop_summary_P['P'][0:10].sort_values()}
    last = {'y' : crop_summary_P['P'][-10:].index, 'x' : crop_summary_P['P'][-10:]}
    fig.add_trace(go.Bar(top, name="Most phosphorus required", marker_color=random.choice(colorarr), orientation='h', text=top['x']), row=1, col=1)
    fig.add_trace(go.Bar(last, name="Least phosphorus required", marker_color=random.choice(colorarr), orientation='h', text=last['x']), row=1, col=2)
    fig.update_traces(texttemplate='%{text}', textposition='inside')
    fig.update_layout(title_text="Phosphorus (P) Requirement", plot_bgcolor='white', font_size=12, font_color='black', height=500)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

    # Potassium Chart
    crop_summary_K = crop_summary.sort_values(by='K', ascending=False)
    fig = make_subplots(rows=1, cols=2)
    top = {'y' : crop_summary_K['K'][0:10].sort_values().index, 'x' : crop_summary_K['K'][0:10].sort_values()}
    last = {'y' : crop_summary_K['K'][-10:].index, 'x' : crop_summary_K['K'][-10:]}
    fig.add_trace(go.Bar(top, name="Most potassium required", marker_color=random.choice(colorarr), orientation='h', text=top['x']), row=1, col=1)
    fig.add_trace(go.Bar(last, name="Least potassium required", marker_color=random.choice(colorarr), orientation='h', text=last['x']), row=1, col=2)
    fig.update_traces(texttemplate='%{text}', textposition='inside')
    fig.update_layout(title_text="Potassium (K) Requirement", plot_bgcolor='white', font_size=12, font_color='black', height=500)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

    # N, P, K Comparison Chart
    fig = go.Figure()
    fig.add_trace(go.Bar(x=crop_summary.index, y=crop_summary['N'], name='Nitrogen', marker_color='indianred'))
    fig.add_trace(go.Bar(x=crop_summary.index, y=crop_summary['P'], name='Phosphorous', marker_color='lightsalmon'))
    fig.add_trace(go.Bar(x=crop_summary.index, y=crop_summary['K'], name='Potash', marker_color='crimson'))
    fig.update_layout(title="N, P, K values comparision between crops", plot_bgcolor='white', barmode='group', xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
    
    # Climate Comparison Chart
    fig = px.bar(crop_summary, x=crop_summary.index, y=["rainfall", "temperature", "humidity"])
    fig.update_layout(title_text="Comparison between rainfall, temperature and humidity", plot_bgcolor='white', height=500)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

    # Heatmap
    st.header("Feature Correlation Heatmap")
    fig_heatmap, ax = plt.subplots(figsize=(15, 9))
    sns.heatmap(cropdf.drop('label', axis=1).corr(), annot=True, cmap='Wistia', ax=ax)
    st.pyplot(fig_heatmap)


# --- TAB 2: CROP RECOMMENDER TOOL ---
with tab2:
    st.header("Get a Personalized Crop Recommendation")
    
    col1, col2 = st.columns([1, 1.5])
    
    # Set default NPK values
    estimated_npk = {'N': 90, 'P': 42, 'K': 43}

    with col1:
        st.subheader("1. Predict Soil Nutrients (Optional)")
        st.write("Upload a soil image for an NPK estimate.")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"], key="recommender_uploader")

        if uploaded_file is not None and soil_model is not None and soil_classes is not None:
            st.image(uploaded_file, caption='Uploaded Image.', width=200)
            with st.spinner('Analyzing soil type...'):
                predicted_soil_type = predict_soil_type(uploaded_file, soil_model, soil_classes)
                st.success(f"Predicted Soil Type: **{predicted_soil_type}**")
                # Update the NPK dictionary with values from the prediction
                estimated_npk = npk_estimates.get(predicted_soil_type, estimated_npk)
        elif soil_model is None or soil_classes is None:
            st.error("Soil analysis model is not loaded. Please check file paths.")

    with col2:
        st.subheader("2. Enter Conditions & Get Recommendation")
        st.write("NPK values below are estimated from the image. Adjust them or enter them manually if you didn't upload an image.")
        N = st.number_input("Nitrogen (N)", value=estimated_npk['N'])
        P = st.number_input("Phosphorus (P)", value=estimated_npk['P'])
        K = st.number_input("Potassium (K)", value=estimated_npk['K'])
        temperature = st.number_input("Temperature (°C)", value=25.0, format="%.2f")
        humidity = st.number_input("Humidity (%)", value=75.0, format="%.2f")
        ph = st.number_input("pH value", value=6.5, format="%.2f")
        rainfall = st.number_input("Rainfall (mm)", value=150.0, format="%.2f")
        land_area = st.number_input("Land Area (hectares)", min_value=0.1, value=1.0, format="%.2f", help="Enter your total land area in hectares for personalized cost and profit estimation.")

    st.write("") # Spacer
    st.info(f"**Debug Info:** N: {N}, P: {P}, K: {K}, Temp: {temperature}, Humidity: {humidity}, pH: {ph}, Rainfall: {rainfall}")
    if st.button("Recommend Crop & Calculate Profit", type="primary", use_container_width=True):
        if crop_model is not None:
            sample = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=['N','P','K','temperature','humidity','ph','rainfall'])
            prediction = crop_model.predict(sample)
            crop_name = prediction[0].lower()
            st.info(f"**Debug Prediction:** {crop_name}")
            st.success(f"**Recommended Crop:** {crop_name.title()}")
            
            with st.spinner("Fetching live market price..."):
                price_per_qtl = get_market_price(crop_name)

            if price_per_qtl is not None:
                price_per_kg = price_per_qtl / 100.0
                st.write(f"**Live Market Price:** ₹{price_per_qtl:,.2f} per Quintal (₹{price_per_kg:,.2f} per kg)")

                if crop_name in profit_data:
                    data = profit_data[crop_name]
                    yield_per_hectare = data['yield_kg_per_hectare']
                    cost_per_hectare = data['cost_per_hectare']
                    total_yield = yield_per_hectare * land_area
                    total_cost = cost_per_hectare * land_area
                    total_revenue = total_yield * price_per_kg
                    total_profit = total_revenue - total_cost
                    st.subheader(f"Estimated Profit Analysis for {crop_name.title()} (Personalized for {land_area} hectares):")
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    metric_col1.metric("Total Revenue", f"₹{total_revenue:,.2f}")
                    metric_col2.metric("Total Cost", f"₹{total_cost:,.2f}")
                    metric_col3.metric("Total Profit", f"₹{total_profit:,.2f}")
                    st.caption(f"Yield: {total_yield:,.2f} kg | Cost per hectare: ₹{cost_per_hectare:,.2f} | Revenue per hectare: ₹{yield_per_hectare * price_per_kg:,.2f}")
                else:
                    st.warning(f"Profit data not available for '{crop_name}'.")
            else:
                st.error(f"Could not fetch market price for {crop_name}.")
        else:
            st.error("Crop recommendation model not loaded.")