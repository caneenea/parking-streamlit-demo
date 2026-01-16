"""
Birmingham Parking Availability Prediction App
Updated for 20-feature model with historical patterns
FIXED: Time input no longer resets to current time
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, time
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Birmingham Parking Predictor",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .free {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #28a745;
    }
    .occupied {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #dc3545;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load all saved models and preprocessing objects."""
    try:
        with open('decision_tree_model.pkl', 'rb') as f:
            dt_model = pickle.load(f)
        with open('svm_model.pkl', 'rb') as f:
            svm_model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('feature_list.pkl', 'rb') as f:
            feature_list = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        with open('facility_mapping.pkl', 'rb') as f:
            facility_mapping = pickle.load(f)
        with open('facility_stats.pkl', 'rb') as f:
            facility_stats = pickle.load(f)
        with open('model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        return dt_model, svm_model, scaler, feature_list, label_encoder, facility_mapping, facility_stats, metadata
    except FileNotFoundError as e:
        st.error(f"⚠️ Model files not found! Please run the training script first. Error: {e}")
        st.stop()

@st.cache_data
def load_parking_data():
    """Load the Birmingham parking dataset for facility information."""
    try:
        df = pd.read_csv('birmingham_parking.csv')
        df['LastUpdated'] = pd.to_datetime(df['LastUpdated'], errors='coerce')
        return df
    except FileNotFoundError:
        st.error("⚠️ birmingham_parking.csv not found!")
        st.stop()

def get_facility_list(df):
    """Get unique parking facilities with their details."""
    facilities = df.groupby('SystemCodeNumber').agg({
        'Capacity': 'first',
        'Occupancy': 'mean'
    }).reset_index()
    
    facilities['FacilityName'] = facilities.apply(
        lambda row: f"{row['SystemCodeNumber']} (Capacity: {int(row['Capacity'])})",
        axis=1
    )
    return facilities

def engineer_features_for_prediction(facility_id, capacity, timestamp, facility_mapping, facility_stats, feature_list):
    """
    Engineer ALL 20 features for prediction.
    """
    
    # Get historical stats for this facility
    facility_hist = facility_stats[facility_stats['SystemCodeNumber'] == facility_id]
    if len(facility_hist) > 0:
        hist_avg = facility_hist['HistoricalAvgOccupancy'].values[0]
        hist_std = facility_hist['HistoricalStdOccupancy'].values[0]
        hist_max = facility_hist['HistoricalMaxOccupancy'].values[0]
        hist_util = facility_hist['HistoricalUtilizationRate'].values[0]
    else:
        # Fallback values
        hist_avg = capacity * 0.7
        hist_std = capacity * 0.1
        hist_max = capacity
        hist_util = 0.7
    
    # Temporal features
    hour = timestamp.hour
    day_of_week = timestamp.weekday()
    day_of_month = timestamp.day
    month = timestamp.month
    is_weekend = 1 if day_of_week >= 5 else 0
    is_peak_hour = 1 if (8 <= hour <= 10) or (17 <= hour <= 19) else 0
    is_business_hours = 1 if 9 <= hour <= 18 else 0
    
    # Facility encoding
    facility_encoded = facility_mapping.get(str(facility_id), 0)
    
    # Advanced temporal
    minute_of_day = hour * 60 + timestamp.minute
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    day_of_week_sin = np.sin(2 * np.pi * day_of_week / 7)
    day_of_week_cos = np.cos(2 * np.pi * day_of_week / 7)
    
    # Facility characteristics
    if capacity <= 200:
        capacity_category = 0
    elif capacity <= 400:
        capacity_category = 1
    elif capacity <= 600:
        capacity_category = 2
    else:
        capacity_category = 3
    
    is_large_capacity = 1 if capacity > 400 else 0
    
    # Risk factors
    high_demand_time = 1 if (is_peak_hour == 1) or (is_weekend == 1 and 10 <= hour <= 16) else 0
    
    # Create feature dictionary
    feature_dict = {
        'Hour': hour,
        'DayOfWeek': day_of_week,
        'DayOfMonth': day_of_month,
        'Month': month,
        'IsWeekend': is_weekend,
        'IsPeakHour': is_peak_hour,
        'IsBusinessHours': is_business_hours,
        'FacilityEncoded': facility_encoded,
        'MinuteOfDay': minute_of_day,
        'HourSin': hour_sin,
        'HourCos': hour_cos,
        'DayOfWeekSin': day_of_week_sin,
        'DayOfWeekCos': day_of_week_cos,
        'Capacity': capacity,
        'CapacityCategory': capacity_category,
        'IsLargeCapacity': is_large_capacity,
        'HistoricalAvgOccupancy': hist_avg,
        'HistoricalStdOccupancy': hist_std,
        'HistoricalMaxOccupancy': hist_max,
        'HistoricalUtilizationRate': hist_util,
        'HighDemandTime': high_demand_time
    }
    
    # Create feature array in exact order
    features = [feature_dict[feat] for feat in feature_list]
    
    return np.array(features).reshape(1, -1), feature_dict

def make_prediction(features, dt_model, svm_model, scaler, model_choice):
    """Make prediction using selected model."""
    features_scaled = scaler.transform(features)
    
    if model_choice == "Decision Tree":
        prediction = dt_model.predict(features_scaled)[0]
        probability = dt_model.predict_proba(features_scaled)[0]
    else:  # SVM
        prediction = svm_model.predict(features_scaled)[0]
        probability = svm_model.predict_proba(features_scaled)[0]
    
    return prediction, probability

def main():
    # Initialize session state for date and time if not exists
    if 'prediction_date' not in st.session_state:
        st.session_state.prediction_date = datetime.now().date()
    if 'prediction_time' not in st.session_state:
        st.session_state.prediction_time = datetime.now().time()
    
    # Header
    st.markdown('<div class="main-header">🅿️ Birmingham Parking Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Parking Availability Prediction System</div>', unsafe_allow_html=True)
    
    # Load models and data
    dt_model, svm_model, scaler, feature_list, label_encoder, facility_mapping, facility_stats, metadata = load_models()
    df = load_parking_data()
    facilities = get_facility_list(df)
    
    # Sidebar - Model information
    with st.sidebar:
        st.header("📊 Model Information")
        st.write(f"**Training Date:** {metadata['training_date']}")
        st.write(f"**Training Samples:** {metadata['n_samples_train']}")
        st.write(f"**Test Samples:** {metadata['n_samples_test']}")
        st.write(f"**Features:** {metadata['n_features']}")
        
        st.markdown("---")
        st.subheader("🎯 Model Performance")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("DT Accuracy", f"{metadata['dt_accuracy']:.2%}")
            st.metric("DT F1-Score", f"{metadata['dt_f1_score']:.3f}")
        with col2:
            st.metric("SVM Accuracy", f"{metadata['svm_accuracy']:.2%}")
            st.metric("SVM F1-Score", f"{metadata['svm_f1_score']:.3f}")
        
        # Show occupied predictions
        if 'occupied_predictions_dt' in metadata:
            st.markdown("---")
            st.subheader("✅ Model Can Predict Both Classes")
            st.write(f"DT 'Occupied' predictions: {metadata['occupied_predictions_dt']}")
            st.write(f"SVM 'Occupied' predictions: {metadata['occupied_predictions_svm']}")
        
        st.markdown("---")
        st.subheader("🤖 Select Model")
        model_choice = st.radio(
            "Choose prediction model:",
            ["Decision Tree", "Support Vector Machine (SVM)"],
            help="Decision Tree is more interpretable, SVM generally has higher accuracy"
        )
        
        # Show feature list
        with st.expander("📋 All 20 Features"):
            for i, feat in enumerate(feature_list, 1):
                st.text(f"{i}. {feat}")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔮 Make Prediction", "📈 Analytics", "ℹ️ About"])
    
    # Tab 1: Prediction
    with tab1:
        st.header("Predict Parking Availability")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Facility selection
            facility_options = facilities['FacilityName'].tolist()
            selected_facility_name = st.selectbox(
                "Select Parking Facility:",
                facility_options,
                help="Choose a parking location in Birmingham"
            )
            
            # Get facility details
            selected_facility = facilities[facilities['FacilityName'] == selected_facility_name].iloc[0]
            facility_id = selected_facility['SystemCodeNumber']
            capacity = int(selected_facility['Capacity'])
            
            # Get historical info
            facility_hist = facility_stats[facility_stats['SystemCodeNumber'] == facility_id]
            if len(facility_hist) > 0:
                hist_util = facility_hist['HistoricalUtilizationRate'].values[0]
                st.info(f"📍 **Facility:** {facility_id} | **Capacity:** {capacity} | **Avg Utilization:** {hist_util:.1%}")
            else:
                st.info(f"📍 **Facility ID:** {facility_id} | **Total Capacity:** {capacity} spaces")
        
        with col2:
            # Date and time selection with session state
            prediction_date = st.date_input(
                "Select Date:",
                value=st.session_state.prediction_date,
                key="date_input"
            )
            # Update session state
            st.session_state.prediction_date = prediction_date
            
            prediction_time = st.time_input(
                "Select Time:",
                value=st.session_state.prediction_time,
                key="time_input"
            )
            # Update session state
            st.session_state.prediction_time = prediction_time
        
        # Combine date and time
        prediction_datetime = datetime.combine(prediction_date, prediction_time)
        
        # Show context
        st.markdown("---")
        st.markdown("#### 📊 Prediction Context")
        context_col1, context_col2, context_col3, context_col4 = st.columns(4)
        
        with context_col1:
            day_name = prediction_datetime.strftime("%A")
            st.info(f"**Day:** {day_name}")
        
        with context_col2:
            hour = prediction_datetime.hour
            is_peak = "Yes" if (8 <= hour <= 10) or (17 <= hour <= 19) else "No"
            st.info(f"**Peak Hour:** {is_peak}")
        
        with context_col3:
            is_weekend = "Yes" if prediction_datetime.weekday() >= 5 else "No"
            st.info(f"**Weekend:** {is_weekend}")
        
        with context_col4:
            is_high_demand = "Yes" if (is_peak == "Yes") or (is_weekend == "Yes" and 10 <= hour <= 16) else "No"
            st.info(f"**High Demand:** {is_high_demand}")
        
        # Prediction button
        if st.button("🔮 Predict Availability", type="primary", use_container_width=True):
            with st.spinner("Making prediction..."):
                # Engineer features
                features, feature_dict = engineer_features_for_prediction(
                    facility_id, capacity, prediction_datetime, 
                    facility_mapping, facility_stats, feature_list
                )
                
                # Make prediction
                prediction, probability = make_prediction(
                    features, dt_model, svm_model, scaler, model_choice
                )
                
                # Display result
                st.markdown("### Prediction Result")
                
                if prediction == 0:
                    st.markdown(
                        f'<div class="prediction-box free">✅ PARKING AVAILABLE</div>',
                        unsafe_allow_html=True
                    )
                    st.success(f"The parking facility is predicted to have available spaces!")
                else:
                    st.markdown(
                        f'<div class="prediction-box occupied">🚫 PARKING FULL</div>',
                        unsafe_allow_html=True
                    )
                    st.error(f"The parking facility is predicted to be completely occupied!")
                
                # Show probability
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Probability: Free", f"{probability[0]:.1%}")
                with col2:
                    st.metric("Probability: Occupied", f"{probability[1]:.1%}")
                
                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability[prediction] * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Prediction Confidence"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 75], 'color': "gray"},
                            {'range': [75, 100], 'color': "darkgray"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 90
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Show key features
                with st.expander("🔍 View Feature Values Used"):
                    st.json(feature_dict)
                
                st.info("💡 **Note:** Prediction based on 20 features including time patterns, facility characteristics, and historical occupancy data.")
    
    # Tab 2: Analytics
    with tab2:
        st.header("Parking Facility Analytics")
        
        # Facility occupancy statistics
        st.subheader("📊 Occupancy Statistics by Facility")
        
        facility_stats_display = df.groupby('SystemCodeNumber').agg({
            'Capacity': 'first',
            'Occupancy': ['mean', 'max', 'min', 'std']
        }).reset_index()
        facility_stats_display.columns = ['Facility', 'Capacity', 'Avg Occupancy', 'Max Occupancy', 'Min Occupancy', 'Std Dev']
        facility_stats_display['Avg Utilization %'] = (facility_stats_display['Avg Occupancy'] / facility_stats_display['Capacity'] * 100).round(2)
        
        st.dataframe(facility_stats_display, use_container_width=True)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(
                facility_stats_display,
                x='Facility',
                y='Avg Utilization %',
                title='Average Utilization by Facility',
                color='Avg Utilization %',
                color_continuous_scale='RdYlGn_r'
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(
                facility_stats_display,
                x='Capacity',
                y='Avg Occupancy',
                size='Avg Utilization %',
                hover_data=['Facility'],
                title='Capacity vs Average Occupancy'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Time-based analysis
        st.subheader("⏰ Temporal Patterns")
        df['Hour'] = pd.to_datetime(df['LastUpdated']).dt.hour
        hourly_occupancy = df.groupby('Hour')['Occupancy'].mean().reset_index()
        
        fig = px.line(
            hourly_occupancy,
            x='Hour',
            y='Occupancy',
            title='Average Occupancy by Hour of Day',
            markers=True
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 3: About
    with tab3:
        st.header("About This Application")
        
        st.markdown(f"""
        ### 🎓 Project Information
        
        **Course:** CEN352 - Artificial Intelligence  
        **Students:** Enea Cane, Jurgen Hila  
        **Instructor:** Mr. Halit Vural  
        **Academic Year:** 2025-2026
        
        ---
        
        ### 📊 Features ({len(feature_list)} Total)
        
        The system uses **{len(feature_list)} engineered numerical features**:
        
        **Temporal Features (12):**
        - Hour, Day of Week, Day of Month, Month
        - Weekend indicator, Peak hour indicator, Business hours indicator
        - Minute of day, Cyclical encodings (sin/cos)
        - High demand time indicator
        
        **Facility Features (4):**
        - Facility ID (encoded), Capacity
        - Capacity category, Large capacity flag
        
        **Historical Patterns (4):**
        - Historical average occupancy
        - Historical standard deviation
        - Historical maximum occupancy
        - Historical utilization rate
        
        ---
        
        ### 🤖 AI Models
        
        **1. Decision Tree Classifier**
        - Interpretable rule-based decisions
        - Learns patterns from 20 features
        
        **2. Support Vector Machine (SVM)**
        - Non-linear decision boundaries (RBF kernel)
        - Robust generalization
        
        ---
        
        ### ✅ Model Improvements
        
        - ✓ **20 numerical features** (as required by project specification)
        - ✓ **Balanced training** (5:1 ratio) for realistic predictions
        - ✓ **Historical patterns** per facility
        - ✓ **Both classes predicted** (Free AND Occupied)
        - ✓ **No feature leakage** (no current occupancy used)
        
        ---
        
        ### 📈 How It Works
        
        The model predicts parking availability based on:
        1. **Time patterns** - When do facilities typically fill up?
        2. **Location** - Which facilities are historically busier?
        3. **Context** - Is it a peak hour, weekend, high-demand time?
        4. **Historical data** - What's the typical utilization?
        
        No current occupancy data is used - predictions are based on learned patterns.
        
        ---
        
        ### 📚 Technologies
        
        - Python, Scikit-learn, Streamlit, Plotly, Pandas, NumPy
        """)

if __name__ == "__main__":
    main()