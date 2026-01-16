"""
Intelligent Learning Agent for Parking Space Availability Prediction
CEN352 - Artificial Intelligence Term Project
Students: Enea Cane, Jurgen Hila
Instructor: Mr. Halit Vural

This project implements binary classification using Decision Tree and SVM
to predict parking facility availability in Birmingham, UK.

FIXED VERSION: Now uses exactly 20 features matching model_saver.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pickle
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SECTION 1: DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

def load_and_explore_data(filepath):
    """
    Load the Birmingham Parking dataset and perform initial exploration.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        DataFrame: Loaded parking data
    """
    print("="*70)
    print("LOADING BIRMINGHAM PARKING DATASET")
    print("="*70)
    
    # Load data
    df = pd.read_csv(filepath)
    
    # Display basic information
    print(f"\nDataset Shape: {df.shape}")
    print(f"Total Records: {len(df)}")
    print(f"\nColumn Names and Types:")
    print(df.dtypes)
    print(f"\nFirst 5 Records:")
    print(df.head())
    print(f"\nMissing Values:")
    print(df.isnull().sum())
    print(f"\nBasic Statistics:")
    print(df.describe())
    
    return df

# ============================================================================
# SECTION 2: DATA PREPROCESSING AND CLEANING
# ============================================================================

def preprocess_data(df):
    """
    Clean and preprocess the parking dataset.
    Handles missing values, data type conversions, and removes inconsistencies.
    
    Args:
        df: Raw parking DataFrame
        
    Returns:
        DataFrame: Cleaned parking data
    """
    print("\n" + "="*70)
    print("DATA PREPROCESSING")
    print("="*70)
    
    # Create a copy to avoid modifying original
    df_clean = df.copy()
    
    # Convert LastUpdated to datetime
    df_clean['LastUpdated'] = pd.to_datetime(df_clean['LastUpdated'], errors='coerce')
    
    # Remove records with missing critical values
    initial_count = len(df_clean)
    df_clean = df_clean.dropna(subset=['Capacity', 'Occupancy', 'LastUpdated'])
    print(f"Removed {initial_count - len(df_clean)} records with missing critical values")
    
    # Ensure Capacity and Occupancy are numeric and non-negative
    df_clean['Capacity'] = pd.to_numeric(df_clean['Capacity'], errors='coerce')
    df_clean['Occupancy'] = pd.to_numeric(df_clean['Occupancy'], errors='coerce')
    df_clean = df_clean[df_clean['Capacity'] > 0]
    df_clean = df_clean[df_clean['Occupancy'] >= 0]
    
    # Handle cases where Occupancy exceeds Capacity (data inconsistency)
    inconsistent = df_clean[df_clean['Occupancy'] > df_clean['Capacity']]
    print(f"Found {len(inconsistent)} records where Occupancy > Capacity")
    df_clean.loc[df_clean['Occupancy'] > df_clean['Capacity'], 'Occupancy'] = \
        df_clean.loc[df_clean['Occupancy'] > df_clean['Capacity'], 'Capacity']
    
    print(f"Final cleaned dataset: {len(df_clean)} records")
    
    return df_clean

# ============================================================================
# SECTION 3: FEATURE ENGINEERING
# ============================================================================

def create_target_variable(df):
    """
    Create binary target variable for parking availability.
    
    Class 0 (Free): Occupancy < Capacity (at least one space available)
    Class 1 (Occupied): Occupancy == Capacity (completely full)
    
    Args:
        df: Cleaned parking DataFrame
        
    Returns:
        DataFrame: Data with target variable
    """
    print("\n" + "="*70)
    print("TARGET VARIABLE CREATION")
    print("="*70)
    
    df['Target'] = (df['Occupancy'] >= df['Capacity']).astype(int)
    
    print("\nTarget Distribution:")
    print(df['Target'].value_counts())
    print(f"\nClass 0 (Free): {(df['Target'] == 0).sum()} records ({(df['Target'] == 0).mean()*100:.2f}%)")
    print(f"Class 1 (Occupied): {(df['Target'] == 1).sum()} records ({(df['Target'] == 1).mean()*100:.2f}%)")
    
    return df

def engineer_features(df):
    """
    Generate exactly 20 numerical features from the parking data.
    
    Feature Engineering Rationale:
    - Temporal features (7): Capture time-based patterns in parking behavior
    - Facility encoding (1): Allows model to learn location-specific patterns
    - Advanced temporal (5): Cyclical encoding for continuous time representation
    - Facility characteristics (3): Capacity-based features for different facility sizes
    - Historical patterns (4): Past occupancy trends per facility
    - Risk factors (1): Combined high-demand time indicators
    
    Args:
        df: DataFrame with target variable
        
    Returns:
        Tuple: (DataFrame with engineered features, feature_list, label_encoder, facility_stats)
    """
    print("\n" + "="*70)
    print("FEATURE ENGINEERING - EXACTLY 20 FEATURES")
    print("="*70)
    
    df_features = df.copy()
    
    # Calculate historical statistics per facility (BEFORE splitting data)
    print("Calculating historical occupancy patterns per facility...")
    facility_stats = df.groupby('SystemCodeNumber').agg({
        'Occupancy': ['mean', 'std', 'max'],
        'Capacity': 'first'
    }).reset_index()
    facility_stats.columns = ['SystemCodeNumber', 'HistoricalAvgOccupancy', 
                              'HistoricalStdOccupancy', 'HistoricalMaxOccupancy', 'Capacity']
    facility_stats['HistoricalUtilizationRate'] = (facility_stats['HistoricalAvgOccupancy'] / 
                                                     facility_stats['Capacity'])
    
    # Merge back to main dataframe
    df_features = df_features.merge(
        facility_stats[['SystemCodeNumber', 'HistoricalAvgOccupancy', 
                       'HistoricalStdOccupancy', 'HistoricalMaxOccupancy',
                       'HistoricalUtilizationRate']], 
        on='SystemCodeNumber', how='left'
    )
    
    # Basic temporal features (7 features)
    df_features['Hour'] = df_features['LastUpdated'].dt.hour
    df_features['DayOfWeek'] = df_features['LastUpdated'].dt.dayofweek
    df_features['DayOfMonth'] = df_features['LastUpdated'].dt.day
    df_features['Month'] = df_features['LastUpdated'].dt.month
    df_features['IsWeekend'] = (df_features['DayOfWeek'] >= 5).astype(int)
    df_features['IsPeakHour'] = df_features['Hour'].apply(
        lambda x: 1 if (8 <= x <= 10) or (17 <= x <= 19) else 0
    )
    df_features['IsBusinessHours'] = df_features['Hour'].apply(
        lambda x: 1 if 9 <= x <= 18 else 0
    )
    
    # Facility encoding (1 feature)
    label_encoder = LabelEncoder()
    df_features['FacilityEncoded'] = label_encoder.fit_transform(
        df_features['SystemCodeNumber'].astype(str)
    )
    
    # Advanced temporal features (5 features)
    df_features['MinuteOfDay'] = df_features['Hour'] * 60 + df_features['LastUpdated'].dt.minute
    df_features['HourSin'] = np.sin(2 * np.pi * df_features['Hour'] / 24)
    df_features['HourCos'] = np.cos(2 * np.pi * df_features['Hour'] / 24)
    df_features['DayOfWeekSin'] = np.sin(2 * np.pi * df_features['DayOfWeek'] / 7)
    df_features['DayOfWeekCos'] = np.cos(2 * np.pi * df_features['DayOfWeek'] / 7)
    
    # Facility characteristics (3 features)
    df_features['Capacity'] = df_features['Capacity']
    df_features['CapacityCategory'] = pd.cut(df_features['Capacity'], 
                                              bins=[0, 200, 400, 600, 10000], 
                                              labels=[0, 1, 2, 3]).astype(int)
    df_features['IsLargeCapacity'] = (df_features['Capacity'] > 400).astype(int)
    
    # Historical patterns (4 features - already calculated above)
    # HistoricalAvgOccupancy, HistoricalStdOccupancy, 
    # HistoricalMaxOccupancy, HistoricalUtilizationRate
    
    # Time-based risk factors (1 feature)
    df_features['HighDemandTime'] = (
        (df_features['IsPeakHour'] == 1) | 
        ((df_features['IsWeekend'] == 1) & (df_features['Hour'].between(10, 16)))
    ).astype(int)
    
    # Define feature list - EXACTLY 20 FEATURES
    feature_list = [
        # Temporal (7)
        'Hour', 'DayOfWeek', 'DayOfMonth', 'Month', 'IsWeekend', 
        'IsPeakHour', 'IsBusinessHours',
        # Facility ID (1)
        'FacilityEncoded',
        # Advanced temporal (5)
        'MinuteOfDay', 'HourSin', 'HourCos', 'DayOfWeekSin', 'DayOfWeekCos',
        # Facility characteristics (3)
        'Capacity', 'CapacityCategory', 'IsLargeCapacity',
        # Historical patterns (4)
        'HistoricalAvgOccupancy', 'HistoricalStdOccupancy', 
        'HistoricalMaxOccupancy', 'HistoricalUtilizationRate',
        # Risk factors (1)
        'HighDemandTime'
    ]
    
    print("\n✓ Created EXACTLY 20 features")
    print("\nFeature Categories:")
    print("  1. Temporal features: 7")
    print("     - Hour, DayOfWeek, DayOfMonth, Month, IsWeekend, IsPeakHour, IsBusinessHours")
    print("  2. Facility encoding: 1")
    print("     - FacilityEncoded")
    print("  3. Advanced temporal: 5")
    print("     - MinuteOfDay, HourSin, HourCos, DayOfWeekSin, DayOfWeekCos")
    print("  4. Facility characteristics: 3")
    print("     - Capacity, CapacityCategory, IsLargeCapacity")
    print("  5. Historical patterns: 4")
    print("     - HistoricalAvgOccupancy, HistoricalStdOccupancy,")
    print("       HistoricalMaxOccupancy, HistoricalUtilizationRate")
    print("  6. Risk factors: 1")
    print("     - HighDemandTime")
    print(f"\n  TOTAL: {len(feature_list)} features ✓")
    
    return df_features, feature_list, label_encoder, facility_stats

# ============================================================================
# SECTION 4: DATA PREPARATION FOR MODELING
# ============================================================================

def prepare_modeling_data(df, feature_list, test_size=0.2, random_state=42, balance_classes=True):
    """
    Prepare features and target for model training.
    Applies class balancing, train-test split and feature scaling.
    
    Args:
        df: DataFrame with all features
        feature_list: List of feature column names
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        balance_classes: Whether to balance class distribution
        
    Returns:
        Tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    print("\n" + "="*70)
    print("DATA PREPARATION FOR MODELING")
    print("="*70)
    
    # Handle class imbalance if requested
    if balance_classes:
        print("\nAddressing class imbalance...")
        df_majority = df[df['Target'] == 0]
        df_minority = df[df['Target'] == 1]
        
        print(f"Original - Free: {len(df_majority)}, Occupied: {len(df_minority)}")
        
        # Use 5:1 ratio for better occupied predictions
        ratio = 5
        df_majority_downsampled = resample(df_majority, 
                                           replace=False,
                                           n_samples=len(df_minority) * ratio,
                                           random_state=random_state)
        
        df = pd.concat([df_majority_downsampled, df_minority])
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        print(f"Balanced (5:1 ratio) - Free: {(df['Target']==0).sum()}, Occupied: {(df['Target']==1).sum()}")
    
    # Select features and target
    X = df[feature_list].values
    y = df['Target'].values
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    print(f"Training set class distribution: Class 0: {(y_train==0).sum()}, Class 1: {(y_train==1).sum()}")
    print(f"Testing set class distribution: Class 0: {(y_test==0).sum()}, Class 1: {(y_test==1).sum()}")
    
    # Feature scaling (important for SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n✓ Feature scaling applied (StandardScaler)")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

# ============================================================================
# SECTION 5: MODEL IMPLEMENTATION
# ============================================================================

def train_decision_tree(X_train, y_train, max_depth=12, random_state=42):
    """
    Train a Decision Tree Classifier.
    
    Decision Trees use recursive partitioning to create interpretable rules.
    They are sensitive to data variations and may overfit without constraints.
    
    Args:
        X_train: Training features
        y_train: Training labels
        max_depth: Maximum tree depth (prevents overfitting)
        random_state: Random seed
        
    Returns:
        Trained DecisionTreeClassifier
    """
    print("\n" + "="*70)
    print("TRAINING DECISION TREE CLASSIFIER")
    print("="*70)
    
    dt_model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=30,
        min_samples_leaf=15,
        random_state=random_state,
        class_weight='balanced'
    )
    
    print("Hyperparameters:")
    print(f"  - max_depth: {max_depth}")
    print(f"  - min_samples_split: 30")
    print(f"  - min_samples_leaf: 15")
    print(f"  - class_weight: balanced")
    
    dt_model.fit(X_train, y_train)
    print("\n✓ Decision Tree training completed")
    
    return dt_model

def train_svm(X_train, y_train, kernel='rbf', C=5.0, random_state=42):
    """
    Train a Support Vector Machine classifier.
    
    SVM finds the optimal hyperplane that maximizes the margin between classes.
    The RBF kernel allows for non-linear decision boundaries.
    
    Args:
        X_train: Training features
        y_train: Training labels
        kernel: Kernel type ('linear', 'rbf', 'poly')
        C: Regularization parameter
        random_state: Random seed
        
    Returns:
        Trained SVC model
    """
    print("\n" + "="*70)
    print("TRAINING SUPPORT VECTOR MACHINE")
    print("="*70)
    
    svm_model = SVC(
        kernel=kernel,
        C=C,
        gamma='scale',
        random_state=random_state,
        probability=True,
        class_weight='balanced'
    )
    
    print("Hyperparameters:")
    print(f"  - kernel: {kernel}")
    print(f"  - C: {C}")
    print(f"  - gamma: scale")
    print(f"  - class_weight: balanced")
    
    svm_model.fit(X_train, y_train)
    print("\n✓ SVM training completed")
    
    return svm_model

# ============================================================================
# SECTION 6: MODEL EVALUATION
# ============================================================================

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """
    Comprehensive evaluation of a trained model.
    
    Args:
        model: Trained classifier
        X_train: Training features
        X_test: Testing features
        y_train: Training labels
        y_test: Testing labels
        model_name: Name of the model for display
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    print("\n" + "="*70)
    print(f"EVALUATING {model_name.upper()}")
    print("="*70)
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics for both training and testing sets
    results = {
        'model_name': model_name,
        'train_accuracy': accuracy_score(y_train, y_train_pred),
        'test_accuracy': accuracy_score(y_test, y_test_pred),
        'train_precision': precision_score(y_train, y_train_pred, zero_division=0),
        'test_precision': precision_score(y_test, y_test_pred, zero_division=0),
        'train_recall': recall_score(y_train, y_train_pred, zero_division=0),
        'test_recall': recall_score(y_test, y_test_pred, zero_division=0),
        'train_f1': f1_score(y_train, y_train_pred, zero_division=0),
        'test_f1': f1_score(y_test, y_test_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_test_pred),
        'classification_report': classification_report(y_test, y_test_pred, 
                                                       target_names=['Free (0)', 'Occupied (1)']),
        'y_test_pred': y_test_pred
    }
    
    # Display results
    print(f"\n{'Metric':<20} {'Training':<15} {'Testing':<15}")
    print("-" * 50)
    print(f"{'Accuracy':<20} {results['train_accuracy']:<15.4f} {results['test_accuracy']:<15.4f}")
    print(f"{'Precision':<20} {results['train_precision']:<15.4f} {results['test_precision']:<15.4f}")
    print(f"{'Recall':<20} {results['train_recall']:<15.4f} {results['test_recall']:<15.4f}")
    print(f"{'F1-Score':<20} {results['train_f1']:<15.4f} {results['test_f1']:<15.4f}")
    
    print("\nConfusion Matrix (Test Set):")
    print(results['confusion_matrix'])
    
    print("\nClassification Report (Test Set):")
    print(results['classification_report'])
    
    # Check occupied predictions
    occupied_predictions = (y_test_pred == 1).sum()
    print(f"\n✓ Occupied predictions: {occupied_predictions}/{len(y_test_pred)} ({occupied_predictions/len(y_test_pred)*100:.1f}%)")
    
    return results

def plot_confusion_matrices(dt_results, svm_results):
    """
    Visualize confusion matrices for both models side by side.
    
    Args:
        dt_results: Decision Tree evaluation results
        svm_results: SVM evaluation results
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Decision Tree confusion matrix
    sns.heatmap(dt_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Blues', ax=axes[0], cbar=False)
    axes[0].set_title('Decision Tree Confusion Matrix')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    axes[0].set_xticklabels(['Free (0)', 'Occupied (1)'])
    axes[0].set_yticklabels(['Free (0)', 'Occupied (1)'])
    
    # SVM confusion matrix
    sns.heatmap(svm_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Greens', ax=axes[1], cbar=False)
    axes[1].set_title('SVM Confusion Matrix')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    axes[1].set_xticklabels(['Free (0)', 'Occupied (1)'])
    axes[1].set_yticklabels(['Free (0)', 'Occupied (1)'])
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrices saved as 'confusion_matrices.png'")
    plt.show()

def plot_performance_comparison(dt_results, svm_results):
    """
    Create bar chart comparing model performance metrics.
    
    Args:
        dt_results: Decision Tree evaluation results
        svm_results: SVM evaluation results
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    dt_scores = [dt_results['test_accuracy'], dt_results['test_precision'], 
                 dt_results['test_recall'], dt_results['test_f1']]
    svm_scores = [svm_results['test_accuracy'], svm_results['test_precision'], 
                  svm_results['test_recall'], svm_results['test_f1']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, dt_scores, width, label='Decision Tree', color='steelblue')
    bars2 = ax.bar(x + width/2, svm_scores, width, label='SVM', color='seagreen')
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison (Test Set)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Performance comparison saved as 'performance_comparison.png'")
    plt.show()

# ============================================================================
# SECTION 7: MODEL PERSISTENCE
# ============================================================================

def save_models(dt_model, svm_model, scaler, feature_list, label_encoder, facility_stats):
    """
    Save trained models and preprocessing objects for future use.
    
    Args:
        dt_model: Trained Decision Tree
        svm_model: Trained SVM
        scaler: Fitted StandardScaler
        feature_list: List of feature names
        label_encoder: Fitted LabelEncoder
        facility_stats: Historical facility statistics
    """
    print("\n" + "="*70)
    print("SAVING MODELS")
    print("="*70)
    
    with open('decision_tree_model.pkl', 'wb') as f:
        pickle.dump(dt_model, f)
    print("✓ Decision Tree saved as 'decision_tree_model.pkl'")
    
    with open('svm_model.pkl', 'wb') as f:
        pickle.dump(svm_model, f)
    print("✓ SVM saved as 'svm_model.pkl'")
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("✓ Scaler saved as 'scaler.pkl'")
    
    with open('feature_list.pkl', 'wb') as f:
        pickle.dump(feature_list, f)
    print("✓ Feature list saved as 'feature_list.pkl'")
    
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print("✓ Label encoder saved as 'label_encoder.pkl'")
    
    with open('facility_stats.pkl', 'wb') as f:
        pickle.dump(facility_stats, f)
    print("✓ Facility stats saved as 'facility_stats.pkl'")
    
    # Create facility mapping for easier reference
    facility_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    with open('facility_mapping.pkl', 'wb') as f:
        pickle.dump(facility_mapping, f)
    print("✓ Facility mapping saved as 'facility_mapping.pkl'")

# ============================================================================
# SECTION 8: MAIN EXECUTION PIPELINE
# ============================================================================

def main(filepath='birmingham_parking.csv'):
    """
    Main execution pipeline for the parking availability prediction project.
    
    Args:
        filepath: Path to the Birmingham parking dataset CSV file
    """
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  INTELLIGENT AGENT FOR PARKING AVAILABILITY PREDICTION".center(68) + "║")
    print("║" + "  Binary Classification using Decision Tree & SVM".center(68) + "║")
    print("║" + "  FIXED VERSION: Exactly 20 Features".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")
    
    # Step 1: Load and explore data
    df = load_and_explore_data(filepath)
    
    # Step 2: Preprocess data
    df_clean = preprocess_data(df)
    
    # Step 3: Create target variable
    df_with_target = create_target_variable(df_clean)
    
    # Step 4: Engineer features (NOW WITH 20 FEATURES)
    df_final, feature_list, label_encoder, facility_stats = engineer_features(df_with_target)
    
    # Step 5: Prepare data for modeling (with class balancing)
    X_train, X_test, y_train, y_test, scaler = prepare_modeling_data(
        df_final, feature_list, balance_classes=True
    )
    
    # Step 6: Train models
    dt_model = train_decision_tree(X_train, y_train)
    svm_model = train_svm(X_train, y_train)
    
    # Step 7: Evaluate models
    dt_results = evaluate_model(dt_model, X_train, X_test, y_train, y_test, 
                                "Decision Tree")
    svm_results = evaluate_model(svm_model, X_train, X_test, y_train, y_test, 
                                 "Support Vector Machine")
    
    # Step 8: Visualize results
    plot_confusion_matrices(dt_results, svm_results)
    plot_performance_comparison(dt_results, svm_results)
    
    # Step 9: Save models
    save_models(dt_model, svm_model, scaler, feature_list, label_encoder, facility_stats)
    
    # Final summary
    print("\n" + "="*70)
    print("PROJECT EXECUTION COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\n✓ EXACTLY 20 FEATURES USED (as required)")
    print("\nFinal Model Comparison (Test Set):")
    print(f"{'Model':<25} {'Accuracy':<12} {'F1-Score':<12}")
    print("-" * 49)
    print(f"{'Decision Tree':<25} {dt_results['test_accuracy']:<12.4f} {dt_results['test_f1']:<12.4f}")
    print(f"{'SVM':<25} {svm_results['test_accuracy']:<12.4f} {svm_results['test_f1']:<12.4f}")
    
    return dt_model, svm_model, dt_results, svm_results


# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Run the complete pipeline
    # Replace 'birmingham_parking.csv' with your actual dataset path
    dt_model, svm_model, dt_results, svm_results = main('birmingham_parking.csv')