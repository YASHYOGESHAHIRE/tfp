import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def train_on_improved_data():
    """Train model on enhanced_training_data_improved.csv"""
    print("🚂 Training Model on Improved Data")
    print("=" * 50)
    
    # Load the improved data
    print("📂 Loading enhanced_training_data_improved.csv...")
    df = pd.read_csv('enhanced_training_data_improved.csv')
    print(f"   Data shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    # Display data info
    print(f"\n📊 Data Overview:")
    print(f"   Total records: {len(df):,}")
    print(f"   Train types: {df['train_type'].value_counts().to_dict()}")
    print(f"   Priority distribution: {df['train_priority'].value_counts().sort_index().to_dict()}")
    
    # Prepare features
    print(f"\n🔧 Preparing features...")
    feature_cols = [
        'departure_delay_minutes', 'scheduled_travel_time_minutes', 
        'distance_between_stations_km', 'train_priority', 'time_priority',
        'is_weekend', 'avg_speed_kmh', 'route_complexity',
        'train_type_encoded', 'day_of_week_encoded', 'time_of_day_encoded',
        'season_encoded', 'from_station_code_encoded', 'to_station_code_encoded'
    ]
    
    # Check which features exist
    available_features = [col for col in feature_cols if col in df.columns]
    missing_features = [col for col in feature_cols if col not in df.columns]
    
    print(f"   Available features: {len(available_features)}")
    print(f"   Missing features: {missing_features}")
    
    # Use available features
    X = df[available_features]
    y = df['target_arrival_delay']  # Target column
    
    print(f"   Feature matrix shape: {X.shape}")
    print(f"   Target range: {y.min():.2f} to {y.max():.2f} minutes")
    
    # Clean data
    print(f"\n🧹 Cleaning data...")
    # Remove any remaining infinity or NaN values
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Check for NaN values
    nan_counts = X.isnull().sum()
    if nan_counts.sum() > 0:
        print(f"   Found NaN values: {dict(nan_counts[nan_counts > 0])}")
        X = X.fillna(X.median())
    
    # Remove rows where target is NaN
    valid_indices = ~y.isnull()
    X = X[valid_indices]
    y = y[valid_indices]
    
    print(f"   Final data shape: {X.shape}")
    
    # Split data
    print(f"\n📊 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"   Training set: {X_train.shape[0]:,} samples")
    print(f"   Test set: {X_test.shape[0]:,} samples")
    
    # Train model
    print(f"\n🤖 Training Random Forest model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Make predictions
    print(f"\n🔮 Making predictions...")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_train_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # Print results
    print(f"\n📈 MODEL PERFORMANCE")
    print("=" * 50)
    print(f"TRAINING METRICS:")
    print(f"   R² Score: {train_r2:.4f}")
    print(f"   MAE: {train_mae:.2f} minutes")
    print(f"   RMSE: {train_rmse:.2f} minutes")
    
    print(f"\nTEST METRICS:")
    print(f"   R² Score: {test_r2:.4f}")
    print(f"   MAE: {test_mae:.2f} minutes")
    print(f"   RMSE: {test_rmse:.2f} minutes")
    
    # Feature importance
    print(f"\n🔍 FEATURE IMPORTANCE (Top 10):")
    feature_importance = pd.DataFrame({
        'feature': available_features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for _, row in feature_importance.head(10).iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")
    
    # Prediction vs Actual comparison
    print(f"\n📊 PREDICTION vs ACTUAL (Sample of 20 test cases):")
    print("-" * 60)
    print(f"{'Index':>5} {'Actual':>8} {'Predicted':>10} {'Error':>8} {'Abs Error':>10}")
    print("-" * 60)
    
    # Show sample predictions
    sample_indices = np.random.choice(len(y_test), min(20, len(y_test)), replace=False)
    for i, idx in enumerate(sample_indices):
        actual = y_test.iloc[idx]
        predicted = y_test_pred[idx]
        error = predicted - actual
        abs_error = abs(error)
        print(f"{i+1:>5} {actual:8.2f} {predicted:10.2f} {error:8.2f} {abs_error:10.2f}")
    
    # Error analysis
    errors = y_test_pred - y_test
    abs_errors = np.abs(errors)
    
    print(f"\n📈 ERROR ANALYSIS:")
    print(f"   Mean Error: {np.mean(errors):.2f} minutes")
    print(f"   Std Error: {np.std(errors):.2f} minutes")
    print(f"   Min Error: {np.min(errors):.2f} minutes")
    print(f"   Max Error: {np.max(errors):.2f} minutes")
    print(f"   Median Absolute Error: {np.median(abs_errors):.2f} minutes")
    
    # Accuracy ranges
    print(f"\n🎯 PREDICTION ACCURACY:")
    print(f"   Within ±5 minutes: {np.sum(abs_errors <= 5) / len(abs_errors) * 100:.1f}%")
    print(f"   Within ±10 minutes: {np.sum(abs_errors <= 10) / len(abs_errors) * 100:.1f}%")
    print(f"   Within ±15 minutes: {np.sum(abs_errors <= 15) / len(abs_errors) * 100:.1f}%")
    print(f"   Within ±30 minutes: {np.sum(abs_errors <= 30) / len(abs_errors) * 100:.1f}%")
    
    # Save model
    model_data = {
        'model': model,
        'feature_columns': available_features,
        'feature_importance': feature_importance,
        'performance': {
            'train_r2': train_r2, 'train_mae': train_mae, 'train_rmse': train_rmse,
            'test_r2': test_r2, 'test_mae': test_mae, 'test_rmse': test_rmse
        }
    }
    
    with open('improved_train_delay_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\n💾 Model saved to: improved_train_delay_model.pkl")
    
    # Save predictions for analysis
    results_df = pd.DataFrame({
        'actual': y_test,
        'predicted': y_test_pred,
        'error': errors,
        'abs_error': abs_errors
    })
    results_df.to_csv('model_predictions.csv', index=False)
    print(f"💾 Predictions saved to: model_predictions.csv")
    
    print(f"\n✅ Training completed successfully!")
    
    return model, feature_importance, {
        'train_r2': train_r2, 'train_mae': train_mae, 'train_rmse': train_rmse,
        'test_r2': test_r2, 'test_mae': test_mae, 'test_rmse': test_rmse
    }

if __name__ == "__main__":
    model, importance, metrics = train_on_improved_data()
