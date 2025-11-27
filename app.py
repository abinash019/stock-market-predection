from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import yfinance as yf
import ta
from datetime import datetime, timedelta
import json
import os
from flask_cors import CORS
import warnings
warnings.filterwarnings('ignore')

# Try to import ML libraries
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    ML_AVAILABLE = True
except ImportError:
    print("Scikit-learn not available, skipping ML models")
    ML_AVAILABLE = False

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("TensorFlow not available, skipping LSTM model")
    TENSORFLOW_AVAILABLE = False

app = Flask(__name__)
CORS(app)

class AdvancedStockPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler() if ML_AVAILABLE else None
    
    def get_stock_data(self, ticker, period="1y"):
        """Get stock data from Yahoo Finance"""
        try:
            print(f"📊 Fetching data for {ticker}...")
            stock = yf.Ticker(ticker)
            data = stock.history(period=period)
            
            if data.empty:
                print(f"❌ No data found for {ticker}")
                return None
            
            data = data.reset_index()
            data['Date'] = pd.to_datetime(data['Date']).dt.strftime('%Y-%m-%d')
            
            print(f"✅ Successfully fetched {len(data)} records for {ticker}")
            return data
        except Exception as e:
            print(f"❌ Error downloading {ticker}: {e}")
            return None
    
    def calculate_advanced_indicators(self, df):
        """Calculate advanced technical indicators"""
        print("🔧 Calculating technical indicators...")
        df_tech = df.copy()
        
        try:
            # Trend Indicators
            df_tech['SMA_20'] = ta.trend.sma_indicator(df_tech['Close'], window=20)
            df_tech['SMA_50'] = ta.trend.sma_indicator(df_tech['Close'], window=50)
            df_tech['EMA_12'] = ta.trend.ema_indicator(df_tech['Close'], window=12)
            df_tech['EMA_26'] = ta.trend.ema_indicator(df_tech['Close'], window=26)
            
            # MACD
            macd = ta.trend.MACD(df_tech['Close'])
            df_tech['MACD'] = macd.macd()
            df_tech['MACD_Signal'] = macd.macd_signal()
            df_tech['MACD_Histogram'] = macd.macd_diff()
            
            # Momentum Indicators
            df_tech['RSI'] = ta.momentum.RSIIndicator(df_tech['Close'], window=14).rsi()
            
            # Volatility Indicators
            bb = ta.volatility.BollingerBands(df_tech['Close'], window=20, window_dev=2)
            df_tech['BB_Upper'] = bb.bollinger_hband()
            df_tech['BB_Lower'] = bb.bollinger_lband()
            df_tech['BB_Middle'] = bb.bollinger_mavg()
            
            # Additional features
            df_tech['Price_Change'] = df_tech['Close'].pct_change()
            df_tech['High_Low_Ratio'] = (df_tech['High'] - df_tech['Low']) / df_tech['Close']
            df_tech['Close_Open_Ratio'] = (df_tech['Close'] - df_tech['Open']) / df_tech['Open']
            df_tech['Volume_Change'] = df_tech['Volume'].pct_change()
            
            print("✅ Technical indicators calculated successfully!")
            
        except Exception as e:
            print(f"⚠ Some technical indicators failed: {e}")
        
        return df_tech
    
    def prepare_features_targets(self, df):
        """Prepare features and targets for ML models"""
        # Create target: 1 if price goes up tomorrow, 0 if down
        df_clean = df.copy()
        df_clean['Target'] = (df_clean['Close'].shift(-1) > df_clean['Close']).astype(int)
        
        # Select features
        feature_columns = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
            'MACD', 'MACD_Signal', 'MACD_Histogram', 'RSI',
            'BB_Upper', 'BB_Lower', 'BB_Middle',
            'Price_Change', 'High_Low_Ratio', 'Close_Open_Ratio', 'Volume_Change'
        ]
        
        # Only use available features
        available_features = [col for col in feature_columns if col in df_clean.columns]
        df_clean = df_clean[available_features + ['Target', 'Date']].dropna()
        
        return df_clean, available_features
    
    def create_sequences(self, data, features, sequence_length=30):
        """Create sequences for LSTM model"""
        X, y, dates = [], [], []
        data_values = data[features].values
        
        for i in range(sequence_length, len(data)):
            X.append(data_values[i-sequence_length:i])
            y.append(data['Target'].iloc[i])
            dates.append(data['Date'].iloc[i])
        
        return np.array(X), np.array(y), dates
    
    def build_lstm_model(self, input_shape):
        """Build LSTM model"""
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def calculate_model_metrics(self, y_true, y_pred, y_proba):
        """Calculate comprehensive metrics for model evaluation"""
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Winning rate (for stock prediction context)
        total_trades = len(y_pred)
        winning_trades = np.sum(y_pred == y_true)
        winning_rate = winning_trades / total_trades
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'winning_rate': winning_rate,
            'confusion_matrix': {
                'true_positive': int(tp),
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn)
            },
            'total_predictions': total_trades,
            'winning_predictions': int(winning_trades)
        }
    
    def train_all_models(self, ticker):
        """Train all three models and return comprehensive results"""
        print(f"\n🤖 TRAINING MODELS FOR {ticker}")
        print("=" * 50)
        
        # Get data
        data = self.get_stock_data(ticker, "2y")
        if data is None or len(data) < 100:
            return {"error": "Not enough data to train models"}
        
        # Calculate indicators
        data_with_indicators = self.calculate_advanced_indicators(data)
        
        # Prepare features
        model_data, feature_columns = self.prepare_features_targets(data_with_indicators)
        
        if len(model_data) < 60:
            return {"error": "Not enough data after preprocessing"}
        
        # Split data (80% train, 20% test)
        split_idx = int(len(model_data) * 0.8)
        train_data = model_data.iloc[:split_idx]
        test_data = model_data.iloc[split_idx:]
        
        X_train = train_data[feature_columns]
        X_test = test_data[feature_columns]
        y_train = train_data['Target']
        y_test = test_data['Target']
        test_dates = test_data['Date']
        
        predictions = {
            'ticker': ticker,
            'test_dates': test_dates.tolist(),
            'actual_movements': y_test.tolist(),
            'models': {},
            'comparison': {
                'best_model': '',
                'best_accuracy': 0,
                'model_rankings': []
            }
        }
        
        model_results = []
        
        # 1. RANDOM FOREST
        if ML_AVAILABLE:
            try:
                print("🌲 Training Random Forest...")
                X_train_scaled = self.scaler.fit_transform(X_train)
                X_test_scaled = self.scaler.transform(X_test)
                
                rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                rf_model.fit(X_train_scaled, y_train)
                rf_pred = rf_model.predict(X_test_scaled)
                rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
                
                # Calculate comprehensive metrics
                rf_metrics = self.calculate_model_metrics(y_test, rf_pred, rf_proba)
                
                print(f"✅ Random Forest Accuracy: {rf_metrics['accuracy']:.2%}")
                
                predictions['models']['Random Forest'] = {
                    'predictions': rf_pred.tolist(),
                    'probabilities': rf_proba.tolist(),
                    'metrics': rf_metrics,
                    'type': 'Ensemble Learning',
                    'description': 'Uses multiple decision trees for robust predictions',
                    'icon': '🌲'
                }
                
                model_results.append(('Random Forest', rf_metrics['accuracy']))
                
            except Exception as e:
                print(f"❌ Random Forest failed: {e}")
        
        # 2. SVM
        if ML_AVAILABLE:
            try:
                print("📊 Training SVM...")
                svm_model = SVC(kernel='rbf', probability=True, random_state=42)
                svm_model.fit(X_train_scaled, y_train)
                svm_pred = svm_model.predict(X_test_scaled)
                svm_proba = svm_model.predict_proba(X_test_scaled)[:, 1]
                
                # Calculate comprehensive metrics
                svm_metrics = self.calculate_model_metrics(y_test, svm_pred, svm_proba)
                
                print(f"✅ SVM Accuracy: {svm_metrics['accuracy']:.2%}")
                
                predictions['models']['SVM'] = {
                    'predictions': svm_pred.tolist(),
                    'probabilities': svm_proba.tolist(),
                    'metrics': svm_metrics,
                    'type': 'Support Vector Machine',
                    'description': 'Finds optimal boundary between UP/DOWN classes',
                    'icon': '📊'
                }
                
                model_results.append(('SVM', svm_metrics['accuracy']))
                
            except Exception as e:
                print(f"❌ SVM failed: {e}")
        
        # 3. LSTM
        if TENSORFLOW_AVAILABLE:
            try:
                print("🧠 Training LSTM...")
                # Create sequences
                X_train_seq, y_train_seq, _ = self.create_sequences(train_data, feature_columns, 30)
                X_test_seq, y_test_seq, test_seq_dates = self.create_sequences(test_data, feature_columns, 30)
                
                if len(X_train_seq) > 0 and len(X_test_seq) > 0:
                    lstm_model = self.build_lstm_model((X_train_seq.shape[1], X_train_seq.shape[2]))
                    
                    # Train quickly for demo
                    lstm_model.fit(
                        X_train_seq, y_train_seq,
                        epochs=10,
                        batch_size=32,
                        validation_split=0.2,
                        verbose=0
                    )
                    
                    lstm_proba = lstm_model.predict(X_test_seq).flatten()
                    lstm_pred = (lstm_proba > 0.5).astype(int)
                    
                    # Calculate comprehensive metrics
                    lstm_metrics = self.calculate_model_metrics(y_test_seq, lstm_pred, lstm_proba)
                    
                    print(f"✅ LSTM Accuracy: {lstm_metrics['accuracy']:.2%}")
                    
                    predictions['models']['LSTM'] = {
                        'predictions': lstm_pred.tolist(),
                        'probabilities': lstm_proba.tolist(),
                        'metrics': lstm_metrics,
                        'type': 'Deep Learning',
                        'description': 'Uses memory cells to learn temporal patterns',
                        'icon': '🧠'
                    }
                    
                    predictions['lstm_dates'] = test_seq_dates
                    model_results.append(('LSTM', lstm_metrics['accuracy']))
                    
            except Exception as e:
                print(f"❌ LSTM failed: {e}")
        
        # Determine best model
        if model_results:
            best_model = max(model_results, key=lambda x: x[1])
            predictions['comparison']['best_model'] = best_model[0]
            predictions['comparison']['best_accuracy'] = best_model[1]
            predictions['comparison']['model_rankings'] = sorted(model_results, key=lambda x: x[1], reverse=True)
        
        # Simple current prediction
        latest_data = data_with_indicators.iloc[-1][feature_columns].values.reshape(1, -1)
        current_price = data_with_indicators.iloc[-1]['Close']
        prev_price = data_with_indicators.iloc[-2]['Close']
        
        simple_prediction = "UP" if current_price > prev_price else "DOWN"
        confidence = min(abs(current_price - prev_price) / prev_price, 0.15)
        
        predictions['current'] = {
            'price': round(current_price, 2),
            'prediction': simple_prediction,
            'confidence': round(confidence, 4),
            'price_change': round(current_price - prev_price, 2),
            'price_change_percent': round((current_price - prev_price) / prev_price * 100, 2)
        }
        
        print(f"\n📈 CURRENT PRICE: ${current_price:.2f}")
        print(f"🎯 SIMPLE PREDICTION: {simple_prediction}")
        print(f"💪 CONFIDENCE: {confidence:.2%}")
        print(f"🏆 BEST MODEL: {predictions['comparison']['best_model']} ({predictions['comparison']['best_accuracy']:.2%})")
        
        return predictions

# Initialize the predictor
advanced_predictor = AdvancedStockPredictor()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/stock/<ticker>')
def get_stock_data(ticker):
    """API endpoint to get stock data"""
    try:
        period = request.args.get('period', '1y')
        
        print(f"📥 API Request for {ticker}, period: {period}")
        
        data = advanced_predictor.get_stock_data(ticker, period)
        if data is None:
            return jsonify({'error': f'Failed to fetch stock data for {ticker}'}), 400
        
        # Calculate indicators
        data_with_indicators = advanced_predictor.calculate_advanced_indicators(data)
        
        # Convert to JSON format
        result = {
            'ticker': ticker,
            'period': period,
            'data': data_with_indicators.tail(100).to_dict('records')
        }
        
        print(f"✅ Successfully returning data for {ticker}")
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Error in API: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/<ticker>')
def predict_stock(ticker):
    """API endpoint for prediction - SIMPLE VERSION"""
    try:
        data = advanced_predictor.get_stock_data(ticker, "6mo")
        if data is None or len(data) < 2:
            return jsonify({'error': 'Not enough data for prediction'}), 400
        
        # Simple prediction logic
        latest = data.iloc[-1]
        prev = data.iloc[-2]
        
        price_change = latest['Close'] - prev['Close']
        prediction = "UP" if price_change > 0 else "DOWN"
        confidence = min(abs(price_change / prev['Close']), 0.1)
        
        return jsonify({
            'ticker': ticker,
            'prediction': prediction,
            'confidence': round(confidence, 4),
            'current_price': round(latest['Close'], 2),
            'price_change': round(price_change, 2),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/advanced-predict/<ticker>')
def advanced_predict_stock(ticker):
    """API endpoint for advanced prediction with all three models"""
    try:
        print(f"\n🎯 ADVANCED PREDICTION REQUEST FOR {ticker}")
        print("=" * 60)
        
        predictions = advanced_predictor.train_all_models(ticker)
        
        if 'error' in predictions:
            return jsonify({'error': predictions['error']}), 400
        
        # Add timestamp
        predictions['timestamp'] = datetime.now().isoformat()
        predictions['model_count'] = len(predictions['models'])
        
        print(f"\n🏁 PREDICTION SUMMARY FOR {ticker}:")
        print(f"📊 Models trained: {list(predictions['models'].keys())}")
        for model_name, model_data in predictions['models'].items():
            print(f"   {model_name}: {model_data['metrics']['accuracy']:.2%} accuracy")
        print(f"🎯 Current Prediction: {predictions['current']['prediction']}")
        print(f"💪 Confidence: {predictions['current']['confidence']:.2%}")
        print(f"🏆 Best Model: {predictions['comparison']['best_model']}")
        
        return jsonify(predictions)
        
    except Exception as e:
        print(f"❌ Advanced prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy', 
        'timestamp': datetime.now().isoformat(),
        'ml_available': ML_AVAILABLE,
        'tensorflow_available': TENSORFLOW_AVAILABLE
    })

if __name__ == '__main__':
    print("🚀 Starting Advanced Stock Prediction Server...")
    print("=" * 50)
    print("Available endpoints:")
    print("  GET /api/stock/<ticker>")
    print("  GET /api/predict/<ticker>") 
    print("  GET /api/advanced-predict/<ticker>  ← All three models with comparison")
    print("  GET /api/health")
    print("  GET /")
    print("=" * 50)
    
    app.run(host='127.0.0.1', port=8000, debug=True)