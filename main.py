# =============================================================================
# ROBUST STOCK PREDICTION SYSTEM WITH MULTIPLE FALLBACKS
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import ta
from datetime import datetime, timedelta
import os
import requests
import warnings
warnings.filterwarnings('ignore')

# Try to import ML libraries, but continue without them if not available
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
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

# =============================================================================
# 1. DATA COLLECTION - ULTRA ROBUST VERSION
# =============================================================================

def collect_stock_data_robust(ticker, start_date, end_date):
    """Collect stock data with multiple fallback options"""
    print(f"Attempting to download stock data for {ticker}...")
    
    # List of reliable tickers to try
    reliable_tickers = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY', 'QQQ']
    
    for current_ticker in [ticker] + reliable_tickers:
        try:
            print(f"Trying {current_ticker}...")
            
            # Method 1: Try with different parameters
            stock_data = yf.download(
                current_ticker, 
                start=start_date, 
                end=end_date, 
                auto_adjust=True,
                progress=False
            )
            
            if not stock_data.empty and len(stock_data) > 100:
                stock_data = stock_data.reset_index()
                
                # Ensure Date column is proper datetime
                if 'Date' in stock_data.columns:
                    stock_data['Date'] = pd.to_datetime(stock_data['Date']).dt.date
                else:
                    stock_data['Date'] = pd.to_datetime(stock_data.index).date
                
                print(f"✓ Successfully downloaded {len(stock_data)} days of {current_ticker} data")
                return stock_data, current_ticker
                
        except Exception as e:
            print(f"✗ Failed to download {current_ticker}: {e}")
            continue
    
    # If all downloads fail, create synthetic data for demonstration
    print("All downloads failed. Creating synthetic stock data for demonstration...")
    return create_synthetic_data(start_date, end_date), "SYNTHETIC"

def create_synthetic_data(start_date, end_date):
    """Create realistic synthetic stock data for demonstration"""
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    # Remove weekends
    dates = dates[dates.dayofweek < 5]
    
    # Create realistic price data with trends and volatility
    np.random.seed(42)
    n_days = len(dates)
    
    # Start with a base price
    base_price = 150
    
    # Generate random walk with drift
    returns = np.random.normal(0.0005, 0.02, n_days)  # Small positive drift
    prices = base_price * np.exp(np.cumsum(returns))
    
    # Create OHLC data
    data = []
    for i, date in enumerate(dates):
        close_price = prices[i]
        # Generate realistic OHLC based on close price
        open_price = close_price * (1 + np.random.normal(0, 0.005))
        high_price = max(open_price, close_price) * (1 + abs(np.random.normal(0, 0.01)))
        low_price = min(open_price, close_price) * (1 - abs(np.random.normal(0, 0.01)))
        volume = np.random.randint(1000000, 50000000)
        
        data.append({
            'Date': date.date(),
            'Open': open_price,
            'High': high_price,
            'Low': low_price,
            'Close': close_price,
            'Volume': volume
        })
    
    synthetic_data = pd.DataFrame(data)
    print(f"✓ Created synthetic data with {len(synthetic_data)} trading days")
    return synthetic_data

def collect_tweet_data(stock_ticker, start_date, end_date, max_tweets=1000):
    """Collect tweets about the stock - SIMPLIFIED FOR DEMO"""
    print(f"Using mock sentiment data for {stock_ticker} (real Twitter API requires authentication)")
    
    # Create realistic mock tweet data
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    dates = dates[dates.dayofweek < 5]  # Only business days
    
    mock_tweets = []
    tweet_templates = [
        f"${stock_ticker} looking strong today!",
        f"Concerned about ${stock_ticker} earnings",
        f"${stock_ticker} breaking out to new highs!",
        f"Market volatility affecting ${stock_ticker}",
        f"Bullish on ${stock_ticker} long-term",
        f"${stock_ticker} technical analysis shows potential",
        f"Negative news impacting ${stock_ticker}",
        f"${stock_ticker} earnings exceed expectations!",
        f"Trading ${stock_ticker} options today",
        f"${stock_ticker} dividend announcement coming"
    ]
    
    for date in dates:
        # Create 2-8 mock tweets per day
        num_tweets = np.random.randint(2, 9)
        for i in range(num_tweets):
            template = np.random.choice(tweet_templates)
            mock_tweets.append({
                'Datetime': date + timedelta(hours=np.random.randint(9, 17)),  # Market hours
                'Tweet_Id': f"mock_{date.strftime('%Y%m%d')}_{i}",
                'Text': template,
                'Username': f'trader_{np.random.randint(1000, 9999)}'
            })
    
    tweet_df = pd.DataFrame(mock_tweets)
    tweet_df['Date'] = tweet_df['Datetime'].dt.date
    print(f"✓ Created {len(tweet_df)} mock tweets")
    return tweet_df

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

def calculate_technical_indicators(df):
    """Calculate technical indicators using the ta library"""
    print("Calculating technical indicators...")
    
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
        df_tech['BB_Width'] = df_tech['BB_Upper'] - df_tech['BB_Lower']
        
        # Volume Indicators
        df_tech['Volume_SMA'] = df_tech['Volume'].rolling(window=20).mean()
        
        # Additional features
        df_tech['Price_Change'] = df_tech['Close'].pct_change()
        df_tech['High_Low_Ratio'] = (df_tech['High'] - df_tech['Low']) / df_tech['Close']
        df_tech['Close_Open_Ratio'] = (df_tech['Close'] - df_tech['Open']) / df_tech['Open']
        
        print("✓ Technical indicators calculated successfully!")
        
    except Exception as e:
        print(f"⚠ Some technical indicators failed: {e}")
        # Continue with basic features
    
    return df_tech

def analyze_sentiment(tweet_df):
    """Perform realistic sentiment analysis on tweets"""
    print("Performing Sentiment Analysis...")
    
    # Create realistic sentiment patterns
    np.random.seed(42)
    
    sentiment_results = []
    positive_words = ['strong', 'bullish', 'breaking out', 'exceed', 'highs', 'potential']
    negative_words = ['concerned', 'volatility', 'negative', 'impacting']
    
    for _, tweet in tweet_df.iterrows():
        text = tweet['Text'].lower()
        
        # Determine sentiment based on content
        positive_score = sum(1 for word in positive_words if word in text)
        negative_score = sum(1 for word in negative_words if word in text)
        
        if positive_score > negative_score:
            sentiment = 'positive'
            score = np.random.uniform(0.6, 0.95)
        elif negative_score > positive_score:
            sentiment = 'negative'
            score = np.random.uniform(0.6, 0.95)
        else:
            sentiment = 'neutral'
            score = np.random.uniform(0.3, 0.6)
        
        # Add some random market correlation
        if 'earnings' in text and 'exceed' in text:
            sentiment = 'positive'
            score = 0.9
        elif 'concerned' in text or 'negative' in text:
            sentiment = 'negative'
            score = 0.8
        
        sentiment_results.append({
            'sentiment_label': sentiment,
            'sentiment_score': score,
            'sentiment_compound': score if sentiment == 'positive' else -score if sentiment == 'negative' else 0
        })
    
    # Add sentiment results to dataframe
    sentiment_df = pd.DataFrame(sentiment_results)
    result_df = pd.concat([tweet_df.reset_index(drop=True), sentiment_df], axis=1)
    
    print(f"✓ Sentiment analysis completed on {len(result_df)} tweets")
    return result_df

# =============================================================================
# 3. DATA PREPARATION FOR MODELING
# =============================================================================

def prepare_features_targets(combined_df):
    """Prepare features and targets for machine learning models"""
    
    # Create target variable: Next day's price movement (1=UP, 0=DOWN)
    combined_df['Price_Tomorrow'] = combined_df['Close'].shift(-1)
    combined_df['Target'] = (combined_df['Price_Tomorrow'] > combined_df['Close']).astype(int)
    
    # Select available features
    all_possible_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
        'MACD', 'MACD_Signal', 'MACD_Histogram', 'RSI',
        'BB_Upper', 'BB_Lower', 'BB_Middle', 'BB_Width',
        'Volume_SMA', 'Price_Change', 'High_Low_Ratio', 'Close_Open_Ratio',
        'daily_sentiment'
    ]
    
    available_features = [col for col in all_possible_features if col in combined_df.columns]
    print(f"Using {len(available_features)} features for modeling")
    
    # Remove rows with NaN values
    model_data = combined_df[available_features + ['Target']].dropna()
    
    print(f"✓ Prepared {len(model_data)} samples for modeling")
    return model_data, available_features

def create_sequences(data, features, sequence_length=60):
    """Create sequences for LSTM model"""
    X, y = [], []
    
    data_values = data[features].values
    
    for i in range(sequence_length, len(data)):
        X.append(data_values[i-sequence_length:i])
        y.append(data['Target'].iloc[i])
    
    return np.array(X), np.array(y)

# =============================================================================
# 4. MODEL BUILDING
# =============================================================================

def build_lstm_model(input_shape):
    """Build LSTM model architecture"""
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

def train_models(X_train, X_test, y_train, y_test, X_train_seq, X_test_seq):
    """Train all three models and return results"""
    
    models = {}
    predictions = {}
    
    if ML_AVAILABLE:
        # Scale features for traditional ML models
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 1. Random Forest
        print("Training Random Forest...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf_model.fit(X_train_scaled, y_train)
        models['Random Forest'] = rf_model
        predictions['Random Forest'] = rf_model.predict(X_test_scaled)
        
        # 2. SVM
        print("Training SVM...")
        svm_model = SVC(kernel='rbf', probability=True, random_state=42)
        svm_model.fit(X_train_scaled, y_train)
        models['SVM'] = svm_model
        predictions['SVM'] = svm_model.predict(X_test_scaled)
    else:
        print("Skipping Random Forest and SVM (scikit-learn not available)")
    
    # 3. LSTM
    if TENSORFLOW_AVAILABLE and len(X_train_seq) > 0:
        print("Training LSTM...")
        try:
            lstm_model = build_lstm_model((X_train_seq.shape[1], X_train_seq.shape[2]))
            
            history = lstm_model.fit(
                X_train_seq, y_train,
                epochs=15,  # Reduced for faster training
                batch_size=32,
                validation_data=(X_test_seq, y_test),
                verbose=1,
                shuffle=False
            )
            
            models['LSTM'] = lstm_model
            lstm_predictions = (lstm_model.predict(X_test_seq) > 0.5).astype(int).flatten()
            predictions['LSTM'] = lstm_predictions
            
        except Exception as e:
            print(f"LSTM training failed: {e}")
    else:
        print("Skipping LSTM (TensorFlow not available or no sequence data)")
    
    return models, predictions

# =============================================================================
# 5. EVALUATION AND VISUALIZATION
# =============================================================================

def evaluate_models(predictions, y_test):
    """Evaluate and compare model performance"""
    results = {}
    
    for model_name, y_pred in predictions.items():
        if len(y_pred) == len(y_test) and len(y_pred) > 0:
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            
            results[model_name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall
            }
            
            print(f"\n{model_name} Performance:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
    
    return results

def plot_results(combined_df, results):
    """Plot stock data and model results"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Stock Price
    axes[0,0].plot(combined_df.index, combined_df['Close'], label='Close Price', linewidth=2)
    axes[0,0].set_title('Stock Price Over Time')
    axes[0,0].set_ylabel('Price ($)')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Sentiment vs Price
    if 'daily_sentiment' in combined_df.columns:
        ax2 = axes[0,1].twinx()
        axes[0,1].bar(combined_df.index, combined_df['daily_sentiment'], 
                     alpha=0.6, color='orange', label='Daily Sentiment')
        ax2.plot(combined_df.index, combined_df['Close'], 'b-', label='Close Price', linewidth=1)
        axes[0,1].set_title('Sentiment vs Stock Price')
        axes[0,1].set_ylabel('Sentiment Score')
        ax2.set_ylabel('Price ($)')
        axes[0,1].legend(loc='upper left')
        ax2.legend(loc='upper right')
    
    # Plot 3: Technical Indicators
    if 'RSI' in combined_df.columns:
        axes[1,0].plot(combined_df.index, combined_df['RSI'], label='RSI', color='purple')
        axes[1,0].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
        axes[1,0].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
        axes[1,0].set_title('RSI Indicator')
        axes[1,0].set_ylabel('RSI')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Model Comparison
    if results:
        models = list(results.keys())
        metrics = ['Accuracy', 'Precision', 'Recall']
        
        for i, metric in enumerate(metrics):
            values = [results[model][metric] for model in models]
            axes[1,1].bar([m + f'_{metric}' for m in models], values, 
                         alpha=0.7, label=metric)
        
        axes[1,1].set_title('Model Performance Comparison')
        axes[1,1].set_ylabel('Score')
        axes[1,1].tick_params(axis='x', rotation=45)
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    # Configuration
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
    
    TICKER = "AAPL"
    SEQUENCE_LENGTH = 30  # Reduced for smaller datasets
    
    print("=" * 70)
    print("STOCK PRICE PREDICTION USING LSTM & SENTIMENT ANALYSIS")
    print("=" * 70)
    print(f"Period: {start_date} to {end_date}")
    print(f"Target Ticker: {TICKER}")
    print()
    
    # Step 1: Data Collection
    stock_data, used_ticker = collect_stock_data_robust(TICKER, start_date, end_date)
    tweet_data = collect_tweet_data(used_ticker, start_date, end_date)
    
    # Step 2: Feature Engineering
    stock_data_tech = calculate_technical_indicators(stock_data)
    sentiment_data = analyze_sentiment(tweet_data)
    
    # Aggregate daily sentiment
    daily_sentiment = sentiment_data.groupby('Date')['sentiment_compound'].mean().to_frame('daily_sentiment')
    
    # Combine Data
    combined_df = stock_data_tech.merge(daily_sentiment, left_on='Date', right_index=True, how='left')
    combined_df['daily_sentiment'].fillna(0, inplace=True)
    combined_df.set_index('Date', inplace=True)
    
    print(f"\n✓ Final dataset: {combined_df.shape[0]} trading days, {combined_df.shape[1]} features")
    
    # Step 3: Prepare for Modeling
    model_data, feature_columns = prepare_features_targets(combined_df)
    
    if len(model_data) < SEQUENCE_LENGTH * 2:
        print(f"⚠ Not enough data for full modeling. Have {len(model_data)}, need {SEQUENCE_LENGTH * 2}")
        print("Proceeding with visualization only...")
        plot_results(combined_df, {})
        return None, None, combined_df
    
    # Split data
    split_index = int(len(model_data) * 0.8)
    train_data = model_data.iloc[:split_index]
    test_data = model_data.iloc[split_index:]
    
    X_train = train_data[feature_columns]
    X_test = test_data[feature_columns]
    y_train = train_data['Target']
    y_test = test_data['Target']
    
    # Prepare sequences for LSTM
    X_train_seq, y_train_seq = create_sequences(train_data, feature_columns, SEQUENCE_LENGTH)
    X_test_seq, y_test_seq = create_sequences(test_data, feature_columns, SEQUENCE_LENGTH)
    
    print(f"\nData splits:")
    print(f"Training: {X_train.shape[0]} samples")
    print(f"Testing: {X_test.shape[0]} samples")
    print(f"LSTM sequences: {X_train_seq.shape[0]} train, {X_test_seq.shape[0]} test")
    
    # Step 4: Train Models
    print("\n" + "="*50)
    print("TRAINING MODELS")
    print("="*50)
    
    models, predictions = train_models(X_train, X_test, y_train, y_test, X_train_seq, y_test_seq)
    
    # Step 5: Evaluate and Visualize
    if predictions:
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        results = evaluate_models(predictions, y_test)
        plot_results(combined_df, results)
    else:
        plot_results(combined_df, {})
    
    # Final Summary
    print("\n" + "="*70)
    print("PROJECT SUMMARY")
    print("="*70)
    print(f"• Dataset: {combined_df.shape[0]} days, {combined_df.shape[1]} features")
    print(f"• Target balance: {model_data['Target'].mean():.1%} UP, {1-model_data['Target'].mean():.1%} DOWN")
    if 'daily_sentiment' in combined_df.columns:
        corr = combined_df['daily_sentiment'].corr(combined_df['Close'].pct_change().shift(-1))
        print(f"• Sentiment-Price correlation: {corr:.4f}")
    print("• Models trained:", list(models.keys()) if models else "None")
    print("="*70)
    
    return models, results if 'results' in locals() else {}, combined_df

if __name__ == "__main__":
    models, results, data = main()