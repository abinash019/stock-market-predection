from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import yfinance as yf
import ta
from datetime import datetime, timedelta
import json
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

class StockPredictor:
    def __init__(self):
        self.model = None
    
    def get_stock_data(self, ticker, period="1y"):
        """Get stock data from Yahoo Finance"""
        try:
            print(f"Fetching data for {ticker}...")
            stock = yf.Ticker(ticker)
            data = stock.history(period=period)
            
            if data.empty:
                return None
            
            data = data.reset_index()
            data['Date'] = pd.to_datetime(data['Date']).dt.strftime('%Y-%m-%d')
            
            print(f"Successfully fetched {len(data)} records for {ticker}")
            return data
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
            return None
    
    def calculate_indicators(self, df):
        """Calculate technical indicators"""
        df_tech = df.copy()
        
        try:
            # Basic indicators
            df_tech['SMA_20'] = df_tech['Close'].rolling(20).mean()
            df_tech['SMA_50'] = df_tech['Close'].rolling(50).mean()
            df_tech['RSI'] = ta.momentum.RSIIndicator(df_tech['Close']).rsi()
            df_tech['Price_Change'] = df_tech['Close'].pct_change()
            
            return df_tech
        except Exception as e:
            print(f"Error calculating indicators: {e}")
            return df

predictor = StockPredictor()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/stock/<ticker>')
def get_stock_data(ticker):
    """API endpoint to get stock data"""
    try:
        period = request.args.get('period', '1y')
        
        print(f"API Request for {ticker}, period: {period}")
        
        data = predictor.get_stock_data(ticker, period)
        if data is None:
            return jsonify({'error': f'Failed to fetch stock data for {ticker}'}), 400
        
        # Calculate indicators
        data_with_indicators = predictor.calculate_indicators(data)
        
        # Convert to JSON format
        result = {
            'ticker': ticker,
            'period': period,
            'data': data_with_indicators.tail(100).to_dict('records')
        }
        
        print(f"Successfully returning data for {ticker}")
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in API: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/<ticker>')
def predict_stock(ticker):
    """API endpoint for prediction"""
    try:
        data = predictor.get_stock_data(ticker, "6mo")
        if data is None or len(data) < 2:
            return jsonify({'error': 'Not enough data for prediction'}), 400
        
        # Simple prediction logic
        latest = data.iloc[-1]
        prev = data.iloc[-2]
        
        price_change = latest['Close'] - prev['Close']
        prediction = "UP" if price_change > 0 else "DOWN"
        confidence = min(abs(price_change / prev['Close']), 0.1)  # Cap at 10%
        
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

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

if __name__ == '__main__':
    print("Starting Flask server...")
    print("Available endpoints:")
    print("  GET /api/stock/<ticker>")
    print("  GET /api/predict/<ticker>") 
    print("  GET /api/health")
    print("  GET /")
    
    app.run(host='127.0.0.1', port=8000, debug=True)