#!/bin/bash
echo "🚀 Deploying Stock Prediction System..."
docker build -t stock-predictor .
docker tag stock-predictor:latest yourusername/stock-predictor:latest
docker push yourusername/stock-predictor:latest
echo "✅ Deployment completed!"