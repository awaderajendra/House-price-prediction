import pickle
import os
import numpy as np

def predict_price(features, model_path='models/house_price_model.pkl'):
    
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file missing! Please run model.py first.")
    
    with open(model_path, 'rb') as f:
        model, scaler = pickle.load(f)
        
    features_scaled = scaler.transform(np.array(features).reshape(1, -1))
    prediction = model.predict(features_scaled)
    
    return float(prediction[0])

if __name__ == "__main__":
    
    sample_house = [1300, 3, 7]
    estimated_price = predict_price(sample_house)
    print(f"Estimated House Price: ${estimated_price:,.2f}")
