import os
import pytest
from app.model import train_model
from app.predict import predict_price

def test_pipeline_and_prediction():
    data_path = 'data/housing_data.csv'
    model_dir = 'models'
    
    score = train_model(data_path, model_dir)
    assert score is not None
    assert os.path.exists(os.path.join(model_dir, 'house_price_model.pkl'))
    
    sample_input = [1200, 3, 6]
    prediction = predict_price(sample_input)
    assert prediction > 0  
