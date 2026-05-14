import pickle
import os
from sklearn.linear_model import LinearRegression
from app.preprocess import load_and_preprocess

def train_model(data_path, model_dir):
    
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess(data_path)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    os.makedirs(model_dir, exist_ok=True)
    
    with open(os.path.join(model_dir, 'house_price_model.pkl'), 'wb') as f:
        pickle.dump((model, scaler), f)
        
    return model.score(X_test, y_test)

if __name__ == "__main__":
    score = train_model('data/housing_data.csv', 'models')
    print(f"Model trained successfully! R2 Score: {score:.2f}")
