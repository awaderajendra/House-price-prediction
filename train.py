import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.model import train_model

def main():
    print("Starting model training...")
    
    data_path = 'data/housing_data.csv'
    model_dir = 'models'
    
    try:
        # Call the training function from app/model.py
        score = train_model(data_path, model_dir)
        
        print("\nTraining completed successfully!")
        print(f"Model R2 Score: {score:.2f}")
        print(f"Saved model to: {os.path.join(model_dir, 'house_price_model.pkl')}")
        
    except Exception as e:
        print(f"\nError during training: {e}")

if __name__ == "__main__":
    main()
