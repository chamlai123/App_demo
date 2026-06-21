import os
import sys
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_preprocessing import load_and_clean_data

def train():
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'house_prices.csv')
    print("Đang tải và làm sạch dữ liệu...")
    X_cat, y_cat, _ = load_and_clean_data(data_path)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_cat, y_cat, test_size=0.2, random_state=42
    )
    
    cat_features = ['location', 'Furnishing']
    
    print("Đang cấu hình và huấn luyện mô hình CatBoost với Uncertainty (Risk Assessment)...")
    # Sử dụng RMSEWithUncertainty và posterior_sampling=True để xuất ra khoảng tin cậy
    model_cb = CatBoostRegressor(
        iterations=2000,
        learning_rate=0.05,
        depth=6,
        cat_features=cat_features,
        loss_function='RMSEWithUncertainty',
        posterior_sampling=True,
        random_seed=42,
        verbose=100
    )
    
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_test, y_test),
        early_stopping_rounds=50
    )
    
    model_save_path = os.path.join(os.path.dirname(__file__), 'catboost_model.cbm')
    model_cb.save_model(model_save_path)
    print(f"Huấn luyện thành công! Mô hình đã được lưu tại: {model_save_path}")

if __name__ == '__main__':
    train()
