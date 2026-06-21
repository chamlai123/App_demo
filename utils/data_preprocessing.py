import pandas as pd
import numpy as np
import re
import os

def convert_amount(x):
    if pd.isna(x): return np.nan
    x = str(x).strip()
    if 'Cr' in x:  
        return float(x.replace('Cr','').strip()) * 100.0
    if 'Lac' in x: 
        return float(x.replace('Lac','').strip())
    return np.nan

def extract_area(x):
    if pd.isna(x): return np.nan
    x = str(x).lower().strip()
    match = re.search(r'([\d\.]+)\s*sqft', x)
    if match:
        return float(match.group(1))
    return np.nan

def load_and_clean_data(file_path):
    """
    Tải và làm sạch dữ liệu từ file CSV, giống hệt pipeline trong notebook CODE_FINAL.ipynb
    """
    df_raw = pd.read_csv(file_path, index_col=0)
    
    # 1. Chuyển đổi giá
    df_raw['Price_Total_Lac'] = df_raw['Amount(in rupees)'].apply(convert_amount)
    
    # 2. Rút trích diện tích
    if 'Carpet Area' in df_raw.columns:
        df_raw['Area'] = df_raw['Carpet Area'].apply(extract_area)
    else:
        df_raw['Area'] = np.nan
        
    if 'Super Area' in df_raw.columns:
        df_raw['Area_Super'] = df_raw['Super Area'].apply(extract_area)
        df_raw['Area'] = df_raw['Area'].fillna(df_raw['Area_Super'])
    
    # 3. Tạo df_cleaned
    df_cleaned = df_raw.copy()
    
    if 'Bathroom' in df_cleaned.columns:
        df_cleaned['Bathroom'] = pd.to_numeric(df_cleaned['Bathroom'], errors='coerce')
    if 'Balcony' in df_cleaned.columns:
        df_cleaned['Balcony'] = pd.to_numeric(df_cleaned['Balcony'], errors='coerce')
    if 'Title' in df_cleaned.columns:
        df_cleaned['BHK'] = df_cleaned['Title'].str.extract(r'(\d+)\s*BHK').astype(float)
        
    # 4. Lọc outliers (Bước này tự động loại bỏ các dòng có Price_Total_Lac hoặc Area là NaN)
    df_cleaned = df_cleaned[
        (df_cleaned['Price_Total_Lac'] <= 1250.0) &
        (df_cleaned['Price_Total_Lac'] >= 1.0)   &
        (df_cleaned['Area'] <= 6805.0)            &
        (df_cleaned['Area'] >= 50.0)              &
        (df_cleaned['Bathroom'] <= 10)            &
        (df_cleaned['Bathroom'] >= 1)             &
        (df_cleaned['Balcony'] <= 10)             &
        (df_cleaned['Balcony'] >= 0)
    ]
    
    # Xóa dòng trùng lặp (giống CatBoost section trong notebook)
    df_ml_cat = df_cleaned.dropna(subset=['Price_Total_Lac']).drop_duplicates().copy()
    
    # Features
    num_features = ['Area', 'BHK', 'Bathroom', 'Balcony']
    cat_features_cat = ['location', 'Furnishing']
    
    # Fill missing values
    for col in num_features:
        df_ml_cat[col] = pd.to_numeric(df_ml_cat[col], errors='coerce')
        df_ml_cat[col] = df_ml_cat[col].fillna(df_ml_cat[col].median())
        
    for col in cat_features_cat:
        df_ml_cat[col] = df_ml_cat[col].fillna('Unknown').astype(str)
        
    X_cat = df_ml_cat[num_features + cat_features_cat]
    y_cat = df_ml_cat['Price_Total_Lac']
    
    return X_cat, y_cat, df_ml_cat


def prepare_input_for_prediction(area, bhk, bathroom, balcony, location, furnishing):
    """
    Chuẩn bị dữ liệu đầu vào từ giao diện người dùng thành DataFrame cho CatBoost
    """
    data = {
        'Area': [float(area)],
        'BHK': [float(bhk)],
        'Bathroom': [float(bathroom)],
        'Balcony': [float(balcony)],
        'location': [str(location)],
        'Furnishing': [str(furnishing)]
    }
    return pd.DataFrame(data)
