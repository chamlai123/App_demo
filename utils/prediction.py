import numpy as np
import pandas as pd

def predict_price(model, input_df):
    """
    Dự đoán giá nhà và khoảng rủi ro (Uncertainty) bằng CatBoost
    Trả về giá trị dự đoán, lower_bound, upper_bound
    """
    # Vì loss_function='RMSEWithUncertainty', model.predict() trả về mảng shape (N, 2) với [mean, variance]
    prediction = model.predict(input_df)
    
    if len(prediction.shape) > 1 and prediction.shape[1] == 2:
        mean_price = prediction[0][0]
        variance = prediction[0][1]
        std_dev = np.sqrt(variance)
        
        # Khoảng tin cậy 95% (1.96 * std)
        lower_bound = max(0, mean_price - 1.96 * std_dev)
        upper_bound = mean_price + 1.96 * std_dev
        return mean_price, lower_bound, upper_bound
    else:
        # Nếu model bình thường, không có uncertainty
        mean_price = prediction[0]
        return mean_price, mean_price * 0.9, mean_price * 1.1

def what_if_simulation(model, base_input_df, variable_to_change, new_value):
    """
    Chạy mô phỏng What-If khi thay đổi một biến duy nhất.
    Trả về giá cũ và giá mới.
    """
    old_price, _, _ = predict_price(model, base_input_df)
    
    new_input_df = base_input_df.copy()
    new_input_df[variable_to_change] = [new_value]
    
    new_price, _, _ = predict_price(model, new_input_df)
    
    return old_price, new_price
