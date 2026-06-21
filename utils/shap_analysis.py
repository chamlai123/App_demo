import shap
import matplotlib.pyplot as plt
import io

def generate_shap_plot(model, input_df):
    """
    Tính toán SHAP values và tạo biểu đồ waterfall để giải thích giá trị dự đoán
    Trả về:
    - Hình ảnh (Matplotlib Figure)
    - Nhận xét tự động (Dựa trên các biến đóng góp tích cực/tiêu cực lớn nhất)
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(input_df)
    
    # SHAP cho dự đoán đơn lẻ (row 0)
    # Cần kiểm tra xem output của model có phải là đa trị (Uncertainty) không
    # Nếu dùng RMSEWithUncertainty, shap_values có dạng 3D: (1, num_features, 2) hoặc tương tự.
    # Thông thường SHAP của CatBoost RMSEWithUncertainty sẽ explain "mean" tại index 0.
    
    if len(shap_values.shape) == 3:
        # Lấy giá trị giải thích cho output thứ 0 (mean)
        sv = shap_values[:, :, 0]
    else:
        sv = shap_values

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.waterfall(sv[0], show=False)
    plt.tight_layout()
    
    # Tự động nhận xét
    vals = sv.values[0]
    feature_names = input_df.columns
    contributions = list(zip(feature_names, vals))
    
    contributions.sort(key=lambda x: x[1], reverse=True)
    top_positive = [c for c in contributions if c[1] > 0]
    top_negative = [c for c in contributions if c[1] < 0]
    
    insights = []
    if top_positive:
        insights.append(f"Yếu tố làm tăng giá nhiều nhất: **{top_positive[0][0]}** (+{top_positive[0][1]:.2f} Lacs)")
    if top_negative:
        # Tiêu cực lớn nhất là phần tử cuối cùng
        insights.append(f"Yếu tố làm giảm giá nhiều nhất: **{top_negative[-1][0]}** ({top_negative[-1][1]:.2f} Lacs)")
    
    return fig, insights
