import streamlit as st
import pandas as pd
import os
from catboost import CatBoostRegressor

# Import utilities
from utils.data_preprocessing import load_and_clean_data, prepare_input_for_prediction
from utils.prediction import predict_price, what_if_simulation
from utils.shap_analysis import generate_shap_plot
from utils.investment import calculate_investment_metrics

# --- Cấu hình giao diện Streamlit ---
st.set_page_config(
    page_title="Hệ Hỗ Trợ Quyết Định Bất Động Sản",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Tùy chỉnh CSS theo phong cách tối giản, màu trung tính ---
st.markdown("""
    <style>
    /* Tổng quan */
    body {
        font-family: 'Inter', sans-serif;
        color: #333333;
        background-color: #FAFAFA;
    }
    /* Loại bỏ khoảng trắng không cần thiết */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Tùy chỉnh thẻ (Tabs) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0 0;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #555555;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EEEEEE;
        color: #111111;
        font-weight: 600;
        border-bottom: 2px solid #333333;
    }
    /* Tùy chỉnh Sidebar */
    [data-testid="stSidebar"] {
        background-color: #F0F0F0;
        padding: 1rem;
    }
    /* Khung kết quả nổi bật */
    .metric-card {
        background-color: #FFFFFF;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border: 1px solid #EAEAEA;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-title {
        font-size: 14px;
        color: #666666;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #111111;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Hàm nạp dữ liệu và mô hình (có cache để tối ưu) ---
@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'house_prices.csv')
    X_cat, y_cat, df_ml = load_and_clean_data(data_path)
    return X_cat, df_ml

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model', 'catboost_model.cbm')
    model = CatBoostRegressor()
    if os.path.exists(model_path):
        model.load_model(model_path)
        return model
    else:
        return None

# Nạp dữ liệu
X_cat, df_ml = load_data()
model = load_model()

# Lấy danh sách giá trị duy nhất cho dropdown
locations = sorted(X_cat['location'].unique().tolist())
furnishings = sorted(X_cat['Furnishing'].unique().tolist())

# --- Cấu trúc Sidebar ---
st.sidebar.title("Thông số Bất Động Sản")

# Form nhập liệu chính
with st.sidebar.form("input_form"):
    st.subheader("Đặc điểm căn nhà")
    area = st.number_input("Diện tích (Sq.ft)", min_value=50.0, max_value=10000.0, value=1000.0, step=50.0)
    bhk = st.number_input("Số phòng ngủ (BHK)", min_value=1, max_value=10, value=2, step=1)
    bathroom = st.number_input("Số phòng tắm", min_value=1, max_value=10, value=2, step=1)
    balcony = st.number_input("Số ban công", min_value=0, max_value=10, value=1, step=1)
    
    st.subheader("Vị trí & Nội thất")
    location = st.selectbox("Khu vực (Location)", locations)
    furnishing = st.selectbox("Tình trạng nội thất", furnishings)
    
    submit_button = st.form_submit_button(label="Dự Đoán Giá")

# Chuẩn bị input gốc
base_input_df = prepare_input_for_prediction(area, bhk, bathroom, balcony, location, furnishing)

# --- Phần thân chính ---
st.title("Hệ Thống Phân Tích & Định Giá Bất Động Sản")
st.markdown("Cung cấp quyết định đầu tư dựa trên mô hình học máy CatBoost.")

if model is None:
    st.warning("Mô hình chưa được huấn luyện. Vui lòng chạy script huấn luyện mô hình trước.")
    st.stop()

if submit_button or 'base_price' not in st.session_state:
    # Chạy dự đoán gốc
    base_price, lower_bound, upper_bound = predict_price(model, base_input_df)
    st.session_state['base_price'] = base_price
    st.session_state['lower_bound'] = lower_bound
    st.session_state['upper_bound'] = upper_bound

# Khởi tạo Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Mô phỏng Giá & What-If", 
    "Phân tích Rủi ro", 
    "Trợ lý Đàm phán", 
    "Bảng Đầu tư"
])

base_price = st.session_state['base_price']
lower_bound = st.session_state['lower_bound']
upper_bound = st.session_state['upper_bound']

with tab1:
    st.header("Mô phỏng Giá trị Căn nhà")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Giá Dự Đoán (Lacs)</div>
            <div class="metric-value">{base_price:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Biên độ Tối thiểu</div>
            <div class="metric-value">{lower_bound:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Biên độ Tối đa</div>
            <div class="metric-value">{upper_bound:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Mô phỏng Kịch bản Cải tạo (What-If)")
    st.markdown("Thay đổi tình trạng nội thất để xem giá trị căn nhà biến động ra sao.")
    
    col_w1, col_w2 = st.columns([1, 2])
    with col_w1:
        new_furnishing = st.selectbox("Thử nâng cấp nội thất thành:", [f for f in furnishings if f != furnishing])
        simulate_btn = st.button("Chạy Mô Phỏng")
        
    with col_w2:
        if simulate_btn:
            _, new_price = what_if_simulation(model, base_input_df, 'Furnishing', new_furnishing)
            diff = new_price - base_price
            
            st.markdown(f"**Giá gốc ({furnishing}):** {base_price:.2f} Lacs")
            st.markdown(f"**Giá sau cải tạo ({new_furnishing}):** {new_price:.2f} Lacs")
            
            if diff > 0:
                st.success(f"**Insight:** Nếu nâng cấp lên '{new_furnishing}', mô hình dự đoán giá trị căn nhà sẽ tăng thêm **{diff:.2f} Lacs**.")
            elif diff < 0:
                st.error(f"**Insight:** Nếu thay đổi thành '{new_furnishing}', giá trị dự kiến giảm **{abs(diff):.2f} Lacs**.")
            else:
                st.info("Sự thay đổi này không ảnh hưởng nhiều đến giá trị căn nhà.")

with tab2:
    st.header("Phân tích Rủi ro & Khoảng tin cậy")
    st.markdown("Dựa trên độ bất định (Uncertainty) của dữ liệu, mô hình đưa ra khoảng giá hợp lý cho giao dịch.")
    
    # Tính toán spread
    spread = upper_bound - lower_bound
    spread_percent = (spread / base_price) * 100 if base_price > 0 else 0
    
    st.markdown(f"- **Mức độ phân tán:** {spread:.2f} Lacs ({spread_percent:.1f}% so với giá trị cốt lõi)")
    
    if spread_percent > 30:
        st.warning("⚠️ Mức độ bất định cao. Có thể dữ liệu khu vực này ít, hoặc đặc điểm căn nhà rất hiếm. Cần thẩm định thêm từ chuyên gia.")
    elif spread_percent < 10:
        st.success("✅ Mức độ bất định thấp. Khả năng dự đoán của mô hình rất chắc chắn.")
    else:
        st.info("ℹ️ Mức độ rủi ro trung bình, khoảng giá có thể thương lượng trong mức bình thường.")
        
    st.markdown("### Lời khuyên Giao dịch")
    st.markdown(f"- **Dành cho Người mua:** Cố gắng thương lượng về gần mức **{lower_bound:.2f} Lacs** để tối ưu lợi ích.")
    st.markdown(f"- **Dành cho Người bán:** Có thể chào giá khởi điểm quanh **{upper_bound:.2f} Lacs** để trừ hao khi thương lượng.")

with tab3:
    st.header("Trợ lý Đàm phán (Phân tích SHAP)")
    st.markdown("Phân tích các yếu tố đóng góp cụ thể vào định giá căn nhà này. Bạn có thể dùng thông tin này làm lập luận khi đàm phán.")
    
    with st.spinner("Đang tính toán SHAP values..."):
        fig, insights = generate_shap_plot(model, base_input_df)
        st.pyplot(fig)
        
        if insights:
            st.subheader("Nhận xét Tự động")
            for insight in insights:
                st.markdown(f"- {insight}")

with tab4:
    st.header("Bảng Tính Hiệu quả Đầu tư")
    st.markdown("Tính toán dòng tiền và lợi suất nếu mua tài sản này để cho thuê.")
    
    col_i1, col_i2 = st.columns([1, 1])
    with col_i1:
        st.subheader("Thông số tài chính")
        down_payment_percent = st.slider("Tỷ lệ Trả trước (%)", 10, 100, 30, 5)
        interest_rate = st.number_input("Lãi suất năm (%)", value=8.5, step=0.1)
        loan_term = st.number_input("Thời hạn vay (Năm)", value=20, step=1)
        
        # Gợi ý giá thuê ngẫu nhiên (hoặc cho user nhập)
        monthly_rent = st.number_input("Dự kiến Giá Thuê Hàng Tháng (Rupees)", value=25000, step=1000)
        
    with col_i2:
        metrics = calculate_investment_metrics(base_price, down_payment_percent, interest_rate, loan_term, monthly_rent)
        
        st.subheader("Chỉ số Giao dịch")
        st.markdown(f"**Tổng giá trị:** {metrics['total_price']:,.0f} Rupees")
        st.markdown(f"**Trả trước:** {metrics['down_payment']:,.0f} Rupees")
        st.markdown(f"**Khoản vay:** {metrics['loan_amount']:,.0f} Rupees")
        st.markdown(f"**Trả góp hàng tháng (EMI):** {metrics['emi']:,.0f} Rupees")
        
        st.subheader("Đánh giá Dòng tiền")
        st.markdown(f"**Tỷ suất lợi nhuận (Rental Yield):** {metrics['rental_yield']:.2f}% / năm")
        
        if metrics['monthly_cash_flow'] > 0:
            st.success(f"**Dòng tiền hàng tháng:** +{metrics['monthly_cash_flow']:,.0f} Rupees (Dòng tiền dương)")
        else:
            st.error(f"**Dòng tiền hàng tháng:** {metrics['monthly_cash_flow']:,.0f} Rupees (Cần bù lỗ trả góp)")
