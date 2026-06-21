def calculate_investment_metrics(price_lacs, down_payment_percent, interest_rate_percent, loan_term_years, monthly_rent):
    """
    Tính toán các chỉ số đầu tư bất động sản.
    price_lacs: Giá nhà (Lacs)
    down_payment_percent: % Trả trước
    interest_rate_percent: Lãi suất năm (%)
    loan_term_years: Thời hạn vay (năm)
    monthly_rent: Giá cho thuê dự kiến hàng tháng (Rupees)
    
    1 Lac = 100,000 Rupees
    """
    total_price = price_lacs * 100000
    down_payment = total_price * (down_payment_percent / 100)
    loan_amount = total_price - down_payment
    
    # Lãi suất tháng
    r = (interest_rate_percent / 100) / 12
    n = loan_term_years * 12
    
    # EMI (Equated Monthly Installment) - Tiền trả góp hàng tháng
    if r > 0 and n > 0:
        emi = loan_amount * r * ((1 + r)**n) / (((1 + r)**n) - 1)
    else:
        emi = loan_amount / n if n > 0 else 0
        
    # Rental Yield (Tỷ suất lợi nhuận cho thuê)
    annual_rent = monthly_rent * 12
    rental_yield = (annual_rent / total_price) * 100 if total_price > 0 else 0
    
    # Cash Flow Hàng tháng (Cho thuê - Trả góp)
    monthly_cash_flow = monthly_rent - emi
    
    metrics = {
        'total_price': total_price,
        'down_payment': down_payment,
        'loan_amount': loan_amount,
        'emi': emi,
        'annual_rent': annual_rent,
        'rental_yield': rental_yield,
        'monthly_cash_flow': monthly_cash_flow
    }
    
    return metrics
