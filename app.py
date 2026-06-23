import math
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


APP_MODE = "website"
SIDEBAR_STATE = "expanded" if APP_MODE == "website" else "collapsed"

st.set_page_config(
    page_title="Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state=SIDEBAR_STATE
)

st.markdown("""
<style>
.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 1220px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(120,120,120,0.25);
    border-radius: 18px;
    padding: 12px 14px;
    background: rgba(128,128,128,0.06);
}

.big-card {
    padding: 1rem;
    border-radius: 18px;
    border: 1px solid rgba(120,120,120,0.25);
    background: rgba(128,128,128,0.07);
    margin-bottom: 0.75rem;
}

.rating-pill, .green-pill, .red-pill, .yellow-pill {
    display:inline-block;
    padding: 7px 11px;
    border-radius: 999px;
    font-weight: 800;
}

.rating-pill {
    border: 1px solid rgba(120,120,120,0.25);
    background: rgba(128,128,128,0.08);
}

.green-pill {
    background: rgba(0, 200, 5, 0.14);
    border: 1px solid rgba(0, 200, 5, 0.35);
}

.red-pill {
    background: rgba(255, 50, 50, 0.14);
    border: 1px solid rgba(255, 50, 50, 0.35);
}

.yellow-pill {
    background: rgba(255, 200, 0, 0.14);
    border: 1px solid rgba(255, 200, 0, 0.35);
}

.small-text {
    font-size: 0.9rem;
    opacity: 0.80;
}

@media only screen and (max-width: 768px) {
    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        padding-top: 0.75rem;
    }
    h1 { font-size: 1.65rem !important; }
    h2 { font-size: 1.25rem !important; }
    h3 { font-size: 1.05rem !important; }
    [data-testid="stMetric"] { margin-bottom: 0.4rem; }
    .stDataFrame { font-size: 0.85rem; }
}
</style>
""", unsafe_allow_html=True)


def safe_float(x):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return float(x)
    except Exception:
        return None


def money(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"${x:,.2f}"


def pct(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{x:,.1f}%"


def number(x):
    if x is None or pd.isna(x):
        return "N/A"
    return f"{x:,.2f}"


def large_money(x):
    if x is None or pd.isna(x):
        return "N/A"
    x = float(x)
    abs_x = abs(x)
    if abs_x >= 1_000_000_000_000:
        return f"${x / 1_000_000_000_000:.2f}T"
    if abs_x >= 1_000_000_000:
        return f"${x / 1_000_000_000:.2f}B"
    if abs_x >= 1_000_000:
        return f"${x / 1_000_000:.2f}M"
    return f"${x:,.0f}"


@st.cache_data(ttl=600)
def load_stock(ticker: str, period: str):
    tk = yf.Ticker(ticker)
    hist = tk.history(period=period, auto_adjust=True)
    try:
        info = tk.get_info()
    except Exception:
        info = {}
    try:
        cashflow = tk.cashflow
    except Exception:
        cashflow = pd.DataFrame()
    return hist, info, cashflow


def add_technicals(df: pd.DataFrame):
    out = df.copy()
    close = out["Close"]

    out["MA20"] = close.rolling(20).mean()
    out["MA50"] = close.rolling(50).mean()
    out["MA200"] = close.rolling(200).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()

    return out


def estimate_fair_value(info: dict, cashflow: pd.DataFrame, assumptions: dict):
    shares = safe_float(info.get("sharesOutstanding"))
    fair_values = []
    details = {}

    # DCF estimate using free cash flow when available
    fcf = None
    if isinstance(cashflow, pd.DataFrame) and not cashflow.empty:
        for row_name in ["Free Cash Flow", "FreeCashFlow", "Total Cash From Operating Activities"]:
            if row_name in cashflow.index:
                values = pd.to_numeric(cashflow.loc[row_name], errors="coerce").dropna()
                if len(values) > 0:
                    fcf = float(values.iloc[0])
                    break

    if shares and fcf and fcf > 0:
        growth = assumptions["growth_rate"] / 100
        discount = assumptions["discount_rate"] / 100
        terminal = assumptions["terminal_growth"] / 100
        years = assumptions["years"]

        pv = 0
        future_fcf = fcf
        for year in range(1, years + 1):
            future_fcf *= (1 + growth)
            pv += future_fcf / ((1 + discount) ** year)

        terminal_value = (future_fcf * (1 + terminal)) / max(discount - terminal, 0.01)
        pv_terminal = terminal_value / ((1 + discount) ** years)
        equity_value = pv + pv_terminal
        dcf_per_share = equity_value / shares

        if dcf_per_share > 0 and np.isfinite(dcf_per_share):
            fair_values.append(("DCF", dcf_per_share))
            details["DCF fair value"] = dcf_per_share

    # P/E estimate
    forward_eps = safe_float(info.get("forwardEps") or info.get("trailingEps"))
    if forward_eps and forward_eps > 0:
        pe_value = forward_eps * assumptions["fair_pe"]
        fair_values.append(("P/E", pe_value))
        details["P/E fair value"] = pe_value

    # P/S estimate
    revenue = safe_float(info.get("totalRevenue"))
    if shares and revenue and revenue > 0:
        sales_per_share = revenue / shares
        ps_value = sales_per_share * assumptions["fair_ps"]
        fair_values.append(("P/S", ps_value))
        details["P/S fair value"] = ps_value

    if not fair_values:
        return None, details

    weights = {"DCF": 0.50, "P/E": 0.35, "P/S": 0.15}
    total_weight = sum(weights[name] for name, _ in fair_values)
    blended = sum(value * weights[name] for name, value in fair_values) / total_weight
    details["Blended fair value"] = blended
    return blended, details


def valuation_analysis(current_price, fair_value, analyst_target, info):
    score_adjust = 0
    notes = []

    if fair_value:
        upside = ((fair_value / current_price) - 1) * 100
        if upside >= 25:
            score_adjust += 35
            notes.append("Fair value model shows strong upside.")
        elif upside >= 10:
            score_adjust += 25
            notes.append("Fair value model shows moderate upside.")
        elif upside >= -10:
            score_adjust += 10
            notes.append("Stock looks close to fair value.")
        else:
            score_adjust -= 20
            notes.append("Stock may be expensive versus fair value.")

    if analyst_target:
        upside = ((analyst_target / current_price) - 1) * 100
        if upside >= 20:
            score_adjust += 20
            notes.append("Wall Street target suggests upside.")
        elif upside >= 0:
            score_adjust += 10
            notes.append("Wall Street target is slightly above price.")
        else:
            score_adjust -= 10
            notes.append("Wall Street target is below price.")

    forward_pe = safe_float(info.get("forwardPE"))
    ps = safe_float(info.get("priceToSalesTrailing12Months"))

    if forward_pe:
        if forward_pe < 15:
            score_adjust += 15
            notes.append("Forward P/E looks cheap.")
        elif forward_pe <= 30:
            score_adjust += 5
            notes.append("Forward P/E looks moderate.")
        else:
            score_adjust -= 10
            notes.append("Forward P/E is high.")

    if ps:
        if ps < 3:
            score_adjust += 10
            notes.append("Price-to-sales is not stretched.")
        elif ps > 10:
            score_adjust -= 10
            notes.append("Price-to-sales is high.")

    score = max(0, min(100, 50 + score_adjust))

    if score >= 70:
        label = "Undervalued / Attractive"
    elif score >= 45:
        label = "Near Fair Value / Mixed"
    else:
        label = "Overvalued / Expensive"

    return label, score, notes


def technical_analysis(df):
    latest = df.dropna(subset=["Close"]).iloc[-1]
    current = latest["Close"]
    ma20 = latest.get("MA20")
    ma50 = latest.get("MA50")
    ma200 = latest.get("MA200")
    rsi = latest.get("RSI14")
    macd = latest.get("MACD")
    macd_sig = latest.get("MACD_signal")

    score = 50
    notes = []

    if pd.notna(ma20) and current > ma20:
        score += 10
        notes.append("Above 20-day MA: short-term trend is positive.")
    elif pd.notna(ma20):
        score -= 10
        notes.append("Below 20-day MA: short-term trend is weak.")

    if pd.notna(ma50) and current > ma50:
        score += 10
        notes.append("Above 50-day MA: medium trend is positive.")
    elif pd.notna(ma50):
        score -= 10
        notes.append("Below 50-day MA: medium trend is weak.")

    if pd.notna(ma200) and current > ma200:
        score += 15
        notes.append("Above 200-day MA: long-term trend is bullish.")
    elif pd.notna(ma200):
        score -= 15
        notes.append("Below 200-day MA: long-term trend is bearish.")

    if pd.notna(rsi):
        if rsi < 30:
            score += 10
            notes.append("RSI under 30: possibly oversold.")
        elif rsi > 70:
            score -= 10
            notes.append("RSI over 70: possibly overbought.")
        else:
            notes.append("RSI is normal.")

    if pd.notna(macd) and pd.notna(macd_sig):
        if macd > macd_sig:
            score += 10
            notes.append("MACD above signal: momentum improving.")
        else:
            score -= 10
            notes.append("MACD below signal: momentum weakening.")

    score = max(0, min(100, score))

    if score >= 70:
        label = "Bullish Technicals"
    elif score >= 45:
        label = "Neutral / Mixed"
    else:
        label = "Bearish Technicals"

    return label, score, notes


def final_rating(score):
    if score >= 75:
        return "Strong Watch / Potential Buy Setup", "Valuation and technicals look favorable."
    if score >= 60:
        return "Watchlist Buy Zone", "Looks interesting, but risk/reward should be checked."
    if score >= 45:
        return "Hold / Wait for Better Price", "Setup is mixed. A pullback or stronger trend would help."
    return "Avoid / Weak Setup", "Valuation or technicals look weak right now."


def wall_street_rating_from_targets(current_price, target):
    if target:
        upside = ((target / current_price) - 1) * 100
        if upside >= 25:
            return "Wall Street sees strong upside", "green-pill"
        elif upside >= 10:
            return "Wall Street sees moderate upside", "green-pill"
        elif upside >= -5:
            return "Wall Street sees fair value / small upside", "yellow-pill"
        else:
            return "Wall Street sees downside", "red-pill"
    return "Wall Street target unavailable", "yellow-pill"


def valuation_verdict(current_price, fair_value, wall_street_target):
    if fair_value and wall_street_target:
        model_upside = ((fair_value / current_price) - 1) * 100
        street_upside = ((wall_street_target / current_price) - 1) * 100
        avg_upside = (model_upside + street_upside) / 2
    elif fair_value:
        avg_upside = ((fair_value / current_price) - 1) * 100
    elif wall_street_target:
        avg_upside = ((wall_street_target / current_price) - 1) * 100
    else:
        return "Not enough data", "yellow-pill", None

    if avg_upside >= 20:
        return "Looks undervalued", "green-pill", avg_upside
    if avg_upside >= 5:
        return "Slightly undervalued", "green-pill", avg_upside
    if avg_upside >= -5:
        return "Looks fairly valued", "yellow-pill", avg_upside
    return "Looks overvalued", "red-pill", avg_upside


def render_valuation_page(prefix="valuation"):
    st.subheader("Valuation Check")
    st.write("Type a ticker and compare the **current stock price** to what **Wall Street thinks the stock price should be**.")

    val_col1, val_col2 = st.columns([1, 1])
    with val_col1:
        valuation_ticker = st.text_input("Ticker for valuation", value="AAPL", key=f"{prefix}_ticker").upper().strip()
    with val_col2:
        valuation_period = st.selectbox("Price period", ["6mo", "1y", "2y", "5y"], index=1, key=f"{prefix}_period")

    with st.expander("Adjust valuation assumptions"):
        v_growth = st.number_input("Growth %", min_value=0.0, max_value=40.0, value=8.0, step=0.5, key=f"{prefix}_growth")
        v_discount = st.number_input("Discount rate %", min_value=5.0, max_value=20.0, value=10.0, step=0.5, key=f"{prefix}_discount")
        v_terminal = st.number_input("Terminal growth %", min_value=0.0, max_value=5.0, value=2.5, step=0.25, key=f"{prefix}_terminal")
        v_years = st.slider("DCF years", 3, 10, 5, key=f"{prefix}_years")
        v_pe = st.number_input("Fair P/E", min_value=5.0, max_value=80.0, value=22.0, step=0.5, key=f"{prefix}_pe")
        v_ps = st.number_input("Fair P/S", min_value=0.5, max_value=30.0, value=5.0, step=0.5, key=f"{prefix}_ps")

    if not valuation_ticker:
        return

    try:
        v_hist, v_info, v_cashflow = load_stock(valuation_ticker, valuation_period)
    except Exception as e:
        st.error(f"Could not load {valuation_ticker}. Error: {e}")
        return

    if v_hist.empty:
        st.error("No data found. Check the ticker.")
        return

    v_df = add_technicals(v_hist)
    v_current = float(v_df["Close"].dropna().iloc[-1])
    v_prev = float(v_df["Close"].dropna().iloc[-2]) if len(v_df.dropna(subset=["Close"])) > 1 else v_current
    v_day_change = ((v_current / v_prev) - 1) * 100 if v_prev else 0

    v_assumptions = {
        "growth_rate": v_growth,
        "discount_rate": v_discount,
        "terminal_growth": v_terminal,
        "years": v_years,
        "fair_pe": v_pe,
        "fair_ps": v_ps,
    }

    v_fair_value, v_fair_details = estimate_fair_value(v_info, v_cashflow, v_assumptions)

    v_target_mean = safe_float(v_info.get("targetMeanPrice"))
    v_target_median = safe_float(v_info.get("targetMedianPrice"))
    v_target_low = safe_float(v_info.get("targetLowPrice"))
    v_target_high = safe_float(v_info.get("targetHighPrice"))
    v_num_analysts = safe_float(v_info.get("numberOfAnalystOpinions"))
    v_recommendation = v_info.get("recommendationKey") or v_info.get("recommendationMean")

    v_target_for_compare = v_target_mean or v_target_median
    v_target_upside = ((v_target_for_compare / v_current) - 1) * 100 if v_target_for_compare else None
    v_fair_upside = ((v_fair_value / v_current) - 1) * 100 if v_fair_value else None

    street_view, street_css = wall_street_rating_from_targets(v_current, v_target_for_compare)
    verdict, verdict_css, combined_upside = valuation_verdict(v_current, v_fair_value, v_target_for_compare)
    rec_text = str(v_recommendation).replace("_", " ").title() if v_recommendation else "N/A"

    v_company = v_info.get("longName") or v_info.get("shortName") or valuation_ticker
    st.markdown(f"### {v_company} ({valuation_ticker})")

    st.markdown(f"""
    <div class="big-card">
        <span class="{verdict_css}">{verdict}</span>
        <h3>Current Price: {money(v_current)}</h3>
        <p><b>Wall Street Price Target:</b> {money(v_target_for_compare)} ({pct(v_target_upside)} implied)</p>
        <p><b>App Fair Value:</b> {money(v_fair_value)} ({pct(v_fair_upside)} implied)</p>
        <p><b>Wall Street View:</b> <span class="{street_css}">{street_view}</span></p>
    </div>
    """, unsafe_allow_html=True)

    pc1, pc2 = st.columns(2)
    pc1.metric("Current Stock Price", money(v_current), f"{v_day_change:.2f}% today")
    pc2.metric("Wall Street Target Price", money(v_target_for_compare), pct(v_target_upside))

    pc3, pc4 = st.columns(2)
    pc3.metric("App Fair Value", money(v_fair_value), pct(v_fair_upside))
    pc4.metric("Analyst Opinions", f"{int(v_num_analysts)}" if v_num_analysts else "N/A", rec_text)

    st.subheader("Current Valuation vs Wall Street Valuation")

    market_cap = safe_float(v_info.get("marketCap"))
    shares = safe_float(v_info.get("sharesOutstanding"))
    street_market_cap = v_target_for_compare * shares if v_target_for_compare and shares else None

    valuation_compare_rows = [
        {
            "Item": "Stock Price",
            "Current Valuation": money(v_current),
            "Wall Street Thinks": money(v_target_for_compare),
            "Difference": pct(v_target_upside)
        },
        {
            "Item": "Company Value / Market Cap",
            "Current Valuation": large_money(market_cap),
            "Wall Street Thinks": large_money(street_market_cap),
            "Difference": pct(v_target_upside)
        },
        {
            "Item": "App Fair Value",
            "Current Valuation": money(v_current),
            "Model Says": money(v_fair_value),
            "Difference": pct(v_fair_upside)
        },
    ]
    st.dataframe(pd.DataFrame(valuation_compare_rows), hide_index=True, use_container_width=True)

    st.subheader("Wall Street Target Range")
    range_rows = [
        {"Target Type": "Low Target", "Price": money(v_target_low), "Upside/Downside": pct(((v_target_low / v_current) - 1) * 100) if v_target_low else "N/A"},
        {"Target Type": "Median Target", "Price": money(v_target_median), "Upside/Downside": pct(((v_target_median / v_current) - 1) * 100) if v_target_median else "N/A"},
        {"Target Type": "Mean Target", "Price": money(v_target_mean), "Upside/Downside": pct(((v_target_mean / v_current) - 1) * 100) if v_target_mean else "N/A"},
        {"Target Type": "High Target", "Price": money(v_target_high), "Upside/Downside": pct(((v_target_high / v_current) - 1) * 100) if v_target_high else "N/A"},
    ]
    st.dataframe(pd.DataFrame(range_rows), hide_index=True, use_container_width=True)

    st.subheader("Valuation Multiples")
    metrics_rows = [
        {"Metric": "Forward P/E", "Current": number(v_info.get("forwardPE")), "What it means": "Price compared to expected earnings."},
        {"Metric": "Trailing P/E", "Current": number(v_info.get("trailingPE")), "What it means": "Price compared to last 12 months earnings."},
        {"Metric": "Price/Sales", "Current": number(v_info.get("priceToSalesTrailing12Months")), "What it means": "Price compared to revenue."},
        {"Metric": "Price/Book", "Current": number(v_info.get("priceToBook")), "What it means": "Price compared to book value."},
        {"Metric": "EV/EBITDA", "Current": number(v_info.get("enterpriseToEbitda")), "What it means": "Enterprise value compared to operating earnings."},
        {"Metric": "Profit Margin", "Current": pct(safe_float(v_info.get("profitMargins")) * 100 if safe_float(v_info.get("profitMargins")) is not None else None), "What it means": "How much profit the company keeps."},
        {"Metric": "Revenue Growth", "Current": pct(safe_float(v_info.get("revenueGrowth")) * 100 if safe_float(v_info.get("revenueGrowth")) is not None else None), "What it means": "Sales growth rate."},
        {"Metric": "Earnings Growth", "Current": pct(safe_float(v_info.get("earningsGrowth")) * 100 if safe_float(v_info.get("earningsGrowth")) is not None else None), "What it means": "Profit growth rate."},
    ]
    st.dataframe(pd.DataFrame(metrics_rows), hide_index=True, use_container_width=True)

    st.subheader("Stock Price Chart")
    st.line_chart(v_df[["Close", "MA20", "MA50", "MA200"]].dropna(how="all"))

    st.subheader("Plain-English Valuation Takeaway")
    if v_target_for_compare:
        if v_target_upside >= 20:
            st.write(f"• Wall Street’s price target says {valuation_ticker} could have strong upside from the current price.")
        elif v_target_upside >= 5:
            st.write(f"• Wall Street’s price target says {valuation_ticker} has some upside, but not huge upside.")
        elif v_target_upside >= -5:
            st.write(f"• Wall Street’s price target says {valuation_ticker} is close to fairly priced right now.")
        else:
            st.write(f"• Wall Street’s price target says {valuation_ticker} may be too expensive right now.")
    else:
        st.write("• Wall Street target data was not available from the data source.")

    if v_fair_value:
        if v_fair_upside >= 20:
            st.write("• The app’s fair-value model also sees strong upside.")
        elif v_fair_upside >= 5:
            st.write("• The app’s fair-value model sees some upside.")
        elif v_fair_upside >= -5:
            st.write("• The app’s fair-value model says it is close to fair value.")
        else:
            st.write("• The app’s fair-value model says the stock may be overvalued.")
    else:
        st.write("• The app could not calculate a full fair-value model because the stock is missing some financial data.")


st.title("📈 Stock Analyzer")
if APP_MODE == "website":
    st.caption("Website stock dashboard: price analysis, fair value, Wall Street target, valuation, technicals, moving averages, RSI, MACD.")
else:
    st.caption("Phone-friendly stock dashboard: price analysis, fair value, Wall Street target, valuation, technicals, moving averages, RSI, MACD.")

main_tab, valuation_only_tab = st.tabs(["Full Analyzer", "Valuation"])

with valuation_only_tab:
    render_valuation_page(prefix="standalone_valuation")

with main_tab:
    with st.expander("Enter stock + assumptions", expanded=True):
        col_a, col_b = st.columns([1, 1])
        with col_a:
            ticker = st.text_input("Ticker", value="AAPL", key="main_ticker").upper().strip()
            period = st.selectbox("Chart period", ["6mo", "1y", "2y", "5y"], index=2, key="main_period")
        with col_b:
            growth_rate = st.number_input("Growth %", min_value=0.0, max_value=40.0, value=8.0, step=0.5, key="main_growth")
            fair_pe = st.number_input("Fair P/E", min_value=5.0, max_value=80.0, value=22.0, step=0.5, key="main_pe")

        with st.expander("Advanced assumptions"):
            discount_rate = st.slider("Discount rate %", 5.0, 20.0, 10.0, 0.5, key="main_discount")
            terminal_growth = st.slider("Terminal growth %", 0.0, 5.0, 2.5, 0.25, key="main_terminal")
            years = st.slider("DCF years", 3, 10, 5, key="main_years")
            fair_ps = st.slider("Fair P/S", 0.5, 30.0, 5.0, 0.5, key="main_ps")

    if ticker:
        try:
            hist, info, cashflow = load_stock(ticker, period)
        except Exception as e:
            st.error(f"Could not load {ticker}. Try another symbol. Error: {e}")
            st.stop()

        if hist.empty:
            st.error("No stock data found. Check the ticker.")
            st.stop()

        df = add_technicals(hist)
        current_price = float(df["Close"].dropna().iloc[-1])
        previous_close = float(df["Close"].dropna().iloc[-2]) if len(df.dropna(subset=["Close"])) > 1 else current_price
        day_change_pct = ((current_price / previous_close) - 1) * 100 if previous_close else 0

        assumptions = {
            "growth_rate": growth_rate,
            "discount_rate": discount_rate,
            "terminal_growth": terminal_growth,
            "years": years,
            "fair_pe": fair_pe,
            "fair_ps": fair_ps,
        }

        fair_value, fair_value_details = estimate_fair_value(info, cashflow, assumptions)
        analyst_target = safe_float(info.get("targetMeanPrice") or info.get("targetMedianPrice"))

        valuation_label, valuation_score, valuation_notes = valuation_analysis(current_price, fair_value, analyst_target, info)
        technical_label, technical_score, technical_notes = technical_analysis(df)
        overall_score = round((valuation_score * 0.55) + (technical_score * 0.45))
        overall_label, overall_reason = final_rating(overall_score)

        upside_fair = ((fair_value / current_price) - 1) * 100 if fair_value else None
        upside_target = ((analyst_target / current_price) - 1) * 100 if analyst_target else None

        company_name = info.get("longName") or info.get("shortName") or ticker
        sector = info.get("sector", "N/A")
        industry = info.get("industry", "N/A")

        st.subheader(f"{company_name} ({ticker})")
        st.caption(f"{sector} • {industry}")

        top1, top2 = st.columns(2)
        top1.metric("Price", money(current_price), f"{day_change_pct:.2f}%")
        top2.metric("Overall Score", f"{overall_score}/100", overall_label)

        m1, m2 = st.columns(2)
        m1.metric("Fair Value", money(fair_value), pct(upside_fair))
        m2.metric("Wall Street Target", money(analyst_target), pct(upside_target))

        m3, m4 = st.columns(2)
        m3.metric("Valuation", f"{valuation_score}/100", valuation_label)
        m4.metric("Technicals", f"{technical_score}/100", technical_label)

        st.markdown(f"""
        <div class="big-card">
            <span class="rating-pill">{overall_label}</span>
            <h3>{overall_score}/100</h3>
            <p>{overall_reason}</p>
        </div>
        """, unsafe_allow_html=True)

        tab1, tab2, tab3, tab4 = st.tabs(["Chart", "Summary", "Valuation", "Technicals"])

        with tab1:
            st.subheader("Price + Moving Averages")
            st.line_chart(df[["Close", "MA20", "MA50", "MA200"]].dropna(how="all"))

        with tab2:
            st.subheader("Plain-English Analysis")
            bullets = []
            if fair_value:
                if current_price < fair_value * 0.90:
                    bullets.append(f"{ticker} looks below fair value in this model.")
                elif current_price > fair_value * 1.10:
                    bullets.append(f"{ticker} looks above fair value in this model.")
                else:
                    bullets.append(f"{ticker} looks close to fair value in this model.")
            else:
                bullets.append("There was not enough data to calculate a strong fair-value estimate.")

            if analyst_target:
                if analyst_target > current_price:
                    bullets.append("Wall Street target implies upside from the current price.")
                else:
                    bullets.append("Wall Street target does not imply much upside from here.")
            else:
                bullets.append("No Wall Street analyst target was available from the data source.")

            bullets.append(f"Technical setup: {technical_label}.")
            bullets.append("Use this as a research dashboard, not a guaranteed prediction.")

            for b in bullets:
                st.write("• " + b)

        with tab3:
            st.subheader("Current Valuation vs Wall Street")
            target_mean = safe_float(info.get("targetMeanPrice"))
            target_median = safe_float(info.get("targetMedianPrice"))
            target_low = safe_float(info.get("targetLowPrice"))
            target_high = safe_float(info.get("targetHighPrice"))
            target_for_compare = target_mean or target_median
            target_upside = ((target_for_compare / current_price) - 1) * 100 if target_for_compare else None

            shares = safe_float(info.get("sharesOutstanding"))
            current_market_cap = safe_float(info.get("marketCap"))
            wall_street_market_cap = target_for_compare * shares if target_for_compare and shares else None

            st.dataframe(pd.DataFrame([
                {"Item": "Stock Price", "Current": money(current_price), "Wall Street Target": money(target_for_compare), "Upside/Downside": pct(target_upside)},
                {"Item": "Market Cap", "Current": large_money(current_market_cap), "Wall Street Implied": large_money(wall_street_market_cap), "Upside/Downside": pct(target_upside)},
                {"Item": "App Fair Value", "Current": money(current_price), "Model Says": money(fair_value), "Upside/Downside": pct(upside_fair)},
            ]), hide_index=True, use_container_width=True)

            st.subheader("Fair Value Breakdown")
            if fair_value_details:
                st.dataframe(
                    pd.DataFrame([{"Method": k, "Value": money(v)} for k, v in fair_value_details.items()]),
                    hide_index=True,
                    use_container_width=True
                )
            else:
                st.info("Not enough financial data available.")

            st.subheader("Wall Street Price Target Range")
            st.dataframe(pd.DataFrame([
                {"Target": "Low", "Price": money(target_low), "Upside/Downside": pct(((target_low / current_price) - 1) * 100) if target_low else "N/A"},
                {"Target": "Median", "Price": money(target_median), "Upside/Downside": pct(((target_median / current_price) - 1) * 100) if target_median else "N/A"},
                {"Target": "Mean", "Price": money(target_mean), "Upside/Downside": pct(((target_mean / current_price) - 1) * 100) if target_mean else "N/A"},
                {"Target": "High", "Price": money(target_high), "Upside/Downside": pct(((target_high / current_price) - 1) * 100) if target_high else "N/A"},
            ]), hide_index=True, use_container_width=True)

            st.subheader("Valuation Notes")
            for n in valuation_notes:
                st.write("• " + n)

            st.subheader("Valuation Multiples")
            metrics_rows = [
                {"Metric": "Forward P/E", "Current": number(info.get("forwardPE")), "Meaning": "Price compared to expected earnings."},
                {"Metric": "Trailing P/E", "Current": number(info.get("trailingPE")), "Meaning": "Price compared to last 12 months earnings."},
                {"Metric": "Price/Sales", "Current": number(info.get("priceToSalesTrailing12Months")), "Meaning": "Price compared to revenue."},
                {"Metric": "Price/Book", "Current": number(info.get("priceToBook")), "Meaning": "Price compared to book value."},
                {"Metric": "EV/EBITDA", "Current": number(info.get("enterpriseToEbitda")), "Meaning": "Company value compared to operating earnings."},
                {"Metric": "Profit Margin", "Current": pct(safe_float(info.get("profitMargins")) * 100 if safe_float(info.get("profitMargins")) is not None else None), "Meaning": "How much profit the company keeps."},
                {"Metric": "Revenue Growth", "Current": pct(safe_float(info.get("revenueGrowth")) * 100 if safe_float(info.get("revenueGrowth")) is not None else None), "Meaning": "Sales growth rate."},
                {"Metric": "Earnings Growth", "Current": pct(safe_float(info.get("earningsGrowth")) * 100 if safe_float(info.get("earningsGrowth")) is not None else None), "Meaning": "Profit growth rate."},
            ]
            st.dataframe(pd.DataFrame(metrics_rows), hide_index=True, use_container_width=True)

        with tab4:
            st.subheader("Technical Notes")
            for n in technical_notes:
                st.write("• " + n)

            latest = df.iloc[-1]
            tech_rows = [
                {"Indicator": "Close", "Value": money(latest.get("Close"))},
                {"Indicator": "20-Day MA", "Value": money(latest.get("MA20"))},
                {"Indicator": "50-Day MA", "Value": money(latest.get("MA50"))},
                {"Indicator": "200-Day MA", "Value": money(latest.get("MA200"))},
                {"Indicator": "RSI 14", "Value": f"{latest.get('RSI14'):.1f}" if pd.notna(latest.get("RSI14")) else "N/A"},
                {"Indicator": "MACD", "Value": f"{latest.get('MACD'):.2f}" if pd.notna(latest.get("MACD")) else "N/A"},
                {"Indicator": "MACD Signal", "Value": f"{latest.get('MACD_signal'):.2f}" if pd.notna(latest.get("MACD_signal")) else "N/A"},
            ]
            st.dataframe(pd.DataFrame(tech_rows), hide_index=True, use_container_width=True)

st.caption("Educational tool only. Data source: yfinance/Yahoo Finance. Fair value and Wall Street target data can be missing, delayed, or incomplete.")