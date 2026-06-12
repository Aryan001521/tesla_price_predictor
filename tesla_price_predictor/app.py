import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# -----------------------
# PAGE CONFIG
# -----------------------
st.set_page_config(
    page_title="Tesla AI Stock Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------
# CUSTOM CSS
# -----------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #0d1117 50%, #0a0f1a 100%);
        color: #e0e0e0;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #111827 100%);
        border-right: 1px solid #cc0000;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #111827 0%, #1a2332 100%);
        border: 1px solid #cc0000;
        border-radius: 12px;
        padding: 16px;
    }
    [data-testid="stMetricLabel"] { color: #9ca3af; font-size: 13px; }
    [data-testid="stMetricValue"] { color: #ff4444; font-size: 28px; font-weight: 700; }
    h1 { color: #ffffff; font-size: 2.2rem !important; font-weight: 800 !important; }
    h2, h3 { color: #f0f0f0 !important; }
    .stButton > button {
        background: linear-gradient(135deg, #cc0000, #ff4444);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 28px;
        font-weight: 600;
        font-size: 15px;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #ff4444, #cc0000);
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(204,0,0,0.4);
    }
    hr { border-color: #cc0000; opacity: 0.3; }
    .info-box {
        background: linear-gradient(135deg, #111827, #1a2332);
        border-left: 4px solid #cc0000;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 12px 0;
        color: #d1d5db;
    }
    .stDownloadButton > button {
        background: #1a2332;
        color: #cc0000;
        border: 1px solid #cc0000;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------
# LOAD DATA
# -----------------------
@st.cache_data
def load_data():
    import datetime
    today = datetime.date.today().strftime("%Y-%m-%d")
    df = yf.download("TSLA", start="2015-01-01", end=today)
    df.columns = df.columns.get_level_values(0)  # Fix MultiIndex
    df.reset_index(inplace=True)
    return df

# -----------------------
# FORECAST FUNCTION
# -----------------------
def forecast(model, seq, days):
    preds = []
    current = seq.copy()
    for _ in range(days):
        pred = model.predict(current, verbose=0)
        preds.append(pred[0][0])
        current = np.append(
            current[:, 1:, :],
            [[[pred[0][0]]]],
            axis=1
        )
    return np.array(preds)

# -----------------------
# SIDEBAR
# -----------------------
with st.sidebar:
    st.markdown("## 🚀 Tesla Dashboard")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["📋 Overview", "📊 Price Analysis", "⚠️ Risk Analysis", "🔮 Forecast"]
    )
    st.markdown("---")
    st.markdown("""
    <div style='color: #6b7280; font-size: 12px; padding: 8px;'>
    📡 Data: Yahoo Finance<br>
    🤖 Model: RNN (LSTM)<br>
    📅 Range: 2015 - 2026
    </div>
    """, unsafe_allow_html=True)

# -----------------------
# LOAD DATA & MODEL
# -----------------------
with st.spinner("📡 Loading Tesla data..."):
    df = load_data()

try:
    model = load_model("best_rnn.keras")
    model_loaded = True
except:
    model_loaded = False

# -----------------------
# OVERVIEW PAGE
# -----------------------
if page == "📋 Overview":

    st.title("🚀 Tesla AI Stock Prediction Dashboard")
    st.markdown("Real-time analysis and AI-powered price forecasting for **TSLA**")
    st.markdown("---")

    latest_price = float(df["Close"].iloc[-1])
    prev_price   = float(df["Close"].iloc[-2])
    change_pct   = ((latest_price - prev_price) / prev_price) * 100
    high_52w     = float(df["Close"].tail(252).max())
    low_52w      = float(df["Close"].tail(252).min())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📈 Latest Close",  f"${latest_price:.2f}", f"{change_pct:+.2f}%")
    col2.metric("🏆 52W High",      f"${high_52w:.2f}")
    col3.metric("📉 52W Low",       f"${low_52w:.2f}")
    col4.metric("📊 Total Records", f"{len(df):,}")

    st.markdown("---")
    st.subheader("📈 Last 1 Year Price")

    fig_mini = go.Figure()
    fig_mini.add_trace(go.Scatter(
        x=df["Date"].tail(365),
        y=df["Close"].tail(365),
        fill="tozeroy",
        fillcolor="rgba(204,0,0,0.1)",
        line=dict(color="#cc0000", width=2),
        name="Close Price"
    ))
    fig_mini.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#9ca3af"),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937"),
        margin=dict(l=0, r=0, t=20, b=0),
        height=300
    )
    st.plotly_chart(fig_mini, use_container_width=True)

    st.markdown("---")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.subheader("📋 Latest 10 Records")
        st.dataframe(df.tail(10)[["Date","Open","High","Low","Close","Volume"]], use_container_width=True)
    with col_b:
        st.subheader("💾 Export")
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download CSV", csv, "tesla_data.csv", "text/csv")
        st.markdown(f"""
        <div class='info-box'>
        <b>Dataset Info</b><br><br>
        Start: {str(df['Date'].min().date())}<br>
        End: {str(df['Date'].max().date())}<br>
        Rows: {len(df):,}
        </div>
        """, unsafe_allow_html=True)

# -----------------------
# PRICE ANALYSIS PAGE
# -----------------------
elif page == "📊 Price Analysis":

    st.title("📊 Price Analysis")
    st.markdown("Explore Tesla's historical price trends and moving averages.")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        date_range = st.select_slider(
            "Select Time Range",
            options=["1Y", "2Y", "3Y", "5Y", "All"],
            value="All"
        )
    with col2:
        show_volume = st.checkbox("Show Volume", value=True)

    range_map = {"1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260, "All": len(df)}
    n = range_map[date_range]
    dff = df.tail(n).copy()
    dff["MA20"]  = dff["Close"].rolling(20).mean()
    dff["MA50"]  = dff["Close"].rolling(50).mean()
    dff["MA200"] = dff["Close"].rolling(200).mean()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=dff["Date"], open=dff["Open"], high=dff["High"],
        low=dff["Low"], close=dff["Close"], name="TSLA",
        increasing_line_color="#00c853", decreasing_line_color="#cc0000"
    ))
    fig.add_trace(go.Scatter(x=dff["Date"], y=dff["MA20"],
        name="MA20", line=dict(color="#ffd700", width=1.5)))
    fig.add_trace(go.Scatter(x=dff["Date"], y=dff["MA50"],
        name="MA50", line=dict(color="#00bcd4", width=1.5)))
    fig.add_trace(go.Scatter(x=dff["Date"], y=dff["MA200"],
        name="MA200", line=dict(color="#ff9800", width=1.5)))
    fig.update_layout(
        title="TSLA Candlestick + Moving Averages",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
        font=dict(color="#9ca3af"),
        xaxis=dict(gridcolor="#1f2937", rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#1f2937", title="Price (USD)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=500, margin=dict(l=0, r=0, t=50, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    if show_volume:
        colors = ["#00c853" if c >= o else "#cc0000"
                  for c, o in zip(dff["Close"], dff["Open"])]
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Bar(
            x=dff["Date"], y=dff["Volume"],
            marker_color=colors, name="Volume", opacity=0.7
        ))
        fig_vol.update_layout(
            title="Trading Volume",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
            font=dict(color="#9ca3af"),
            xaxis=dict(gridcolor="#1f2937"),
            yaxis=dict(gridcolor="#1f2937", title="Volume"),
            height=200, margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Price Statistics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean",   f"${dff['Close'].mean():.2f}")
    c2.metric("Median", f"${dff['Close'].median():.2f}")
    c3.metric("Max",    f"${dff['Close'].max():.2f}")
    c4.metric("Min",    f"${dff['Close'].min():.2f}")

# -----------------------
# RISK ANALYSIS PAGE
# -----------------------
elif page == "⚠️ Risk Analysis":

    st.title("⚠️ Risk Analysis")
    st.markdown("Understand Tesla's volatility and risk profile.")
    st.markdown("---")

    df["Daily Return"]     = df["Close"].pct_change()
    df["Cumulative Return"] = (1 + df["Daily Return"]).cumprod()

    volatility   = df["Daily Return"].std() * np.sqrt(252)
    sharpe       = (df["Daily Return"].mean() / df["Daily Return"].std()) * np.sqrt(252)
    max_drawdown = ((df["Close"] / df["Close"].cummax()) - 1).min()
    total_return = df["Cumulative Return"].iloc[-1] - 1

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📉 Annual Volatility", f"{volatility*100:.1f}%")
    c2.metric("⚡ Sharpe Ratio",      f"{sharpe:.2f}")
    c3.metric("🕳️ Max Drawdown",     f"{max_drawdown*100:.1f}%")
    c4.metric("🚀 Total Return",      f"{total_return*100:.0f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=df["Daily Return"].dropna() * 100,
            nbinsx=80, marker_color="#cc0000", opacity=0.75
        ))
        fig_hist.update_layout(
            title="Daily Returns Distribution",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
            font=dict(color="#9ca3af"),
            xaxis=dict(gridcolor="#1f2937", title="Return (%)"),
            yaxis=dict(gridcolor="#1f2937", title="Frequency"),
            height=380, margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=df["Date"], y=df["Cumulative Return"],
            fill="tozeroy", fillcolor="rgba(204,0,0,0.1)",
            line=dict(color="#cc0000", width=2)
        ))
        fig_cum.update_layout(
            title="Cumulative Return (2015 → Now)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
            font=dict(color="#9ca3af"),
            xaxis=dict(gridcolor="#1f2937"),
            yaxis=dict(gridcolor="#1f2937", title="Growth of $1"),
            height=380, margin=dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig_cum, use_container_width=True)

    st.markdown("---")
    df["Rolling_Vol"] = df["Daily Return"].rolling(30).std() * np.sqrt(252) * 100
    fig_rvol = go.Figure()
    fig_rvol.add_trace(go.Scatter(
        x=df["Date"], y=df["Rolling_Vol"],
        line=dict(color="#ff9800", width=2),
        fill="tozeroy", fillcolor="rgba(255,152,0,0.1)"
    ))
    fig_rvol.update_layout(
        title="30-Day Rolling Volatility (%)",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
        font=dict(color="#9ca3af"),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937", title="Volatility (%)"),
        height=300, margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig_rvol, use_container_width=True)

# -----------------------
# FORECAST PAGE
# -----------------------
elif page == "🔮 Forecast":

    st.title("🔮 AI Price Forecast")
    st.markdown("LSTM neural network predicts Tesla's future closing prices.")
    st.markdown("---")

    if not model_loaded:
        st.error("⚠️ Model file `best_rnn.keras` not found! Place it in the project folder.")
    else:
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("⚙️ Settings")
            days = st.slider("Days to Predict", 1, 30, 7)
            st.markdown(f"""
            <div class='info-box'>
            🤖 <b>Model:</b> RNN/LSTM<br>
            📊 <b>Input:</b> Last 60 days<br>
            🎯 <b>Output:</b> {days} day forecast<br>
            📈 <b>Feature:</b> Close Price
            </div>
            """, unsafe_allow_html=True)
            predict_btn = st.button("🚀 Run Prediction")

        with col2:
            if predict_btn:
                with st.spinner("🤖 AI is predicting..."):
                    scaler  = MinMaxScaler()
                    scaled  = scaler.fit_transform(df[["Close"]])
                    last_60 = scaled[-60:].reshape(1, 60, 1)

                    pred = forecast(model, last_60, days)
                    pred = scaler.inverse_transform(pred.reshape(-1, 1))

                    future_dates = pd.date_range(
                        start=df["Date"].iloc[-1] + pd.Timedelta(days=1),
                        periods=days, freq="B"
                    )
                    result = pd.DataFrame({
                        "Date": future_dates,
                        "Predicted Price": pred.flatten()
                    })

                fig_pred = go.Figure()
                hist = df.tail(60)
                fig_pred.add_trace(go.Scatter(
                    x=hist["Date"], y=hist["Close"],
                    name="Historical", line=dict(color="#9ca3af", width=2)
                ))
                fig_pred.add_trace(go.Scatter(
                    x=result["Date"], y=result["Predicted Price"],
                    name="Forecast",
                    line=dict(color="#cc0000", width=3, dash="dot"),
                    mode="lines+markers",
                    marker=dict(size=8, color="#ff4444")
                ))
                fig_pred.update_layout(
                    title=f"TSLA {days}-Day Price Forecast",
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
                    font=dict(color="#9ca3af"),
                    xaxis=dict(gridcolor="#1f2937"),
                    yaxis=dict(gridcolor="#1f2937", title="Price (USD)"),
                    legend=dict(bgcolor="rgba(0,0,0,0)"),
                    height=420, margin=dict(l=0, r=0, t=50, b=0)
                )
                st.plotly_chart(fig_pred, use_container_width=True)

                st.subheader("📋 Predicted Prices")
                result["Change"]   = result["Predicted Price"].diff()
                result["Change %"] = result["Predicted Price"].pct_change() * 100
                st.dataframe(result, use_container_width=True)

                st.markdown("---")
                m1, m2, m3 = st.columns(3)
                m1.metric("📈 Predicted High", f"${result['Predicted Price'].max():.2f}")
                m2.metric("📉 Predicted Low",  f"${result['Predicted Price'].min():.2f}")
                m3.metric("🎯 Final Price",
                          f"${result['Predicted Price'].iloc[-1]:.2f}",
                          f"{((result['Predicted Price'].iloc[-1] / float(df['Close'].iloc[-1])) - 1)*100:+.2f}%")
            else:
                st.markdown("""
                <div class='info-box' style='text-align:center; padding: 40px;'>
                <h3 style='color:#cc0000'>🤖 Ready to Predict</h3>
                <p>Configure settings on the left and click <b>Run Prediction</b>.</p>
                </div>
                """, unsafe_allow_html=True)
