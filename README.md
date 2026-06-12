# 🚀 Tesla AI Stock Prediction Dashboard

An interactive web app built with **Streamlit** that uses a trained **LSTM neural network** to predict Tesla (TSLA) stock prices.

---

## 📸 Features

- 📋 **Overview** — Live metrics, 52-week high/low, download data
- 📊 **Price Analysis** — Candlestick chart, Moving Averages (MA20/50/200), Volume bars
- ⚠️ **Risk Analysis** — Volatility, Sharpe Ratio, Max Drawdown, Cumulative Returns
- 🔮 **AI Forecast** — LSTM model predicts up to 30 days into the future

---

## 🗂️ Project Structure

```
tesla_price_predictor/
│
├── app.py               ← Main Streamlit app
├── best_rnn.keras       ← Trained LSTM model (required)
├── requirements.txt     ← Python dependencies
└── README.md            ← This file
```

---

## ⚙️ Local Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/tesla-stock-dashboard.git
cd tesla-stock-dashboard
```

### 2. Create virtual environment
```bash
python -m venv myenv
myenv\Scripts\activate        # Windows
# source myenv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Cloud

1. Push your code to **GitHub** (include `app.py`, `best_rnn.keras`, `requirements.txt`)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"**
4. Select your GitHub repo → branch → `app.py`
5. Click **Deploy** ✅

> ⚠️ Make sure `best_rnn.keras` is uploaded to GitHub — it is required for the Forecast page.

---

## 📦 Tech Stack

| Tool | Purpose |
|---|---|
| Streamlit | Web app framework |
| yFinance | Tesla stock data |
| TensorFlow/Keras | LSTM model |
| Plotly | Interactive charts |
| Scikit-learn | Data preprocessing |
| Pandas / NumPy | Data handling |

---

## 🤖 Model Info

- **Architecture:** RNN with LSTM layers
- **Input:** Last 60 days closing prices
- **Output:** Next N days predicted prices
- **Trained on:** TSLA data 2015–2024

---

## 👨‍💻 Author

Made with ❤️ by **Aryan**
