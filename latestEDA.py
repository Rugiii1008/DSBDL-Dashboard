import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# 1. LOAD DATA
# =========================================================
try:
    df = pd.read_csv("clean_indian_stocks.csv", encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv("clean_indian_stocks.csv", encoding="latin1")

print("✅ CSV loaded successfully")

# =========================================================
# 2. CLEAN COLUMN NAMES
# =========================================================
df.columns = df.columns.str.strip().str.lower()

df.rename(columns={
    'date': 'Date',
    'ticker': 'Ticker',
    'open': 'Open',
    'high': 'High',
    'low': 'Low',
    'close': 'Close',
    'volume': 'Volume'
}, inplace=True)

# =========================================================
# 3. DATE CONVERSION & SORTING
# =========================================================
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df.dropna(subset=['Date'], inplace=True)

df.sort_values(by=['Ticker', 'Date'], inplace=True)

# =========================================================
# 4. FEATURE ENGINEERING
# =========================================================

# Daily Return
df['Daily_Return'] = df.groupby('Ticker')['Close'].pct_change()

# Log Return (FIXED – no deprecated code)
df['Log_Return'] = np.log(
    df['Close'] / df.groupby('Ticker')['Close'].shift(1)
)

# Cumulative Return
df['Cumulative_Return'] = (
    1 + df['Daily_Return']
).groupby(df['Ticker']).cumprod()

# Moving Averages
df['MA_20'] = (
    df.groupby('Ticker')['Close']
      .rolling(window=20)
      .mean()
      .reset_index(level=0, drop=True)
)

df['MA_50'] = (
    df.groupby('Ticker')['Close']
      .rolling(window=50)
      .mean()
      .reset_index(level=0, drop=True)
)

# Rolling Volatility (Risk)
df['Volatility_20'] = (
    df.groupby('Ticker')['Daily_Return']
      .rolling(window=20)
      .std()
      .reset_index(level=0, drop=True)
)

# Intraday Metrics
df['Daily_Range'] = df['High'] - df['Low']
df['Intraday_Return'] = (df['Close'] - df['Open']) / df['Open']

# =========================================================
# 5. CLEAN INVALID VALUES (IMPORTANT FOR POWER BI)
# =========================================================
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# =========================================================
# 6. FINAL COLUMNS FOR POWER BI
# =========================================================
final_columns = [
    'Date', 'Ticker',
    'Open', 'High', 'Low', 'Close', 'Volume',
    'Daily_Return', 'Log_Return',
    'Cumulative_Return',
    'MA_20', 'MA_50',
    'Volatility_20',
    'Daily_Range', 'Intraday_Return'
]

df_final = df[final_columns]

# =========================================================
# 7. EDA SUMMARY
# =========================================================
print("\n📊 DESCRIPTIVE STATISTICS")
print(df_final.describe())

print("\n🧹 MISSING VALUES CHECK")
print(df_final.isnull().sum())

# =========================================================
# 8. VISUALIZATION – SINGLE STOCK TREND
# =========================================================
sample_ticker = df_final['Ticker'].unique()[0]
subset = df_final[df_final['Ticker'] == sample_ticker]

plt.figure(figsize=(12, 6))
plt.plot(subset['Date'], subset['Close'], label='Close Price', alpha=0.6)
plt.plot(subset['Date'], subset['MA_20'], label='MA 20')
plt.plot(subset['Date'], subset['MA_50'], label='MA 50')
plt.title(f"Stock Price Trend – {sample_ticker}")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# 9. CORRELATION HEATMAP
# =========================================================
plt.figure(figsize=(10, 8))
sns.heatmap(
    df_final[['Close', 'Daily_Return', 'Volatility_20', 'Volume']].corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# =========================================================
# 10. EXPORT FOR POWER BI
# =========================================================
df_final.to_csv("new_powerbi_indian_stocks.csv", index=False)

print("\n✅ new_powerbi_indian_stocks.csv created successfully")
print("🚀 Ready for Power BI, Portfolio Analysis & ML")
