import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Create synthetic closing price data (simulated trend with ups and downs)
np.random.seed(42)
price = np.concatenate([
    np.linspace(50, 60, 10),           # upward trend
    np.linspace(60, 55, 5),            # short pullback
    np.linspace(55, 65, 10),           # strong rise
    np.linspace(65, 52, 10),           # drop to show oversold
    np.linspace(52, 58, 5)             # recovery
])

# Create a DataFrame
data = pd.DataFrame({'Close': price})

# Calculate RSI manually (14-period)
delta = data['Close'].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()

rs = avg_gain / avg_loss
rsi = 100 - (100 / (1 + rs))
data['RSI'] = rsi

# Plotting the Close Price and RSI
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
fig.suptitle('Relative Strength Index (RSI) Explained with Synthetic Data', fontsize=15)

# Price chart
ax1.plot(data['Close'], label='Synthetic Close Price', color='blue')
ax1.set_ylabel('Price')
ax1.legend(loc='upper left')
ax1.grid(True)

# RSI chart
ax2.plot(data['RSI'], label='RSI (14)', color='purple')
ax2.axhline(70, color='red', linestyle='--', label='Overbought (70)')
ax2.axhline(30, color='green', linestyle='--', label='Oversold (30)')
ax2.fill_between(data.index, 70, 100, color='red', alpha=0.1)
ax2.fill_between(data.index, 0, 30, color='green', alpha=0.1)

# Annotations for better understanding
ax2.annotate('Overbought Zone', xy=(18, 75), xytext=(12, 85),
             arrowprops=dict(facecolor='red', arrowstyle='->'), fontsize=10)
ax2.annotate('Oversold Zone', xy=(28, 25), xytext=(22, 10),
             arrowprops=dict(facecolor='green', arrowstyle='->'), fontsize=10)

ax2.set_ylabel('RSI')
ax2.set_xlabel('Time Steps')
ax2.set_ylim(0, 100)
ax2.legend(loc='upper left')
ax2.grid(True)

plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.show()
