import sys
import traceback
import pandas as pd
import numpy as np


def load_input(path_csv="indian_stocks.csv", path_xlsx="indian_stocks.xlsx"):
	"""Try reading CSV first, then XLSX. Try both single & dual-header mode."""
	errors = []
	for path, is_excel, headers in [
		(path_csv, False, None),
		(path_csv, False, [0, 1]),
		(path_csv, True, None),
		(path_csv, True, [0, 1]),
		(path_xlsx, True, None),
		(path_xlsx, True, [0, 1]),
	]:
		try:
			if is_excel:
				if headers:
					df = pd.read_excel(path, header=headers)
				else:
					df = pd.read_excel(path)
			else:
				if headers:
					df = pd.read_csv(path, header=headers)
				else:
					df = pd.read_csv(path)
			print(f"Loaded {path} (shape={df.shape}, headers={headers})")
			return df
		except Exception as e:
			errors.append((path, headers, e))
	
	# If all attempts failed, raise a helpful error
	msgs = "; ".join([f"{p}(h={h}): {type(e).__name__}" for p, h, e in errors])
	raise RuntimeError(f"Failed to load input files. Tried: {msgs}")


def reshape_yfinance_export(df):
	"""
	Handle yfinance exports. Typical structure after reading raw (no MultiIndex):
	- Row 0: first col = "Ticker" (indicates row contains ticker symbols in cols 1+)
	- Row 1: first col = "Date" (indicates row contains dates below)
	- Row 2+: first col = date values, cols 1+ = data
	- Column names (header): Price, Adj Close, Unnamed:2, Unnamed:3, Close, ...
	  (where column names are attributes, and rows 0-1 contain metadata about ticker/date layout).
	
	Goal: reshape to long format (Date, Ticker, Price, Adj Close, Close, ...).
	"""
	if df.shape[0] <= 2:
		return df
	
	# Check if this matches the pattern
	if (str(df.iloc[0, 0]).strip() == 'Ticker' and 
	    str(df.iloc[1, 0]).strip() == 'Date'):
		
		# Row 0 (idx 1 onward): ticker symbols
		tickers = df.iloc[0, 1:].dropna().values
		if len(tickers) == 0:
			return df
		
		# Row 2+ (idx 2 onward): data, with col 0 = dates
		dates = df.iloc[2:, 0].values
		data = df.iloc[2:, 1:].values  # shape (num_dates, num_tickers)
		
		# Column names / attributes
		attrs = df.columns[1:].values  # skip first column name
		
		# Use melt to efficiently reshape: reshape to (dates, attrs*tickers) then to long
		# Simpler approach: use pandas melt on a simpler structure
		# For now, drop NaN tickers and proceed
		valid_tickers = df.iloc[0, 1:].dropna()
		if len(valid_tickers) == 0:
			return df
		
		# Subset to valid ticker columns only
		valid_cols = [0] + list(valid_tickers.index)
		df_clean = df.iloc[2:, valid_cols].copy()
		df_clean.columns = ['Date'] + list(valid_tickers.values)
		
		# Melt to long format
		df_melted = df_clean.melt(id_vars=['Date'], var_name='Ticker', value_name='Close')
		print(f"Reshaped yfinance export to long format: shape {df_melted.shape}")
		return df_melted
	
	# If not a yfinance export structure, check for MultiIndex
	if isinstance(df.columns, pd.MultiIndex):
		# stack second level (tickers) into rows
		df = df.stack(level=1).reset_index()
		df.rename(columns={"level_1": "Ticker"}, inplace=True)
		print(f'Detected MultiIndex columns; converted to long format: {df.shape}')

	return df


def main():
	try:
		df = load_input()

		print("Raw Data Shape:", df.shape)
		print(df.head(3))

		# Reshape yfinance MultiIndex export if needed
		df = reshape_yfinance_export(df)
		print(f"After reshape: {df.shape}")

		# Ensure required columns exist
		required = {"Date", "Ticker"}
		missing = required - set(df.columns)
		if missing:
			raise KeyError(f"Missing required columns: {missing}")

		# Parse dates and sort
		df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
		if df['Date'].isna().any():
			raise ValueError("Some 'Date' values could not be parsed. Check input file format.")
		df.sort_values(by='Date', inplace=True)

		# Drop duplicate Date+Ticker rows
		df.drop_duplicates(subset=['Date', 'Ticker'], inplace=True)

		# Numeric coercion for price/volume columns if present
		numeric_cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'] if c in df.columns]
		if numeric_cols:
			df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

		# Forward-fill only numeric columns to avoid overwriting categorical data
		df[numeric_cols] = df[numeric_cols].ffill()

		# Drop rows still having missing critical values
		critical = [c for c in ['Adj Close', 'Ticker', 'Date'] if c in df.columns]
		df.dropna(subset=critical, inplace=True)

		# Compute Daily_Return using Adjusted Close
		if 'Adj Close' in df.columns:
			df['Daily_Return'] = df.groupby('Ticker')['Adj Close'].pct_change()
		else:
			df['Daily_Return'] = np.nan

		# Moving averages and volatility (only if Adj Close exists)
		if 'Adj Close' in df.columns:
			df['MA_20'] = df.groupby('Ticker')['Adj Close'].rolling(20).mean().reset_index(0, drop=True)
			df['MA_50'] = df.groupby('Ticker')['Adj Close'].rolling(50).mean().reset_index(0, drop=True)

		if 'Daily_Return' in df.columns:
			df['Volatility_20'] = df.groupby('Ticker')['Daily_Return'].rolling(20).std().reset_index(0, drop=True)

		# Handle zero or missing volume safely
		if 'Volume' in df.columns:
			df.loc[df['Volume'] == 0, 'Volume'] = np.nan
			df['Volume'] = df['Volume'].ffill()

		print("Cleaned Data Shape:", df.shape)
		print(df.head(3))

		out = "clean_indian_stocks.csv"
		df.to_csv(out, index=False)
		print(f"Data cleaning completed. File saved as {out}")

	except Exception as exc:
		print("ERROR: Data cleaning failed:")
		traceback.print_exc()
		sys.exit(1)


if __name__ == '__main__':
	main()
