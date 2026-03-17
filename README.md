# Mean Reversion Quant Trading (India: NSE/BSE)

A Streamlit app for:
- Single-stock mean reversion analysis (signals + backtest + charts)
- Index/sector scanning for live signals across Indian equities
- Institutional-style screener + ML Lab (Markov regime + Random Forest)

## Quickstart

```bash
cd "mean-reversion-india"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Data is fetched from Yahoo Finance via `yfinance` (end-of-day, not intraday).
- The app caches downloads for speed and refreshes automatically.

## ML Lab (Markov + Random Forest)

The **ML Lab** page scores a stock universe using:
- **Markov regime model**: 4 regimes (Up/Down × High/Low volatility) with a transition matrix and expected next-day return.
- **Random Forest**: predicts next-day direction (up/down) from OHLCV-derived features.

### Run it

```bash
cd "mean-reversion-india"
source .venv/bin/activate
streamlit run app.py
```

In the app:
- Open **ML Lab**
- Choose **Group** and **History** (use **5y** for stability)
- Click **Run models**

### Output fields
- **P(up)**: Random Forest probability of an up day tomorrow.
- **Markov state**: one of `DL`, `DH`, `UL`, `UH`.
- **E[next ret]**: Markov expected next-day return for the current regime.
- **Signal**: `BUY` when \(P(up)\) ≥ threshold **and** \(E[next ret)\) > 0; else `WAIT`.

## Publish (make it live)

### Option A (recommended): Streamlit Community Cloud
1. Create a GitHub repo and push this folder (`mean-reversion-india/`).
2. Go to Streamlit Community Cloud and click **New app**.
3. Select your repo + branch and set **Main file path** to `app.py`.
4. Deploy.

Notes:
- This repo includes `requirements.txt` and `runtime.txt` (Python 3.11) for consistent builds.
- No secrets are required for the current data sources.

### Option B: Render / Railway
- Create a new **Web Service**
- Build command:

```bash
pip install -r requirements.txt
```

- Start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```


# India-screener-
