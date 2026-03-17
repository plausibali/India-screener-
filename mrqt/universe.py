GROUPS: dict[str, list[str]] = {
    # Large caps
    "NIFTY 50 (core)": [
        "RELIANCE.NS",
        "TCS.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "INFY.NS",
        "ITC.NS",
        "LT.NS",
        "AXISBANK.NS",
        "SBIN.NS",
        "HINDUNILVR.NS",
        "BHARTIARTL.NS",
        "KOTAKBANK.NS",
        "BAJFINANCE.NS",
        "ASIANPAINT.NS",
        "MARUTI.NS",
        "SUNPHARMA.NS",
        "TITAN.NS",
        "HCLTECH.NS",
        "WIPRO.NS",
        "ONGC.NS",
    ],
    "NIFTY NEXT 50 (sample)": [
        "ZOMATO.NS",
        "DLF.NS",
        "IRCTC.NS",
        "INDIGO.NS",  # InterGlobe Aviation trades as INDIGO.NS
        "PIDILITIND.NS",
        "GODREJCP.NS",
        "BANDHANBNK.NS",
        "ICICIGI.NS",
        "SIEMENS.NS",
        "BERGEPAINT.NS",
    ],
    # Sectors (examples)
    "Banking & Finance": [
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "KOTAKBANK.NS",
        "AXISBANK.NS",
        "SBIN.NS",
        "INDUSINDBK.NS",
        "FEDERALBNK.NS",
        "BAJFINANCE.NS",
        "BAJAJFINSV.NS",
        "HDFCLIFE.NS",
        "SBILIFE.NS",
    ],
    "IT & Technology": [
        "TCS.NS",
        "INFY.NS",
        "HCLTECH.NS",
        "WIPRO.NS",
        "TECHM.NS",
        "LTIM.NS",
        "PERSISTENT.NS",
        "COFORGE.NS",
        "MPHASIS.NS",
    ],
    "Pharma": [
        "SUNPHARMA.NS",
        "CIPLA.NS",
        "DRREDDY.NS",
        "DIVISLAB.NS",
        "APOLLOHOSP.NS",
        "LUPIN.NS",
        "ALKEM.NS",
        "AUROPHARMA.NS",
    ],
    "Auto": [
        "MARUTI.NS",
        "M&M.NS",
        "TATAMOTORS.NS",
        "BAJAJ-AUTO.NS",
        "EICHERMOT.NS",
        "HEROMOTOCO.NS",
        "TVSMOTOR.NS",
    ],
    "FMCG": [
        "HINDUNILVR.NS",
        "ITC.NS",
        "NESTLEIND.NS",
        "TATACONSUM.NS",
        "BRITANNIA.NS",
        "DABUR.NS",
    ],
    "Metals": [
        "TATASTEEL.NS",
        "JSWSTEEL.NS",
        "HINDALCO.NS",
        "VEDL.NS",
        "COALINDIA.NS",
        "SAIL.NS",
    ],
    "Real Estate": [
        "DLF.NS",
        "GODREJPROP.NS",
        "OBEROIRLTY.NS",
        "PRESTIGE.NS",
        "BRIGADE.NS",
    ],
    "Energy": [
        "RELIANCE.NS",
        "ONGC.NS",
        "BPCL.NS",
        "IOC.NS",
        "NTPC.NS",
        "POWERGRID.NS",
        "TATAPOWER.NS",
    ],
    # Mid/small (samples)
    "NIFTY MIDCAP (sample)": [
        "MCX.NS",
        "DEEPAKNTR.NS",
        "PERSISTENT.NS",
        "DIXON.NS",
        "TRENT.NS",
        "AUBANK.NS",
        "POLYCAB.NS",
        "LALPATHLAB.NS",
    ],
}


def all_tickers(groups: dict[str, list[str]] = GROUPS) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for tickers in groups.values():
        for t in tickers:
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out

