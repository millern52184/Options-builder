import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from scipy.stats import norm

st.set_page_config(page_title="Options Builder", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #000000; color: #FFFFFF; }
    .block-container { padding-top: 0.9rem; padding-bottom: 2.5rem; max-width: 720px; }
    [data-testid="stMetricValue"] { font-size: 1.25rem; font-weight: 700; }
    [data-testid="stMetricLabel"] { font-size: 0.78rem; color: #9CA3AF; }
    div[data-testid="stHorizontalBlock"] { gap: 0.45rem; }
</style>
""", unsafe_allow_html=True)

def bs_price_greeks(S, K, T, r, sigma, opt_type="call"):
    T = np.maximum(T, 1e-6)
    sigma = np.maximum(sigma, 1e-4)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    return price, delta, gamma, theta, vega

def intrinsic(S, K, opt_type="call"):
    return np.maximum(S - K, 0) if opt_type == "call" else np.maximum(K - S, 0)

def find_breakevens(xs, ys):
    bes = []
    for i in range(len(ys) - 1):
        if ys[i] == 0:
            bes.append(float(xs[i]))
        elif (ys[i] < 0 < ys[i + 1]) or (ys[i] > 0 > ys[i + 1]):
            frac = abs(ys[i]) / (abs(ys[i]) + abs(ys[i + 1]))
            bes.append(float(xs[i] + frac * (xs[i + 1] - xs[i])))
    return bes

@st.cache_data(ttl=120)
def fetch_market(sym):
    try:
        t = yf.Ticker(sym)
        hist = t.history(period="5d")["Close"].dropna()
        spot = float(hist.iloc[-1]) if not hist.empty else None
        exps = list(t.options)
        return spot, exps
    except Exception:
        return None, []

@st.cache_data(ttl=120)
def fetch_vix():
    try:
        v = yf.Ticker("^VIX").history(period="5d")["Close"].dropna()
        cur = float(v.iloc[-1])
        chg = float(v.iloc[-1] - v.iloc[-2]) if len(v) > 1 else 0.0
        return cur, chg
    except Exception:
        return None, 0.0

@st.cache_data(ttl=120)
def fetch_chain(sym, exp):
    try:
        c = yf.Ticker(sym).option_chain(exp)
        return c.calls, c.puts
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

def nearest_strike(df, target, fallback_spot=500.0):
    try:
        t = float(target)
        if df is None or df.empty:
            return round(t), 1.00, 0.18
        df = df.dropna(subset=["strike"])
        if df.empty:
            return round(t), 1.00, 0.18
        idx = (df["strike"] - t).abs().idxmin()
        row = df.loc[idx]
        bid = float(row["bid"]) if pd.notna(row["bid"]) else 0.0
        ask = float(row["ask"]) if pd.notna(row["ask"]) else 0.0
        mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else (float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else 1.00)
        iv = float(row["impliedVolatility"]) if pd.notna(row["impliedVolatility"]) and row["impliedVolatility"] > 0.01 else 0.18
        return float(row["strike"]), round(mid, 2), round(iv, 4)
    except Exception:
        return round(float(fallback_spot)), 1.00, 0.18

# --- 1. TOP BAR ---
c_tick, c_exp = st.columns([1, 1.3])
ticker = c_tick.text_input("Ticker", "SPY").upper().strip()

spot, expirations = fetch_market(ticker)
vix_val, vix_chg = fetch_vix()
using_fallback = False

if spot is None or not expirations:
    using_fallback = True
    if spot is None:
        spot = 737.00
    today = pd.Timestamp.today()
    expirations = [(today + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (1, 2, 3, 7, 14, 30, 45)]

exp = c_exp.selectbox("Expiration", expirations[:12])
dte = max((pd.to_datetime(exp) - pd.Timestamp.today()).days, 1)

if using_fallback:
    st.caption(f"⚠️ Live chain delayed for **{ticker}** — enter price below:")
    spot = st.number_input(f"{ticker} Price ($)", value=float(spot), step=1.0, min_value=0.5, label_visibility="collapsed")

calls_df, puts_df = (pd.DataFrame(), pd.DataFrame()) if using_fallback else fetch_chain(ticker, exp)
_, _, iv_c = nearest_strike(calls_df, spot, spot)
_, _, iv_p = nearest_strike(puts_df, spot, spot)
atm_iv = (iv_c + iv_p) / 2
em = max(spot * atm_iv * np.sqrt(dte / 365), 0.50)

vix_badge = f"VIX `{vix_val:.2f}` ({vix_chg:+.2f})" if vix_val is not None else "VIX `N/A`"
st.markdown(f"**{ticker} `${spot:,.2f}`** &nbsp;•&nbsp; EM `±${em:.2f}` ({atm_iv*100:.1f}% IV) &nbsp;•&nbsp; {vix_badge}")
# --- 2. ONE-TAP STRATEGY PILLS ---
STRATEGIES = ["Iron Condor", "Batman", "Iron Fly", "Put Credit", "Call Debit"]
preset = st.segmented_control(
    "Primary Strategy",
    STRATEGIES,
    default="Iron Condor",
    label_visibility="collapsed",
)
if not preset:
    preset = "Iron Condor"

def build_preset(name, shift_dollars=0.0, width_mult=1.0):
    base_w = max(1.0, round(spot * 0.005 * width_mult))
    c_spot = spot + shift_dollars
    if name == "Put Credit":
        sk, sp, siv = nearest_strike(puts_df, c_spot - em, c_spot)
        lk, lp, liv = nearest_strike(puts_df, sk - base_w, c_spot)
        return [
            {"Side": "Sell", "Type": "put", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv},
            {"Side": "Buy",  "Type": "put", "Strike": lk, "Qty": 1, "Price": lp, "IV": liv},
        ]
    elif name == "Call Debit":
        lk, lp, liv = nearest_strike(calls_df, c_spot, c_spot)
        sk, sp, siv = nearest_strike(calls_df, lk + base_w, c_spot)
        return [
            {"Side": "Buy",  "Type": "call", "Strike": lk, "Qty": 1, "Price": lp, "IV": liv},
            {"Side": "Sell", "Type": "call", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv},
        ]
    elif name == "Iron Condor":
        spk, spp, spiv = nearest_strike(puts_df, c_spot - em, c_spot)
        lpk, lpp, lpiv = nearest_strike(puts_df, spk - base_w, c_spot)
        sck, scp, sciv = nearest_strike(calls_df, c_spot + em, c_spot)
        lck, lcp, lciv = nearest_strike(calls_df, sck + base_w, c_spot)
        return [
            {"Side": "Buy",  "Type": "put",  "Strike": lpk, "Qty": 1, "Price": lpp, "IV": lpiv},
            {"Side": "Sell", "Type": "put",  "Strike": spk, "Qty": 1, "Price": spp, "IV": spiv},
            {"Side": "Sell", "Type": "call", "Strike": sck, "Qty": 1, "Price": scp, "IV": sciv},
            {"Side": "Buy",  "Type": "call", "Strike": lck, "Qty": 1, "Price": lcp, "IV": lciv},
        ]
    elif name == "Iron Fly":
        ka, pp, ivp = nearest_strike(puts_df, c_spot, c_spot)
        _, pc, ivc = nearest_strike(calls_df, ka, c_spot)
        wing = max(2.0, round(em * width_mult))
        lpk, lpp, lpiv = nearest_strike(puts_df, ka - wing, c_spot)
        lck, lcp, lciv = nearest_strike(calls_df, ka + wing, c_spot)
        return [
            {"Side": "Buy",  "Type": "put",  "Strike": lpk, "Qty": 1, "Price": lpp, "IV": lpiv},
            {"Side": "Sell", "Type": "put",  "Strike": ka,  "Qty": 1, "Price": pp,  "IV": ivp},
            {"Side": "Sell", "Type": "call", "Strike": ka,  "Qty": 1, "Price": pc,  "IV": ivc},
            {"Side": "Buy",  "Type": "call", "Strike": lck, "Qty": 1, "Price": lcp, "IV": lciv},
        ]
    # Batman (6-Leg BWB)
    step = max(1.0, round(spot * 0.003 * width_mult))
    ostep = max(1.0, round(step * 1.5))
    pek, pep, peiv = nearest_strike(puts_df, c_spot - em, c_spot)
    ipk, ipp, ipiv = nearest_strike(puts_df, pek + step, c_spot)
    opk, opp, opiv = nearest_strike(puts_df, pek - ostep, c_spot)
    cek, cep, ceiv = nearest_strike(calls_df, c_spot + em, c_spot)
    ick, icp, iciv = nearest_strike(calls_df, cek - step, c_spot)
    ock, ocp, ociv = nearest_strike(calls_df, cek + ostep, c_spot)
    return [
        {"Side": "Buy",  "Type": "put",  "Strike": ipk, "Qty": 1, "Price": ipp, "IV": ipiv},
        {"Side": "Sell", "Type": "put",  "Strike": pek, "Qty": 2, "Price": pep, "IV": peiv},
        {"Side": "Buy",  "Type": "put",  "Strike": opk, "Qty": 1, "Price": opp, "IV": opiv},
        {"Side": "Buy",  "Type": "call", "Strike": ick, "Qty": 1, "Price": icp, "IV": iciv},
        {"Side": "Sell", "Type": "call", "Strike": cek, "Qty": 2, "Price": cep, "IV": ceiv},
        {"Side": "Buy",  "Type": "call", "Strike": ock, "Qty": 1, "Price": ocp, "IV": ociv},
    ]

# --- 3. SAFE SLIDERS TO MOVE TRADE & COMPARE OVERLAP ---
max_shift = max(1.0, float(round(em * 1.5, 0)))
mv1, mv
# --- 6. ROBINHOOD-STYLE P/L CHART + OVERLAP + HEATMAP ---
tab_chart, tab_grid = st.tabs(["P/L Chart", "Heatmap Grid"])

with tab_chart:
    t1, t2 = st.columns(2)
    show_today = t1.toggle("Show Today (T+0)", value=True)
    unlock_zoom = t2.toggle("Unlock zoom / pan", value=False)

    fig = go.Figure()

    # Expected Move shaded zone (±1 EM)
    em_low = spot - em
    em_high = spot + em
    fig.add_vrect(
        x0=em_low, x1=em_high,
        fillcolor="rgba(168, 85, 247, 0.09)",
        line_width=1, line_dash="dot", line_color="rgba(192, 132, 252, 0.55)",
        annotation_text=f"±1 EM (${em_low:.0f}–${em_high:.0f})",
        annotation_position="top",
        annotation_font=dict(color="#c4b5fd", size=11),
    )

    # Robinhood neon green profit fill & orange-red loss fill
    pos_y = np.where(exp_pnl >= 0, exp_pnl, 0)
    neg_y = np.where(exp_pnl <= 0, exp_pnl, 0)

    fig.add_trace(go.Scatter(
        x=prices, y=pos_y,
        fill="tozeroy", mode="none",
        fillcolor="rgba(0, 200, 5, 0.18)",
        showlegend=False, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=prices, y=neg_y,
        fill="tozeroy", mode="none",
        fillcolor="rgba(255, 80, 0, 0.18)",
        showlegend=False, hoverinfo="skip"
    ))

    # Split primary curve into green (profit) and orange-red (loss) segments
    fig.add_trace(go.Scatter(
        x=prices, y=np.where(exp_pnl >= 0, exp_pnl, np.nan),
        name=f"{preset} Profit",
        line=dict(color="#00C805", width=3),
        hovertemplate="<b>+$%{y:,.0f}</b><extra>" + preset + " Exp</extra>"
    ))
    fig.add_trace(go.Scatter(
        x=prices, y=np.where(exp_pnl <= 0, exp_pnl, np.nan),
        name=f"{preset} Loss",
        line=dict(color="#FF5000", width=3),
        hovertemplate="<b>$%{y:+,.0f}</b><extra>" + preset + " Exp</extra>"
    ))

    # Strike corner inflection dots (like Robinhood)
    strike_xs = sorted(set(float(lg["Strike"]) for lg in legs))
    strike_ys = []
    strike_colors = []
    for sk in strike_xs:
        val = -fees
        for lg in legs:
            sign = 1 if lg["Side"] == "Buy" else -1
            px = intrinsic(sk, float(lg["Strike"]), lg["Type"])
            val += sign * (px - float(lg["Price"])) * int(lg["Qty"]) * 100
        strike_ys.append(val)
        strike_colors.append("#00C805" if val >= 0 else "#FF5000")

    if strike_xs:
        fig.add_trace(go.Scatter(
            x=strike_xs, y=strike_ys,
            mode="markers",
            showlegend=False,
            marker=dict(color=strike_colors, size=9, line=dict(color="#000000", width=1.5)),
            hovertemplate="Strike $\%{x:.2f}: <b>$%{y:+,.0f}</b><extra></extra>",
        ))

    # Optional Today (T+0) dotted curve
    if show_today:
        fig.add_trace(go.Scatter(
            x=prices, y=today_pnl,
