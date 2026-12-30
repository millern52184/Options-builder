import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from scipy.stats import norm

st.set_page_config(page_title="Options Builder", layout="wide", initial_sidebar_state="collapsed")

# --- Styling for clean mobile OptionStrat feel ---
st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 900px; }
    [data-testid="stMetricValue"] { font-size: 1.35rem; }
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

# --- TOP BAR (OptionStrat style) ---
top1, top2, top3 = st.columns([1.2, 1.3, 1.2])
ticker = top1.text_input("Ticker", "SPY").upper().strip()
vix_val, vix_chg = fetch_vix()

spot, expirations = fetch_market(ticker)
using_fallback = False

if spot is None or not expirations:
    using_fallback = True
    if spot is None:
        spot = 100.0
    today = pd.Timestamp.today()
    expirations = [(today + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (1, 2, 3, 7, 14, 30, 45)]

exp = top2.selectbox("Expiration", expirations[:15])
dte = max((pd.to_datetime(exp) - pd.Timestamp.today()).days, 1)

preset = top3.selectbox(
    "Strategy",
    ["Batman (6-Leg BWB)", "Iron Condor", "Iron Butterfly", "Put Credit Spread", "Call Debit Spread", "Custom"]
)

# --- Live Header Strip ---
calls_df, puts_df = (pd.DataFrame(), pd.DataFrame()) if using_fallback else fetch_chain(ticker, exp)
_, _, iv_c = nearest_strike(calls_df, spot, spot)
_, _, iv_p = nearest_strike(puts_df, spot, spot)
atm_iv = (iv_c + iv_p) / 2
em = spot * atm_iv * np.sqrt(dte / 365)

if using_fallback:
    st.warning(f"Yahoo Finance blocked/delayed live data for **{ticker}** on this shared server. You can type the exact current stock price below to calculate accurately.")
    spot = st.number_input(f"Manual {ticker} Price ($)", value=float(spot), step=1.0)
    em = spot * atm_iv * np.sqrt(dte / 365)

vix_str = f"{vix_val:.2f} ({vix_chg:+.2f})" if vix_val is not None else "N/A"
st.caption(f"**{ticker}** `${spot:,.2f}`  •  Exp Move: `±${em:.2f}` ({atm_iv*100:.1f}% IV)  •  VIX: `{vix_str}`")

def build_preset(name):
    w = max(1.0, round(spot * 0.005))
    if name == "Put Credit Spread":
        sk, sp, siv = nearest_strike(puts_df, spot - em, spot)
        lk, lp, liv = nearest_strike(puts_df, sk - w, spot)
        return pd.DataFrame([
            {"Side": "Sell", "Type": "put", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv},
            {"Side": "Buy",  "Type": "put", "Strike": lk, "Qty": 1, "Price": lp, "IV": liv},
        ])
    elif name == "Call Debit Spread":
        lk, lp, liv = nearest_strike(calls_df, spot, spot)
        sk, sp, siv = nearest_strike(calls_df, lk + w, spot)
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "call", "Strike": lk, "Qty": 1, "Price": lp, "IV": liv},
            {"Side": "Sell", "Type": "call", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv},
        ])
    elif name == "Iron Condor":
        spk, spp, spiv = nearest_strike(puts_df, spot - em, spot)
        lpk, lpp, lpiv = nearest_strike(puts_df, spk - w, spot)
        sck, scp, sciv = nearest_strike(calls_df, spot + em, spot)
        lck, lcp, lciv = nearest_strike(calls_df, sck + w, spot)
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "put",  "Strike": lpk, "Qty": 1, "Price": lpp, "IV": lpiv},
            {"Side": "Sell", "Type": "put",  "Strike": spk, "Qty": 1, "Price": spp, "IV": spiv},
            {"Side": "Sell", "Type": "call", "Strike": sck, "Qty": 1, "Price": scp, "IV": sciv},
            {"Side": "Buy",  "Type": "call", "Strike": lck, "Qty": 1, "Price": lcp, "IV": lciv},
        ])
    elif name == "Iron Butterfly":
        ka, pp, ivp = nearest_strike(puts_df, spot, spot)
        _, pc, ivc = nearest_strike(calls_df, ka, spot)
        lpk, lpp, lpiv = nearest_strike(puts_df, ka - max(2.0, round(em)), spot)
        lck, lcp, lciv = nearest_strike(calls_df, ka + max(2.0, round(em)), spot)
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "put",  "Strike": lpk, "Qty": 1, "Price": lpp, "IV": lpiv},
            {"Side": "Sell", "Type": "put",  "Strike": ka,  "Qty": 1, "Price": pp,  "IV": ivp},
            {"Side": "Sell", "Type": "call", "Strike": ka,  "Qty": 1, "Price": pc,  "IV": ivc},
            {"Side": "Buy",  "Type": "call", "Strike": lck, "Qty": 1, "Price": lcp, "IV": lciv},
        ])
    elif name == "Batman (6-Leg BWB)":
        step = max(1.0, round(spot * 0.003))
        ostep = round(step * 1.5)
        pek, pep, peiv = nearest_strike(puts_df, spot - em, spot)
        ipk, ipp, ipiv = nearest_strike(puts_df, pek + step, spot)
        opk, opp, opiv = nearest_strike(puts_df, pek - ostep, spot)
        cek, cep, ceiv = nearest_strike(calls_df, spot + em, spot)
        ick, icp, iciv = nearest_strike(calls_df, cek - step, spot)
        ock, ocp, ociv = nearest_strike(calls_df, cek + ostep, spot)
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "put",  "Strike": ipk, "Qty": 1, "Price": ipp, "IV": ipiv},
            {"Side": "Sell", "Type": "put",  "Strike": pek, "Qty": 2, "Price": pep, "IV": peiv},
            {"Side": "Buy",  "Type": "put",  "Strike": opk, "Qty": 1, "Price": opp, "IV": opiv},
            {"Side": "Buy",  "Type": "call", "Strike": ick, "Qty": 1, "Price": icp, "IV": iciv},
            {"Side": "Sell", "Type": "call", "Strike": cek, "Qty": 2, "Price": cep, "IV": ceiv},
            {"Side": "Buy",  "Type": "call", "Strike": ock, "Qty": 1, "Price": ocp, "IV": ociv},
        ])
    sk, sp, siv = nearest_strike(puts_df, spot, spot)
    return pd.DataFrame([{"Side": "Sell", "Type": "put", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv}])

# --- Editable Legs Table ---
with st.expander("Option Legs (Tap to edit strikes, qty, or fill price)", expanded=True):
    leg_df = st.data_editor(
        build_preset(preset),
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Side": st.column_config.SelectboxColumn(options=["Buy", "Sell"]),
            "Type": st.column_config.SelectboxColumn(options=["call", "put"]),
            "Qty": st.column_config.NumberColumn(min_value=1, step=1),
        },
    )

# --- Controls Strip ---
c1, c2, c3 = st.columns(3)
fee_mode = c1.selectbox("Fees", ["SPY/ETF ($0.04)", "XSP Gold ($0.39)", "XSP ($0.54)", "None ($0.00)"])
fee_per = 0.04 if "SPY" in fee_mode else (0.39 if "Gold" in fee_mode else (0.54 if "0.54" in fee_mode else 0.0))
iv_shift = c2.slider("IV Adjust (%)", -20.0, 30.0, 0.0, 1.0) / 100
rng_mult = c3.slider("Price Range (× EM)", 1.0, 4.0, 2.0, 0.25)

r = 0.045
span = max(em * rng_mult, spot * 0.025)
prices = np.linspace(spot - span, spot + span, 300)

exp_pnl = np.zeros_like(prices)
gross_credit = 0.0
contracts = 0
nd = ng = nt = nv = 0.0

for _, leg in leg_df.iterrows():
    if pd.isna(leg["Strike"]) or pd.isna(leg["Qty"]) or pd.isna(leg["Price"]):
        continue
    sign = 1 if str(leg["Side"]).lower() == "buy" else -1
    qty, K, entry = int(leg["Qty"]), float(leg["Strike"]), float(leg["Price"])
    sigma = max(float(leg["IV"]) + iv_shift, 0.01)
    contracts += qty
    gross_credit += -sign * entry * qty * 100
    exp_pnl += sign * (intrinsic(prices, K, leg["Type"]) - entry) * qty * 100
    _, d, g, th, v = bs_price_greeks(spot, K, dte / 365, r, sigma, leg["Type"])
    nd += sign * d * qty * 100
    ng += sign * g * qty * 100
    nt += sign * th * qty * 100
    nv += sign * v * qty * 100

fees = contracts * fee_per
exp_pnl -= fees
net_credit = gross_credit - fees

T_em = max(dte / 365, 1e-6)
s_em = max(atm_iv + iv_shift, 0.01)
pdf = norm.pdf(np.log(prices / spot), loc=(r - 0.5 * s_em**2) * T_em, scale=s_em * np.sqrt(T_em)) / prices
pdf_norm = pdf / np.trapezoid(pdf, prices)
pop = np.trapezoid(pdf_norm[exp_pnl > 0], prices[exp_pnl > 0]) * 100

# --- KPI Metrics ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Net Credit/Debit", f"${net_credit:,.0f}", delta=f"-${fees:.2f} fees")
k2.metric("Max Profit", f"${exp_pnl.max():,.0f}")
k3.metric("Max Loss", f"${exp_pnl.min():,.0f}")
k4.metric("Chance of Profit", f"{pop:.0f}%")

# --- TABS: Heatmap (OptionStrat Grid) vs Chart ---
tab_grid, tab_chart = st.tabs(["Heatmap Grid (OptionStrat)", "Payoff Curve"])

with tab_grid:
    # Build Price rows (top = highest, bottom = lowest, like OptionStrat)
    grid_prices = np.round(np.linspace(spot + span, spot - span, 17), 2)
    # Build Date columns (from Today up to Expiration)
    num_cols = min(dte + 1, 7)
    dte_steps = np.unique(np.round(np.linspace(dte, 0, num_cols)).astype(int))[::-1]

    heat_data = []
    text_data = []
    col_labels = []
    today = pd.Timestamp.today()

    for d_left in dte_steps:
        dt_lbl = "Exp" if d_left == 0 else (today + pd.Timedelta(days=int(dte - d_left))).strftime("%b %d")
        col_labels.append(f"{dt_lbl} ({d_left}d)")

    for p in grid_prices:
        row_vals = []
        row_txt = []
        for d_left in dte_steps:
            val = -fees
            for _, leg in leg_df.iterrows():
                if pd.isna(leg["Strike"]) or pd.isna(leg["Qty"]) or pd.isna(leg["Price"]):
                    continue
                sign = 1 if str(leg["Side"]).lower() == "buy" else -1
                qty, K, entry = int(leg["Qty"]), float(leg["Strike"]), float(leg["Price"])
                sigma = max(float(leg["IV"]) + iv_shift, 0.01)
                if d_left == 0:
                    px = intrinsic(p, K, leg["Type"])
                else:
                    px, _, _, _, _ = bs_price_greeks(p, K, d_left / 365, r, sigma, leg["Type"])
                val += sign * (px - entry) * qty * 100
            row_vals.append(val)
            row_txt.append(f"${val:+,.0f}")
        heat_data.append(row_vals)
        text_data.append(row_txt)

    heat_arr = np.array(heat_data)
    z_max = max(abs(heat_arr.max()), abs(heat_arr.min()), 50)

    fig_hm = go.Figure(data=go.Heatmap(
        z=heat_arr,
        x=col_labels,
        y=[f"${p:,.2f}" for p in grid_prices],
        text=text_data,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorscale=[
            [0.0, "#b91c1c"],
            [0.42, "#f87171"],
            [0.5, "#f3f4f6"],
            [0.58, "#4ade80"],
            [1.0, "#15803d"],
        ],
        zmin=-z_max,
        zmax=z_max,
        showscale=False,
        hoverongaps=False,
    ))
    fig_hm.update_layout(
        height=540,
        margin=dict(l=10, r=10, t=15, b=10),
        xaxis_side="top",
        yaxis=dict(autorange="reversed"),
        template="plotly_dark",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

with tab_chart:
    fig = go.Figure()
    m_abs = max(abs(exp_pnl.max()), abs(exp_pnl.min()), 100)
    fig.add_trace(go.Scatter(x=prices, y=(pdf / pdf.max()) * (m_abs * 0.4) - m_abs * 0.02,
                             fill="tozeroy", mode="none", fillcolor="rgba(124,58,237,0.15)", name="Bell Curve"))
    fig.add_trace(go.Scatter(x=prices, y=np.where(exp_pnl >= 0, exp_pnl, 0),
                             fill="tozeroy", mode="none", fillcolor="rgba(34,197,94,0.22)", showlegend=False))
    fig.add_trace(go.Scatter(x=prices, y=np.where(exp_pnl < 0, exp_pnl, 0),
                             fill="tozeroy", mode="none", fillcolor="rgba(239,68,68,0.22)", showlegend=False))
    fig.add_trace(go.Scatter(x=prices, y=exp_pnl, name="At Expiration", line=dict(color="#f8fafc", width=2.5)))
    fig.add_vline(x=spot, line_dash="dot", line_color="#94a3b8", annotation_text=f"Spot ${spot:.2f}")
    fig.add_hline(y=0, line_color="#475569", line_width=1)
    fig.update_layout(height=420, xaxis_title=f"{ticker} Price", yaxis_title="P/L ($)",
                      hovermode="x unified", template="plotly_dark",
                      margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig, use_container_width=True)

# --- Greeks Footer ---
g1, g2, g3, g4 = st.columns(4)
g1.caption(f"**Delta:** {nd:+.1f}")
g2.caption(f"**Gamma:** {ng:+.2f}")
g3.caption(f"**Theta:** ${nt:+.2f}/day")
g4.caption(f"**Vega:** ${nv:+.2f}")
