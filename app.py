import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from scipy.stats import norm

st.set_page_config(page_title="Options Builder", layout="wide")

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

@st.cache_data(ttl=180)
def fetch_market(sym):
    try:
        t = yf.Ticker(sym)
        closes = t.history(period="5d")["Close"].dropna()
        spot = float(closes.iloc[-1]) if not closes.empty else 738.58
        exps = list(t.options)
        return spot, exps
    except Exception:
        return 738.58, []

@st.cache_data(ttl=180)
def fetch_vix():
    try:
        v = yf.Ticker("^VIX").history(period="5d")["Close"].dropna()
        cur = float(v.iloc[-1])
        chg = float(v.iloc[-1] - v.iloc[-2]) if len(v) > 1 else 0.0
        return cur, chg
    except Exception:
        return 15.55, 0.0

@st.cache_data(ttl=180)
def fetch_chain(sym, exp):
    try:
        c = yf.Ticker(sym).option_chain(exp)
        return c.calls, c.puts
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

def nearest_strike(df, target):
    try:
        t = float(target)
        if df is None or df.empty:
            return round(t), 1.00, 0.15
        df = df.dropna(subset=["strike"])
        if df.empty:
            return round(t), 1.00, 0.15
        idx = (df["strike"] - t).abs().idxmin()
        row = df.loc[idx]
        bid = float(row["bid"]) if pd.notna(row["bid"]) else 0.0
        ask = float(row["ask"]) if pd.notna(row["ask"]) else 0.0
        mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else (float(row["lastPrice"]) if pd.notna(row["lastPrice"]) else 1.00)
        iv = float(row["impliedVolatility"]) if pd.notna(row["impliedVolatility"]) and row["impliedVolatility"] > 0.01 else 0.15
        return float(row["strike"]), round(mid, 2), round(iv, 4)
    except Exception:
        return round(float(target)), 1.00, 0.15

# --- Sidebar ---
st.sidebar.title("Trade Setup")
ticker = st.sidebar.text_input("Ticker", "SPY").upper().strip()

spot, expirations = fetch_market(ticker)
using_fallback = False

if not expirations:
    using_fallback = True
    today = pd.Timestamp.today()
    expirations = [(today + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (1, 2, 3, 7, 14, 30)]

exp = st.sidebar.selectbox("Expiration Date", expirations[:12])
dte = max((pd.to_datetime(exp) - pd.Timestamp.today()).days, 1)

preset = st.sidebar.selectbox(
    "Strategy Preset",
    ["Batman (6-Leg BWB)", "Iron Condor", "Iron Butterfly", "Put Credit Spread", "Custom"]
)

fee_mode = st.sidebar.selectbox(
    "Robinhood Fees",
    ["SPY / ETFs ($0.04 reg)", "XSP Gold ($0.39 total)", "XSP Non-Gold ($0.54 total)", "No Fees ($0.00)"]
)
fee_per = 0.04 if "SPY" in fee_mode else (0.39 if "Gold" in fee_mode else (0.54 if "Non-Gold" in fee_mode else 0.0))

calls_df, puts_df = (pd.DataFrame(), pd.DataFrame()) if using_fallback else fetch_chain(ticker, exp)
_, _, iv_c = nearest_strike(calls_df, spot)
_, _, iv_p = nearest_strike(puts_df, spot)
atm_iv = (iv_c + iv_p) / 2
em = spot * atm_iv * np.sqrt(dte / 365)

def build_preset(name):
    if name == "Put Credit Spread":
        sk, sp, siv = nearest_strike(puts_df, spot - em)
        lk, lp, liv = nearest_strike(puts_df, sk - max(2.0, round(spot * 0.007)))
        return pd.DataFrame([
            {"Side": "Sell", "Type": "put", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv},
            {"Side": "Buy",  "Type": "put", "Strike": lk, "Qty": 1, "Price": lp, "IV": liv},
        ])
    elif name == "Iron Condor":
        spk, spp, spiv = nearest_strike(puts_df, spot - em)
        lpk, lpp, lpiv = nearest_strike(puts_df, spk - max(2.0, round(spot * 0.007)))
        sck, scp, sciv = nearest_strike(calls_df, spot + em)
        lck, lcp, lciv = nearest_strike(calls_df, sck + max(2.0, round(spot * 0.007)))
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "put",  "Strike": lpk, "Qty": 1, "Price": lpp, "IV": lpiv},
            {"Side": "Sell", "Type": "put",  "Strike": spk, "Qty": 1, "Price": spp, "IV": spiv},
            {"Side": "Sell", "Type": "call", "Strike": sck, "Qty": 1, "Price": scp, "IV": sciv},
            {"Side": "Buy",  "Type": "call", "Strike": lck, "Qty": 1, "Price": lcp, "IV": lciv},
        ])
    elif name == "Iron Butterfly":
        ka, pp, ivp = nearest_strike(puts_df, spot)
        _, pc, ivc = nearest_strike(calls_df, ka)
        lpk, lpp, lpiv = nearest_strike(puts_df, ka - max(3.0, round(em)))
        lck, lcp, lciv = nearest_strike(calls_df, ka + max(3.0, round(em)))
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "put",  "Strike": lpk, "Qty": 1, "Price": lpp, "IV": lpiv},
            {"Side": "Sell", "Type": "put",  "Strike": ka,  "Qty": 1, "Price": pp,  "IV": ivp},
            {"Side": "Sell", "Type": "call", "Strike": ka,  "Qty": 1, "Price": pc,  "IV": ivc},
            {"Side": "Buy",  "Type": "call", "Strike": lck, "Qty": 1, "Price": lcp, "IV": lciv},
        ])
    elif name == "Batman (6-Leg BWB)":
        step = max(1.0, round(spot * 0.0027))
        ostep = round(step * 1.5)
        pek, pep, peiv = nearest_strike(puts_df, spot - em)
        ipk, ipp, ipiv = nearest_strike(puts_df, pek + step)
        opk, opp, opiv = nearest_strike(puts_df, pek - ostep)
        cek, cep, ceiv = nearest_strike(calls_df, spot + em)
        ick, icp, iciv = nearest_strike(calls_df, cek - step)
        ock, ocp, ociv = nearest_strike(calls_df, cek + ostep)
        return pd.DataFrame([
            {"Side": "Buy",  "Type": "put",  "Strike": ipk, "Qty": 1, "Price": ipp, "IV": ipiv},
            {"Side": "Sell", "Type": "put",  "Strike": pek, "Qty": 2, "Price": pep, "IV": peiv},
            {"Side": "Buy",  "Type": "put",  "Strike": opk, "Qty": 1, "Price": opp, "IV": opiv},
            {"Side": "Buy",  "Type": "call", "Strike": ick, "Qty": 1, "Price": icp, "IV": iciv},
            {"Side": "Sell", "Type": "call", "Strike": cek, "Qty": 2, "Price": cep, "IV": ceiv},
            {"Side": "Buy",  "Type": "call", "Strike": ock, "Qty": 1, "Price": ocp, "IV": ociv},
        ])
    sk, sp, siv = nearest_strike(puts_df, spot)
    return pd.DataFrame([{"Side": "Sell", "Type": "put", "Strike": sk, "Qty": 1, "Price": sp, "IV": siv}])

vix_val, vix_chg = fetch_vix()
st.title(f"{ticker} ${spot:,.2f}  |  {exp} ({dte} DTE)")
st.caption(f"Expected Move: **±${em:.2f}** ({atm_iv*100:.1f}% IV)  •  VIX: **{vix_val:.2f}**")
if using_fallback:
    st.info("Yahoo Finance didn't return live expirations right now—showing estimated strikes/prices. You can still tweak any fill below or refresh during market hours.")

with st.expander("Tap to Edit Strikes / Fills", expanded=False):
    leg_df = st.data_editor(build_preset(preset), num_rows="dynamic", use_container_width=True)

c1, c2, c3 = st.columns(3)
days_left = c1.slider("Days Until Exp", 0, dte, dte)
iv_shift = c2.slider("IV Shift (%)", -15.0, 25.0, 0.0, 0.5) / 100
rng_mult = c3.slider("Chart Width (× EM)", 1.5, 4.0, 2.5, 0.25)

r = 0.045
span = max(em * rng_mult, spot * 0.03)
prices = np.linspace(spot - span, spot + span, 400)
exp_pnl = np.zeros_like(prices)
cur_pnl = np.zeros_like(prices)
gross_credit = 0.0
contracts = 0
nd = ng = nt = nv = 0.0

for _, leg in leg_df.iterrows():
    sign = 1 if str(leg["Side"]).lower() == "buy" else -1
    qty, K, entry = int(leg["Qty"]), float(leg["Strike"]), float(leg["Price"])
    sigma = max(float(leg["IV"]) + iv_shift, 0.01)
    contracts += qty
    gross_credit += -sign * entry * qty * 100
    exp_pnl += sign * (intrinsic(prices, K, leg["Type"]) - entry) * qty * 100
    pn, _, _, _, _ = bs_price_greeks(prices, K, days_left / 365, r, sigma, leg["Type"])
    cur_pnl += sign * (pn - entry) * qty * 100
    _, d, g, th, v = bs_price_greeks(spot, K, days_left / 365, r, sigma, leg["Type"])
    nd += sign * d * qty * 100
    ng += sign * g * qty * 100
    nt += sign * th * qty * 100
    nv += sign * v * qty * 100

fees = contracts * fee_per
exp_pnl -= fees
cur_pnl -= fees
net_credit = gross_credit - fees

T_em = max(dte / 365, 1e-6)
s_em = max(atm_iv + iv_shift, 0.01)
pdf = norm.pdf(np.log(prices / spot), loc=(r - 0.5 * s_em**2) * T_em, scale=s_em * np.sqrt(T_em)) / prices
pdf_norm = pdf / np.trapezoid(pdf, prices)
pop = np.trapezoid(pdf_norm[exp_pnl > 0], prices[exp_pnl > 0]) * 100

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Net Credit", f"${net_credit:,.2f}", delta=f"-${fees:.2f} fees")
k2.metric("Max Profit", f"${exp_pnl.max():,.0f}")
k3.metric("Max Loss", f"${exp_pnl.min():,.0f}")
k4.metric("Prob. Profit", f"{pop:.0f}%")
k5.metric("Theta", f"${nt:+.2f}/d")
k6.metric("VIX", f"{vix_val:.2f}", delta=f"{vix_chg:+.2f}", delta_color="inverse")

fig = go.Figure()
m_abs = max(abs(exp_pnl.max()), abs(exp_pnl.min()), 100)
fig.add_trace(go.Scatter(x=prices, y=(pdf / pdf.max()) * (m_abs * 0.45) - m_abs * 0.02,
                         fill="tozeroy", mode="none", fillcolor="rgba(124,58,237,0.10)", name="Bell Curve"))
fig.add_trace(go.Scatter(x=prices, y=np.where(exp_pnl >= 0, exp_pnl, 0),
                         fill="tozeroy", mode="none", fillcolor="rgba(34,197,94,0.22)", showlegend=False))
fig.add_trace(go.Scatter(x=prices, y=np.where(exp_pnl < 0, exp_pnl, 0),
                         fill="tozeroy", mode="none", fillcolor="rgba(239,68,68,0.20)", showlegend=False))
fig.add_trace(go.Scatter(x=prices, y=exp_pnl, name="At Expiration", line=dict(color="#111827", width=2.5)))
fig.add_trace(go.Scatter(x=prices, y=cur_pnl, name=f"Today ({days_left} DTE)",
                         line=dict(color="#6366f1", width=2, dash="dash")))
fig.add_vline(x=spot, line_dash="dot", line_color="#6b7280", annotation_text=f"Spot ${spot:.2f}")
fig.add_vline(x=spot - em, line_dash="dash", line_color="#9333ea", opacity=0.45)
fig.add_vline(x=spot + em, line_dash="dash", line_color="#9333ea", opacity=0.45)
fig.add_hline(y=0, line_color="#374151", line_width=1)
fig.update_layout(height=460, xaxis_title=f"{ticker} Price", yaxis_title="P/L ($)",
                  hovermode="x unified", template="plotly_white",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                  margin=dict(l=20, r=20, t=40, b=20))
st.plotly_chart(fig, use_container_width=True)

g1, g2, g3, g4 = st.columns(4)
g1.caption(f"**Delta:** {nd:+.1f}")
g2.caption(f"**Gamma:** {ng:+.2f}")
g3.caption(f"**Theta:** ${nt:+.2f}/day")
g4.caption(f"**Vega:** ${nv:+.2f}")
