import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from scipy.stats import norm

st.set_page_config(page_title="Options Builder", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .block-container { padding-top: 1rem; padding-bottom: 2.5rem; max-width: 720px; }
    [data-testid="stMetricValue"] { font-size: 1.2rem; }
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

# --- 1. TOP BAR: Ticker & Expiration ---
c_tick, c_exp = st.columns([1, 1.3])
ticker = c_tick.text_input("Ticker", "SPY").upper().strip()

spot, expirations = fetch_market(ticker)
vix_val, vix_chg = fetch_vix()
using_fallback = False

if spot is None or not expirations:
    using_fallback = True
    if spot is None:
        spot = 100.0
    today = pd.Timestamp.today()
    expirations = [(today + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in (1, 2, 3, 7, 14, 30, 45)]

exp = c_exp.selectbox("Expiration", expirations[:12])
dte = max((pd.to_datetime(exp) - pd.Timestamp.today()).days, 1)

if using_fallback:
    st.caption(f"⚠️ Live data delayed/blocked for **{ticker}** — enter price below:")
    spot = st.number_input(f"{ticker} Price ($)", value=float(spot), step=1.0, min_value=0.5, label_visibility="collapsed")

calls_df, puts_df = (pd.DataFrame(), pd.DataFrame()) if using_fallback else fetch_chain(ticker, exp)
_, _, iv_c = nearest_strike(calls_df, spot, spot)
_, _, iv_p = nearest_strike(puts_df, spot, spot)
atm_iv = (iv_c + iv_p) / 2
em = max(spot * atm_iv * np.sqrt(dte / 365), 0.50)

vix_badge = f"VIX `{vix_val:.2f}` ({vix_chg:+.2f})" if vix_val is not None else "VIX `N/A`"
st.markdown(f"**{ticker} `${spot:,.2f}`** &nbsp;•&nbsp; EM `±${em:.2f}` ({atm_iv*100:.1f}% IV) &nbsp;•&nbsp; {vix_badge}")

# --- 2. ONE-TAP STRATEGY PILLS ---
STRATEGIES = ["Batman", "Iron Condor", "Iron Fly", "Put Credit", "Call Debit"]
preset = st.segmented_control(
    "Primary Strategy",
    STRATEGIES,
    default="Batman",
    label_visibility="collapsed",
)
if not preset:
    preset = "Batman"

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
mv1, mv2, mv3 = st.columns(3)
shift_dollars = mv1.slider("Shift Trade ($)", -max_shift, max_shift, 0.0, step=1.0)
width_mult = mv2.slider("Wing Width (×)", 0.5, 2.5, 1.0, step=0.25)
compare_with = mv3.selectbox("Overlap Compare", ["None"] + [s for s in STRATEGIES if s != preset])

base_legs = build_preset(preset, shift_dollars, width_mult)

# --- 4. MOBILE-FRIENDLY LEG CARDS ---
legs = []
with st.expander(f"Edit {len(base_legs)} Legs  (strikes / fill prices)", expanded=False):
    for i, lg in enumerate(base_legs):
        tag = f"{lg['Side']} {lg['Qty']}× {lg['Type'].upper()}"
        st.caption(f"**Leg {i+1}:** {tag}")
        a, b, c = st.columns([1.2, 1.1, 0.9])
        new_k = a.number_input("Strike", value=float(lg["Strike"]), step=1.0, key=f"{preset}_{ticker}_{shift_dollars}_{width_mult}_{i}_k")
        new_p = b.number_input("Price $", value=float(lg["Price"]), step=0.05, min_value=0.01, key=f"{preset}_{ticker}_{shift_dollars}_{width_mult}_{i}_p")
        new_q = c.number_input("Qty", value=int(lg["Qty"]), step=1, min_value=1, key=f"{preset}_{ticker}_{shift_dollars}_{width_mult}_{i}_q")
        legs.append({
            "Side": lg["Side"], "Type": lg["Type"],
            "Strike": new_k, "Price": new_p, "Qty": new_q, "IV": lg["IV"]
        })

if not legs:
    legs = base_legs

# --- 5. FEES, IV, & CALCULATIONS ---
f_col, iv_col, rng_col = st.columns([1.2, 1, 1])
fee_mode = f_col.selectbox("Fees", ["SPY ($0.04)", "XSP Gold ($0.39)", "XSP ($0.54)", "None ($0.00)"])
fee_per = 0.04 if "SPY" in fee_mode else (0.39 if "Gold" in fee_mode else (0.54 if "0.54" in fee_mode else 0.0))
iv_shift = iv_col.number_input("IV Shift %", value=0, step=1, min_value=-25, max_value=40) / 100
rng_mult = rng_col.slider("Range (× EM)", 1.0, 3.5, 2.0, 0.25)

r = 0.045
span = max(em * rng_mult, spot * 0.025)
prices = np.linspace(max(0.01, spot - span), spot + span, 400)

def compute_curve(leg_list, days_remaining):
    pnl = np.zeros_like(prices)
    g_cred = 0.0
    cnt = 0
    nd = ng = nt = nv = 0.0
    for leg in leg_list:
        sign = 1 if leg["Side"] == "Buy" else -1
        qty, K, entry = int(leg["Qty"]), float(leg["Strike"]), float(leg["Price"])
        sigma = max(float(leg["IV"]) + iv_shift, 0.01)
        cnt += qty
        g_cred += -sign * entry * qty * 100
        if days_remaining <= 0:
            px = intrinsic(prices, K, leg["Type"])
        else:
            px, _, _, _, _ = bs_price_greeks(prices, K, days_remaining / 365, r, sigma, leg["Type"])
        pnl += sign * (px - entry) * qty * 100
        _, d, g, th, v = bs_price_greeks(spot, K, max(days_remaining, 1) / 365, r, sigma, leg["Type"])
        nd += sign * d * qty * 100
        ng += sign * g * qty * 100
        nt += sign * th * qty * 100
        nv += sign * v * qty * 100
    fees = cnt * fee_per
    return pnl - fees, g_cred - fees, fees, (nd, ng, nt, nv)

exp_pnl, net_credit, fees, (nd, ng, nt, nv) = compute_curve(legs, 0)
today_pnl, _, _, _ = compute_curve(legs, dte)

T_em = max(dte / 365, 1e-6)
s_em = max(atm_iv + iv_shift, 0.01)
pdf = norm.pdf(np.log(prices / spot), loc=(r - 0.5 * s_em**2) * T_em, scale=s_em * np.sqrt(T_em)) / prices
pdf_area = np.trapezoid(pdf, prices)
if pdf_area > 0:
    pdf_norm = pdf / pdf_area
    pop = np.trapezoid(pdf_norm[exp_pnl > 0], prices[exp_pnl > 0]) * 100
else:
    pop = 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Net", f"${net_credit:+,.0f}", delta=f"-${fees:.2f} fee", delta_color="off")
k2.metric("Max Win", f"${exp_pnl.max():,.0f}")
k3.metric("Max Loss", f"${exp_pnl.min():,.0f}")
k4.metric("POP", f"{pop:.0f}%")
# --- 6. TABS: POLISHED PAYOFF & OVERLAP vs HEATMAP ---
tab_chart, tab_grid = st.tabs(["Payoff & Overlap", "Heatmap Grid"])

with tab_chart:
    t1, t2 = st.columns(2)
    show_today = t1.toggle("Show Today (T+0)", value=True)
    unlock_zoom = t2.toggle("Unlock zoom / pan", value=False)

    fig = go.Figure()

    # Expected Move shaded zone (±1 EM) with lower & upper labels
    em_low = spot - em
    em_high = spot + em
    fig.add_vrect(
        x0=em_low, x1=em_high,
        fillcolor="rgba(168, 85, 247, 0.11)",
        line_width=1.2, line_dash="dash", line_color="rgba(192, 132, 252, 0.6)",
        annotation_text=f"±1 EM (${em_low:.0f}–${em_high:.0f})",
        annotation_position="top",
        annotation_font=dict(color="#e9d5ff", size=11),
    )

    # Bell curve probability backdrop
    m_abs = max(abs(exp_pnl.max()), abs(exp_pnl.min()), 100)
    pdf_max = float(pdf.max()) if pdf.max() > 0 else 1.0
    fig.add_trace(go.Scatter(
        x=prices, y=(pdf / pdf_max) * (m_abs * 0.34),
        fill="tozeroy", mode="none", fillcolor="rgba(147, 51, 234, 0.09)",
        name="Prob.", hoverinfo="skip"
    ))

    # Crisp green / red expiration shading
    fig.add_trace(go.Scatter(
        x=prices, y=np.where(exp_pnl >= 0, exp_pnl, 0),
        fill="tozeroy", mode="none", fillcolor="rgba(34, 197, 94, 0.22)",
        showlegend=False, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=prices, y=np.where(exp_pnl < 0, exp_pnl, 0),
        fill="tozeroy", mode="none", fillcolor="rgba(239, 68, 68, 0.20)",
        showlegend=False, hoverinfo="skip"
    ))

    # Primary strategy curve
    fig.add_trace(go.Scatter(
        x=prices, y=exp_pnl,
        name=f"{preset} (Exp)",
        line=dict(color="#f8fafc", width=3),
        hovertemplate="<b>$%{y:+,.0f}</b><extra>" + preset + " Exp</extra>"
    ))

    # Today (T+0) curve
    if show_today:
        fig.add_trace(go.Scatter(
            x=prices, y=today_pnl,
            name=f"{preset} (T+0)",
            line=dict(color="#38bdf8", width=2, dash="dot"),
            hovertemplate="<b>$%{y:+,.0f}</b><extra>" + preset + " T+0</extra>"
        ))

    # Compare overlap strategy
    if compare_with != "None":
        cmp_legs = build_preset(compare_with, 0.0, 1.0)
        cmp_exp, _, _, _ = compute_curve(cmp_legs, 0)
        fig.add_trace(go.Scatter(
            x=prices, y=cmp_exp,
            name=f"{compare_with} (Exp)",
            line=dict(color="#f59e0b", width=2.5, dash="dash"),
            hovertemplate="<b>$%{y:+,.0f}</b><extra>" + compare_with + " Exp</extra>"
        ))

    # Breakeven markers on $0 line
    bes = find_breakevens(prices, exp_pnl)
    if bes:
        fig.add_trace(go.Scatter(
            x=bes, y=[0] * len(bes),
            mode="markers+text",
            name="Breakeven",
            marker=dict(color="#facc15", size=8, line=dict(color="#0f172a", width=1.5)),
            text=[f"${b:.1f}" for b in bes],
            textposition="bottom center",
            textfont=dict(color="#fef08a", size=10),
            hovertemplate="BE: <b>$%{x:.2f}</b><extra></extra>",
        ))

    # Spot line and zero line
    fig.add_vline(
        x=spot, line_dash="dot", line_color="#cbd5e1", line_width=1.2,
        annotation_text=f"Spot ${spot:.2f}", annotation_position="bottom left",
        annotation_font=dict(color="#cbd5e1", size=10),
    )
    fig.add_hline(y=0, line_color="#64748b", line_width=1.2)

    fig.update_layout(
        height=430,
        plot_bgcolor="#0f172a",
        paper_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        hovermode="x unified",
        margin=dict(l=12, r=12, t=42, b=16),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5, font=dict(size=11)
        ),
        xaxis=dict(
            title=f"{ticker} Price",
            tickprefix="$",
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
            fixedrange=not unlock_zoom,
        ),
        yaxis=dict(
            title="P/L",
            tickprefix="$",
            gridcolor="rgba(148, 163, 184, 0.14)",
            zeroline=False,
            fixedrange=not unlock_zoom,
        ),
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": unlock_zoom, "scrollZoom": unlock_zoom}
    )

with tab_grid:
    display_mode = st.radio("Display", ["Dollar ($)", "% Return"], horizontal=True, label_visibility="collapsed")
    risk_base = max(abs(exp_pnl.min()), abs(net_credit), 1.0)

    grid_prices = np.round(np.linspace(spot + span, spot - span, 13), 2)
    num_cols = min(dte + 1, 5)
    dte_steps = np.unique(np.round(np.linspace(dte, 0, num_cols)).astype(int))[::-1]

    heat_data, text_data, col_labels = [], [], []
    today = pd.Timestamp.today()

    for d_left in dte_steps:
        dt_lbl = "Exp" if d_left == 0 else (today + pd.Timedelta(days=int(dte - d_left))).strftime("%b %d")
        col_labels.append(dt_lbl)

    for p in grid_prices:
        row_vals, row_txt = [], []
        for d_left in dte_steps:
            val = -fees
            for leg in legs:
                sign = 1 if leg["Side"] == "Buy" else -1
                qty, K, entry = int(leg["Qty"]), float(leg["Strike"]), float(leg["Price"])
                sigma = max(float(leg["IV"]) + iv_shift, 0.01)
                px = intrinsic(p, K, leg["Type"]) if d_left == 0 else bs_price_greeks(p, K, d_left / 365, r, sigma, leg["Type"])[0]
                val += sign * (px - entry) * qty * 100
            row_vals.append(val)
            row_txt.append(f"${val:+,.0f}" if "Dollar" in display_mode else f"{(val / risk_base)*100:+.0f}%")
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
        textfont={"size": 13},
        colorscale=[
            [0.0, "#b91c1c"],
            [0.42, "#ef4444"],
            [0.5, "#334155"],
            [0.58, "#22c55e"],
            [1.0, "#15803d"],
        ],
        zmin=-z_max,
        zmax=z_max,
        showscale=False,
    ))
    fig_hm.update_layout(
        height=490,
        plot_bgcolor="#0f172a",
        paper_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        margin=dict(l=5, r=5, t=15, b=5),
        xaxis_side="top",
        xaxis=dict(fixedrange=True),
        yaxis=dict(autorange="reversed", fixedrange=True),
    )
    st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})

g1, g2, g3, g4 = st.columns(4)
g1.caption(f"**Δ** {nd:+.1f}")
g2.caption(f"**Γ** {ng:+.2f}")
g3.caption(f"**Θ** ${nt:+.2f}/d")
g4.caption(f"**V** ${nv:+.2f}")

