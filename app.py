import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from mftool import Mftool
from ta.trend import EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator
from datetime import datetime, timedelta
from scipy import optimize
import os
import json
import concurrent.futures 
import numpy as np 

# --- Configuration ---
st.set_page_config(page_title="Pro MF Dashboard", layout="wide", page_icon="📈")
obj = Mftool()

# --- CONSTANTS ---
WATCHLIST_FILE = "mf_watchlist_data.json"

# --- Initialize Session State ---
if 'selected_scheme_code' not in st.session_state:
    st.session_state.selected_scheme_code = None 

# --- Storage Functions ---
def load_watchlist():
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, 'r') as f:
                return json.load(f)
        except:
            return []
    return []

def save_watchlist(codes):
    try:
        with open(WATCHLIST_FILE, 'w') as f:
            json.dump(codes, f)
    except Exception as e:
        st.toast(f"⚠️ Save Warning: {e}")

# --- Load Watchlist EARLY ---
if 'watchlist' not in st.session_state:
    st.session_state.watchlist = load_watchlist()

# --- Data Engine ---
@st.cache_data(ttl=24*3600)
def get_all_schemes(): 
    return obj.get_scheme_codes()

@st.cache_data(ttl=3600)
def get_fund_data(code):
    try:
        data = obj.get_scheme_historical_nav(code, as_json=False)
        if data and 'data' in data and len(data['data']) > 0:
            df = pd.DataFrame(data['data'])
            df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
            df['nav'] = pd.to_numeric(df['nav'])
            df = df.sort_values('date')
            return df
        return pd.DataFrame()
    except: 
        return pd.DataFrame()

def fetch_data_parallel(codes_list):
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        future_to_code = {executor.submit(get_fund_data, code): code for code in codes_list}
        for future in concurrent.futures.as_completed(future_to_code):
            code = future_to_code[future]
            try:
                data = future.result()
                results[code] = data
            except:
                results[code] = pd.DataFrame()
    return results

# --- Calculation Helpers ---
def calculate_indicators(df):
    if df.empty or len(df) < 50: return None
    
    df_calc = df.copy()
    if 'date' in df_calc.columns:
        df_calc.set_index('date', inplace=True)
    
    rsi_d_14 = RSIIndicator(close=df_calc['nav'], window=14).rsi().iloc[-1]
    
    ema_20 = EMAIndicator(close=df_calc['nav'], window=20).ema_indicator().iloc[-1]
    ema_50 = EMAIndicator(close=df_calc['nav'], window=50).ema_indicator().iloc[-1]
    ema_signal = "🟢 Bullish" if ema_20 > ema_50 else "🔴 Bearish"

    return {
        "RSI_D_14": round(rsi_d_14, 1),
        "EMA_Signal": ema_signal,
        "NAV": df['nav'].iloc[-1],
        "Date": df['date'].iloc[-1].strftime('%d-%b')
    }

def xirr(transactions):
    dates = [t[0] for t in transactions]
    amounts = [t[1] for t in transactions]
    if not amounts or sum(amounts) == 0: return 0.0
    def xnpv(rate, amounts, dates):
        if rate <= -1.0: return float('inf')
        d0 = dates[0]
        return sum([a / (1 + rate)**((d - d0).days / 365.0) for a, d in zip(amounts, dates)])
    try:
        return optimize.newton(lambda r: xnpv(r, amounts, dates), 0.1)
    except:
        return 0.0

# ==========================================
# 1. SIDEBAR SECTION
# ==========================================
st.sidebar.header("🔍 Fund Selector")
schemes_dict = get_all_schemes()
name_to_code = {f"{v}": k for k, v in schemes_dict.items()}
scheme_names = list(name_to_code.keys())

# Quick Watchlist
if st.session_state.watchlist:
    wl_map = {schemes_dict.get(code, code): code for code in st.session_state.watchlist}
    wl_options = ["-- Select from Watchlist --"] + list(wl_map.keys())
    selected_wl_name = st.sidebar.selectbox("⭐ Quick Watchlist", wl_options, index=0, key="wl_loader")
    
    if selected_wl_name != "-- Select from Watchlist --":
        new_code = wl_map[selected_wl_name]
        if st.session_state.selected_scheme_code != new_code:
            st.session_state.selected_scheme_code = new_code
            st.rerun()

# Search Fund
default_fund_code = "125497" # SBI Small Cap
if st.session_state.selected_scheme_code is None:
    st.session_state.selected_scheme_code = default_fund_code

try:
    current_name = [name for name, code in name_to_code.items() if code == st.session_state.selected_scheme_code][0]
    default_index = scheme_names.index(current_name)
except:
    default_index = 0

selected_scheme_name = st.sidebar.selectbox("Search Fund", scheme_names, index=default_index)
st.session_state.selected_scheme_code = name_to_code[selected_scheme_name]
selected_scheme_code = st.session_state.selected_scheme_code
st.sidebar.markdown("---") 

with st.spinner("Processing data..."):
    df_raw = get_fund_data(selected_scheme_code)

# --- TABS ---
tab_chart, tab_strategy, tab_watchlist = st.tabs(["📊 Live Chart", "🧪 Smart Strategy", "📋 Watchlist"])

# ==========================================
# TAB 1: LIVE CHART (Mobile & Laptop Dual Mode)
# ==========================================
with tab_chart:
    if df_raw.empty: 
        st.error("Data Unavailable.")
        st.stop()
    
    st.subheader(selected_scheme_name)
    
    # --- CONTROLS ---
    st.sidebar.header("⚙️ Chart Settings")
    
    # --- 1. THE TOGGLE (Crucial for User Experience) ---
    is_mobile = st.sidebar.checkbox("📱 Mobile View", value=False, help="Turn ON for Phones (Easier Swipe/Zoom)")
    
    st.sidebar.subheader("📅 Time Range")
    time_options = ["6M", "1Y", "3Y", "5Y", "All"]
    selected_time = st.sidebar.radio("Zoom To:", time_options, index=1, horizontal=True)

    st.sidebar.subheader("📈 Moving Averages")
    show_ema1 = st.sidebar.checkbox("EMA 1", value=True)
    len_ema1 = st.sidebar.number_input("Len 1", value=20, label_visibility="collapsed") if show_ema1 else 20
    show_ema2 = st.sidebar.checkbox("EMA 2", value=True)
    len_ema2 = st.sidebar.number_input("Len 2", value=50, label_visibility="collapsed") if show_ema2 else 50
    show_ema3 = st.sidebar.checkbox("EMA 3", value=False)
    len_ema3 = st.sidebar.number_input("Len 3", value=100, label_visibility="collapsed") if show_ema3 else 100
    show_ema4 = st.sidebar.checkbox("EMA 4", value=False)
    len_ema4 = st.sidebar.number_input("Len 4", value=200, label_visibility="collapsed") if show_ema4 else 200

    st.sidebar.subheader("📉 RSI Settings")
    rsi_len_chart = st.sidebar.number_input("RSI Length", value=14, min_value=2)
    show_smooth = st.sidebar.checkbox("Show Smoothed RSI", value=True)
    smooth_len = st.sidebar.number_input("Smoothing Length (SMA)", value=14, min_value=2) if show_smooth else 14
    
    chart_height = st.sidebar.slider("Height", 400, 1000, 650)

    # --- CALCULATIONS ---
    df_chart = df_raw.copy()
    
    df_chart['RSI'] = RSIIndicator(close=df_chart['nav'], window=rsi_len_chart).rsi()
    if show_smooth:
        df_chart['RSI_Smooth'] = SMAIndicator(close=df_chart['RSI'], window=smooth_len).sma_indicator()

    if show_ema1: df_chart['EMA1'] = EMAIndicator(close=df_chart['nav'], window=len_ema1).ema_indicator()
    if show_ema2: df_chart['EMA2'] = EMAIndicator(close=df_chart['nav'], window=len_ema2).ema_indicator()
    if show_ema3: df_chart['EMA3'] = EMAIndicator(close=df_chart['nav'], window=len_ema3).ema_indicator()
    if show_ema4: df_chart['EMA4'] = EMAIndicator(close=df_chart['nav'], window=len_ema4).ema_indicator()

    # --- INTELLIGENT DATA CUT ---
    end_date = df_chart['date'].max()
    if selected_time == "6M": start_date = end_date - timedelta(days=180)
    elif selected_time == "1Y": start_date = end_date - timedelta(days=365)
    elif selected_time == "3Y": start_date = end_date - timedelta(days=365*3)
    elif selected_time == "5Y": start_date = end_date - timedelta(days=365*5)
    else: start_date = df_chart['date'].min()

    # Y-Range Calc
    mask = (df_chart['date'] >= start_date) & (df_chart['date'] <= end_date)
    view_df = df_chart.loc[mask]
    if not view_df.empty:
        y_min = view_df['nav'].min()
        y_max = view_df['nav'].max()
        pad = (y_max - y_min) * 0.05
        y_range = [y_min - pad, y_max + pad]
    else:
        y_range = None

    # --- PLOTTING ---
    fig = make_subplots(
        rows=2, cols=1, 
        shared_xaxes=True, 
        row_heights=[0.75, 0.25], 
        vertical_spacing=0.03
    )

    # Main NAV
    fig.add_trace(go.Scatter(
        x=df_chart['date'], y=df_chart['nav'],
        name='NAV', line=dict(color='#2962FF', width=2),
        hovertemplate='Price: ₹%{y:.2f}'
    ), row=1, col=1)

    # EMAs
    if show_ema1: fig.add_trace(go.Scatter(x=df_chart['date'], y=df_chart['EMA1'], name=f'EMA {len_ema1}', line=dict(color='#FF6D00', width=1)), row=1, col=1)
    if show_ema2: fig.add_trace(go.Scatter(x=df_chart['date'], y=df_chart['EMA2'], name=f'EMA {len_ema2}', line=dict(color='#00C853', width=1)), row=1, col=1)
    if show_ema3: fig.add_trace(go.Scatter(x=df_chart['date'], y=df_chart['EMA3'], name=f'EMA {len_ema3}', line=dict(color='#D50000', width=1)), row=1, col=1)
    if show_ema4: fig.add_trace(go.Scatter(x=df_chart['date'], y=df_chart['EMA4'], name=f'EMA {len_ema4}', line=dict(color='#AA00FF', width=1)), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(
        x=df_chart['date'], y=df_chart['RSI'],
        name='RSI', line=dict(color='#7E57C2', width=1.5)
    ), row=2, col=1)

    if show_smooth:
        fig.add_trace(go.Scatter(
            x=df_chart['date'], y=df_chart['RSI_Smooth'],
            name='Signal', line=dict(color='#FFD600', width=1.5)
        ), row=2, col=1)

    fig.add_hline(y=70, line_dash="dot", line_color="gray", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", row=2, col=1)

    # --- 2. DYNAMIC LAYOUT ENGINE (Mobile vs Laptop) ---
    
    if is_mobile:
        # === MOBILE MODE ===
        # - LOCKED Axis (No dragging numbers, prevents mess)
        # - Touch Optimized Margins
        # - Hidden Toolbar
        
        layout_updates = dict(
            dragmode="pan", 
            margin=dict(l=5, r=50, t=30, b=20),
            showlegend=False
        )
        axis_config_fixed = True # Lock axes on mobile so you don't break the scale
        config = {
            'scrollZoom': True, 
            'displayModeBar': False, # Clean screen for phone
            'staticPlot': False
        }
        
    else:
        # === LAPTOP MODE ===
        # - UNLOCKED Axis (Drag numbers to stretch like TradingView)
        # - Visible Toolbar
        
        layout_updates = dict(
            dragmode="pan", 
            margin=dict(l=0, r=60, t=30, b=0),
            legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"),
            showlegend=True
        )
        axis_config_fixed = False # Unlock axes on laptop for precision control
        config = {
            'scrollZoom': True, 
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToRemove': ['zoom2d', 'select2d', 'lasso2d'] 
        }

    # Apply Common Settings
    fig.update_layout(
        template="plotly_dark", 
        height=chart_height, 
        hovermode="x unified",
        **layout_updates
    )
    
    # Apply Axis Settings
    fig.update_xaxes(
        range=[start_date, end_date], 
        showgrid=False,
        fixedrange=axis_config_fixed # Mobile=Locked, Laptop=Unlocked
    )
    
    fig.update_yaxes(
        side="right",
        gridcolor='rgba(255,255,255,0.05)', 
        range=y_range,
        fixedrange=axis_config_fixed, # Mobile=Locked, Laptop=Unlocked
        row=1, col=1
    )
    
    fig.update_yaxes(side="right", range=[0, 100], fixedrange=True, row=2, col=1)

    st.plotly_chart(fig, use_container_width=True, config=config)
# ==========================================
# TAB 2: PRO SMART STRATEGY (DEBUGGED & FIXED)
# ==========================================
with tab_strategy:
    if df_raw.empty:
        st.error("Data Unavailable.")
        st.stop()

    st.header(f"⚖️ Pro Hybrid Strategy: {selected_scheme_name}")
    st.caption("Hybrid Logic: Fixed SIP + RSI-Based Top-Ups (Authentic TradingView Spline Visuals)")

    # --- 1. SETTINGS ---
    with st.expander("🛠️ Strategy & RSI Settings", expanded=True):
        c1, c2, c3 = st.columns(3)
        sip_amount = c1.number_input("Monthly SIP (₹)", value=5000, step=500)
        topup_amount = c2.number_input("RSI Top-Up (₹)", value=2000, step=500)
        sip_day = c3.number_input("SIP Day of Month", value=5, min_value=1, max_value=28)

        st.divider()
        c4, c5, c6 = st.columns(3)
        rsi_len = c4.number_input("RSI Length", value=14, min_value=1)
        ma_len = c6.number_input("RSI MA Length", value=14, min_value=1)

        c7, c8, c9 = st.columns(3)
        rsi_buy = c7.number_input("Buy RSI <", value=35)
        logic_tf = c8.selectbox("RSI Logic Timeframe", ["Daily", "Weekly"])
        available_years = sorted(df_raw['date'].dt.year.unique())
        start_year = c9.selectbox("Backtest Start", ["Inception"] + list(available_years))

    if st.button("🚀 Run Pro Backtest"):
        with st.spinner("Building authentic TradingView-style chart..."):

            # --- 2. DATA PREP ---
            df = df_raw.copy()
            df['date'] = pd.to_datetime(df['date'])
            df.sort_values('date', inplace=True)
            
            # Filter Year First to optimize calculation
            if start_year != "Inception":
                df = df[df['date'].dt.year >= int(start_year)]
            df = df.reset_index(drop=True)

            # ======================
            # RSI LOGIC (The "Brain")
            # ======================
            if logic_tf == "Weekly":
                # Resample logic properly
                w = df.set_index('date').resample('W-FRI').last().dropna()
                w['RSI_logic'] = RSIIndicator(w['nav'], window=rsi_len).rsi().shift(1) # T+1
                
                # Merge logic back to daily (backward fill prevents look-ahead)
                df = pd.merge_asof(df, w[['RSI_logic']].reset_index(), on='date', direction='backward')
            else:
                # Daily Logic
                df['RSI_calc'] = RSIIndicator(df['nav'], window=rsi_len).rsi()
                df['RSI_logic'] = df['RSI_calc'].shift(1) # T+1

            # ======================
            # RSI VISUAL (The "Beauty")
            # ======================
            # FIX: We calculate the visual RSI exactly as it is (Daily)
            # We do NOT smooth the data values. We let Plotly smooth the line.
            df['RSI_Visual'] = RSIIndicator(df['nav'], window=rsi_len).rsi()
            df['RSI_MA'] = SMAIndicator(df['RSI_Visual'], window=ma_len).sma_indicator()
            
            df.dropna(subset=['nav'], inplace=True)
            df.reset_index(drop=True, inplace=True)

            # ======================
            # 3. SIMULATION LOOP (Accurate Cash Flow)
            # ======================
            reg_units = smart_units = 0
            reg_inv = smart_inv = 0
            reg_tx, smart_tx = [], []
            logs = []

            sip_done, topup_done = set(), set()
            df['m_id'] = df['date'].dt.strftime('%Y%m')

            for _, r in df.iterrows():
                d, nav, rsi_signal, mid = r['date'], r['nav'], r['RSI_logic'], r['m_id']
                daily_cash = 0

                # A. Monthly SIP
                if d.day >= sip_day and mid not in sip_done:
                    reg_units += sip_amount / nav
                    smart_units += sip_amount / nav
                    reg_inv += sip_amount
                    smart_inv += sip_amount
                    reg_tx.append((d, -sip_amount))
                    daily_cash += sip_amount
                    sip_done.add(mid)

                # B. RSI Top-Up
                # Uses rsi_signal (Logic) for decision, but we log RSI_Visual for the tooltip
                if pd.notna(rsi_signal) and rsi_signal < rsi_buy and mid not in topup_done:
                    smart_units += topup_amount / nav
                    smart_inv += topup_amount
                    daily_cash += topup_amount
                    
                    # Tooltip shows the Visual RSI (User sees this on chart)
                    tooltip_rsi = r['RSI_Visual'] if pd.notna(r['RSI_Visual']) else rsi_signal
                    logs.append({'date': d, 'nav': nav, 'rsi': tooltip_rsi})
                    topup_done.add(mid)

                if daily_cash > 0:
                    smart_tx.append((d, -daily_cash))

            # ======================
            # 4. TRADINGVIEW-STYLE PLOT (SPLINE FIXED)
            # ======================
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.65, 0.35], vertical_spacing=0.04)

            # NAV Line - Spline
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['nav'], name="NAV",
                line=dict(color="#2962FF", width=2, shape='spline') # Spline = Organic
            ), row=1, col=1)

            # Buy Markers
            if logs:
                l = pd.DataFrame(logs)
                fig.add_trace(go.Scatter(
                    x=l['date'], y=l['nav'],
                    mode="markers", name="RSI Buy",
                    marker=dict(color="#00E676", size=10, symbol="triangle-up",
                                line=dict(color="black", width=1))
                ), row=1, col=1)

            # RSI Zones
            fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255,82,82,0.12)", line_width=0, row=2, col=1)
            fig.add_hrect(y0=0, y1=30, fillcolor="rgba(0,230,118,0.12)", line_width=0, row=2, col=1)

            # RSI Yellow MA - Spline
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['RSI_MA'], name="RSI MA",
                line=dict(color="#FFD600", width=1.5, shape='spline')
            ), row=2, col=1)

            # RSI Purple Line - Spline
            fig.add_trace(go.Scatter(
                x=df['date'], y=df['RSI_Visual'], name="RSI",
                line=dict(color="#7E57C2", width=2, shape='spline')
            ), row=2, col=1)

            fig.add_hline(y=rsi_buy, line_dash="dash", line_color="#FF5252", row=2, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color="#777", row=2, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color="#777", row=2, col=1)

            fig.update_layout(
                height=750, template="plotly_dark",
                hovermode="x unified", dragmode="pan",
                legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"),
                margin=dict(l=0, r=50, t=30, b=0)
            )
            fig.update_yaxes(range=[0, 100], row=2, col=1)
            fig.update_yaxes(side="right")

            st.plotly_chart(fig, use_container_width=True,
                            config={"scrollZoom": True, "displaylogo": False, 
                                    "modeBarButtonsToRemove": ['zoom2d', 'select2d', 'lasso2d']})

            # ======================
            # 5. RESULTS
            # ======================
            last_nav = df['nav'].iloc[-1]
            reg_val = reg_units * last_nav
            smart_val = smart_units * last_nav

            reg_tx.append((df['date'].iloc[-1], reg_val))
            smart_tx.append((df['date'].iloc[-1], smart_val))

            st.table(pd.DataFrame({
                "Metric": ["Total Invested", "Current Value", "Profit", "XIRR %"],
                "Regular SIP": [
                    f"₹{reg_inv:,.0f}", f"₹{reg_val:,.0f}", f"₹{reg_val - reg_inv:,.0f}", f"{xirr(reg_tx)*100:.2f}%"
                ],
                "Smart Strategy": [
                    f"₹{smart_inv:,.0f}", f"₹{smart_val:,.0f}", f"₹{smart_val - smart_inv:,.0f}", f"{xirr(smart_tx)*100:.2f}%"
                ]
            }))
with tab_watchlist:
    st.header("📋 Fund Watchlist")
    
    if 'watchlist' not in st.session_state:
        st.session_state.watchlist = load_watchlist()

    c_add1, c_add2 = st.columns([3, 1])
    with c_add1:
        wl_fund_name = st.selectbox("Select to Add", scheme_names, key='wl_sel')
    with c_add2:
        if st.button("➕ Add Fund"):
            code = name_to_code[wl_fund_name]
            if code not in st.session_state.watchlist:
                st.session_state.watchlist.append(code)
                save_watchlist(st.session_state.watchlist) 
                st.success("Added!"); st.rerun()
            else:
                st.warning("Exists!")

    st.markdown("---")
    
    h1, h2, h3, h4, h5, h6 = st.columns([0.5, 3, 1, 1, 1, 0.5])
    h1.markdown("**Chart**")
    h2.markdown("**Fund Name**")
    h3.markdown("**NAV**")
    h4.markdown("**Daily RSI**")
    h5.markdown("**Trend (EMA)**")
    h6.markdown("**Del**")
    st.divider()

    if st.session_state.watchlist:
        with st.spinner(f"⚡ Fast Loading {len(st.session_state.watchlist)} funds..."):
            bulk_data = fetch_data_parallel(st.session_state.watchlist)

        for code in st.session_state.watchlist:
            c1, c2, c3, c4, c5, c6 = st.columns([0.5, 3, 1, 1, 1, 0.5])
            
            fund_name = schemes_dict.get(code, code)
            df_wl = bulk_data.get(code, pd.DataFrame()) 
            
            if c1.button("📊", key=f"chart_{code}"):
                st.session_state.selected_scheme_code = code
                st.rerun()

            c2.write(f"**{fund_name}**")
            
            stats = calculate_indicators(df_wl)
            if stats:
                c3.write(f"₹{stats['NAV']:.2f}")
                c3.caption(stats['Date'])
                c4.write(f"14: **{stats['RSI_D_14']}**")
                c5.write(stats['EMA_Signal'])
            else:
                c3.write("Error")
            
            if c6.button("🗑️", key=f"del_{code}"):
                st.session_state.watchlist.remove(code)
                save_watchlist(st.session_state.watchlist)
                st.rerun()
            
            st.divider()
    else:
        st.info("Watchlist is empty.")  




   #streamlit run D:\invest\mutual_fund_with_gemini\app.py
