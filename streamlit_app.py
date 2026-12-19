"""Streamlit web app for NSE Engine V2 research platform.

Provides a web interface to:
- Screen NSE stocks for multibagger potential
- Generate factor scores (momentum, quality, value, growth)
- View TradingView chart links
- Run backtest simulations
- View risk metrics and rankings
"""

import streamlit as st
import pandas as pd
import numpy as np

# V2 module imports
from nse_engine.research.multibagger import MultibaggerConfig, screen_multibagger_candidates, StockScore
from nse_engine.research.scoring import (
    weighted_score, compute_momentum_score, compute_quality_score,
    compute_value_score, compute_growth_score, tradingview_symbol_url
)
from nse_engine.risk.risk_management import risk_management_assessment
from nse_engine.backtest.backtest_engine import BacktestConfig, run_historical_backtest
from nse_engine.research.transaction_costs import TransactionCostConfig
from nse_engine.config import V2Config, load_config_from_env

st.set_page_config(
    page_title="NSE Engine V2",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton > button {
        width: 100%;
        margin-top: 0.5rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("🧮 NSE Engine V2 - Research Platform")
st.markdown("**Independent NSE equity research, screening, and backtesting platform**")
st.markdown("*V1 frozen and independent. V2 is a separate enhanced platform.*")

# Sidebar
st.sidebar.header("⚙️ Configuration")
capital = st.sidebar.number_input("Paper Capital (Rs)", value=1000000, step=100000)
st.sidebar.caption("Used for backtest and risk assessment")

st.sidebar.header("📊 Screening Criteria")
min_eps_growth = st.sidebar.slider("Min 3Y EPS CAGR %", 0, 50, 10)
min_roce = st.sidebar.slider("Min ROCE %", 0, 50, 15)
max_leverage = st.sidebar.slider("Max D/E Ratio", 0.5, 5.0, 2.0)
min_turnover_cr = st.sidebar.number_input("Min Daily Turnover (Cr)", value=1.0, step=0.5)
max_pe = st.sidebar.slider("Max P/E Ratio", 0, 100, 25)

# Main tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Screen Stocks", "📊 Backtest", "⚖️ Risk Assessment", "ℹ️ Info"])

with tab1:
    st.header("Multibagger Screening")
    st.markdown("Screen NSE equities for multi-bagger potential (3x, 5x, 10x returns over 3-5 years)")
    
    # Note: In a real app, you'd load fundamental + price data from NSE/Screener
    st.info("📌 Select screening criteria on the left, then click 'Run Screening'")
    st.markdown("*Note: Requires fundamental data (ROCE, EPS growth, PE, etc.) and price data from NSE/Screener.*")
    
    if st.button("Run Screening", type="primary"):
        st.warning("Screening requires fundamental/price data. Please provide data or use the API directly.")
        
        # Demo with placeholder data
        with st.spinner("Running screening..."):
            # Create dummy config
            config = MultibaggerConfig(
                min_eps_growth_cagr=min_eps_growth,
                min_revenue_growth_cagr=8.0,
                min_roce=min_roce,
                max_leverage=max_leverage,
                max_pe=max_pe,
                min_daily_turnover_cr=min_turnover_cr,
            )
            
            # Display config summary
            st.success("Configuration loaded:")
            st.write(f"- Min EPS Growth CAGR: {config.min_eps_growth_cagr}%")
            st.write(f"- Min ROCE: {config.min_roce}%")
            st.write(f"- Max D/E: {config.max_leverage}")
            st.write(f"- Max P/E: {max_pe}")
            st.write(f"- Min Turnover: {min_turnover_cr} Cr")
            
            st.markdown("### 📈 Sample Stock Scores (placeholder)")
            st.markdown("*Replace with real NSE data for actual screening*")
            
            # Sample scores
            sample_scores = [
                {"Symbol": "RELIANCE", "Composite": 72.5, "Quality": 85.2, "Growth": 68.4, "MB_3x": "70%"},
                {"Symbol": "TCS", "Composite": 68.3, "Quality": 82.1, "Growth": 55.7, "MB_3x": "55%"},
                {"Symbol": "HDFCBANK", "Composite": 75.1, "Quality": 90.3, "Growth": 72.8, "MB_3x": "80%"},
            ]
            
            df = pd.DataFrame(sample_scores)
            st.dataframe(df, use_container_width=True)
            
            # TradingView link demo
            st.markdown("### 📷 TradingView Links")
            for symbol in ["RELIANCE", "TCS", "HDFCBANK"]:
                url = tradingview_symbol_url(symbol)
                st.markdown(f"- **{symbol}**: [TradingView Chart]({url})")

with tab2:
    st.header("📈 Historical Backtest")
    st.markdown("Run a historical backtest with realistic transaction costs")
    
    if st.button("Run Sample Backtest", type="primary"):
        with st.spinner("Running backtest..."):
            # Create config
            tc_config = TransactionCostConfig(
                brokerage_percent=0.003,
                stt_buy_percent=0.001,
                stt_sell_percent=0.001,
                stamp_duty_buy_percent=0.002,
            )
            
            backtest_config = BacktestConfig(
                initial_capital=capital,
                transaction_cost_config=tc_config,
                walk_forward=False,
                horizon_months=6,
                risk_free_rate=7.0,
            )
            
            # Generate sample price data and signals
            np.random.seed(42)
            n_days = 252  # 1 year
            n_stocks = 5
            dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")
            
            price_data = {}
            signals = {}
            
            for i in range(n_stocks):
                symbol = f"STOCK_{i}"
                returns = np.random.normal(0.0005, 0.02, n_days).tolist()
                # Buy signals on first 10 days
                signal_actions = [{"date": dates[d], "action": "BUY"} if d < 10 else {} 
                                 for d in range(n_days)]
                signals[symbol] = [s for s in signal_actions if s]  # Remove empties
                price_data[symbol] = [
                    {"date": dates[d], "open": 100, "high": 105, "low": 95, "close": 100 + np.random.normal(0, 2), "volume": 1000000}
                    for d in range(n_days)
                ]
            
            result = run_historical_backtest(price_data, signals, backtest_config)
            
            st.success("Backtest complete!")
            
            # Display results
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Return", f"{result.total_return*100:.1f}%")
                st.metric("Annualized Return", f"{result.annualized_return*100:.1f}%")
            with col2:
                st.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")
                st.metric("Sortino Ratio", f"{result.sortino_ratio:.2f}")
            with col3:
                st.metric("Max Drawdown", f"{result.max_drawdown:.1f}%")
                st.metric("Calmar Ratio", f"{result.calmar_ratio:.2f}")
            
            st.info(f"Total Trades: {result.trade_count}")
            st.info(f"Total Costs: Rs {result.total_costs:,.0f}")
            st.info(f"Cost Ratio: {result.cost_ratio*100:.2f}% of turnover")
    
    st.markdown("### 📋 Backtest Configuration")
    st.caption(f"""Initial Capital: Rs {capital:,.0f}
Transaction Costs: 0.3% brokerage + 0.1% STT (buy) + 0.1% STT (sell) + 0.2% stamp duty
Risk-Free Rate: 7% annual
Horizon: 6 months
Walk-Forward: Disabled
""")

with tab3:
    st.header("⚖️ Risk Assessment")
    
    st.markdown("Assess portfolio risk with drawdown guards, position sizing, and regime filters")
    
    current_value = st.number_input("Current Portfolio Value (Rs)", value=950000)
    peak_value = st.number_input("Peak Portfolio Value (Rs)", value=1000000)
    nifty_breadth = st.slider("NIFTY 500 Above 200-DMA %", 0.0, 1.0, 0.60, step=0.01)
    
    if st.button("Run Risk Assessment"):
        with st.spinner("Assessing risk..."):
            # Create assessment
            assessment = risk_management_assessment(
                capital=capital,
                current_portfolio_value=current_value,
                peak_value=peak_value,
                current_prices={"RELIANCE": 2500, "TCS": 3800},
                entry_prices={"RELIANCE": 2300, "TCS": 3500},
                stop_losses={"RELIANCE": 2200, "TCS": 3300},
                sector_weights={"Financial": 15.0, "IT": 12.0},
                nifty_500_breadth=nifty_breadth,
            )
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Risk Status", assessment.risk_status.value)
                st.metric("Exposure Recommendation", f"{assessment.exposure_recommendation:.1f}%")
            
            with col2:
                st.metric("Position Size Recommendation", f"{assessment.position_size_recommendation:.1f}%")
                st.metric("Drawdown", f"{assessment.drawdown_pct:.1f}%")
            
            with col3:
                st.metric("VaR (estimate)", f"{assessment.var_pct:.1f}%")
                st.metric("Rationale", assessment.rationale[:150] + "..." if len(assessment.rationale) > 150 else assessment.rationale)
            
            if assessment.exit_signals:
                st.warning(f"Exit Signals Triggered: {', '.join([e.value for e in assessment.exit_signals])}")
    
    st.markdown("### 📍 Risk Configurations")
    st.caption("""Risk Status Hierarchy: CRITICAL > WARNING > PAUSED > ACTIVE
Exposure Levels: 100% (full) → 50% (reduced) → 10% (heavy gold/cash) → 0% (no equity)
Position Sizing: Based on risk per trade, max portfolio risk, sector concentration
Regime Filters: NIFTY 500 breadth thresholds for full/half/reduced exposure""")

with tab4:
    st.header("ℹ️ About V2")
    
    st.markdown("## NSE Engine V2 - Research Platform")
    st.markdown("---")
    
    st.markdown("### 🎯 Purpose")
    st.markdown("Independent research, screening, ranking, forecasting and backtesting platform for NSE-listed equities.")
    
    st.markdown("### 🔒 V1 Independence")
    st.markdown("**V1 is completely frozen and independent:**")
    st.markdown("• V1 config.yaml NOT edited, moved, renamed, or broken")
    st.markdown("• V1 continues to function exactly as before")
    st.markdown("• V1 paper trading, backtest results, and live configurations remain intact")
    st.markdown("• V2 uses `nse_engine-v2` repository; V1 uses `nse-engine`")
    
    st.markdown("### 📊 Key Features")
    features = [
        "4-factor scoring model (momentum, quality, value, growth)",
        "Walk-forward validation with out-of-sample holdout",
        "Realistic NSE transaction cost modeling",
        "Comprehensive risk metrics (Sharpe, Sortino, VaR, drawdown)",
        "Portfolio optimization (M-V, risk parity, horizon-aware)",
        "Evidence-based multibagger screening (3x/5x/10x probabilities)",
        "Risk management (position sizing, drawdown guards, regime filters)",
        "TradingView chart links per stock per factor",
        "Backtesting with costs, slippage, and execution timing",
        "V2-specific config independent of V1's config.yaml",
    ]
    for f in features:
        st.markdown(f"• {f}")
    
    st.markdown("### ⚠️ Safety Boundary")
    st.markdown("> **This project is for research and paper trading.** It does not place live orders, ")
    st.markdown("> access broker trading endpoints, or make guaranteed-return claims. Forecasts are ")
    st.markdown("> estimates and must be validated out of sample before being used in decisions.")
    
    st.markdown("### 📦 Installation")
    st.code("""python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e \"/tmp/nse-engine-v2[dev]\" """, language="bash")
    
    st.markdown("### 🔗 GitHub")
    st.markdown("[https://github.com/pareshnayak2001-bit/nse-engine-v2](https://github.com/pareshnayak2001-bit/nse-engine-v2)")

# Run app
if __name__ == "__main__":
    st.write("V2 Streamlit app running...")
