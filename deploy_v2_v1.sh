#!/bin/bash
# Deployment script for V1 (frozen) and V2 (enhanced NSE research) alongside
# This script sets up BOTH apps on a new system without touching V1

echo "=========================================="
echo "V1 + V2 DEPLOYMENT SCRIPT"
echo "=========================================="
echo ""

# ==========================================
# V1 SETUP (FROZEN - NO CHANGES)
# ==========================================
echo "--- V1 SETUP (FROZEN - JUST USE EXISTING) ---"
echo ""
echo "V1 is already deployed at:"
echo "  https://pareshnayak2001-bit.github.io/live-app/"
echo ""
echo "No installation needed for V1 - it's your existing GitHub Pages site."
echo ""
echo "V1 config.yaml is FROZEN - do not edit, move, or rename."
echo ""
echo "To access V1: open https://pareshnayak2001-bit.github.io/live-app/ in your browser"
echo ""

# ==========================================
# V2 SETUP (ENHANCED RESEARCH PACKAGE)
# ==========================================
echo "--- V2 SETUP (ENHANCED NSE RESEARCH PACKAGE) ---"
echo ""

# Step 1: Create separate venv for V2
echo "Step 1: Creating isolated Python venv for V2..."
python3 -m venv .venv_v2
if [ $? -ne 0 ]; then
    echo "❌ Failed to create venv"
    exit 1
fi
echo "✅ Venv created at .venv_v2"
echo ""

# Step 2: Activate venv
echo "Step 2: Activating venv..."
source .venv_v2/bin/activate
if [ $? -ne 0 ]; then
    echo "❌ Failed to activate venv"
    exit 1
fi
echo "✅ Venv activated"
echo ""

# Step 3: Install V2 package
echo "Step 3: Installing V2 package (side-by-side, no V1 impact)..."
python3 -m pip install -e "/tmp/nse-engine-v2[dev]"
if [ $? -ne 0 ]; then
    echo "❌ Failed to install V2 package"
    exit 1
fi
echo "✅ V2 package installed"
echo ""

# Step 4: Verify V2 imports work
echo "Step 4: Verifying V2 installation..."
python3 -c "
from nse_engine.research.scoring import weighted_score, compute_momentum_score
from nse_engine.config import default_config
print('V2 verification OK')
print(f'  Environment: {default_config.environment}')
print(f'  Capital: {default_config.capital}')
"
if [ $? -ne 0 ]; then
    echo "❌ V2 verification failed"
    exit 1
fi
echo "✅ V2 verified - all modules import successfully"
echo ""

# Step 5: Start Streamlit app with absolute path
echo "Step 5: Starting Streamlit app (V2 web UI)..."
echo "   The app will run at http://localhost:8501"
echo "   Press Ctrl+C in this terminal to stop it"
echo ""
STREAMLIT_CMD="streamlit run /tmp/nse-engine-v2/streamlit_app.py --server.headless true --server.port 8501"
$STREAMLIT_CMD &
STREAMLIT_PID=$!
echo "✅ Streamlit started (PID: $STREAMLIT_PID)"
echo "   Access V2 UI at: http://localhost:8501"
echo ""

echo "=========================================="
echo "DEPLOYMENT COMPLETE"
echo "=========================================="
echo ""
echo "V1 (Frozen):"
echo "  URL: https://pareshnayak2001-bit.github.io/live-app/"
echo "  Status: No changes - already deployed"
echo ""
echo "V2 (Enhanced Research):"
echo "  Install: pip install -e \"/tmp/nse-engine-v2[dev]\""
echo "  Venv: .venv_v2 (created above)"
echo "  UI: http://localhost:8501 (Streamlit running above)"
echo "  Features: Scoring, Backtest, Risk, Multibagger, Dashboard"
echo ""
echo "KEY - V1/V2 SEPARATION:"
echo "  • V1: GitHub Pages (no venv, no pip install needed)"
echo "  • V2: Python venv + pip install (side-by-side)"
echo "  • Both run independently, no conflicts"
echo "  • V1 config.yaml: FROZEN - never edit"
echo ""
echo "QUICK COMMANDS:"
echo "  # To use V1: open https://pareshnayak2001-bit.github.io/live-app/"
echo "  # To use V2: source .venv_v2/bin/activate && streamlit run /tmp/nse-engine-v2/streamlit_app.py"
echo "  # To stop V2: kill $STREAMLIT_PID"
echo "  # V1 never needs installation - it's your existing GitHub Pages site"
echo ""
echo "=========================================="
