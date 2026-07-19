"""
QuantSense — Professional-Grade AI Financial Research & Risk Intelligence Agent
Powered by Google Gemini REST API (no extra packages needed — uses built-in requests)
Get your FREE API key at: https://aistudio.google.com/app/apikey
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QuantSense | Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #0d1117; color: #e6edf3; }
section[data-testid="stSidebar"] { background-color: #161b22 !important; border-right: 1px solid #21262d; }
section[data-testid="stSidebar"] * { color: #c9d1d9 !important; }
.qs-header {
    background: linear-gradient(135deg, #0d1117 0%, #1c2333 100%);
    border: 1px solid #21262d; border-radius: 12px;
    padding: 1.5rem 2rem; margin-bottom: 1.5rem;
}
.qs-header h1 { font-size: 1.8rem; font-weight: 700; color: #58a6ff; margin: 0; }
.qs-header p  { color: #8b949e; font-size: 0.85rem; margin: 0.2rem 0 0; }
.metric-card  { background: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 1rem 1.25rem; text-align: center; }
.metric-card .label { color: #8b949e; font-size: 0.72rem; text-transform: uppercase; letter-spacing: .08em; }
.metric-card .value { color: #58a6ff; font-size: 1.6rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
.metric-card .dp { color: #3fb950; font-size: 0.8rem; }
.metric-card .dn { color: #f85149; font-size: 0.8rem; }
.user-msg  { background:#1c2333; border:1px solid #21262d; border-radius:8px; padding:.85rem 1rem; margin:.5rem 0; color:#e6edf3; }
.agent-msg { background:#0d2440; border:1px solid #1f6feb; border-left:3px solid #58a6ff; border-radius:8px; padding:.85rem 1rem; margin:.5rem 0; color:#e6edf3; font-size:.9rem; line-height:1.65; }
.disclaimer { background:#161b22; border:1px solid #d2992244; border-radius:8px; padding:.7rem 1rem; color:#8b949e; font-size:.75rem; margin-top:1rem; }
.free-badge { background:#3fb95022; border:1px solid #3fb950aa; color:#3fb950; border-radius:6px; padding:.3rem .7rem; font-size:.75rem; font-weight:600; display:inline-block; margin-bottom:.5rem; }
.tag      { display:inline-block; background:#1f6feb22; border:1px solid #1f6feb55; color:#58a6ff; border-radius:20px; padding:.15rem .6rem; font-size:.7rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; margin-right:.4rem; }
.tag-warn { background:#9e6a0322; border-color:#d29922aa; color:#d29922; }
.tag-bear { background:#f8514922; border-color:#f85149aa; color:#f85149; }
.tag-bull { background:#3fb95022; border-color:#3fb950aa; color:#3fb950; }
.stTextArea textarea { background-color:#161b22 !important; color:#e6edf3 !important; border:1px solid #21262d !important; border-radius:8px !important; }
.stTextArea textarea:focus { border-color:#58a6ff !important; }
.stButton > button { background:linear-gradient(135deg,#1f6feb,#388bfd) !important; color:white !important; border:none !important; border-radius:8px !important; font-weight:600 !important; }
.stButton > button:hover { opacity:.85 !important; }
hr { border-color:#21262d !important; }
::-webkit-scrollbar { width:6px; }
::-webkit-scrollbar-track { background:#0d1117; }
::-webkit-scrollbar-thumb { background:#21262d; border-radius:3px; }
</style>
""", unsafe_allow_html=True)

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are QuantSense, a professional-grade AI financial research and risk intelligence agent with the analytical rigour of a Goldman Sachs equity analyst.

RULES:
- Cite source and date for every data point (e.g. "NVDA 10-K FY2024")
- Label FACT vs OPINION clearly
- Present BEAR / BASE / BULL scenarios for every valuation
- Flag all model assumptions explicitly
- Use CFA Institute standards
- End every response with: "⚠️ Not personalised investment advice. For research purposes only."
"""

# ── Gemini REST API call (no SDK needed) ─────────────────────────────────────
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

def query_gemini(prompt: str, api_key: str, history: list = None) -> str:
    import time
    if not api_key or not api_key.strip():
        return "❌ Please enter your Gemini API key in the sidebar."

    contents = []
    if history:
        contents.extend(history)
    contents.append({"role": "user", "parts": [{"text": prompt}]})

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 4096,
        }
    }

    # Retry up to 5 times with exponential backoff for rate limits
    wait_times = [5, 15, 30, 60, 90]
    for attempt, wait in enumerate(wait_times):
        try:
            resp = requests.post(
                GEMINI_URL,
                params={"key": api_key.strip()},
                json=payload,
                timeout=90,
            )

            if resp.status_code == 200:
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]

            if resp.status_code == 429:
                # Rate limited — wait and retry silently
                if attempt < len(wait_times) - 1:
                    rate_placeholder = st.empty()
                    for remaining in range(wait, 0, -1):
                        rate_placeholder.warning(f"⏳ Rate limit hit — retrying in {remaining}s (attempt {attempt+1}/5)...")
                        time.sleep(1)
                    rate_placeholder.empty()
                    continue
                else:
                    return "❌ Rate limit persists after 5 retries. Please wait 1–2 minutes and try again."

            if resp.status_code in (400, 401, 403):
                return "❌ **Invalid API Key.** Get your free key at https://aistudio.google.com/app/apikey"

            if resp.status_code == 404:
                return "❌ **Model not found.** Please contact support — the Gemini model endpoint may have changed."

            return f"❌ API Error {resp.status_code}: {resp.text[:300]}"

        except requests.exceptions.Timeout:
            if attempt < len(wait_times) - 1:
                time.sleep(wait)
                continue
            return "❌ Request timed out after multiple retries. Please try again."
        except Exception as e:
            return f"❌ Unexpected error: {str(e)}"

    return "❌ Failed after 5 attempts. Please try again in a few minutes."

# ── DCF chart ─────────────────────────────────────────────────────────────────
def build_dcf_chart(ticker, revenues, fcf_margin, wacc, tgr):
    years = [f"FY{datetime.now().year + i}" for i in range(1, 6)]
    fcfs  = [r * fcf_margin for r in revenues]
    dfs   = [1 / (1 + wacc) ** i for i in range(1, 6)]
    pvs   = [f * d for f, d in zip(fcfs, dfs)]
    tv    = (fcfs[-1] * (1 + tgr)) / (wacc - tgr)
    pv_tv = tv * dfs[-1]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=years, y=pvs, name="PV of FCF", marker_color="#1f6feb", opacity=.85))
    fig.add_trace(go.Bar(x=[years[-1]], y=[pv_tv], name="PV Terminal Value", marker_color="#3fb950", opacity=.85))
    fig.add_trace(go.Scatter(x=years, y=revenues, name="Revenue ($B)", mode="lines+markers",
                             line=dict(color="#d29922", width=2), yaxis="y2"))
    fig.update_layout(
        title=dict(text=f"{ticker} — DCF Waterfall  |  WACC {wacc*100:.1f}%  |  TGR {tgr*100:.1f}%", font_color="#e6edf3"),
        paper_bgcolor="#161b22", plot_bgcolor="#0d1117",
        font=dict(color="#8b949e", family="Inter"),
        legend=dict(bgcolor="#161b22", bordercolor="#21262d"),
        barmode="stack",
        yaxis=dict(title="PV ($B)", gridcolor="#21262d", color="#8b949e"),
        yaxis2=dict(title="Revenue ($B)", overlaying="y", side="right", color="#d29922"),
        xaxis=dict(gridcolor="#21262d", color="#8b949e"),
        height=420,
    )
    return fig, sum(pvs) + pv_tv

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown('<div class="free-badge">✅ 100% FREE — Google Gemini</div>', unsafe_allow_html=True)
    st.markdown("**Step 1:** [Get free API key →](https://aistudio.google.com/app/apikey)")
    st.markdown("**Step 2:** Paste it below 👇")
    api_key = st.text_input("Gemini API Key", type="password", placeholder="AIza...")
    if api_key:
        st.success("✅ Key entered")

    st.markdown("---")
    st.markdown("## 🔬 Research Modules")
    module = st.selectbox("Active Module", [
        "💬 Research Chat",
        "📐 DCF Model Builder",
        "⚖️ Scenario Analysis",
        "🚨 Risk Dashboard",
        "📋 Earnings Analyser",
    ])

    st.markdown("---")
    st.markdown("## 📌 Quick Prompts")
    quick_prompts = {
        "NVDA Revenue Drivers":    "What are the key revenue growth drivers for NVDA in the next 2 fiscal years? Cover data centre, inference workloads, and sovereign AI.",
        "AAPL Credit Risk":        "Assess Apple's credit risk profile. Include leverage ratios, interest coverage, and liquidity analysis.",
        "Fed Macro Regime":        "What is the current macro regime given recent Fed decisions? How does it affect equity multiples and credit spreads?",
        "TSLA Earnings Anomalies": "Detect financial statement anomalies in Tesla's recent quarterly filings. Flag any earnings quality concerns.",
        "MSFT LBO Analysis":       "Outline a hypothetical LBO of Microsoft: entry multiple, leverage capacity, and exit scenarios.",
    }
    for label, prompt in quick_prompts.items():
        if st.button(label, use_container_width=True, key=f"qp_{label}"):
            st.session_state["prefill_prompt"] = prompt

    st.markdown("---")
    st.markdown("<div style='color:#8b949e;font-size:.72rem;'>QuantSense v2.2 · Gemini 2.0 Flash<br>No extra packages · Pure requests<br>CFA Standards · Not investment advice</div>", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="qs-header">
  <h1>📊 QuantSense</h1>
  <p>Professional-Grade AI Financial Research &amp; Risk Intelligence &nbsp;·&nbsp; Google Gemini (Free) &nbsp;·&nbsp; No extra packages required</p>
</div>
""", unsafe_allow_html=True)

# ── Market pulse strip ────────────────────────────────────────────────────────
pulse = [
    ("S&P 500","5,918","+0.43%",True),
    ("10Y UST","4.52%","-2bps",False),
    ("VIX","18.4","-1.2",False),
    ("DXY","104.2","+0.1%",True),
    ("WTI","$82.1","+0.8%",True),
]
cols = st.columns(5)
for col, (lbl, val, delta, pos) in zip(cols, pulse):
    col.markdown(
        f'<div class="metric-card"><div class="label">{lbl}</div>'
        f'<div class="value">{val}</div>'
        f'<div class="{"dp" if pos else "dn"}">{delta}</div></div>',
        unsafe_allow_html=True,
    )
st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MODULE: Research Chat
# ══════════════════════════════════════════════════════════════════════════════
if module == "💬 Research Chat":
    st.markdown("### 💬 Institutional Research Chat")
    st.markdown('<span class="tag">EQUITY</span><span class="tag">MACRO</span><span class="tag">CREDIT</span><span class="tag">QUANT</span>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "gemini_history" not in st.session_state:
        st.session_state.gemini_history = []

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-msg">🧑‍💼 <strong>Analyst:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            content = msg["content"].replace("\n", "<br>")
            st.markdown(f'<div class="agent-msg">🤖 <strong>QuantSense:</strong><br><br>{content}</div>', unsafe_allow_html=True)

    prefill    = st.session_state.pop("prefill_prompt", "")
    user_input = st.text_area("Your research query", value=prefill,
        placeholder="e.g. What are the key revenue growth drivers for NVDA in the next 2 fiscal years?",
        height=100, key="chat_input")

    c1, c2 = st.columns([1, 5])
    with c1:
        send = st.button("▶ Analyse", use_container_width=True)
    with c2:
        if st.button("🗑 Clear History"):
            st.session_state.chat_history  = []
            st.session_state.gemini_history = []
            st.rerun()

    if send and user_input.strip():
        if not api_key:
            st.error("⬅️ Please enter your Gemini API key in the sidebar first.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_input.strip()})
            with st.spinner("🔍 Analysing..."):
                reply = query_gemini(user_input.strip(), api_key, st.session_state.gemini_history)
            st.session_state.gemini_history.append({"role": "user",  "parts": [{"text": user_input.strip()}]})
            st.session_state.gemini_history.append({"role": "model", "parts": [{"text": reply}]})
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()

    st.markdown('<div class="disclaimer">⚠️ <strong>Disclaimer:</strong> For informational and research purposes only. Not personalised investment advice. Verify all data independently.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MODULE: DCF Model Builder
# ══════════════════════════════════════════════════════════════════════════════
elif module == "📐 DCF Model Builder":
    st.markdown("### 📐 Interactive DCF Model Builder")
    st.markdown('<span class="tag">VALUATION</span><span class="tag">DCF</span><span class="tag-warn tag">ASSUMPTIONS REQUIRED</span>', unsafe_allow_html=True)
    st.info("⚠️ GIGO Warning: Revenue and margin figures should come from verified filings or consensus estimates.", icon="⚠️")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("#### Model Inputs")
        ticker   = st.text_input("Ticker", value="NVDA").upper()
        base_rev = st.number_input("Base Year Revenue ($B)", value=60.9, step=0.1)
        st.markdown("**Revenue Growth Rates (%)**")
        g1 = st.slider("Year 1", -20, 100, 55) / 100
        g2 = st.slider("Year 2", -20, 100, 35) / 100
        g3 = st.slider("Year 3", -20, 100, 22) / 100
        g4 = st.slider("Year 4", -20, 100, 15) / 100
        g5 = st.slider("Year 5", -20, 100, 12) / 100
        fcf_m  = st.slider("FCF Margin (%)", 5, 60, 38) / 100
        wacc   = st.slider("WACC (%)", 5, 20, 10) / 100
        tgr    = st.slider("Terminal Growth Rate (%)", 1, 6, 3) / 100
        net_d  = st.number_input("Net Debt / (Cash) ($B)", value=-26.0, step=0.5)
        shares = st.number_input("Shares Outstanding (B)", value=24.4, step=0.1)

    revs = [base_rev]
    for g in [g1, g2, g3, g4, g5]:
        revs.append(revs[-1] * (1 + g))
    revs = revs[1:]

    with c2:
        st.markdown("#### DCF Waterfall")
        fig, ev = build_dcf_chart(ticker, revs, fcf_m, wacc, tgr)
        st.plotly_chart(fig, use_container_width=True)

        eq_val = ev - net_d
        pt     = eq_val / shares if shares > 0 else 0
        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="metric-card"><div class="label">Enterprise Value</div><div class="value">${ev:.1f}B</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><div class="label">Equity Value</div><div class="value">${eq_val:.1f}B</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-card"><div class="label">Price Target</div><div class="value">${pt:.2f}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>")
        proj = pd.DataFrame({
            "Year":       [f"FY{datetime.now().year+i}" for i in range(1, 6)],
            "Revenue":    [f"${r:.1f}B" for r in revs],
            "FCF Margin": [f"{fcf_m*100:.0f}%"] * 5,
            "FCF":        [f"${r*fcf_m:.1f}B" for r in revs],
        })
        st.dataframe(proj, use_container_width=True, hide_index=True)

    if st.button("🤖 Generate AI Commentary on this DCF"):
        if not api_key:
            st.error("⬅️ Please enter your Gemini API key in the sidebar first.")
        else:
            p = (f"Analyse this DCF model for {ticker}: base revenue ${base_rev}B, "
                 f"growth Y1={g1*100:.0f}% Y2={g2*100:.0f}% Y3={g3*100:.0f}% Y4={g4*100:.0f}% Y5={g5*100:.0f}%, "
                 f"FCF margin {fcf_m*100:.0f}%, WACC {wacc*100:.0f}%, TGR {tgr*100:.0f}%, "
                 f"implied EV ${ev:.1f}B, price target ${pt:.2f}. "
                 "Provide: 1) Key assumption risks 2) Bear/Base/Bull sensitivity table "
                 "3) Comparable company context 4) Credibility assessment.")
            with st.spinner("Generating commentary..."):
                r = query_gemini(p, api_key)
            st.markdown(f'<div class="agent-msg">🤖 <strong>QuantSense DCF Commentary:</strong><br><br>{r.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MODULE: Scenario Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif module == "⚖️ Scenario Analysis":
    st.markdown("### ⚖️ Bear / Base / Bull Scenario Analysis")
    st.markdown('<span class="tag-bear tag">BEAR</span><span class="tag">BASE</span><span class="tag-bull tag">BULL</span>', unsafe_allow_html=True)
    st.markdown("<br>")

    ticker_s = st.text_input("Ticker / Asset", value="NVDA").upper()
    sq = st.text_area("Describe the situation to scenario-analyse:",
        value=f"Analyse {ticker_s} across three scenarios for the next 12 months, covering AI demand trends, competitive threats, macro headwinds, and valuation multiples.",
        height=100)
    p_bear = st.slider("Bear probability (%)", 5, 60, 20)
    p_base = st.slider("Base probability (%)", 10, 80, 50)
    p_bull = 100 - p_bear - p_base
    st.markdown(f"🐂 **Bull (auto): {p_bull}%**")

    if st.button("🤖 Generate Scenario Analysis"):
        if not api_key:
            st.error("⬅️ Please enter your Gemini API key in the sidebar first.")
        else:
            p = (f"{sq}\n\nStructure EXACTLY as:\n"
                 f"1. BEAR CASE ({p_bear}% probability): key assumptions, catalysts, price target, downside %\n"
                 f"2. BASE CASE ({p_base}% probability): key assumptions, catalysts, price target, return %\n"
                 f"3. BULL CASE ({p_bull}% probability): key assumptions, catalysts, price target, upside %\n"
                 "4. PROBABILITY-WEIGHTED TARGET: calculation and final number\n"
                 "5. KEY RISKS TO MONITOR: top 3 with time horizons\n"
                 "6. RECOMMENDED HEDGES: specific instruments or strategies")
            with st.spinner("Running scenario analysis..."):
                r = query_gemini(p, api_key)
            st.markdown(f'<div class="agent-msg">🤖 <strong>QuantSense Scenario Analysis — {ticker_s}:</strong><br><br>{r.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MODULE: Risk Dashboard
# ══════════════════════════════════════════════════════════════════════════════
elif module == "🚨 Risk Dashboard":
    st.markdown("### 🚨 Risk Intelligence Dashboard")
    st.markdown('<span class="tag-warn tag">MARKET RISK</span><span class="tag-bear tag">CREDIT RISK</span><span class="tag">LIQUIDITY RISK</span>', unsafe_allow_html=True)
    st.markdown("<br>")

    risk_ticker = st.text_input("Ticker / Issuer", value="TSLA")
    risk_types  = st.multiselect("Risk Categories to Assess", [
        "Market Risk (Beta, VaR)",
        "Credit Risk (Leverage, Coverage)",
        "Liquidity Risk (Burn Rate, Runway)",
        "Earnings Quality / Manipulation Risk",
        "Geopolitical / Macro Risk",
    ], default=["Market Risk (Beta, VaR)", "Credit Risk (Leverage, Coverage)"])

    cats   = ["Market", "Credit", "Liquidity", "Earnings Quality", "Geopolitical"]
    scores = [65, 40, 30, 55, 70]
    fig_r  = go.Figure(go.Scatterpolar(
        r=scores + [scores[0]], theta=cats + [cats[0]],
        fill="toself", fillcolor="rgba(31,111,235,0.15)",
        line=dict(color="#1f6feb", width=2), name=f"{risk_ticker} Risk Profile"))
    fig_r.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], color="#8b949e", gridcolor="#21262d"),
            angularaxis=dict(color="#8b949e", gridcolor="#21262d"),
            bgcolor="#0d1117"),
        paper_bgcolor="#161b22", font=dict(color="#e6edf3"),
        title=dict(text=f"{risk_ticker} — Risk Radar (Illustrative)", font_color="#e6edf3"),
        height=380)
    st.plotly_chart(fig_r, use_container_width=True)
    st.caption("Radar scores are illustrative — generate the AI report below for quantitative assessment.")

    if st.button("🤖 Generate Full Risk Report"):
        if not api_key:
            st.error("⬅️ Please enter your Gemini API key in the sidebar first.")
        else:
            p = (f"Comprehensive risk assessment for {risk_ticker} covering: {', '.join(risk_types)}.\n"
                 "For each category provide: quantitative metrics with sources, "
                 "risk rating (LOW/MEDIUM/HIGH/CRITICAL), probability and severity, "
                 "time horizon, monitoring triggers, mitigation strategies.\n"
                 "End with overall risk score (1–10) and portfolio sizing recommendation.")
            with st.spinner("Conducting risk analysis..."):
                r = query_gemini(p, api_key)
            st.markdown(f'<div class="agent-msg">🤖 <strong>QuantSense Risk Report — {risk_ticker}:</strong><br><br>{r.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MODULE: Earnings Analyser
# ══════════════════════════════════════════════════════════════════════════════
elif module == "📋 Earnings Analyser":
    st.markdown("### 📋 Earnings Quality & Filing Analyser")
    st.markdown('<span class="tag">10-K</span><span class="tag">10-Q</span><span class="tag">8-K</span><span class="tag-warn tag">ANOMALY DETECTION</span>', unsafe_allow_html=True)
    st.markdown("<br>")

    earn_ticker = st.text_input("Ticker", value="AAPL")
    filing_type = st.selectbox("Filing Type", ["10-K Annual", "10-Q Quarterly", "8-K Event", "Earnings Call Transcript"])
    pasted      = st.text_area("Paste filing excerpt (or leave blank to use AI knowledge):",
                               height=150, placeholder="Paste MD&A, financial tables, or earnings transcript...")
    focus       = st.multiselect("Analysis Focus", [
        "Revenue recognition anomalies",
        "Working capital red flags",
        "Cash flow vs earnings divergence",
        "Channel stuffing indicators",
        "Guidance credibility",
        "Management tone analysis",
        "Key metric trends",
    ], default=["Revenue recognition anomalies", "Cash flow vs earnings divergence", "Guidance credibility"])

    if st.button("🔍 Analyse Filing"):
        if not api_key:
            st.error("⬅️ Please enter your Gemini API key in the sidebar first.")
        else:
            ctx = f"\n\nFiling excerpt provided:\n{pasted}" if pasted.strip() else ""
            p = (f"Earnings quality analysis for {earn_ticker} ({filing_type}).{ctx}\n"
                 f"Focus areas: {', '.join(focus)}\n"
                 "Provide:\n"
                 "1. EARNINGS QUALITY SCORE: 1–10 with justification\n"
                 "2. KEY FINDINGS: per focus area with specific metrics\n"
                 "3. RED FLAGS: anomalies suggesting manipulation (cite Beneish M-score factors)\n"
                 "4. GREEN FLAGS: positive quality signals\n"
                 "5. YOY TREND: improving or deteriorating?\n"
                 "6. ANALYST QUESTIONS: 5 questions for management\n"
                 "7. INVESTMENT IMPLICATION: how quality affects valuation confidence")
            with st.spinner("Analysing filing quality..."):
                r = query_gemini(p, api_key)
            st.markdown(f'<div class="agent-msg">🤖 <strong>QuantSense Earnings Analysis — {earn_ticker}:</strong><br><br>{r.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#8b949e;font-size:.72rem;padding:.5rem;'>"
    "QuantSense v2.2 &nbsp;·&nbsp; Google Gemini 2.0 Flash (Free) &nbsp;·&nbsp; "
    "Pure requests — no extra packages &nbsp;·&nbsp; Not investment advice &nbsp;·&nbsp; © 2025"
    "</div>",
    unsafe_allow_html=True,
)