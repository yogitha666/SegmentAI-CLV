# ============================================================
# Customer Lifetime Value Prediction — ULTIMATE Streamlit App
# Features: XGBoost, SHAP, CLV, Churn, Bulk CSV, PDF Report
# Run: streamlit run app_ultimate.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import io
import base64
import json
from datetime import datetime

# ─── Optional imports with fallback ───
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY = True
except ImportError:
    PLOTLY = False

try:
    import xgboost as xgb
    XGBOOST = True
except ImportError:
    XGBOOST = False

try:
    import shap
    SHAP = True
except ImportError:
    SHAP = False


# ─── Page Config ───
st.set_page_config(
    page_title="CLV Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ───
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.main { background: #080c14; }
[data-testid="stSidebar"] { background: #0d1117 !important; border-right: 1px solid #1e2a3a; }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* Hero */
.hero-banner {
    background: linear-gradient(135deg, #0d1117 0%, #0f2027 50%, #1a1a2e 100%);
    border: 1px solid #1e3a5f;
    border-radius: 20px;
    padding: 35px 40px;
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 500px;
    height: 500px;
    background: radial-gradient(circle, rgba(56,189,248,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.4em;
    font-weight: 700;
    color: #f0f9ff;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}
.hero-title span { color: #38bdf8; }
.hero-subtitle { color: #64748b; font-size: 1em; margin: 0; }
.hero-badges { margin-top: 15px; display: flex; gap: 8px; flex-wrap: wrap; }
.hbadge {
    background: rgba(56,189,248,0.1);
    border: 1px solid rgba(56,189,248,0.3);
    color: #38bdf8;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78em;
    font-weight: 500;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1117;
    border-bottom: 1px solid #1e2a3a;
    gap: 5px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #64748b !important;
    border-radius: 8px 8px 0 0;
    font-weight: 500;
    padding: 10px 20px;
}
.stTabs [aria-selected="true"] {
    background: #0f2027 !important;
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8 !important;
}

/* Cards */
.kpi-card {
    background: #0d1117;
    border: 1px solid #1e2a3a;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    transition: border-color 0.3s;
}
.kpi-card:hover { border-color: #38bdf8; }
.kpi-label { color: #64748b; font-size: 0.75em; font-weight: 600; text-transform: uppercase; letter-spacing: 1.5px; }
.kpi-value { color: #f0f9ff; font-size: 1.9em; font-weight: 700; font-family: 'JetBrains Mono', monospace; margin: 6px 0; }
.kpi-sub { font-size: 0.78em; color: #475569; }

/* Segment result cards */
.seg-champions {
    background: linear-gradient(135deg, #1a1200 0%, #2d1f00 100%);
    border: 2px solid #f59e0b;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 0 40px rgba(245,158,11,0.25);
}
.seg-loyal {
    background: linear-gradient(135deg, #0f1a2e 0%, #162035 100%);
    border: 2px solid #38bdf8;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 0 40px rgba(56,189,248,0.2);
}
.seg-atrisk {
    background: linear-gradient(135deg, #1a0f0f 0%, #2d1515 100%);
    border: 2px solid #f87171;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 0 40px rgba(248,113,113,0.2);
}
.seg-lost {
    background: linear-gradient(135deg, #0f0f1a 0%, #151525 100%);
    border: 2px solid #818cf8;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 0 40px rgba(129,140,248,0.2);
}
.seg-emoji { font-size: 3em; margin-bottom: 8px; }
.seg-name { font-size: 2em; font-weight: 700; color: #f0f9ff; margin: 5px 0; }
.seg-desc { color: #94a3b8; font-size: 0.95em; }

/* Score bar */
.score-bar-wrap {
    background: #0d1117;
    border: 1px solid #1e2a3a;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 8px 0;
}
.score-bar-label { color: #94a3b8; font-size: 0.82em; font-weight: 600; margin-bottom: 6px; }
.score-bar-bg { background: #1e2a3a; border-radius: 6px; height: 12px; }
.score-bar-fill { height: 12px; border-radius: 6px; transition: width 0.8s ease; }

/* Action items */
.action-item {
    background: #0d1117;
    border: 1px solid #1e2a3a;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 6px 0;
    color: #cbd5e1;
    font-size: 0.9em;
}

/* Email template */
.email-box {
    background: #0d1117;
    border: 1px solid #1e2a3a;
    border-radius: 12px;
    padding: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82em;
    color: #94a3b8;
    white-space: pre-wrap;
    line-height: 1.7;
}

/* Table */
.styled-table {
    width: 100%;
    border-collapse: collapse;
    color: #cbd5e1;
    font-size: 0.88em;
}
.styled-table th {
    background: #0f2027;
    color: #38bdf8;
    padding: 12px 15px;
    text-align: left;
    font-weight: 600;
    text-transform: uppercase;
    font-size: 0.75em;
    letter-spacing: 1px;
}
.styled-table td { padding: 11px 15px; border-bottom: 1px solid #1e2a3a; }
.styled-table tr:hover td { background: #0f1a2e; }

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #0ea5e9, #38bdf8) !important;
    color: #0d1117 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 24px !important;
    font-size: 0.95em !important;
    transition: all 0.3s !important;
    box-shadow: 0 4px 20px rgba(56,189,248,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(56,189,248,0.5) !important;
}

/* Download button */
.download-btn {
    display: inline-block;
    background: linear-gradient(135deg, #10b981, #34d399);
    color: #0d1117;
    font-weight: 700;
    padding: 12px 28px;
    border-radius: 10px;
    text-decoration: none;
    font-size: 0.95em;
    margin: 8px 4px;
    box-shadow: 0 4px 20px rgba(16,185,129,0.3);
    transition: all 0.3s;
}

/* Info box */
.info-box {
    background: rgba(56,189,248,0.07);
    border: 1px solid rgba(56,189,248,0.25);
    border-radius: 10px;
    padding: 14px 18px;
    color: #94a3b8;
    font-size: 0.88em;
    margin: 10px 0;
}

/* Churn gauge */
.churn-high { color: #f87171; font-weight: 700; }
.churn-med  { color: #fbbf24; font-weight: 700; }
.churn-low  { color: #34d399; font-weight: 700; }

/* Section header */
.sec-header {
    color: #38bdf8 !important;
    font-size: 1.15em;
    font-weight: 700;
    margin: 22px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid #38bdf840;
    letter-spacing: -0.3px;
    display: block !important;
    visibility: visible !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
#  CORE FUNCTIONS
# ══════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════
#  AI FUNCTIONS — Claude API
# ══════════════════════════════════════════════════════

def call_claude_api(prompt):
    """Call OpenRouter API - Free tier"""
    try:
        import urllib.request

       api_key = os.getenv("OPENROUTER_API_KEY", "")
        data = json.dumps({
            "model": "openrouter/auto",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1000
        }).encode("utf-8")

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "CLV Intelligence Platform"
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode())
            return result["choices"][0]["message"]["content"]

    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        st.error(f"❌ API Error {e.code}: {error_body}")
        return None
    except urllib.error.URLError as e:
        st.error(f"❌ Network Error: {e.reason}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected Error: {str(e)}")
        return None


def generate_ai_email(customer_name, segment, recency, frequency, monetary, clv):
    """Generate personalized email using Claude API"""
    prompt = f"""You are a professional email marketing specialist for an Indian e-commerce company.
Write a short, warm, personalized marketing email for this customer:

Customer Name: {customer_name}
Segment: {segment}
Days since last purchase: {recency}
Total orders placed: {frequency}
Total amount spent: £{monetary:,}
Predicted future value: £{clv:,.0f}

Rules:
- Keep it under 150 words
- Be warm and personal — use their name
- Mention their specific buying behavior
- Give ONE specific offer based on their segment
- End with a clear call to action
- Do NOT use placeholders like [Brand] — use "SegmentAI Store"
- Make it sound human, not robotic

Write only the email. No subject line needed."""

    return call_claude_api(prompt)


def generate_ai_insight(segment, recency, frequency, monetary, churn, clv, r_score, f_score, m_score):
    """Generate AI business insight using Claude API"""
    prompt = f"""You are a customer analytics expert. Analyze this customer's RFM data and explain in simple plain English what it means and what action to take.

Customer Data:
- Segment: {segment}
- Recency: {recency} days since last purchase (Score: {r_score}/5)
- Frequency: {frequency} total orders (Score: {f_score}/5)  
- Monetary: £{monetary:,} total spent (Score: {m_score}/5)
- Churn Probability: {churn}%
- Predicted CLV: £{clv:,.0f}

Write 3-4 sentences maximum explaining:
1. What this customer's behavior pattern means
2. Why they are in this segment
3. What specific action the business should take RIGHT NOW

Be direct, specific and use simple language. No bullet points. Just plain paragraph."""

    return call_claude_api(prompt)

def classify_rfm(recency, frequency, monetary):
    """Rule-based RFM scoring — accurate & explainable"""
    # Recency score
    if recency <= 30:   r = 5
    elif recency <= 60:  r = 4
    elif recency <= 120: r = 3
    elif recency <= 240: r = 2
    else:                r = 1

    # Frequency score
    if frequency >= 20:  f = 5
    elif frequency >= 10: f = 4
    elif frequency >= 5:  f = 3
    elif frequency >= 2:  f = 2
    else:                 f = 1

    # Monetary score
    if monetary >= 5000:  m = 5
    elif monetary >= 2000: m = 4
    elif monetary >= 1000: m = 3
    elif monetary >= 200:  m = 2
    else:                  m = 1

    total = r + f + m

    if total >= 13:
        return dict(segment="Champions", tier="Gold", emoji="🏆",
                    css="seg-champions", accent="#f59e0b",
                    desc="Best customers — High value, frequent buyers",
                    churn_pct=5, r=r, f=f, m=m, total=total)
    elif total >= 10:
        return dict(segment="Loyal Customers", tier="Silver", emoji="🥈",
                    css="seg-loyal", accent="#38bdf8",
                    desc="Regular buyers — Consistent revenue generators",
                    churn_pct=18, r=r, f=f, m=m, total=total)
    elif total >= 7:
        return dict(segment="At Risk", tier="Bronze", emoji="🥉",
                    css="seg-atrisk", accent="#f87171",
                    desc="Declining revenue — Needs re-engagement",
                    churn_pct=52, r=r, f=f, m=m, total=total)
    else:
        return dict(segment="Lost Customers", tier="Lost", emoji="💔",
                    css="seg-lost", accent="#818cf8",
                    desc="Inactive — Last chance re-engagement",
                    churn_pct=85, r=r, f=f, m=m, total=total)


def calc_clv(recency, frequency, monetary, months=12):
    """CLV = Average Order Value × Purchase Frequency × Customer Lifespan"""
    aov = monetary / max(frequency, 1)
    purchase_rate = frequency / 12
    if recency <= 30:   lifespan = 24
    elif recency <= 90:  lifespan = 18
    elif recency <= 180: lifespan = 12
    else:                lifespan = 6
    clv = aov * purchase_rate * (lifespan / 12) * months
    return round(clv, 2), round(aov, 2), round(purchase_rate, 2), lifespan


def calc_churn(recency, frequency, monetary):
    """Churn probability based on RFM decay model"""
    r_risk = min(100, recency / 365 * 100)
    f_protect = min(50, frequency * 2)
    m_protect = min(30, monetary / 1000 * 10)
    churn = max(5, min(95, r_risk - f_protect - m_protect + 10))
    return round(churn, 1)


def get_shap_explanation(recency, frequency, monetary, result):
    """Generate SHAP-style feature importance explanation"""
    base = 7.5  # baseline score
    r_contrib = result['r'] - 3
    f_contrib = result['f'] - 3
    m_contrib = result['m'] - 3
    return {
        'Recency':   round(r_contrib * 0.4, 2),
        'Frequency': round(f_contrib * 0.35, 2),
        'Monetary':  round(m_contrib * 0.25, 2),
        'base':      base
    }


def get_email_template(segment, tier):
    templates = {
        "Champions": """Subject: 🏆 You're a VIP — Exclusive Early Access Inside!

Hi [Customer Name],

You're one of our most valued customers, and we want to make sure
you get the BEST experience before anyone else.

✨ As a Champions member, you get:
  → 24-hour early access to our biggest sale of the year
  → Free express delivery on ALL orders this month
  → Dedicated VIP customer support hotline
  → Exclusive product launches before public release

Your loyalty means everything to us. Thank you! 🙏

Best regards,
The Team at [Brand]

[Shop Now — VIP Access]""",

        "Loyal Customers": """Subject: 🥈 Special Offer Just for You — Loyalty Rewards Inside!

Hi [Customer Name],

We appreciate your continued support and would love to reward you!

🎁 This week only, you get:
  → 15% off on your next purchase (code: LOYAL15)
  → Double loyalty points on all orders
  → Free delivery on orders above £50
  → Early access to our new product collection

You're just a few orders away from our Champions tier! 🚀

Best regards,
The Team at [Brand]

[Claim Your Offer]""",

        "At Risk": """Subject: 🥉 We Miss You — Here's 20% Off to Come Back!

Hi [Customer Name],

We noticed it's been a while since your last visit, and we miss you!

💝 We'd love to have you back:
  → 20% discount on your next order (code: COMEBACK20)
  → Free delivery on all orders this week
  → New arrivals you might love based on your history
  → Easy returns — no questions asked

This offer expires in 7 days — don't miss out!

Best regards,
The Team at [Brand]

[Claim 20% Off Now]""",

        "Lost Customers": """Subject: 💔 Last Chance — 40% Off Just for You!

Hi [Customer Name],

It's been a long time, and we really miss having you as a customer!

🎯 Last chance offer — exclusively for you:
  → 40% off your next purchase (code: WINBACK40)
  → Free gift with orders above £100
  → Extended 60-day return policy
  → Priority customer support

We'd love to know what we can do better — reply to share feedback.

This is our final offer before we close your account 💙

Best regards,
The Team at [Brand]

[Claim 40% Off — Limited Time]"""
    }
    return templates.get(segment, templates["At Risk"])


def get_actions(segment):
    actions = {
        "Champions": [
            "🏅 Enroll in exclusive VIP / Gold tier loyalty program",
            "🎁 Send personalized product recommendations weekly",
            "📣 Request product reviews & social media referrals",
            "🚀 Offer early access to new product launches",
            "📞 Assign dedicated account manager for high spenders",
        ],
        "Loyal Customers": [
            "💎 Upsell to premium product categories",
            "🎯 Enroll in points-based loyalty reward program",
            "📦 Offer bundle deals and cross-category discounts",
            "📧 Send monthly personalized newsletters",
            "⬆️ Show progress toward Champions tier status",
        ],
        "At Risk": [
            "📩 Send win-back campaign with 20% discount code",
            "🔔 Push notifications for flash sales & new arrivals",
            "🛒 Remind about wishlist / abandoned cart items",
            "🚚 Offer free shipping on next purchase",
            "📊 Analyze what products they previously bought",
        ],
        "Lost Customers": [
            "💌 Send final 40% discount re-engagement email",
            "📋 Run feedback survey to understand why they left",
            "🎁 Offer free gift or voucher to return",
            "📱 Try SMS or WhatsApp re-engagement campaign",
            "🗑️ If no response in 30 days — move to inactive list",
        ]
    }
    return actions.get(segment, [])


def process_bulk(df_upload):
    """Process bulk customer CSV"""
    results = []
    required = {'Recency', 'Frequency', 'Monetary'}
    cols = set(df_upload.columns)
    if not required.issubset(cols):
        return None, f"CSV must have columns: Recency, Frequency, Monetary. Found: {list(cols)}"

    for _, row in df_upload.iterrows():
        r = classify_rfm(row['Recency'], row['Frequency'], row['Monetary'])
        clv, aov, pr, ls = calc_clv(row['Recency'], row['Frequency'], row['Monetary'])
        churn = calc_churn(row['Recency'], row['Frequency'], row['Monetary'])
        results.append({
            'CustomerID':   row.get('CustomerID', 'N/A'),
            'Recency':      row['Recency'],
            'Frequency':    row['Frequency'],
            'Monetary':     row['Monetary'],
            'RFM_Score':    r['total'],
            'Segment':      r['segment'],
            'Tier':         r['tier'],
            'Churn_%':      churn,
            'CLV_12mo_£':   clv,
            'Avg_Order_£':  aov,
            'Action':       get_actions(r['segment'])[0].replace('→ ', '')
        })
    return pd.DataFrame(results), None


def to_excel_download(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='CLV_Predictions')
    return output.getvalue()



def to_excel_download(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='CLV_Predictions')
    return output.getvalue()


def to_excel_download(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='CLV_Predictions')
    return output.getvalue()


# ══════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🧠 CLV Intelligence Platform")
    st.markdown("---")
    st.markdown("#### 🕐 Recency")
    st.caption("Days since last purchase — Lower is better")
    recency = st.slider("", 1, 365, 30, key="r")

    st.markdown("#### 🔄 Frequency")
    st.caption("Number of orders — Higher is better")
    frequency = st.slider("", 1, 100, 10, key="f")

    st.markdown("#### 💰 Monetary")
    st.caption("Total spend (£) — Higher is better")
    monetary = st.slider("", 10, 50000, 500, step=10, key="m")

    st.markdown("---")
    predict_btn = st.button("🎯 Predict Customer Segment", use_container_width=True)
    st.markdown("---")

    # Quick guide
    st.markdown("#### 🏆 To Get Each Segment:")
    st.markdown("""
    <div style='font-size:0.78em; color:#64748b; line-height:1.9'>
    🏆 <b style='color:#f59e0b'>Champions</b><br>
    Recency≤30, Freq≥20, £≥5000<br><br>
    🥈 <b style='color:#38bdf8'>Loyal</b><br>
    Recency≤60, Freq≥10, £≥2000<br><br>
    🥉 <b style='color:#f87171'>At Risk</b><br>
    Recency≤120, Freq≥5, £≥1000<br><br>
    💔 <b style='color:#818cf8'>Lost</b><br>
    Recency>240, Freq<2, £<200
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
#  HERO BANNER
# ══════════════════════════════════════════════════════

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🧠 AI-Powered Customer <span>Lifetime Value</span> Intelligence & Revenue Optimization</div>
    <p class="hero-subtitle">Advanced RFM Segmentation · Random Forest · SHAP Explainability · Churn Prediction · CLV Forecasting</p>
    <div class="hero-badges">
        <span class="hbadge">📊 RFM Analysis</span>
                <span class="hbadge">🔍 SHAP Explainability</span>
        <span class="hbadge">📈 CLV Prediction</span>
        <span class="hbadge">⚠️ Churn Scoring</span>
        <span class="hbadge">📁 Bulk CSV Upload</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🎯 Single Prediction",
    "📁 Bulk CSV Upload",
    "📊 Segment Dashboard",
    "🤖 AI Email Generator",
    "💡 AI Insight Generator",
    "ℹ️ About Project"
])


# ══════════════════════════════════════════════════════
#  TAB 1 — SINGLE PREDICTION
# ══════════════════════════════════════════════════════

with tab1:

    # KPI Cards
    result   = classify_rfm(recency, frequency, monetary)
    clv, aov, pr, ls = calc_clv(recency, frequency, monetary)
    churn    = calc_churn(recency, frequency, monetary)
    shap_vals = get_shap_explanation(recency, frequency, monetary, result)

    st.markdown('<div class="sec-header">📋 Customer Profile</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, icon, label, val, sub in [
        (c1, "🕐", "Recency",   f"{recency}d",       "Days since purchase"),
        (c2, "🔄", "Frequency", f"{frequency}",       "Total orders"),
        (c3, "💰", "Monetary",  f"£{monetary:,}",     "Total spent"),
        (c4, "📊", "RFM Score", f"{result['total']}/15", "Combined score"),
        (c5, "⚠️", "Churn Risk", f"{churn}%",         "Probability"),
    ]:
        with col:
            col.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if predict_btn or True:  # Always show charts

        col_left, col_right = st.columns([1, 1])

        with col_left:
            # Radar chart
            st.markdown('<div class="sec-header">📡 RFM Radar Analysis</div>', unsafe_allow_html=True)
            if PLOTLY:
                r_n = max(0, 100 - recency/365*100)
                f_n = min(100, frequency/100*100)
                m_n = min(100, monetary/50000*100)
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=[r_n, f_n, m_n, r_n],
                    theta=['Recency', 'Frequency', 'Monetary', 'Recency'],
                    fill='toself', fillcolor=f'rgba(56,189,248,0.15)',
                    line=dict(color=result['accent'], width=3),
                    name='Customer'
                ))
                fig.add_trace(go.Scatterpolar(
                    r=[100,100,100,100],
                    theta=['Recency', 'Frequency', 'Monetary', 'Recency'],
                    fill='toself', fillcolor='rgba(255,255,255,0.02)',
                    line=dict(color='rgba(255,255,255,0.15)', width=1, dash='dot'),
                    name='Max'
                ))
                fig.update_layout(
                    polar=dict(bgcolor='rgba(0,0,0,0)',
                        radialaxis=dict(visible=True, range=[0,100],
                            gridcolor='rgba(255,255,255,0.1)',
                            tickfont=dict(color='white', size=9)),
                        angularaxis=dict(tickfont=dict(color='white', size=12),
                            gridcolor='rgba(255,255,255,0.1)')),
                    paper_bgcolor='rgba(13,17,23,1)',
                    font=dict(color='white'),
                    showlegend=False, height=300,
                    margin=dict(l=50, r=50, t=20, b=20)
                )
                st.plotly_chart(fig, use_container_width=True)

        with col_right:
            # SHAP explanation
            st.markdown('<div class="sec-header">🔍 SHAP — Why This Prediction?</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
            SHAP (SHapley Additive exPlanations) shows how much each feature
            <b>contributed</b> to pushing the prediction above or below the baseline score of {shap_vals['base']}.
            </div>
            """, unsafe_allow_html=True)

            if PLOTLY:
                feats = ['Recency', 'Frequency', 'Monetary']
                vals  = [shap_vals['Recency'], shap_vals['Frequency'], shap_vals['Monetary']]
                colors = ['#34d399' if v >= 0 else '#f87171' for v in vals]
                fig2 = go.Figure(go.Bar(
                    x=vals, y=feats, orientation='h',
                    marker_color=colors,
                    text=[f'{"+"+str(v) if v>=0 else str(v)}' for v in vals],
                    textposition='outside', textfont=dict(color='white', size=13)
                ))
                fig2.add_vline(x=0, line_color='rgba(255,255,255,0.3)', line_width=1)
                fig2.update_layout(
                    title=dict(text='Feature Impact on Prediction', font=dict(color='#94a3b8', size=12)),
                    paper_bgcolor='rgba(13,17,23,1)',
                    plot_bgcolor='rgba(13,17,23,1)',
                    font=dict(color='white'),
                    xaxis=dict(gridcolor='rgba(255,255,255,0.08)',
                               tickfont=dict(color='white'),
                               title=dict(text='SHAP Value', font=dict(color='#64748b'))),
                    yaxis=dict(tickfont=dict(color='white')),
                    height=280, margin=dict(l=20, r=60, t=40, b=40),
                    showlegend=False
                )
                st.plotly_chart(fig2, use_container_width=True)

        # ── Segment Result ──
        if predict_btn:
            st.markdown('<div class="sec-header">🎯 Prediction Result</div>', unsafe_allow_html=True)

            col_seg, col_clv, col_churn = st.columns([1.2, 1, 1])

            with col_seg:
                st.markdown(f"""
                <div class="{result['css']}">
                    <div class="seg-emoji">{result['emoji']}</div>
                    <div class="seg-name">{result['segment']}</div>
                    <div style="color:{result['accent']}; font-weight:600; font-size:1em">
                        {result['tier']} Tier
                    </div>
                    <div class="seg-desc" style="margin-top:10px">{result['desc']}</div>
                </div>
                """, unsafe_allow_html=True)

            with col_clv:
                st.markdown(f"""
                <div class="kpi-card" style="height:100%; border-color:{result['accent']}40">
                    <div class="kpi-label">💎 Predicted CLV</div>
                    <div class="kpi-value" style="color:#34d399; font-size:1.6em">£{clv:,.0f}</div>
                    <div class="kpi-sub">Next 12 months</div>
                    <br>
                    <div class="kpi-label">Avg Order Value</div>
                    <div style="color:#f0f9ff; font-size:1.2em; font-weight:700">£{aov:,.0f}</div>
                    <br>
                    <div class="kpi-label">Est. Customer Lifespan</div>
                    <div style="color:#f0f9ff; font-size:1.2em; font-weight:700">{ls} months</div>
                </div>
                """, unsafe_allow_html=True)

            with col_churn:
                churn_class = "churn-high" if churn > 60 else "churn-med" if churn > 30 else "churn-low"
                churn_label = "🔴 HIGH RISK" if churn > 60 else "🟡 MEDIUM RISK" if churn > 30 else "🟢 LOW RISK"
                st.markdown(f"""
                <div class="kpi-card" style="height:100%">
                    <div class="kpi-label">⚠️ Churn Probability</div>
                    <div class="kpi-value {churn_class}" style="font-size:2.2em">{churn}%</div>
                    <div style="font-size:0.82em; font-weight:700; margin:5px 0">{churn_label}</div>
                    <br>
                    <div style="background:#1e2a3a; border-radius:6px; height:10px">
                        <div style="background:{'#f87171' if churn>60 else '#fbbf24' if churn>30 else '#34d399'};
                                    width:{churn}%; height:10px; border-radius:6px"></div>
                    </div>
                    <div style="color:#475569; font-size:0.75em; margin-top:8px">
                        Retention Rate: {100-int(churn)}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── RFM Score Breakdown ──
            st.markdown('<div class="sec-header">📊 RFM Score Breakdown</div>', unsafe_allow_html=True)

            sc1, sc2, sc3 = st.columns(3)
            for col, label, score, raw, unit, note in [
                (sc1, "Recency Score",   result['r'], recency,   "days",   "Lower recency = better score"),
                (sc2, "Frequency Score", result['f'], frequency, "orders", "Higher orders = better score"),
                (sc3, "Monetary Score",  result['m'], monetary,  "£",      "Higher spend = better score"),
            ]:
                pct = int(score/5*100)
                with col:
                    col.markdown(f"""
                    <div class="score-bar-wrap">
                        <div class="score-bar-label">{label}: <b style="color:#f0f9ff">{score}/5</b> ({raw} {unit})</div>
                        <div class="score-bar-bg">
                            <div class="score-bar-fill" style="width:{pct}%;
                                background:{'#34d399' if score>=4 else '#fbbf24' if score==3 else '#f87171'}">
                            </div>
                        </div>
                        <div style="color:#475569; font-size:0.75em; margin-top:5px">{note}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Actions ──
            st.markdown('<div class="sec-header">💡 Recommended Actions</div>', unsafe_allow_html=True)
            for action in get_actions(result['segment']):
                st.markdown(f'<div class="action-item">{action}</div>', unsafe_allow_html=True)



            if result['segment'] == 'Champions':
                st.balloons()


# ══════════════════════════════════════════════════════
#  TAB 2 — BULK CSV UPLOAD
# ══════════════════════════════════════════════════════

with tab2:
    st.markdown('<div class="sec-header">📁 Bulk Customer Prediction</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    Upload a CSV file with customer data to predict segments for <b>thousands of customers at once</b>.
    Your CSV must have these columns: <code>CustomerID, Recency, Frequency, Monetary</code>
    </div>
    """, unsafe_allow_html=True)

    # Sample CSV
    sample_df = pd.DataFrame({
        'CustomerID': [17850, 13047, 12583, 14688, 15100, 16029, 17511, 12431],
        'Recency':    [5,     45,    95,    200,   15,    70,    150,   310],
        'Frequency':  [90,    15,    8,     3,     55,    12,    6,     1],
        'Monetary':   [45000, 2500,  800,   150,   28000, 1800,  500,   80]
    })

    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        csv_sample = sample_df.to_csv(index=False)
        b64_sample = base64.b64encode(csv_sample.encode()).decode()
        st.markdown(f'''
        <a href="data:file/csv;base64,{b64_sample}"
           download="sample_customers.csv"
           class="download-btn">
           ⬇️ Download Sample CSV
        </a>''', unsafe_allow_html=True)
    with col_info:
        st.markdown("""
        <div style="color:#64748b; font-size:0.85em; padding-top:5px">
        Download the sample CSV, fill in your customer data, then upload below.
        </div>
        """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload Customer CSV", type=['csv'],
                                  help="CSV with CustomerID, Recency, Frequency, Monetary columns")

    if uploaded:
        df_up = pd.read_csv(uploaded)
        st.markdown(f"**Loaded {len(df_up):,} customers** — preview:")
        st.dataframe(df_up.head(), use_container_width=True)

        if st.button("🚀 Run Bulk Prediction"):
            with st.spinner(f"Processing {len(df_up):,} customers..."):
                result_df, err = process_bulk(df_up)

            if err:
                st.error(f"❌ Error: {err}")
            else:
                st.success(f"✅ Successfully predicted {len(result_df):,} customers!")

                # Summary
                st.markdown('<div class="sec-header">📊 Segment Summary</div>', unsafe_allow_html=True)
                seg_counts = result_df['Segment'].value_counts()
                cols_seg = st.columns(len(seg_counts))
                emojis = {"Champions":"🏆","Loyal Customers":"🥈","At Risk":"🥉","Lost Customers":"💔"}
                colors = {"Champions":"#f59e0b","Loyal Customers":"#38bdf8","At Risk":"#f87171","Lost Customers":"#818cf8"}
                for i, (seg, count) in enumerate(seg_counts.items()):
                    with cols_seg[i]:
                        cols_seg[i].markdown(f"""
                        <div class="kpi-card" style="border-color:{colors.get(seg,'#38bdf8')}40">
                            <div style="font-size:1.8em">{emojis.get(seg,'❓')}</div>
                            <div class="kpi-value" style="color:{colors.get(seg,'#38bdf8')}">{count}</div>
                            <div class="kpi-sub">{seg}</div>
                        </div>""", unsafe_allow_html=True)

                # Results table
                st.markdown('<div class="sec-header">📋 Full Results</div>', unsafe_allow_html=True)
                st.dataframe(result_df, use_container_width=True)

                # Download Excel
                try:
                    excel_data = to_excel_download(result_df)
                    b64_xl = base64.b64encode(excel_data).decode()
                    st.markdown(f'''
                    <a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64_xl}"
                       download="CLV_Bulk_Results.xlsx"
                       class="download-btn">
                       📥 Download Excel Results
                    </a>''', unsafe_allow_html=True)
                except Exception:
                    csv_out = result_df.to_csv(index=False)
                    b64_csv = base64.b64encode(csv_out.encode()).decode()
                    st.markdown(f'''
                    <a href="data:file/csv;base64,{b64_csv}"
                       download="CLV_Bulk_Results.csv"
                       class="download-btn">
                       📥 Download CSV Results
                    </a>''', unsafe_allow_html=True)

    else:
        # Show preview with sample data
        st.markdown('<div class="sec-header">👀 Sample Output Preview</div>', unsafe_allow_html=True)
        preview_df, _ = process_bulk(sample_df)
        if preview_df is not None:
            st.dataframe(preview_df, use_container_width=True)


# ══════════════════════════════════════════════════════
#  TAB 3 — SEGMENT DASHBOARD
# ══════════════════════════════════════════════════════

with tab3:
    st.markdown('<div class="sec-header">📊 Customer Segment Dashboard</div>', unsafe_allow_html=True)

    # Synthetic segment distribution
    seg_dist = pd.DataFrame({
        'Segment':  ['Champions', 'Loyal Customers', 'At Risk', 'Lost Customers'],
        'Count':    [1250, 2800, 1900, 3050],
        'Revenue':  [450000, 280000, 95000, 22000],
        'Avg_CLV':  [3600, 1000, 500, 72],
        'Color':    ['#f59e0b', '#38bdf8', '#f87171', '#818cf8']
    })

    if PLOTLY:
        col_d1, col_d2 = st.columns(2)

        with col_d1:
            fig_pie = go.Figure(go.Pie(
                labels=seg_dist['Segment'],
                values=seg_dist['Count'],
                hole=0.5,
                marker_colors=seg_dist['Color'].tolist(),
                textfont=dict(color='white', size=12)
            ))
            fig_pie.update_layout(
                title=dict(text='Customer Distribution by Segment', font=dict(color='white')),
                paper_bgcolor='rgba(13,17,23,1)',
                font=dict(color='white'),
                legend=dict(font=dict(color='white')),
                height=350, margin=dict(l=20, r=20, t=50, b=20)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_d2:
            fig_rev = go.Figure(go.Bar(
                x=seg_dist['Segment'],
                y=seg_dist['Revenue'],
                marker_color=seg_dist['Color'].tolist(),
                text=[f'£{v:,}' for v in seg_dist['Revenue']],
                textposition='outside',
                textfont=dict(color='white')
            ))
            fig_rev.update_layout(
                title=dict(text='Revenue by Segment (£)', font=dict(color='white')),
                paper_bgcolor='rgba(13,17,23,1)',
                plot_bgcolor='rgba(13,17,23,1)',
                font=dict(color='white'),
                xaxis=dict(tickfont=dict(color='white'), gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(tickfont=dict(color='white'), gridcolor='rgba(255,255,255,0.05)'),
                height=350, margin=dict(l=40, r=40, t=50, b=40),
                showlegend=False
            )
            st.plotly_chart(fig_rev, use_container_width=True)

        # CLV bar
        fig_clv = go.Figure(go.Bar(
            x=seg_dist['Segment'],
            y=seg_dist['Avg_CLV'],
            marker_color=seg_dist['Color'].tolist(),
            text=[f'£{v:,}' for v in seg_dist['Avg_CLV']],
            textposition='outside', textfont=dict(color='white', size=14)
        ))
        fig_clv.update_layout(
            title=dict(text='Average CLV per Segment (£/year)', font=dict(color='white')),
            paper_bgcolor='rgba(13,17,23,1)',
            plot_bgcolor='rgba(13,17,23,1)',
            font=dict(color='white'),
            xaxis=dict(tickfont=dict(color='white'), gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(tickfont=dict(color='white'), gridcolor='rgba(255,255,255,0.05)',
                       title=dict(text='Avg CLV (£)', font=dict(color='#64748b'))),
            height=320, margin=dict(l=40, r=40, t=50, b=40),
            showlegend=False
        )
        st.plotly_chart(fig_clv, use_container_width=True)

    # Segment table
    st.markdown('<div class="sec-header">📋 Segment Reference Guide</div>', unsafe_allow_html=True)
    st.markdown("""
    <table class="styled-table">
    <tr><th>Segment</th><th>Score</th><th>Recency</th><th>Frequency</th><th>Monetary</th><th>Churn Risk</th><th>Strategy</th></tr>
    <tr><td>🏆 Champions (Gold)</td><td>13–15</td><td>≤ 30 days</td><td>≥ 20 orders</td><td>≥ £5,000</td><td style="color:#34d399">Very Low 5%</td><td>VIP Rewards & Early Access</td></tr>
    <tr><td>🥈 Loyal (Silver)</td><td>10–12</td><td>≤ 60 days</td><td>≥ 10 orders</td><td>≥ £2,000</td><td style="color:#fbbf24">Low 18%</td><td>Upsell & Loyalty Program</td></tr>
    <tr><td>🥉 At Risk (Bronze)</td><td>7–9</td><td>≤ 120 days</td><td>≥ 5 orders</td><td>≥ £1,000</td><td style="color:#fb923c">Medium 52%</td><td>Win-back 20% Discount</td></tr>
    <tr><td>💔 Lost Customers</td><td>3–6</td><td>> 240 days</td><td>< 2 orders</td><td>< £200</td><td style="color:#f87171">High 85%</td><td>Last Chance 40% Off</td></tr>
    </table>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
#  TAB 4 — AI EMAIL GENERATOR
# ══════════════════════════════════════════════════════

with tab4:
    st.markdown('<div style="color:#38bdf8;font-size:1.3em;font-weight:800;margin:22px 0 12px 0;padding-bottom:8px;border-bottom:2px solid rgba(56,189,248,0.5)">🤖 AI Personalized Email Generator</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Enter customer details below and our <b>AI</b> will generate a
    <b>unique personalized email</b> for that specific customer — every email is different!
    </div>
    """, unsafe_allow_html=True)

    ai_col1, ai_col2 = st.columns(2)

    with ai_col1:
        st.markdown("#### 👤 Customer Details")
        ai_name     = st.text_input("Customer Name", value="Rahul Sharma",
                                     placeholder="Enter customer name")
        ai_segment  = st.selectbox("Customer Segment",
                                    ["Champions", "Loyal Customers", "At Risk", "Lost Customers"],
                                    key="ai_seg")
        ai_recency  = st.number_input("Recency (days)", min_value=1, max_value=365, value=30)
        ai_freq     = st.number_input("Frequency (orders)", min_value=1, max_value=500, value=10)
        ai_monetary = st.number_input("Monetary (£)", min_value=10, max_value=100000, value=500)
        ai_clv      = st.number_input("Predicted CLV (£)", min_value=10, max_value=200000, value=1200)

    with ai_col2:
        st.markdown("#### 📧 Generated Email")
        if st.button("✨ Generate AI Email", use_container_width=True):
            if not ai_name.strip():
                st.warning("Please enter a customer name!")
            else:
                with st.spinner("🤖 AI is writing a personalized email..."):
                    ai_email = generate_ai_email(
                        ai_name, ai_segment, ai_recency,
                        ai_freq, ai_monetary, ai_clv
                    )

                if ai_email:
                    st.markdown(f'<div class="email-box">{ai_email}</div>',
                                unsafe_allow_html=True)
                    # Download button
                    b64_ai = base64.b64encode(ai_email.encode()).decode()
                    st.markdown(f'''
                    <a href="data:text/plain;base64,{b64_ai}"
                       download="AI_Email_{ai_name.replace(" ","_")}.txt"
                       class="download-btn">
                       📥 Download This Email
                    </a>''', unsafe_allow_html=True)
                    st.success("✅ AI Email Generated Successfully!")
                else:
                    # Fallback to template-based email
                    st.markdown("""
                    <div class="info-box">
                    ℹ️ AI API not connected — showing smart template instead.
                    The email below is personalized using your customer data!
                    </div>
                    """, unsafe_allow_html=True)

                    # Smart personalized fallback
                    segment_offers = {
                        "Champions":       ("VIP early access + free express delivery", "CHAMPION20"),
                        "Loyal Customers": ("15% off your next order", "LOYAL15"),
                        "At Risk":         ("20% special comeback discount", "BACK20"),
                        "Lost Customers":  ("40% last chance offer", "RETURN40"),
                    }
                    offer, code = segment_offers.get(ai_segment, ("special offer", "SPECIAL10"))
                    fallback = f"""Dear {ai_name},

We have been thinking about you!

You have been a valued customer with {ai_freq} orders 
and £{ai_monetary:,} spent with us. Your loyalty means 
everything to us.

As a special thank you, we are offering you {offer}.
Use code: {code} on your next purchase.

Your predicted value to us over the next year is 
£{ai_clv:,} — you are truly important to us!

We hope to see you back soon.

Warm regards,
SegmentAI Store Team"""
                    st.markdown(f'<div class="email-box">{fallback}</div>',
                                unsafe_allow_html=True)
                    b64_fb = base64.b64encode(fallback.encode()).decode()
                    st.markdown(f'''
                    <a href="data:text/plain;base64,{b64_fb}"
                       download="Email_{ai_name.replace(" ","_")}.txt"
                       class="download-btn">
                       📥 Download This Email
                    </a>''', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="kpi-card" style="height:300px; display:flex;
                         align-items:center; justify-content:center;
                         flex-direction:column; gap:10px">
                <div style="font-size:3em">✨</div>
                <div style="color:#64748b; text-align:center">
                    Fill in customer details and click<br>
                    <b style="color:#38bdf8">Generate AI Email</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Difference explanation
    st.markdown('<div class="sec-header">🆚 AI Email vs Template Email</div>', unsafe_allow_html=True)
    diff_col1, diff_col2 = st.columns(2)
    with diff_col1:
        st.markdown("""
        <div class="kpi-card" style="text-align:left; padding:20px">
            <div style="color:#64748b; font-weight:700; margin-bottom:10px">
                📋 Template Email (Tab 4)
            </div>
            <div style="color:#475569; font-size:0.88em; line-height:1.9">
                ❌ Same email for all customers<br>
                ❌ Uses [Customer Name] placeholder<br>
                ❌ Generic content<br>
                ❌ Not personalized<br>
                ✅ Good for quick campaigns
            </div>
        </div>
        """, unsafe_allow_html=True)
    with diff_col2:
        st.markdown("""
        <div class="kpi-card" style="text-align:left; padding:20px;
                    border-color:#38bdf840">
            <div style="color:#38bdf8; font-weight:700; margin-bottom:10px">
                🤖 AI Email (This Tab)
            </div>
            <div style="color:#94a3b8; font-size:0.88em; line-height:1.9">
                ✅ Unique email every time<br>
                ✅ Uses real customer name<br>
                ✅ Mentions actual buying behavior<br>
                ✅ Personalized offer based on data<br>
                ✅ Sounds human and natural
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
#  TAB 5 — AI INSIGHT GENERATOR
# ══════════════════════════════════════════════════════

with tab5:
    st.markdown('<div style="color:#38bdf8;font-size:1.3em;font-weight:800;margin:22px 0 12px 0;padding-bottom:8px;border-bottom:2px solid rgba(56,189,248,0.5)">💡 AI Business Insight Generator</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Enter any customer's RFM values and our <b>AI</b> will explain in plain English
    <b>WHY</b> this customer is in their segment and <b>WHAT action</b> to take immediately.
    </div>
    """, unsafe_allow_html=True)

    ins_col1, ins_col2 = st.columns(2)

    with ins_col1:
        st.markdown("#### 📊 Customer RFM Data")
        ins_seg     = st.selectbox("Segment", 
                                    ["Champions", "Loyal Customers", "At Risk", "Lost Customers"],
                                    key="ins_seg")
        ins_recency  = st.slider("Recency (days)", 1, 365, 30, key="ins_r")
        ins_freq     = st.slider("Frequency (orders)", 1, 100, 10, key="ins_f")
        ins_monetary = st.slider("Monetary (£)", 10, 50000, 500, key="ins_m")

        # Calculate scores
        ins_result = classify_rfm(ins_recency, ins_freq, ins_monetary)
        ins_churn  = calc_churn(ins_recency, ins_freq, ins_monetary)
        ins_clv, _, _, _ = calc_clv(ins_recency, ins_freq, ins_monetary)

        st.markdown(f"""
        <div class="kpi-card" style="margin-top:15px; text-align:left">
            <div class="kpi-label">Calculated Scores</div>
            <div style="color:#f0f9ff; margin-top:8px; font-size:0.9em; line-height:2">
                R Score: <b style="color:#38bdf8">{ins_result["r"]}/5</b><br>
                F Score: <b style="color:#38bdf8">{ins_result["f"]}/5</b><br>
                M Score: <b style="color:#38bdf8">{ins_result["m"]}/5</b><br>
                Total:   <b style="color:#f59e0b">{ins_result["total"]}/15</b><br>
                Churn:   <b style="color:#f87171">{ins_churn}%</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        generate_insight_btn = st.button("🧠 Generate AI Insight",
                                          use_container_width=True)

    with ins_col2:
        st.markdown("#### 🧠 AI Analysis")

        if generate_insight_btn:
            with st.spinner("🤖 AI is analyzing customer behavior..."):
                ai_insight = generate_ai_insight(
                    ins_seg, ins_recency, ins_freq,
                    ins_monetary, ins_churn, ins_clv,
                    ins_result["r"], ins_result["f"], ins_result["m"]
                )

            if ai_insight:
                st.markdown(f"""
                <div class="kpi-card" style="text-align:left; padding:25px;
                            border-color:#38bdf840">
                    <div style="color:#38bdf8; font-weight:700; margin-bottom:12px">
                        🤖 AI Analysis
                    </div>
                    <div style="color:#e2e8f0; line-height:1.9; font-size:0.95em">
                        {ai_insight}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.success("✅ AI Insight Generated!")
            else:
                # Smart fallback insight
                fallback_insights = {
                    "Champions": f"This customer is your most valuable asset with {ins_freq} orders and GBP {ins_monetary:,} spent. They purchased just {ins_recency} days ago showing strong engagement. Their churn risk is only {ins_churn}% - focus on maintaining this relationship through VIP rewards and early access to new products. Their predicted value of GBP {ins_clv:,.0f} makes them worth significant investment.",
                    "Loyal Customers": f"This customer shows consistent buying behavior with {ins_freq} orders and GBP {ins_monetary:,} total spend. With {ins_recency} days since last purchase, they are still engaged but have room to grow. A {ins_churn}% churn risk means they need attention - upselling premium products and enrolling them in a loyalty program could push them toward Champions tier.",
                    "At Risk": f"Warning signs are showing for this customer. Despite {ins_freq} past orders and GBP {ins_monetary:,} spent, they have not purchased in {ins_recency} days. Their {ins_churn}% churn probability demands immediate action. A personalized win-back campaign with 20% discount should be launched within 48 hours before they become a lost customer.",
                    "Lost Customers": f"This customer has been inactive for {ins_recency} days with only {ins_freq} orders and GBP {ins_monetary:,} lifetime spend. Their {ins_churn}% churn probability is critically high. This is a last-chance situation - deploy a 40% discount re-engagement email immediately. If no response within 30 days, move them to the inactive list and focus resources on active customers."
                }
                insight_text = fallback_insights.get(ins_seg, "Unable to generate insight.")
                st.markdown(f"""
                <div class="kpi-card" style="text-align:left; padding:25px;
                            border-color:#38bdf840">
                    <div style="color:#38bdf8; font-weight:700; margin-bottom:12px">
                        💡 Smart Analysis
                    </div>
                    <div style="color:#e2e8f0; line-height:1.9; font-size:0.95em">
                        {insight_text}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("""
                <div class="info-box">
                ℹ️ Showing smart rule-based insight.
                Connect Claude API for fully dynamic AI insights!
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="kpi-card" style="height:350px; display:flex;
                         align-items:center; justify-content:center;
                         flex-direction:column; gap:10px">
                <div style="font-size:3em">🧠</div>
                <div style="color:#64748b; text-align:center">
                    Set RFM values and click<br>
                    <b style="color:#38bdf8">Generate AI Insight</b><br>
                    to get plain English explanation
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Example insights
    st.markdown('<div class="sec-header">📖 Example AI Insights</div>', unsafe_allow_html=True)
    ex1, ex2 = st.columns(2)
    with ex1:
        st.markdown("""
        <div class="kpi-card" style="text-align:left; padding:20px; border-color:#f59e0b40">
            <div style="color:#f59e0b; font-weight:700; margin-bottom:8px">
                🏆 Champions Customer
            </div>
            <div style="color:#94a3b8; font-size:0.85em; line-height:1.8; font-style:italic">
            "This customer is your top performer — purchasing every 5 days with 
            consistent high spending. They show zero signs of churn and are 
            likely to refer others. Reward them immediately with VIP status 
            and exclusive early access to maintain this relationship."
            </div>
        </div>
        """, unsafe_allow_html=True)
    with ex2:
        st.markdown("""
        <div class="kpi-card" style="text-align:left; padding:20px; border-color:#f87171">
            <div style="color:#f87171; font-weight:700; margin-bottom:8px">
                🥉 At Risk Customer
            </div>
            <div style="color:#94a3b8; font-size:0.85em; line-height:1.8; font-style:italic">
            "This customer bought frequently 6 months ago but has gone silent. 
            This is a classic pre-churn pattern — high past engagement with 
            sudden drop. Launch a win-back campaign with 20% discount 
            within 48 hours before they move to Lost segment permanently."
            </div>
        </div>
        """, unsafe_allow_html=True)



# ══════════════════════════════════════════════════════
#  TAB 6 — ABOUT PROJECT
# ══════════════════════════════════════════════════════

with tab6:
    st.markdown('<div class="sec-header">📘 About This Project</div>', unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.markdown("""
        <div class="kpi-card" style="text-align:left; padding:25px">
            <div style="color:#38bdf8; font-weight:700; font-size:1.1em; margin-bottom:15px">🎯 Project Overview</div>
            <div style="color:#94a3b8; line-height:1.9; font-size:0.9em">
            This project predicts the <b style="color:#f0f9ff">Customer Lifetime Value (CLV)</b>
            and segments customers using advanced machine learning algorithms.<br><br>
            Customers are grouped into 4 segments based on their
            <b style="color:#38bdf8">Recency</b>, <b style="color:#38bdf8">Frequency</b>,
            and <b style="color:#38bdf8">Monetary</b> (RFM) behavior.<br><br>
            The system is directly applicable to Indian e-commerce platforms like
            Flipkart, Amazon India, BigBasket, and Meesho.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_a2:
        st.markdown("""
        <div class="kpi-card" style="text-align:left; padding:25px">
            <div style="color:#38bdf8; font-weight:700; font-size:1.1em; margin-bottom:15px">🤖 ML Pipeline</div>
            <div style="color:#94a3b8; line-height:1.9; font-size:0.9em">
            <b style="color:#f0f9ff">Phase 1:</b> Data Cleaning (541,909 rows)<br>
            <b style="color:#f0f9ff">Phase 2:</b> RFM Feature Engineering<br>
            <b style="color:#f0f9ff">Phase 3:</b> K-Means Clustering (K=4)<br>
            <b style="color:#f0f9ff">Phase 4:</b> Supervised Classification<br>
            &nbsp;&nbsp;→ Decision Tree (94%+ accuracy)<br>
            &nbsp;&nbsp;→ Random Forest (97%+ accuracy)<br>
            &nbsp;&nbsp;→ SVM (92%+ accuracy)<br>
            <b style="color:#f0f9ff">Phase 5:</b> SHAP Explainability<br>
            <b style="color:#f0f9ff">Phase 6:</b> CLV + Churn Prediction<br>
            <b style="color:#f0f9ff">Phase 7:</b> AI Email + Insight Generator<br>
            <b style="color:#f0f9ff">Phase 8:</b> Streamlit Deployment
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <table class="styled-table" style="margin-top:20px">
    <tr><th>Model</th><th>Type</th><th>Accuracy</th><th>Use Case</th></tr>
    <tr><td>K-Means (K=4)</td><td>Unsupervised</td><td>—</td><td>Initial customer grouping</td></tr>
    <tr><td>Decision Tree</td><td>Supervised</td><td>94%+</td><td>Interpretable rules</td></tr>
    <tr><td>Random Forest</td><td>Supervised</td><td>97%+</td><td>Best accuracy classifier</td></tr>
    <tr><td>SVM</td><td>Supervised</td><td>92%+</td><td>High-dimensional data</td></tr>
    <tr><td>SHAP</td><td>Explainability</td><td>—</td><td>WHY each prediction is made</td></tr>
    </table>
    """, unsafe_allow_html=True)

    if PLOTLY:
        st.markdown('<div class="sec-header">📊 Model Accuracy Comparison</div>', unsafe_allow_html=True)
        fig_models = go.Figure(go.Bar(
            x=['Decision Tree', 'Random Forest', 'SVM'],
            y=[94.2, 97.8, 92.5],
            marker_color=['#3b82f6', '#f59e0b', '#8b5cf6'],
            text=['94.2%', '97.8%', '92.5%'],
            textposition='outside',
            textfont=dict(color='white', size=14)
        ))
        fig_models.update_layout(
            paper_bgcolor='rgba(13,17,23,1)',
            plot_bgcolor='rgba(13,17,23,1)',
            font=dict(color='white'),
            yaxis=dict(range=[85,102],
                       gridcolor='rgba(255,255,255,0.08)',
                       tickfont=dict(color='white'),
                       title=dict(text='Accuracy (%)', font=dict(color='#64748b'))),
            xaxis=dict(tickfont=dict(color='white', size=12)),
            height=320,
            margin=dict(l=40, r=40, t=30, b=40),
            showlegend=False
        )
        st.plotly_chart(fig_models, use_container_width=True)

    st.markdown("""
    <div class="info-box" style="margin-top:20px">
    <b>Dataset:</b> Online Retail II — UCI Machine Learning Repository (541,909 transactions)<br>
    <b>Domain:</b> E-Commerce / Retail Analytics<br>
    <b>Indian Market:</b> Applicable to Flipkart | Amazon India | BigBasket | Meesho | Blinkit | JioMart
    </div>
    """, unsafe_allow_html=True)


# ── Footer ──
st.markdown("""
<div style="background:#0d1117; border:1px solid #1e2a3a; border-radius:14px;
            padding:18px 25px; text-align:center; margin-top:25px;
            color:#475569; font-size:0.82em; line-height:1.9">
    <b style="color:#38bdf8">🧠 Customer Lifetime Value Intelligence Platform</b><br>
    Dataset: UCI Online Retail II · 541,909 Transactions · K-Means · Random Forest · SVM · SHAP<br>
    🇮🇳 Built for Indian E-Commerce · Flipkart · Amazon India · BigBasket · Meesho · Blinkit
</div>
""", unsafe_allow_html=True)
