import streamlit as st
from predictor import JobGuardPredictor

st.set_page_config(
    page_title="JobGuard AI — Recruitment Scam Detector",
    page_icon="🛡️",
    layout="wide"
)

SAMPLES = {
    "Nigerian Slot / Fee Scam": (
        "URGENT 2026 FEDERAL CIVIL SERVICE SLOT! Limited slots available for direct employment, "
        "no interview required. Send your CV and NIN to federalrecruitmentdesk@gmail.com or chat us on "
        "WhatsApp +2348000000000. Applicants must pay a ₦15,000 processing and medical fee today to secure their slot."
    ),
    "Remote / Data Entry Scam": (
        "Data Entry Clerk - Work From Home! Earn $3,500 weekly typing simple forms from home. "
        "No experience needed, instant offer! Contact hiring manager via Telegram for immediate start."
    ),
    "Legitimate Tech Role": (
        "Backend Software Engineer (Python/Django) - Lagos, Nigeria (Hybrid). "
        "Paystack is looking for an experienced Backend Engineer to build reliable payment APIs. "
        "Requirements: 3+ years with Python, PostgreSQL, and REST APIs. Apply via our official careers portal."
    ),
}

@st.cache_resource
def load_predictor():
    return JobGuardPredictor("jobguard_pipeline.joblib")

st.title("🛡️ JobGuard AI")
st.caption("Hybrid Fake Job & Recruitment Scam Detector (TF-IDF Calibrated LinearSVC + Domain Red-Flag Engine)")

if "job_text" not in st.session_state:
    st.session_state.job_text = ""

st.markdown("**Try a sample message:**")
c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
with c1:
    if st.button("🚨 Slot / Fee Scam", use_container_width=True):
        st.session_state.job_text = SAMPLES["Nigerian Slot / Fee Scam"]
with c2:
    if st.button("⚠️ Remote Scam", use_container_width=True):
        st.session_state.job_text = SAMPLES["Remote / Data Entry Scam"]
with c3:
    if st.button("✅ Legitimate Role", use_container_width=True):
        st.session_state.job_text = SAMPLES["Legitimate Tech Role"]
with c4:
    if st.button("🧹 Clear", use_container_width=True):
        st.session_state.job_text = ""

job_input = st.text_area(
    "Paste a job advert, recruitment email, or WhatsApp/SMS message:",
    height=180,
    key="job_text",
    placeholder="Paste the full job posting or recruiter message here..."
)

analyze_clicked = st.button("🔍 Analyze Job Posting", type="primary", use_container_width=True)

if analyze_clicked:
    if not job_input.strip():
        st.warning("Please paste a job advertisement or click one of the sample buttons above.")
    else:
        predictor = load_predictor()
        result = predictor.predict(job_input)

        st.divider()
        level = result["risk_level"]
        if level == "High Risk":
            st.error(f"### 🚨 {level} — Overall Risk Score: {result['risk_score_pct']}%")
        elif level == "Suspicious":
            st.warning(f"### ⚠️ {level} — Overall Risk Score: {result['risk_score_pct']}%")
        else:
            st.success(f"### ✅ {level} — Overall Risk Score: {result['risk_score_pct']}%")

        m1, m2, m3 = st.columns(3)
        m1.metric("Combined Risk Score", f"{result['risk_score_pct']}%")
        m2.metric("ML Classifier Fraud Prob.", f"{result['ml_probability_pct']}%")
        m3.metric("Red Flags Triggered", len(result["triggered_indicators"]))

        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("🚩 Risk Indicators & Explanation")
            if result["triggered_indicators"]:
                for ind in result["triggered_indicators"]:
                    st.markdown(f"- **{ind}**")
            else:
                st.markdown("- No explicit heuristic red flags detected.")

            if result["ml_keywords"]:
                st.markdown("**Top ML Fraud-Associated Terms:** " + ", ".join(f"`{k}`" for k in result["ml_keywords"]))

        with right_col:
            st.subheader("🛡️ Safety Recommendations")
            for rec in result["recommendations"]:
                st.markdown(f"- {rec}")

with st.expander("ℹ️ Dataset & Model Limitations"):
    st.markdown(
        "- **Historical Bias & Imbalance:** Primary training data includes EMSCAD (2012–2014, ~4.8% fraud rate, unclear original licence), "
        "augmented with deduplicated internship and scam datasets (~6.8% combined fraud rate).\n"
        "- **Hybrid Safeguard:** Heuristic rules address modern tactics (WhatsApp/Telegram redirects, upfront fees, NIN/BVN requests) "
        "that historical datasets alone may miss.\n"
        "- **Disclaimer:** JobGuard AI is a decision-support tool, not a guarantee of authenticity."
    )
