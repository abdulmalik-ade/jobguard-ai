# 🛡️ JobGuard AI — Fake Job & Recruitment Scam Detector

JobGuard AI evaluates pasted job adverts, recruitment emails, and WhatsApp/SMS messages to flag potential recruitment scams and explain why. It combines a calibrated text classifier with domain-specific red-flag rules tailored to modern and Nigerian recruitment tactics.

> **Live Demo:** `https://jobguard-ai-95kh.onrender.com/`  
> **Portfolio:** `https://abdulmalik-ade.github.io`

---

## Features

- **Three-Tier Risk Assessment:** Classifies postings into **Likely Legitimate**, **Suspicious**, or **High Risk** with a combined risk score and ML probability.
- **Hybrid Detection Engine:**
  - **ML Layer:** TF-IDF (`1–2` n-grams, up to `20,000` features, sublinear TF) paired with a `CalibratedClassifierCV` (`LinearSVC`) model.
  - **Heuristic Red-Flag Layer:** Checks for upfront payment/fee requests, BVN/NIN/OTP harvesting, WhatsApp/Telegram redirects, free personal email domains (`@gmail.com`, `@yahoo.com`, etc.) used for official hiring, artificial urgency/no-interview claims, and unrealistic pay lures.
- **Explainability & Safety Guidance:** Highlights top fraud-associated n-grams (by multiplying TF-IDF weights against averaged linear coefficients across calibrated folds) alongside practical verification steps.
- **One-Click Sample Presets:** Includes sample inputs for a Nigerian slot/fee scam, a remote work-from-home scam, and a legitimate tech job posting.

---

## Datasets & Limitations

- **Training Sources (Deduplicated, 35,240 unique rows; ~6.8% positive class):**
  - **EMSCAD** (`fake_job_postings.csv`): 17,880 postings (17,014 legitimate, 866 fraudulent) collected between 2012 and 2014.
  - **Internship Job Scam Dataset** (`agnialf/Internship-Job-Scam-Dataset`): filtered to `legitimate` and `fraudulent` entries.
  - **ScamShield Scam Detection Data** (`Him1304/scamshield-scam-detection-data`).
- **Important Caveats:** EMSCAD is historical (2012–2014), heavily imbalanced, and lacks a clearly established formal dataset licence. Rule heuristics help cover modern local tactics (such as fake slots, NIN/BVN requests, and WhatsApp redirects), but JobGuard AI is a decision-support tool rather than a guarantee of authenticity.

---

## Project Structure

```text
jobguard-ai/
├── app.py                  # Streamlit web interface
├── predictor.py            # Hybrid ML + rule-based scoring and explanations
├── jobguard_pipeline.joblib # Saved TF-IDF + Calibrated LinearSVC pipeline
├── requirements.txt        # Python dependencies
└── README.md
