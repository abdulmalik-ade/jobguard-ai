import re
import html
import joblib
import numpy as np
from typing import List, Dict, Any

RED_FLAG_RULES = [
    {
        "id": "upfront_payment",
        "label": "Upfront Payment / Fee Request",
        "weight": 0.45,
        "pattern": r"\b(application fee|training fee|processing fee|form fee|medical fee|uniform fee|registration fee|activation fee|slot fee|data capturing fee|pay to apply|pay before|deposit|courier charge)\b",
        "advice": "Never pay for job forms, medicals, training, uniforms, or 'slots'—legitimate employers do not charge applicants."
    },
    {
        "id": "sensitive_data",
        "label": "Sensitive Banking / Identity Harvesting (BVN/NIN/OTP)",
        "weight": 0.50,
        "pattern": r"\b(bvn|bank verification number|nin|national identification number|atm pin|card cvv|otp|bank password|account login)\b",
        "advice": "Never share your BVN, NIN, or banking credentials during a job application or screening stage."
    },
    {
        "id": "whatsapp_telegram_redirect",
        "label": "Unofficial Messaging Channel (WhatsApp / Telegram)",
        "weight": 0.25,
        "pattern": r"\b(whatsapp|wa\.me|telegram|t\.me|dm on whatsapp|chat us on whatsapp|message this number)\b",
        "advice": "Verify whether the company actually conducts hiring via WhatsApp/Telegram by checking its official website independently."
    },
    {
        "id": "free_email_domain",
        "label": "Personal / Free Email Used for Official Hiring",
        "weight": 0.25,
        "pattern": r"[a-zA-Z0-9._%+-]+@(gmail\.com|yahoo\.com|yahoo\.co\.uk|hotmail\.com|outlook\.com)\b",
        "advice": "Confirm the recruiter's email uses the company's official corporate or .gov.ng domain rather than a free Gmail/Yahoo account."
    },
    {
        "id": "no_interview_urgency",
        "label": "Artificial Urgency or Instant Offer Without Interview",
        "weight": 0.30,
        "pattern": r"\b(no interview|instant offer|direct employment|special quota|protocol list|limited slots|pay today|within 2 hours|urgent slot|add your name)\b",
        "advice": "Treat claims of 'no interview', 'special quotas', or urgent payment deadlines as high-probability scam tactics."
    },
    {
        "id": "unrealistic_easy_money",
        "label": "Unrealistic Pay for Minimal / No-Experience Work",
        "weight": 0.25,
        "pattern": r"\b(earn daily|instant payout|no experience needed|copy[- ]paste|click work|task scam|work 1 hour daily|earn ₦?\d{3},?\d{3} weekly)\b",
        "advice": "Cross-check the offered salary against standard market rates for the role and required qualifications."
    }
]

def clean_text_for_inference(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " [URL] ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

class JobGuardPredictor:
    def __init__(self, model_path: str = "jobguard_pipeline.joblib"):
        self.pipeline = joblib.load(model_path)
        self.vectorizer = self.pipeline.named_steps["tfidf"]
        calibrated_clf = self.pipeline.named_steps["clf"]
        coefs = [c.estimator.coef_[0] for c in calibrated_clf.calibrated_classifiers_]
        self.avg_coef = np.mean(coefs, axis=0)
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())

    def _get_top_ml_signals(self, cleaned_text: str, ml_prob: float, top_k: int = 5) -> List[str]:
        if ml_prob < 0.30:
            return []
        vec = self.vectorizer.transform([cleaned_text])
        nz_indices = vec.nonzero()[1]
        if len(nz_indices) == 0:
            return []
        contributions = vec.data * self.avg_coef[nz_indices]
        fraud_mask = contributions > 0.03
        if not np.any(fraud_mask):
            return []
        fraud_indices = nz_indices[fraud_mask]
        fraud_scores = contributions[fraud_mask]
        top_order = np.argsort(fraud_scores)[::-1][:top_k]
        return self.feature_names[fraud_indices[top_order]].tolist()

    def predict(self, raw_text: str) -> Dict[str, Any]:
        cleaned = clean_text_for_inference(raw_text)
        ml_prob = float(self.pipeline.predict_proba([cleaned])[0][1])

        lower_raw = raw_text.lower()
        triggered_rules = []
        rule_boost = 0.0
        for rule in RED_FLAG_RULES:
            if re.search(rule["pattern"], lower_raw):
                triggered_rules.append(rule)
                rule_boost += rule["weight"]

        rule_boost = min(rule_boost, 0.65)
        final_score = min(1.0, round(0.70 * ml_prob + 0.30 * min(1.0, ml_prob + rule_boost), 4))
        if rule_boost >= 0.45:
            final_score = max(final_score, 0.78)

        if final_score >= 0.65:
            risk_level = "High Risk"
        elif final_score >= 0.32:
            risk_level = "Suspicious"
        else:
            risk_level = "Likely Legitimate"

        ml_signals = self._get_top_ml_signals(cleaned, ml_prob=ml_prob, top_k=5)

        recommendations = [
            "Verify the organization independently via its official website or CAC registry (search.cac.gov.ng) rather than links in the message.",
            "Confirm the role appears on the employer's official careers portal before sharing personal documents."
        ]
        for r in triggered_rules:
            if r["advice"] not in recommendations:
                recommendations.append(r["advice"])

        return {
            "risk_level": risk_level,
            "risk_score_pct": round(final_score * 100, 1),
            "ml_probability_pct": round(ml_prob * 100, 1),
            "triggered_indicators": [r["label"] for r in triggered_rules],
            "ml_keywords": ml_signals,
            "recommendations": recommendations,
        }
