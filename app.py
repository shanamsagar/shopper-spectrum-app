import json
import pickle
from pathlib import Path

import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Shopper Spectrum | E-Commerce Analytics",
    page_icon="🛒",
    layout="wide",
)

SEGMENT_DESCRIPTIONS = {
    "High-Value": "Regular, frequent, recent, and high-spending customers. Ideal for VIP loyalty rewards and early-access offers.",
    "Regular": "Steady purchasers with moderate frequency and spend. Great candidates for cross-sell and bundle promotions.",
    "Occasional": "Rare or infrequent buyers with lower spend. Engage with seasonal campaigns and personalized reminders.",
    "At-Risk": "Haven't purchased in a long time with low frequency and spend. Target with win-back discounts and re-engagement emails.",
}


@st.cache_resource
def load_artifacts():
    base = Path(".")
    kmeans_path = base / "kmeans_model.pkl"
    scaler_path = base / "scaler.pkl"
    labels_path = base / "cluster_labels.json"
    recs_path = base / "product_recommendations.pkl"

    missing = [
        p.name
        for p in (kmeans_path, scaler_path, labels_path, recs_path)
        if not p.exists()
    ]
    if missing:
        return None, f"Missing model artifact(s): {', '.join(missing)}. Run shopper_spectrum_analysis.ipynb first."

    with open(kmeans_path, "rb") as f:
        kmeans = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(labels_path, "r", encoding="utf-8") as f:
        raw_labels = json.load(f)
        cluster_labels = {int(k): v for k, v in raw_labels.items()}
    with open(recs_path, "rb") as f:
        recs_dict = pickle.load(f)

    return {
        "kmeans": kmeans,
        "scaler": scaler,
        "cluster_labels": cluster_labels,
        "recs_dict": recs_dict,
    }, None


st.title("🛒 Shopper Spectrum: E-Commerce Analytics")
st.caption("Customer Segmentation (RFM + KMeans) & Item-Based Collaborative Filtering Recommendations")

artifacts, error_msg = load_artifacts()
if error_msg:
    st.warning(error_msg)

tab_rec, tab_seg = st.tabs(["🎯 Product Recommendation", "👥 Customer Segmentation"])

with tab_rec:
    st.subheader("Product Recommendation Module")
    st.write("Enter a product name to find the top 5 similar products based on customer purchase history.")

    product_query = st.text_input(
        "Product Name",
        placeholder="e.g., WHITE HANGING HEART T-LIGHT HOLDER",
    )

    if st.button("Get Recommendations", type="primary"):
        if not artifacts:
            st.error("Model artifacts are not loaded yet.")
        elif not product_query.strip():
            st.warning("Please enter a product name.")
        else:
            recs_dict = artifacts["recs_dict"]
            query_clean = product_query.strip()

            matched_name = None
            if query_clean in recs_dict:
                matched_name = query_clean
            else:
                matches = [p for p in recs_dict if query_clean.lower() in p.lower()]
                if matches:
                    matched_name = matches[0]

            if not matched_name:
                st.error(f"No product matching '{query_clean}' was found in the catalog.")
            else:
                st.success(f"Showing top 5 recommendations for: **{matched_name}**")
                recs = recs_dict[matched_name]
                for idx, item in enumerate(recs, start=1):
                    with st.container(border=True):
                        col1, col2 = st.columns([4, 1])
                        col1.markdown(f"**{idx}. {item['product']}**")
                        col2.metric("Similarity", f"{item['similarity']:.2f}")

with tab_seg:
    st.subheader("Customer Segmentation Module")
    st.write("Enter a customer's RFM metrics to predict their segment.")

    col_r, col_f, col_m = st.columns(3)
    recency = col_r.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = col_f.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    monetary = col_m.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)

    if st.button("Predict Cluster", type="primary"):
        if not artifacts:
            st.error("Model artifacts are not loaded yet.")
        else:
            features = np.array([[recency, frequency, monetary]], dtype=float)
            scaled = artifacts["scaler"].transform(features)
            cluster_id = int(artifacts["kmeans"].predict(scaled)[0])
            segment = artifacts["cluster_labels"].get(cluster_id, f"Cluster {cluster_id}")

            st.success(f"Predicted Customer Segment: **{segment}**")
            if segment in SEGMENT_DESCRIPTIONS:
                st.info(SEGMENT_DESCRIPTIONS[segment])
