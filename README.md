# Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

An end-to-end retail analytics project featuring RFM-based customer segmentation (KMeans, Hierarchical, DBSCAN) and item-based collaborative filtering product recommendations, deployed as an interactive Streamlit web application.

## Project Structure

```text
shopper_spectrum/
├── shopper_spectrum_analysis.ipynb   # Data cleaning, EDA, RFM clustering, collaborative filtering & model export
├── app.py                            # Streamlit web application (Product Recommendation & Customer Segmentation)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation and setup guide
└── online_retail.csv                 # Dataset (download from Google Drive and place here)
```

## Setup & Execution Guide

### 1. Download the Dataset
Download `online_retail.csv` from the project Google Drive link and place it in the project root directory alongside `shopper_spectrum_analysis.ipynb`.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Jupyter Notebook
Open and run all cells in `shopper_spectrum_analysis.ipynb`:
```bash
jupyter notebook shopper_spectrum_analysis.ipynb
```
Running the notebook will:
- Clean the transaction data (drop missing `CustomerID`, exclude cancelled `'C'` invoices, filter `Quantity > 0` and `UnitPrice > 0`).
- Generate all EDA plots, Elbow & Silhouette evaluations, 3D RFM cluster plots, and the product similarity heatmap.
- Export the model artifacts needed by Streamlit:
  - `kmeans_model.pkl`
  - `scaler.pkl`
  - `cluster_labels.json`
  - `product_recommendations.pkl`

### 4. Launch the Streamlit Web App
Once the model artifacts are generated in the same directory:
```bash
streamlit run app.py
```

## App Modules
1. **Product Recommendation**: Enter a product name (e.g., `WHITE HANGING HEART T-LIGHT HOLDER`) and click **Get Recommendations** to view the top 5 similar products ranked by cosine similarity.
2. **Customer Segmentation**: Enter **Recency** (days), **Frequency** (purchases), and **Monetary** (total spend), then click **Predict Cluster** to classify the customer as **High-Value**, **Regular**, **Occasional**, or **At-Risk**.
