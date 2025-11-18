import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------
# LOAD DATA & MODELS (cached for speed)
# ---------------------------------------------------------------
@st.cache_data
def load_all_data():
    df_full = pd.read_csv("C:/Users/sreeb/Documents/Data Science/Swiggy Restaurent Recomendation/cleaned_data_full_v2.csv")       # display columns
    df_encoded = pd.read_csv("C:/Users/sreeb/Documents/Data Science/Swiggy Restaurent Recomendation/encoded_data_v2.csv")    # ML feature matrix

    with open("C:/Users/sreeb/Documents/Data Science/Swiggy Restaurent Recomendation/encoder_v2.pkl", "rb") as f:
        enc_data = pickle.load(f)

    with open("C:/Users/sreeb/Documents/Data Science/Swiggy Restaurent Recomendation/kmeans_model_v2.pkl", "rb") as f:
        model = pickle.load(f)

    return df_full, df_encoded, enc_data, model


# ---------------------------------------------------------------
# RECOMMENDATION FUNCTION
# ---------------------------------------------------------------
def recommend_restaurants(city, cuisine, rating, cost, top_n=5):

    df_full, df_encoded, enc, model = load_all_data()

    encoder = enc["ordinal_encoder"]
    scaler = enc["scaler"]
    all_cols = enc["columns"]
    cat_cols = enc["categorical_cols"]

    # --------------------------------------------
    # Build user input row
    # --------------------------------------------
    user_df = pd.DataFrame([{
        "rating": rating,
        "rating_count": df_full["rating_count"].median(),
        "cost": cost,
        "city": city,
        "cuisine": cuisine
    }])

    # Ordinal Encode (safe fallback)
    try:
        user_df[cat_cols] = encoder.transform(user_df[cat_cols])
    except:
        user_df[cat_cols] = -1

    # Scale
    user_scaled = scaler.transform(user_df[all_cols])
    user_scaled = np.nan_to_num(user_scaled)

    # --------------------------------------------
    # Predict cluster
    # --------------------------------------------
    cluster_num = model.predict(user_scaled)[0]

    # rows belonging to this cluster
    cluster_indices = np.where(model.labels_ == cluster_num)[0]
    cluster_features = df_encoded.iloc[cluster_indices].fillna(0)

    # --------------------------------------------
    # Cosine Similarity
    # --------------------------------------------
    sims = cosine_similarity(user_scaled, cluster_features)[0]
    best_positions = sims.argsort()[::-1][:top_n]
    selected_indices = cluster_indices[best_positions]

    # Return matching restaurants from full dataset
    return df_full.iloc[selected_indices].reset_index(drop=True)


# ---------------------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------------------
st.set_page_config(page_title="Swiggy Restaurant Recommendation", layout="wide")
st.title("🍽️ Swiggy Restaurant Recommendation System")
st.write("Personalized restaurant recommendations based on your preferences.")

st.markdown("---")

# Load datasets for dropdowns
df_full, _, _, _ = load_all_data()

# Ensure proper dtype (fixes sorting errors)
df_full["city"] = df_full["city"].astype(str)
df_full["cuisine"] = df_full["cuisine"].astype(str)


# ---------------------------------------------------------------
# FORM UI
# ---------------------------------------------------------------
with st.form("recommend_form"):
    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox(
            "Select City",
            sorted(df_full["city"].astype(str).unique())
        )
        rating = st.slider("Minimum Rating", 1.0, 5.0, 4.0, step=0.1)

    with col2:
        cost = st.slider("Average Cost (₹)", 50, 1000, 200, step=50)
        cuisine = st.selectbox(
            "Preferred Cuisine",
            sorted(df_full["cuisine"].astype(str).unique())
        )

    submitted = st.form_submit_button("🔍 Get Recommendations")


# ---------------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------------
if submitted:
    with st.spinner("Finding the best matching restaurants..."):
        recommendations = recommend_restaurants(city, cuisine, rating, cost, top_n=5)

    st.markdown("## 🎯 Top Recommendations")
    st.markdown("---")

    # Display each restaurant as a “card”
    for _, row in recommendations.iterrows():
        with st.container():
            st.subheader(f"🍴 {row.get('name','Unnamed Restaurant')}")
            st.write(f"📍 **Address:** {row.get('address','Not Available')}")
            st.write(f"⭐ **Rating:** {row.get('rating','N/A')} ({int(row.get('rating_count',0))} ratings)")
            st.write(f"💰 **Cost for Two:** ₹{int(row.get('cost',0))}")
            st.write(f"🍽️ **Cuisine:** {row.get('cuisine','N/A')}")
            if "link" in row and pd.notna(row["link"]):
                st.markdown(f"[🔗 View on Swiggy]({row['link']})")
            st.markdown("---")
