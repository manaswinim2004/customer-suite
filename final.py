import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Customer Analytics Suite",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# Load Models
# -------------------------------

churn_model = tf.keras.models.load_model("model.h5")

with open("kmeans.pkl", "rb") as file:
    kmeans = pickle.load(file)

# -------------------------------
# Load Encoders
# -------------------------------

with open("label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open("onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)

# -------------------------------
# Load Scalers
# -------------------------------

with open("scaler_churn.pkl", "rb") as file:
    churn_scaler = pickle.load(file)

with open("scaler_segmentation.pkl", "rb") as file:
    segmentation_scaler = pickle.load(file)

# -------------------------------
# Sidebar
# -------------------------------

st.sidebar.title("📊 Customer Analytics Suite")

page = st.sidebar.radio(
    "Choose Module",
    [
        "Customer Churn Prediction",
        "Customer Segmentation"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    Developed using

    • TensorFlow ANN

    • KMeans Clustering

    • Streamlit

    • Scikit-Learn
    """
)

# ======================================================
# Shared Inputs
# ======================================================

st.title(page)

col1, col2 = st.columns(2)

with col1:

    geography = st.selectbox(
        "Geography",
        onehot_encoder_geo.categories_[0]
    )

    gender = st.selectbox(
        "Gender",
        label_encoder_gender.classes_
    )

    credit_score = st.number_input(
        "Credit Score",
        300,
        900,
        650
    )

    age = st.slider(
        "Age",
        18,
        92,
        35
    )

    tenure = st.slider(
        "Tenure",
        0,
        10,
        5
    )

with col2:

    balance = st.number_input(
        "Balance",
        value=50000.0
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        value=100000.0
    )

    num_of_products = st.slider(
        "Number of Products",
        1,
        4,
        2
    )

    has_cr_card = st.selectbox(
        "Has Credit Card",
        [0, 1]
    )

    is_active_member = st.selectbox(
        "Is Active Member",
        [0, 1]
    )

# ======================================================
# Prepare Input
# ======================================================

input_df = pd.DataFrame({

    "CreditScore":[credit_score],

    "Gender":[
        label_encoder_gender.transform([gender])[0]
    ],

    "Age":[age],

    "Tenure":[tenure],

    "Balance":[balance],

    "NumOfProducts":[num_of_products],

    "HasCrCard":[has_cr_card],

    "IsActiveMember":[is_active_member],

    "EstimatedSalary":[estimated_salary]

})

geo_encoded = onehot_encoder_geo.transform(
    [[geography]]
).toarray()

geo_df = pd.DataFrame(

    geo_encoded,

    columns=onehot_encoder_geo.get_feature_names_out(
        ["Geography"]
    )

)

input_df = pd.concat(
    [
        input_df.reset_index(drop=True),
        geo_df
    ],
    axis=1
)
# ======================================================
# CUSTOMER CHURN PREDICTION
# ======================================================

if page == "Customer Churn Prediction":

    st.markdown("## 🧠 Predict Customer Churn")

    input_scaled = churn_scaler.transform(input_df)

    prediction = churn_model.predict(input_scaled, verbose=0)

    probability = float(prediction[0][0])

    st.markdown("---")

    st.metric(
        label="Churn Probability",
        value=f"{probability*100:.2f}%"
    )

    st.progress(probability)

    st.markdown("---")

    if probability >= 0.5:

        st.error("⚠️ Customer is likely to churn.")

        st.subheader("Recommended Business Actions")

        st.write("• Offer personalized discounts")
        st.write("• Contact customer through relationship manager")
        st.write("• Provide loyalty rewards")
        st.write("• Recommend premium banking services")

    else:

        st.success("✅ Customer is likely to stay.")

        st.subheader("Recommended Business Actions")

        st.write("• Continue regular engagement")
        st.write("• Recommend cross-selling opportunities")
        st.write("• Encourage long-term investment products")

    st.markdown("---")

    with st.expander("Prediction Details"):

        st.write("Model : Artificial Neural Network (ANN)")
        st.write("Accuracy : 86.1%")
        st.write("ROC-AUC : 0.855")
        st.write("Dataset : Bank Customer Churn Modelling")
        st.write("Features Used : 12")
# ======================================================
# CUSTOMER SEGMENTATION
# ======================================================

elif page == "Customer Segmentation":

    st.markdown("## 👥 Customer Segmentation")

    input_scaled = segmentation_scaler.transform(input_df)

    cluster = kmeans.predict(input_scaled)[0]

    cluster_names = {
        0: "🟢 Stable Customer",
        1: "🔵 Loyal Customer",
        2: "🔴 Premium High-Risk Customer"
    }

    st.success(f"### {cluster_names[cluster]}")

    if cluster == 0:

        st.info("""
### Stable Customer

**Characteristics**
- Moderate account balance
- Low churn tendency
- Regular banking activity

**Recommended Actions**
- Maintain regular customer engagement
- Offer personalized banking services
- Promote savings and investment products
        """)

    elif cluster == 1:

        st.info("""
### Loyal Customer

**Characteristics**
- Consistent banking behaviour
- Lowest churn tendency
- Long-term customer relationship

**Recommended Actions**
- Reward loyalty with exclusive benefits
- Recommend premium products
- Encourage referrals and upgrades
        """)

    else:

        st.warning("""
### Premium High-Risk Customer

**Characteristics**
- High account balance
- Higher churn tendency
- High-value customer

**Recommended Actions**
- Prioritize for retention campaigns
- Assign dedicated relationship manager
- Offer personalized financial products
- Provide loyalty incentives
        """)

    st.markdown("---")

    with st.expander("Model Information"):

        st.write("Algorithm : K-Means Clustering")
        st.write("Optimal Clusters : 3")
        st.write("Selection Method : Elbow Method + Silhouette Analysis")
        st.write("Silhouette Score : 0.203")
        st.write("Dataset : Bank Customer Churn Modelling")