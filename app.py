
import streamlit as st
import pickle
import numpy as np

# --------------------------------
# Page Configuration
# --------------------------------
st.set_page_config(
    page_title="Banknote Authentication",
    page_icon="💵",
    layout="wide"
)

# --------------------------------
# Load Model and Scaler
# --------------------------------
@st.cache_resource
def load_model():
    with open("banknote_model.pkl", "rb") as file:
        saved_data = pickle.load(file)

    return saved_data["model"], saved_data["scaler"]


try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------
# Header
# --------------------------------
st.title("💵 Banknote Authentication System")

st.write(
    "A Machine Learning application that predicts whether "
    "a banknote is Genuine or Forged using the K-Nearest "
    "Neighbors (KNN) algorithm."
)

st.divider()


# --------------------------------
# Navigation Tabs
# --------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Home",
    "📖 About Project",
    "📊 Feature Guide",
    "🔍 Predict Banknote",
    "🧪 Example Predictions"
])


# --------------------------------
# TAB 1: HOME
# --------------------------------
with tab1:

    st.header("Welcome to Banknote Authentication")

    st.write("""
    This application uses Machine Learning to identify
    whether a banknote is genuine or forged.

    It analyzes four numerical measurements extracted
    from images of banknotes.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "1,372")
    col2.metric("Input Features", "4")
    col3.metric("Algorithm", "KNN")

    st.subheader("What can you do here?")

    st.markdown("""
    - Learn about the Banknote Authentication project.
    - Understand the four input features.
    - Enter measurements and predict a banknote.
    - Explore example predictions.
    """)

    st.info(
        "Start with the About Project and Feature Guide tabs "
        "to understand how the application works."
    )


# --------------------------------
# TAB 2: ABOUT PROJECT
# --------------------------------
with tab2:

    st.header("📖 About the Project")

    st.subheader("Project Overview")

    st.write("""
    Banknote Authentication is a Machine Learning project
    designed to classify banknotes as Genuine or Forged.

    The system uses four statistical measurements obtained
    from images of banknotes. These measurements are given
    to a K-Nearest Neighbors (KNN) classification model.
    """)

    st.subheader("What is KNN?")

    st.write("""
    K-Nearest Neighbors is a supervised Machine Learning
    algorithm.

    It compares a new data point with existing data points
    and finds the nearest neighbors.

    The majority class among those neighbors determines
    the prediction.
    """)

    st.subheader("How does this project work?")

    st.markdown("""
    1. Collect banknote image measurements.
    2. Prepare and preprocess the dataset.
    3. Split the data into training and testing sets.
    4. Scale the input features using StandardScaler.
    5. Train the KNN classification model.
    6. Compare different K values.
    7. Evaluate the model.
    8. Predict whether a banknote is genuine or forged.
    """)

    st.subheader("Target Classes")

    col1, col2 = st.columns(2)

    with col1:
        st.success("0 — Genuine Banknote")

    with col2:
        st.error("1 — Forged Banknote")

    st.subheader("Technologies Used")

    st.write("""
    Python | Pandas | NumPy | Matplotlib |
    Seaborn | Scikit-learn | Streamlit
    """)


# --------------------------------
# TAB 3: FEATURE GUIDE
# --------------------------------
with tab3:

    st.header("📊 Understanding the Four Features")

    st.write("""
    The dataset contains four statistical measurements.
    These measurements are extracted from images after
    applying a Wavelet Transform.
    """)

    with st.expander("1. Variance", expanded=True):

        st.write("""
        **Simple meaning:**

        Variance tells us how much the image values differ
        from their average value.

        - Low variance: Values are closer to the average.
        - High variance: Values are more spread out.

        **In this project:** It represents the variance
        of the wavelet-transformed banknote image.
        """)

    with st.expander("2. Skewness"):

        st.write("""
        **Simple meaning:**

        Skewness tells us whether the distribution of values
        is balanced or tilted to one side.

        - Zero: Approximately symmetrical distribution.
        - Positive: Distribution has a longer right tail.
        - Negative: Distribution has a longer left tail.

        **In this project:** It describes the skewness
        of the wavelet-transformed image values.
        """)

    with st.expander("3. Curtosis (Kurtosis)"):

        st.write("""
        **Simple meaning:**

        Kurtosis describes the tail heaviness of a
        distribution compared with a normal distribution.

        - Higher kurtosis: Heavier tails.
        - Lower kurtosis: Lighter tails.

        **In this project:** It describes the kurtosis
        of the wavelet-transformed image values.

        Note: The dataset column is named 'curtosis'.
        """)

    with st.expander("4. Entropy"):

        st.write("""
        **Simple meaning:**

        Entropy measures uncertainty or randomness
        in a set of values.

        - Higher entropy: More uncertainty.
        - Lower entropy: Less uncertainty.

        **In this project:** It represents the entropy
        of the wavelet-transformed banknote image.
        """)

    st.info(
        "Important: These four measurements are numerical "
        "image features. They are not direct measurements "
        "of the physical banknote."
    )


# --------------------------------
# TAB 4: PREDICT BANKNOTE
# --------------------------------
with tab4:

    st.header("🔍 Banknote Prediction")

    st.write(
        "Enter the four statistical measurements "
        "to classify a banknote."
    )

    col1, col2 = st.columns(2)

    with col1:
        variance = st.number_input(
            "Variance",
            value=0.0,
            format="%.5f"
        )

        skewness = st.number_input(
            "Skewness",
            value=0.0,
            format="%.5f"
        )

    with col2:
        curtosis = st.number_input(
            "Curtosis",
            value=0.0,
            format="%.5f"
        )

        entropy = st.number_input(
            "Entropy",
            value=0.0,
            format="%.5f"
        )

    if st.button("🔍 Predict Banknote", use_container_width=True):

        input_data = np.array([[
            variance,
            skewness,
            curtosis,
            entropy
        ]])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]

        st.subheader("Prediction Result")

        if prediction == 0:
            st.success("✅ Genuine Banknote")
            st.write(
                "The model classifies this banknote as Genuine."
            )
        else:
            st.error("⚠️ Forged Banknote")
            st.write(
                "The model classifies this banknote as Forged."
            )

        st.caption(
            "This is a machine learning prediction, "
            "not a guarantee of authenticity."
        )


# --------------------------------
# TAB 5: EXAMPLE PREDICTIONS
# --------------------------------
with tab5:

    st.header("🧪 Example Predictions")

    st.write(
        "Explore sample measurements and see how "
        "the trained KNN model classifies them."
    )

    examples = [
        {
            "name": "Example 1",
            "values": [3.6216, 8.6661, -2.8073, -0.44699]
        },
        {
            "name": "Example 2",
            "values": [4.5459, 8.1674, -2.4586, -1.4621]
        },
        {
            "name": "Example 3",
            "values": [-1.3971, 3.3191, -1.3927, -1.9948]
        }
    ]

    for example in examples:

        values = np.array([example["values"]])

        scaled_values = scaler.transform(values)

        prediction = model.predict(scaled_values)[0]

        with st.container(border=True):

            st.subheader(example["name"])

            col1, col2 = st.columns(2)

            with col1:
                st.write(f"**Variance:** {example['values'][0]}")
                st.write(f"**Skewness:** {example['values'][1]}")

            with col2:
                st.write(f"**Curtosis:** {example['values'][2]}")
                st.write(f"**Entropy:** {example['values'][3]}")

            if prediction == 0:
                st.success("Prediction: Genuine Banknote")
            else:
                st.error("Prediction: Forged Banknote")


# --------------------------------
# FOOTER
# --------------------------------
st.divider()

st.caption(
    "Banknote Authentication | Machine Learning with KNN | "
    "Developed by Raja Mohan Reddy V."
)
