import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA


class DiabetesAnalysis:
    def __init__(self):
        self.df = None
        self.features = None
        self.scaler = StandardScaler()
        self.regression_model = None
        self.classification_model = None
        self.kmeans_model = None
        self.feature_scaler = None

    def load_data(self):
        try:
            self.df = pd.read_csv('diabetes_binary_health_indicators_BRFSS2015.csv')
            st.success("Dataset loaded successfully")
        except FileNotFoundError:
            st.error(
                "Dataset file not found. Please ensure 'diabetes_binary_health_indicators_BRFSS2015.csv' is in the same directory.")
            return False

        self.preprocess_data()
        return True

    def preprocess_data(self):
        self.features = [
            'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker',
            'Stroke', 'HeartDiseaseorAttack', 'PhysActivity',
            'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare',
            'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth',
            'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
        ]

        self.df = self.df.dropna()
        st.write(f"Dataset: {self.df.shape[0]} samples, {self.df.shape[1]} features")
        st.write(f"Diabetes Prevalence: {self.df['Diabetes_binary'].mean():.2%}")

    def train_models(self):
        X = self.df[self.features]
        y_reg = self.df['PhysHlth']
        y_clf = self.df['Diabetes_binary']

        X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
            X, y_reg, y_clf, test_size=0.3, random_state=42, stratify=y_clf
        )

        self.feature_scaler = StandardScaler()
        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        X_test_scaled = self.feature_scaler.transform(X_test)

        self.regression_model = LinearRegression()
        self.regression_model.fit(X_train, y_reg_train)

        self.classification_model = GaussianNB()
        self.classification_model.fit(X_train_scaled, y_clf_train)

        self.kmeans_model = KMeans(n_clusters=4, random_state=42, n_init=10)
        self.kmeans_model.fit(X_train_scaled)

        y_reg_pred = self.regression_model.predict(X_test)
        y_clf_pred = self.classification_model.predict(X_test_scaled)

        r2 = r2_score(y_reg_test, y_reg_pred)
        accuracy = accuracy_score(y_clf_test, y_clf_pred)

        return r2, accuracy

    def predict_new_data(self, input_data):
        input_df = pd.DataFrame([input_data])

        regression_pred = self.regression_model.predict(input_df)[0]

        input_scaled = self.feature_scaler.transform(input_df)
        classification_pred = self.classification_model.predict(input_scaled)[0]
        classification_proba = self.classification_model.predict_proba(input_scaled)[0]

        cluster_pred = self.kmeans_model.predict(input_scaled)[0]

        return {
            'regression': regression_pred,
            'classification': classification_pred,
            'classification_proba': classification_proba,
            'cluster': cluster_pred
        }


def main():
    st.set_page_config(page_title="Diabetes Analysis System", layout="wide")
    st.title("Diabetes Health Analysis System")

    analyzer = DiabetesAnalysis()

    if not analyzer.load_data():
        return

    st.sidebar.header("System Controls")

    if st.sidebar.button("Train All Models"):
        with st.spinner("Training models..."):
            r2, accuracy = analyzer.train_models()
            st.session_state.models_trained = True
            st.session_state.r2_score = r2
            st.session_state.accuracy_score = accuracy
            st.success("All models trained successfully!")

    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False

    if st.session_state.models_trained:
        st.sidebar.success("Models are trained and ready")
        st.sidebar.metric("Regression R²", f"{st.session_state.r2_score:.3f}")
        st.sidebar.metric("Classification Accuracy", f"{st.session_state.accuracy_score:.3f}")

    tab1, tab2, tab3, tab4 = st.tabs(["Data Overview", "Model Analysis", "New Prediction", "Results Summary"])

    with tab1:
        st.header("Dataset Overview")
        st.dataframe(analyzer.df.head(10))

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Diabetes Distribution")
            fig = px.pie(analyzer.df, names='Diabetes_binary',
                         title='Diabetes vs Non-Diabetes Distribution')
            st.plotly_chart(fig)

        with col2:
            st.subheader("Age Distribution")
            fig = px.histogram(analyzer.df, x='Age', title='Age Distribution')
            st.plotly_chart(fig)

    with tab2:
        st.header("Model Performance Analysis")

        if st.session_state.models_trained:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Multiple Regression")
                st.metric("R² Score", f"{st.session_state.r2_score:.3f}")

                coefficients = pd.DataFrame({
                    'Feature': analyzer.features,
                    'Coefficient': analyzer.regression_model.coef_
                }).sort_values('Coefficient', key=abs, ascending=False)

                st.write("Feature Coefficients:")
                st.dataframe(coefficients.head(10))

            with col2:
                st.subheader("Naive Bayes Classifier")
                st.metric("Accuracy", f"{st.session_state.accuracy_score:.3f}")

                st.subheader("K-means Clustering")
                st.write("4 patient risk clusters identified")

                cluster_features = ['HighBP', 'HighChol', 'BMI', 'GenHlth', 'PhysHlth', 'MentHlth', 'Age']
                X_cluster = analyzer.df[cluster_features]
                X_cluster_scaled = StandardScaler().fit_transform(X_cluster)

                kmeans_cluster = KMeans(n_clusters=4, random_state=42, n_init=10)
                clusters = kmeans_cluster.fit_predict(X_cluster_scaled)
                analyzer.df['Cluster'] = clusters

                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X_cluster_scaled)

                analyzer.df['PCA1'] = X_pca[:, 0]
                analyzer.df['PCA2'] = X_pca[:, 1]

                fig = px.scatter(analyzer.df, x='PCA1', y='PCA2', color='Cluster',
                                 title='Patient Risk Clusters',
                                 labels={'Cluster': 'Risk Group'})
                st.plotly_chart(fig)
        else:
            st.warning("Please train models first using the sidebar button.")

    with tab3:
        st.header("New Patient Prediction")

        if not st.session_state.models_trained:
            st.warning("Please train models first to enable predictions.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Patient Information")
                high_bp = st.selectbox("High Blood Pressure", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                high_chol = st.selectbox("High Cholesterol", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                chol_check = st.selectbox("Cholesterol Check in Last 5 Years", [0, 1],
                                          format_func=lambda x: "No" if x == 0 else "Yes")
                bmi = st.slider("BMI", 15.0, 50.0, 25.0)
                smoker = st.selectbox("Smoker", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                stroke = st.selectbox("History of Stroke", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                heart_disease = st.selectbox("Heart Disease or Attack", [0, 1],
                                             format_func=lambda x: "No" if x == 0 else "Yes")
                phys_activity = st.selectbox("Physical Activity", [0, 1],
                                             format_func=lambda x: "No" if x == 0 else "Yes")
                fruits = st.selectbox("Consumes Fruit Daily", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                veggies = st.selectbox("Consumes Vegetables Daily", [0, 1],
                                       format_func=lambda x: "No" if x == 0 else "Yes")

            with col2:
                st.subheader("Additional Information")
                alcohol = st.selectbox("Heavy Alcohol Consumption", [0, 1],
                                       format_func=lambda x: "No" if x == 0 else "Yes")
                healthcare = st.selectbox("Has Healthcare", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                no_doc_cost = st.selectbox("Could Not See Doctor Due to Cost", [0, 1],
                                           format_func=lambda x: "No" if x == 0 else "Yes")
                gen_health = st.slider("General Health (1=Excellent, 5=Poor)", 1, 5, 3)
                ment_health = st.slider("Days of Poor Mental Health (Past 30 days)", 0, 30, 5)
                phys_health = st.slider("Days of Poor Physical Health (Past 30 days)", 0, 30, 5)
                diff_walk = st.selectbox("Difficulty Walking", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
                sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
                age = st.slider("Age Category (1=18-24, 13=80+)", 1, 13, 5)
                education = st.slider("Education Level (1=No School, 6=College Grad)", 1, 6, 3)
                income = st.slider("Income Level (1=Low, 8=High)", 1, 8, 4)

            if st.button("Predict Health Outcomes", type="primary"):
                input_data = {
                    'HighBP': high_bp, 'HighChol': high_chol, 'CholCheck': chol_check,
                    'BMI': bmi, 'Smoker': smoker, 'Stroke': stroke,
                    'HeartDiseaseorAttack': heart_disease, 'PhysActivity': phys_activity,
                    'Fruits': fruits, 'Veggies': veggies, 'HvyAlcoholConsump': alcohol,
                    'AnyHealthcare': healthcare, 'NoDocbcCost': no_doc_cost,
                    'GenHlth': gen_health, 'MentHlth': ment_health, 'PhysHlth': phys_health,
                    'DiffWalk': diff_walk, 'Sex': sex, 'Age': age,
                    'Education': education, 'Income': income
                }

                predictions = analyzer.predict_new_data(input_data)

                st.subheader("Prediction Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Predicted Physical Health Days", f"{predictions['regression']:.1f}")
                    st.write("Multiple Regression Result")

                with col2:
                    diabetes_status = "Diabetes" if predictions['classification'] == 1 else "No Diabetes"
                    diabetes_prob = predictions['classification_proba'][1] * 100
                    st.metric("Diabetes Prediction", diabetes_status, f"{diabetes_prob:.1f}% probability")
                    st.write("Naive Bayes Result")

                with col3:
                    risk_levels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk", 3: "Very High Risk"}
                    st.metric("Risk Cluster", risk_levels[predictions['cluster']])
                    st.write("K-means Clustering Result")

                st.info("""
                **Interpretation Guide:**
                - **Physical Health Days**: Predicted number of days with poor physical health
                - **Diabetes Prediction**: Likelihood of diabetes diagnosis  
                - **Risk Cluster**: Overall health risk profile based on similar patients
                """)

    with tab4:
        st.header("Results Summary")

        if st.session_state.models_trained:
            st.subheader("Algorithm Performance Summary")

            summary_data = {
                'Algorithm': ['Multiple Linear Regression', 'Naive Bayes', 'K-means Clustering'],
                'Task': ['Predict Physical Health Days', 'Diabetes Classification', 'Patient Segmentation'],
                'Performance': [f'R² = {st.session_state.r2_score:.3f}',
                                f'Accuracy = {st.session_state.accuracy_score:.3f}',
                                '4 Risk Clusters'],
                'Strengths': ['Interpretable coefficients', 'Fast training', 'Unsupervised grouping'],
                'Limitations': ['Linear assumptions', 'Feature independence', 'Cluster interpretation']
            }

            st.table(pd.DataFrame(summary_data))

            st.subheader("Key Findings")
            st.write("""
            1. **Multiple Regression** effectively predicts physical health impact based on patient characteristics
            2. **Naive Bayes** provides quick diabetes risk assessment  
            3. **K-means** identifies distinct patient risk profiles for targeted interventions
            4. The system demonstrates practical application of multiple ML algorithms on healthcare data
            """)
        else:
            st.warning("Train models to see performance summary")


if __name__ == "__main__":
    main()