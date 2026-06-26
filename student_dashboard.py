"""
Student Performance Analytics System - Interactive Dashboard
================================================================
Run with:  streamlit run student_dashboard.py

Make sure student_performance_clean.csv is in the same folder as this script.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                              classification_report, silhouette_score)

# -------------------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analytics System",
    page_icon="🎓",
    layout="wide"
)

# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("student_performance_clean.csv")


@st.cache_data
def prepare_data(raw_df):
    df = raw_df.copy()
    df["Gender_enc"] = LabelEncoder().fit_transform(df["Gender"])
    df["ParentalSupport_enc"] = LabelEncoder().fit_transform(df["ParentalSupport"])
    df["OnlineClasses_enc"] = df["OnlineClassesTaken"].astype(int)
    df["PassFail_enc"] = LabelEncoder().fit_transform(df["PassFail"])     # Fail=0, Pass=1
    df["DropoutRisk_enc"] = LabelEncoder().fit_transform(df["DropoutRisk"])  # No=0, Yes=1
    return df


try:
    raw_df = load_data()
except FileNotFoundError:
    st.error("Could not find 'student_performance_clean.csv'. Place it in the same folder as this script.")
    st.stop()

df = prepare_data(raw_df)

# -------------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------------
st.sidebar.title("🎓 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Overview", "📈 Linear Regression", "✅ Logistic Regression",
     "👥 KNN", "🌳 Decision Tree", "🌲 Random Forest",
     "🧩 K-Means", "📉 PCA"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Summary**")
st.sidebar.write(f"Total Students: {len(df)}")
st.sidebar.write(f"Pass Rate: {(df['PassFail']=='Pass').mean():.1%}")
st.sidebar.write(f"Dropout Risk Rate: {(df['DropoutRisk']=='Yes').mean():.1%}")

# -------------------------------------------------------------------
# PAGE: OVERVIEW
# -------------------------------------------------------------------
if page == "🏠 Overview":
    st.title("🎓 Student Performance Analytics System")
    st.subheader("Problem Statement")
    st.write(
        "Predict student academic success and recommend personalized learning paths "
        "using machine learning models trained on study habits, attendance, parental "
        "support, and prior academic performance."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", len(df))
    col2.metric("Avg. Final Grade", f"{df['FinalGrade'].mean():.1f}")
    col3.metric("Pass Rate", f"{(df['PassFail']=='Pass').mean():.1%}")
    col4.metric("Dropout Risk Rate", f"{(df['DropoutRisk']=='Yes').mean():.1%}")

    st.markdown("---")
    st.subheader("Algorithms Used")
    algo_table = pd.DataFrame({
        "Algorithm": ["Linear Regression", "Logistic Regression", "KNN",
                      "Decision Tree", "Random Forest", "K-Means", "PCA"],
        "Purpose": ["Marks prediction", "Pass/Fail prediction",
                    "Similar student retrieval", "Academic performance analysis",
                    "Dropout prediction", "Student grouping",
                    "Feature reduction"]
    })
    st.table(algo_table)

    st.markdown("---")
    st.subheader("Sample Data")
    st.dataframe(raw_df.head(15))

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df["FinalGrade"], bins=20, color="steelblue", edgecolor="white")
        ax.set_title("Distribution of Final Grades")
        ax.set_xlabel("Grade")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 4))
        df["PassFail"].value_counts().plot(kind="bar", ax=ax, color=["seagreen", "indianred"])
        ax.set_title("Pass vs Fail Count")
        st.pyplot(fig)

# -------------------------------------------------------------------
# PAGE: LINEAR REGRESSION
# -------------------------------------------------------------------
elif page == "📈 Linear Regression":
    st.title("📈 Linear Regression — Marks Prediction")
    st.write("Predicts a student's **final grade** from study habits and background factors.")

    features_lr = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade",
                   "ExtracurricularActivities", "OnlineClasses_enc", "ParentalSupport_enc"]
    X = df[features_lr]
    y = df["FinalGrade"]

    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    col1, col2 = st.columns(2)
    col1.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")
    col2.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.5, color="steelblue")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax.set_xlabel("Actual Grade")
    ax.set_ylabel("Predicted Grade")
    ax.set_title("Actual vs Predicted Final Grade")
    st.pyplot(fig)

    st.subheader("Feature Coefficients")
    coef_df = pd.DataFrame({"Feature": features_lr, "Coefficient": model.coef_})
    st.bar_chart(coef_df.set_index("Feature"))

    st.markdown("##### Try a Prediction")
    c1, c2, c3, c4 = st.columns(4)
    study_in = c1.number_input("Study hours/week", 0.0, 40.0, 15.0)
    att_in = c2.number_input("Attendance %", 0.0, 100.0, 85.0)
    prev_in = c3.number_input("Previous grade", 0.0, 100.0, 78.0)
    extra_in = c4.number_input("Extracurricular activities", 0, 5, 1)
    pred_input = pd.DataFrame([[study_in, att_in, prev_in, extra_in,
                                 df["OnlineClasses_enc"].mode()[0],
                                 df["ParentalSupport_enc"].mode()[0]]], columns=features_lr)
    st.success(f"Predicted Final Grade: {model.predict(pred_input)[0]:.1f} / 100")

# -------------------------------------------------------------------
# PAGE: LOGISTIC REGRESSION
# -------------------------------------------------------------------
elif page == "✅ Logistic Regression":
    st.title("✅ Logistic Regression — Pass/Fail Prediction")
    st.write("Predicts whether a student will **Pass or Fail** based on academic and behavioral factors.")

    features_log = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade",
                    "ExtracurricularActivities", "OnlineClasses_enc", "ParentalSupport_enc"]
    X = df[features_log]
    y = df["PassFail_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    col2.metric("Actual Pass Rate (test set)", f"{y_test.mean():.2%}")

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=["Fail", "Pass"],
                                    output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y_proba[y_test == 1], bins=20, alpha=0.6, label="Pass", color="seagreen")
    ax.hist(y_proba[y_test == 0], bins=20, alpha=0.6, label="Fail", color="indianred")
    ax.set_xlabel("Predicted Pass Probability")
    ax.set_ylabel("Count")
    ax.legend()
    ax.set_title("Predicted Probability Distribution")
    st.pyplot(fig)

# -------------------------------------------------------------------
# PAGE: KNN
# -------------------------------------------------------------------
elif page == "👥 KNN":
    st.title("👥 K-Nearest Neighbors — Similar Student Retrieval")
    st.write("Finds students with similar academic profiles — useful for peer-group learning recommendations.")

    features_knn = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade", "ExtracurricularActivities"]
    X_students = df[features_knn]
    X_scaled = StandardScaler().fit_transform(X_students)

    selected_student = st.selectbox("Select a Student ID", df["StudentID"].tolist())
    k = st.slider("Number of similar students (k)", 3, 15, 5)

    nn_model = NearestNeighbors(n_neighbors=k + 1)
    nn_model.fit(X_scaled)

    idx = df.index[df["StudentID"] == selected_student][0]
    distances, indices = nn_model.kneighbors([X_scaled[idx]])

    similar_students = df.iloc[indices[0][1:]].copy()
    similar_students["distance"] = distances[0][1:]
    st.subheader(f"Students most similar to Student {selected_student}")
    st.dataframe(similar_students[["StudentID", "Name", "StudyHoursPerWeek", "AttendanceRate",
                                    "PreviousGrade", "FinalGrade", "PassFail",
                                    "distance"]].reset_index(drop=True))

    st.markdown("---")
    st.subheader("KNN Classifier: Predict Pass/Fail")
    X = X_students
    y = df["PassFail_enc"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    st.metric("Classifier Accuracy", f"{acc:.3f}")

# -------------------------------------------------------------------
# PAGE: DECISION TREE
# -------------------------------------------------------------------
elif page == "🌳 Decision Tree":
    st.title("🌳 Decision Tree — Academic Performance Analysis")
    st.write("Analyzes which factors most strongly determine whether a student passes or fails.")

    features_dt = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade",
                    "ExtracurricularActivities", "OnlineClasses_enc", "ParentalSupport_enc"]
    X = df[features_dt]
    y = df["PassFail_enc"]

    max_depth = st.slider("Max Tree Depth", 2, 10, 4)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    st.metric("Accuracy", f"{acc:.3f}")

    st.subheader("Feature Importance")
    imp_df = pd.DataFrame({"Feature": features_dt, "Importance": model.feature_importances_})
    st.bar_chart(imp_df.set_index("Feature"))

    st.subheader("Tree Visualization")
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(model, feature_names=features_dt, class_names=["Fail", "Pass"],
              filled=True, fontsize=8, ax=ax)
    st.pyplot(fig)

# -------------------------------------------------------------------
# PAGE: RANDOM FOREST
# -------------------------------------------------------------------
elif page == "🌲 Random Forest":
    st.title("🌲 Random Forest — Dropout Prediction")
    st.write("Predicts whether a student is at risk of dropping out.")

    features_rf = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade",
                   "ExtracurricularActivities", "ParentalSupport_enc", "OnlineClasses_enc"]
    X = df[features_rf]
    y = df["DropoutRisk_enc"]

    n_estimators = st.slider("Number of Trees", 50, 500, 200, 50)
    max_depth = st.slider("Max Depth", 2, 20, 8)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")

    st.subheader("Feature Importance")
    imp_df = pd.DataFrame({"Feature": features_rf, "Importance": model.feature_importances_})
    imp_df = imp_df.sort_values("Importance", ascending=False)
    st.bar_chart(imp_df.set_index("Feature"))

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, target_names=["No Dropout", "Dropout Risk"],
                                    output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).transpose().round(3))

# -------------------------------------------------------------------
# PAGE: K-MEANS
# -------------------------------------------------------------------
elif page == "🧩 K-Means":
    st.title("🧩 K-Means — Student Grouping")
    st.write("Groups students into clusters based on study habits and performance — useful for tailoring learning paths.")

    features_km = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade", "FinalGrade"]
    n_clusters = st.slider("Number of Groups (k)", 2, 8, 4)

    X_cluster = df[features_km]
    X_scaled = StandardScaler().fit_transform(X_cluster)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_temp = df.copy()
    df_temp["segment"] = model.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, df_temp["segment"])
    st.metric("Silhouette Score", f"{sil:.3f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(df_temp["StudyHoursPerWeek"], df_temp["FinalGrade"],
                          c=df_temp["segment"], cmap="viridis", alpha=0.7)
    ax.set_xlabel("Study Hours per Week")
    ax.set_ylabel("Final Grade")
    ax.set_title("Student Groups")
    plt.colorbar(scatter, ax=ax, label="Group")
    st.pyplot(fig)

    st.subheader("Group Profiles")
    st.dataframe(df_temp.groupby("segment")[features_km].mean().round(2))

    st.markdown("##### Suggested Learning Path per Group")
    for seg in sorted(df_temp["segment"].unique()):
        avg_grade = df_temp[df_temp["segment"] == seg]["FinalGrade"].mean()
        avg_study = df_temp[df_temp["segment"] == seg]["StudyHoursPerWeek"].mean()
        if avg_grade >= 85:
            advice = "Advanced track — enrichment & challenge material."
        elif avg_grade >= 70:
            advice = "Standard track — reinforce weak topics with practice."
        else:
            advice = "Remedial track — foundational concepts + mentoring."
        st.write(f"**Group {seg}** (avg grade {avg_grade:.1f}, avg study {avg_study:.1f} hrs/week): {advice}")

# -------------------------------------------------------------------
# PAGE: PCA
# -------------------------------------------------------------------
elif page == "📉 PCA":
    st.title("📉 PCA — Feature Reduction")
    st.write("Reduces multiple correlated academic/behavioral features into fewer principal components.")

    features_pca = ["StudyHoursPerWeek", "AttendanceRate", "PreviousGrade",
                     "ExtracurricularActivities", "Gender_enc", "ParentalSupport_enc",
                     "OnlineClasses_enc"]
    X = df[features_pca].dropna()
    X_scaled = StandardScaler().fit_transform(X)

    n_components = st.slider("Number of Components", 2, len(features_pca), 3)
    model = PCA(n_components=n_components)
    X_pca = model.fit_transform(X_scaled)

    st.subheader("Explained Variance Ratio")
    var_df = pd.DataFrame({
        "Component": [f"PC{i+1}" for i in range(n_components)],
        "Variance Explained": model.explained_variance_ratio_
    })
    st.bar_chart(var_df.set_index("Component"))
    st.write(f"**Total variance explained:** {model.explained_variance_ratio_.sum():.2%}")

    if n_components >= 2:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, color="purple")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("Data Projected onto First 2 Principal Components")
        st.pyplot(fig)

    st.subheader("Top Contributing Features per Component")
    for i, comp in enumerate(model.components_):
        top_idx = np.argsort(np.abs(comp))[::-1][:3]
        contrib = pd.DataFrame({
            "Feature": [features_pca[j] for j in top_idx],
            "Loading": [round(comp[j], 3) for j in top_idx]
        })
        st.write(f"**PC{i+1}**")
        st.dataframe(contrib, hide_index=True)
