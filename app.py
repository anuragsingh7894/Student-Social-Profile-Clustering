"""Interactive Streamlit dashboard for student social-profile clustering."""

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from train_model import MODEL_PATH, StudentFeaturePreprocessor  # noqa: F401 (needed to load joblib class)


st.set_page_config(page_title="Student Interest Segments", page_icon="🎓", layout="wide")


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
st.title("🎓 Student Social Profile Clustering")
st.caption("Explore interest-based student segments, cohort patterns, and assign new profiles.")

if bundle is None:
    st.warning("Model artifact not found. Train it first with `python train_model.py`.")
    st.stop()

profile = bundle["profile"].copy()
profile.index.name = "cluster"
profile = profile.reset_index()
interest_means = bundle["interest_means"]
trend = bundle["trend"]

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Students used for training", f"{bundle['dataset_rows']:,}")
metric2.metric("Interest/network features", len(bundle["feature_columns"]))
metric3.metric("Segments", len(profile))

tab_overview, tab_segments, tab_assign = st.tabs(["Overview", "Segment insights", "Assign a student"])

with tab_overview:
    st.subheader("Segment overview")
    left, right = st.columns(2)
    with left:
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": profile},
                "xAxis": {"type": "category", "name": "Segment"},
                "yAxis": {"type": "value", "name": "Students (%)"},
                "series": [{"type": "bar", "name": "Student share", "encode": {"x": "cluster", "y": "share_pct", "tooltip": ["cluster", "students", "share_pct"]}}],
            },
            alt="Segment 0 contains the largest share of students; hover to inspect segment sizes.",
            height=340,
        )
    with right:
        trend_wide = trend.pivot(index="gradyear", columns="cluster", values="share").reset_index()
        trend_wide.columns = ["gradyear"] + [f"Segment {int(c)}" for c in trend_wide.columns[1:]]
        st.echarts_chart(
            {
                "legend": {"top": 8},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": trend_wide},
                "xAxis": {"type": "category", "name": "Graduation year"},
                "yAxis": {"type": "value", "name": "Share within cohort", "axisLabel": {"formatter": "percent"}},
                "series": [
                    {"type": "line", "name": column, "showSymbol": True, "encode": {"x": "gradyear", "y": column}}
                    for column in trend_wide.columns[1:]
                ],
            },
            alt="The chart compares each segment's share within graduation cohorts from 2006 through 2009.",
            height=340,
        )
    st.markdown("**How to read this:** Cohort lines are normalized within each graduation year. Hover over marks for exact counts or shares.")

with tab_segments:
    st.subheader("Demographic and interest profiles")
    display_profile = profile.copy()
    display_profile["mean_age"] = display_profile["mean_age"].round(1)
    display_profile["female_pct"] = display_profile["female_pct"].round(1)
    display_profile["share_pct"] = display_profile["share_pct"].round(1)
    st.dataframe(display_profile, hide_index=True, alt="Student count, average age, reported female share, and population share for each segment.")

    long_interest = interest_means.rename_axis("cluster").reset_index().melt(
        id_vars="cluster", var_name="interest", value_name="mean_count"
    )
    long_interest["rank"] = long_interest.groupby("cluster")["mean_count"].rank(
        method="first", ascending=False
    )
    long_interest = long_interest[long_interest["rank"] <= 5]
    interest_chart = alt.Chart(long_interest).mark_bar().encode(
        x=alt.X("mean_count:Q", title="Mean mentions per student"),
        y=alt.Y("interest:N", sort="-x", title="Interest"),
        color=alt.Color("cluster:N", title="Segment"),
        tooltip=["cluster:O", "interest:N", alt.Tooltip("mean_count:Q", format=".2f")],
    ).properties(height=150).facet(row=alt.Row("cluster:N", title="Segment"), columns=1).interactive()
    st.altair_chart(interest_chart, alt="The five most frequently mentioned interests in each student segment.")
    st.info("Gender percentages use only records labeled F or M. 'Unknown' gender values are retained for model-independent profiling and not counted in that denominator.")

with tab_assign:
    st.subheader("Assign a new student profile")
    st.write("Enter interest/network counts below. Leave unspecified features at zero; age and gender are optional profile details and do not affect segment assignment.")
    with st.form("student_profile"):
        friends = st.number_input("Number of friends", min_value=0, max_value=10000, value=20, step=1)
        age = st.number_input("Age (optional, for display only)", min_value=0.0, max_value=120.0, value=18.0, step=0.5)
        gender = st.selectbox("Gender (optional, for display only)", ["Unknown", "F", "M"])
        interest_columns = [c for c in bundle["interest_columns"] if c in bundle["feature_columns"]]
        chosen_interests = st.multiselect("Select interests to add", interest_columns)
        counts = {}
        if chosen_interests:
            fields = st.columns(min(3, len(chosen_interests)))
            for i, interest in enumerate(chosen_interests):
                with fields[i % len(fields)]:
                    counts[interest] = st.number_input(
                        f"{interest} count", min_value=0, max_value=1000, value=1, step=1, key=f"count_{interest}"
                    )
        submitted = st.form_submit_button("Find segment", type="primary")

    if submitted:
        record = {feature: 0 for feature in bundle["feature_columns"]}
        if "NumberOffriends" in record:
            record["NumberOffriends"] = friends
        record.update(counts)
        predicted = int(bundle["pipeline"].predict(pd.DataFrame([record]))[0])
        row = profile.loc[profile["cluster"] == predicted].iloc[0]
        st.success(f"This profile is assigned to Segment {predicted}.")
        a, b, c = st.columns(3)
        a.metric("Segment size", f"{int(row.students):,}")
        b.metric("Share of students", f"{row.share_pct:.1f}%")
        c.metric("Average age in segment", f"{row.mean_age:.1f}")
        st.write("**Common interests:** " + ", ".join(bundle["top_interests"].get(predicted, [])))
        st.caption(f"Entered profile details: age {age:g}, gender {gender}. These are shown for context only and were not used to form segments.")

with st.expander("Method and limitations"):
    st.markdown(
        "The model imputes numeric values using training medians, preserves gender missingness as `Unknown`, "
        "applies skew/outlier handling, log transforms, standard scaling, then assigns profiles with a four-cluster K-Means model. "
        "Clusters describe similarity in the available coded interests and friend count; they are exploratory groups, "
        "not labels of ability, identity, or future behavior. The dataset is a historical snapshot, so cohort comparisons "
        "are descriptive rather than proof of change over time."
    )
