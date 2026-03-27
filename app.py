import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import geopandas as gpd
from wordcloud import WordCloud
from collections import Counter
import os


# Configuration
matplotlib.use("Agg")
st.set_page_config(
    page_title="GATEWAYS-2025 Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Custom CSS for premium look
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #0a3d12 0%, #82e88a 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(10, 61, 18, 0.35);
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; }
    .main-header p  { color: #c8e6c9; margin: 0.3rem 0 0 0; font-size: 1rem; }

    /* KPI cards */
    .kpi-card {
        background: linear-gradient(135deg, #f1fdf2 0%, #b9f0be 100%);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        transition: transform 0.2s;
    }
    .kpi-card:hover { transform: translateY(-2px); }
    .kpi-card h2 { color: #0a3d12; margin: 0; font-size: 1.8rem; }
    .kpi-card p  { color: #555; margin: 0.2rem 0 0 0; font-size: 0.85rem; }

    /* Section headers */
    .section-header {
        border-left: 4px solid #1b7a20;
        padding-left: 12px;
        margin: 1.5rem 0 1rem 0;
        font-size: 1.2rem;
        font-weight: 600;
        color: white;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a3d12 0%, #82e88a 100%);
    }
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stSelectbox label {
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)


# Data Loading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_data():
    csv_path = os.path.join(BASE_DIR, "C5-FestDataset - fest_dataset.csv")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df

@st.cache_data
def load_shapefile():
    shp_path = os.path.join(BASE_DIR, "india_shp", "India_State_Boundary.shp")
    gdf = gpd.read_file(shp_path)
    return gdf

df = load_data()
gdf = load_shapefile()


# State name mapping  (dataset → shapefile)
# Detect the state‑name column in the shapefile
state_col = None
for col in gdf.columns:
    if col.lower() in ("state_name", "name", "st_nm", "state", "nam", "state_nam"):
        state_col = col
        break
if state_col is None:
    for col in gdf.columns:
        if gdf[col].dtype == object and col.lower() != "geometry":
            state_col = col
            break

STATE_MAP = {
    "Tamil Nadu": "Tamil Nadu",
    "Kerala": "Kerala",
    "Karnataka": "Karnataka",
    "Telangana": "Telangana",
    "Maharashtra": "Maharashtra",
    "Gujarat": "Gujarat",
    "Rajasthan": "Rajasthan",
    "Uttar Pradesh": "Uttar Pradesh",
    "Delhi": "NCT of Delhi",
    "Delhi": "Delhi",
}


# Helper — color palette

PALETTE = ["#0a3d12", "#145218", "#1b6b20", "#228b22", "#2eab2e",
           "#4dcc55", "#72e07a", "#99eda0", "#c0f5c3", "#e8fde9"]

def get_palette(n):
    return (PALETTE * ((n // len(PALETTE)) + 1))[:n]


# Sidebar Navigation
st.sidebar.markdown("## GATEWAYS-2025")
page = st.sidebar.radio(
    "Navigate",
    ["Participation Trends", "Feedback & Ratings", "Interactive Dashboard"],
    label_visibility="collapsed",
)

# PAGE 1 — Participation Trends

if page == "Participation Trends":
    st.markdown(
        '<div class="main-header"><h1>Participation Trends</h1>'
        '<p>Event-wise, College-wise &amp; State-wise analysis of GATEWAYS-2025</p></div>',
        unsafe_allow_html=True,
    )

    #State-wise India Map
    st.markdown('<div class="section-header">State-wise Participants - India Map</div>', unsafe_allow_html=True)

    state_counts = df["State"].value_counts().reset_index()
    state_counts.columns = ["State", "Participants"]

    # Try to merge with shapefile
    merged = gdf.copy()
    # Attempt direct merge on the detected state column
    merged = merged.merge(state_counts, left_on=state_col, right_on="State", how="left")
    # If no matches, try a normalised merge
    if merged["Participants"].notna().sum() == 0:
        merged = gdf.copy()
        merged["_norm"] = merged[state_col].str.strip().str.lower()
        state_counts["_norm"] = state_counts["State"].str.strip().str.lower()
        merged = merged.merge(state_counts[["_norm", "Participants"]], on="_norm", how="left")
        merged.drop(columns=["_norm"], inplace=True)
        state_counts.drop(columns=["_norm"], inplace=True)
    # Also try mapping Delhi <-> NCT of Delhi
    if merged["Participants"].isna().any():
        delhi_count = state_counts.loc[state_counts["State"] == "Delhi", "Participants"]
        if not delhi_count.empty:
            mask = merged[state_col].str.contains("Delhi", case=False, na=False)
            merged.loc[mask & merged["Participants"].isna(), "Participants"] = delhi_count.values[0]

    merged["Participants"] = merged["Participants"].fillna(0)

    fig_map, ax_map = plt.subplots(1, 1, figsize=(10, 10))
    merged.plot(
        column="Participants",
        cmap="YlOrRd",
        linewidth=0.5,
        ax=ax_map,
        edgecolor="0.5",
        legend=True,
        legend_kwds={"label": "Number of Participants", "orientation": "horizontal", "shrink": 0.6, "pad": 0.02},
        missing_kwds={"color": "lightgrey"},
    )
    # Annotate states with counts > 0
    for _, row in merged.iterrows():
        if row["Participants"] > 0:
            centroid = row.geometry.centroid
            ax_map.annotate(
                f'{row[state_col]}\n{int(row["Participants"])}',
                xy=(centroid.x, centroid.y),
                ha="center", va="center",
                fontsize=6.5, fontweight="bold",
                color="#222",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0),
            )
    ax_map.set_title("State-wise Participation across India", fontsize=14, fontweight="bold", pad=10)
    ax_map.axis("off")
    fig_map.patch.set_facecolor("#fafafa")
    st.pyplot(fig_map)

    #State-wise bar chart
    st.markdown('<div class="section-header">State-wise Participant Count</div>', unsafe_allow_html=True)
    state_sorted = state_counts.sort_values("Participants", ascending=True)
    fig_sb, ax_sb = plt.subplots(figsize=(8, 4))
    colors = get_palette(len(state_sorted))
    ax_sb.barh(state_sorted["State"], state_sorted["Participants"], color=colors)
    for i, v in enumerate(state_sorted["Participants"]):
        ax_sb.text(v + 0.3, i, str(v), va="center", fontsize=9, fontweight="bold")
    ax_sb.set_xlabel("Number of Participants")
    ax_sb.set_title("Participants per State", fontweight="bold")
    ax_sb.spines[["top", "right"]].set_visible(False)
    fig_sb.tight_layout()
    st.pyplot(fig_sb)

    # Event-wise and College-wise
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Event-wise Participation</div>', unsafe_allow_html=True)
        event_counts = df["Event Name"].value_counts()
        fig_e, ax_e = plt.subplots(figsize=(6, 4))
        bars = ax_e.bar(event_counts.index, event_counts.values, color=get_palette(len(event_counts)))
        ax_e.set_ylabel("Participants")
        ax_e.set_title("Participants per Event", fontweight="bold")
        ax_e.set_xticklabels(event_counts.index, rotation=35, ha="right", fontsize=8)
        for bar, val in zip(bars, event_counts.values):
            ax_e.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                      str(val), ha="center", fontsize=8, fontweight="bold")
        ax_e.spines[["top", "right"]].set_visible(False)
        fig_e.tight_layout()
        st.pyplot(fig_e)

    with col2:
        st.markdown('<div class="section-header">College-wise Participation</div>', unsafe_allow_html=True)
        college_counts = df["College"].value_counts().sort_values(ascending=True)
        fig_c, ax_c = plt.subplots(figsize=(6, 4))
        ax_c.barh(college_counts.index, college_counts.values, color=get_palette(len(college_counts)))
        for i, v in enumerate(college_counts.values):
            ax_c.text(v + 0.2, i, str(v), va="center", fontsize=8, fontweight="bold")
        ax_c.set_xlabel("Participants")
        ax_c.set_title("Participants per College", fontweight="bold")
        ax_c.spines[["top", "right"]].set_visible(False)
        fig_c.tight_layout()
        st.pyplot(fig_c)

    # Event Type distribution
    st.markdown('<div class="section-header">Event Type Distribution</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns([1, 2])
    type_counts = df["Event Type"].value_counts()
    with col_a:
        fig_pie, ax_pie = plt.subplots(figsize=(4, 4))
        wedges, texts, autotexts = ax_pie.pie(
            type_counts.values, labels=type_counts.index,
            autopct="%1.1f%%", startangle=140,
            colors=["#2e7d32", "#81c784"],
            textprops={"fontsize": 10},
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        for t in autotexts:
            t.set_fontweight("bold")
        ax_pie.set_title("Individual vs Group Events", fontweight="bold")
        fig_pie.tight_layout()
        st.pyplot(fig_pie)
    with col_b:
        type_event = df.groupby(["Event Name", "Event Type"]).size().unstack(fill_value=0)
        fig_te, ax_te = plt.subplots(figsize=(7, 4))
        type_event.plot(kind="bar", ax=ax_te, color=["#2e7d32", "#81c784"])
        ax_te.set_ylabel("Count")
        ax_te.set_title("Event Type Breakdown per Event", fontweight="bold")
        ax_te.set_xticklabels(type_event.index, rotation=35, ha="right", fontsize=8)
        ax_te.legend(title="Type")
        ax_te.spines[["top", "right"]].set_visible(False)
        fig_te.tight_layout()
        st.pyplot(fig_te)



# PAGE 2 — Feedback & Ratings Analysis

elif page == "Feedback & Ratings":
    st.markdown(
        '<div class="main-header"><h1>Feedback &amp; Ratings Analysis</h1>'
        '<p>Understanding participant sentiment and satisfaction</p></div>',
        unsafe_allow_html=True,
    )

    #Overall Rating Distribution
    st.markdown('<div class="section-header">Overall Rating Distribution</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        rating_counts = df["Rating"].value_counts().sort_index()
        fig_r, ax_r = plt.subplots(figsize=(5, 4))
        colors_r = ["#f5576c", "#fa709a", "#fee140", "#43e97b", "#667eea"]
        bars_r = ax_r.bar(rating_counts.index.astype(str), rating_counts.values, color=colors_r[:len(rating_counts)])
        for bar, val in zip(bars_r, rating_counts.values):
            ax_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                      str(val), ha="center", fontweight="bold")
        ax_r.set_xlabel("Rating")
        ax_r.set_ylabel("Number of Participants")
        ax_r.set_title("Rating Distribution", fontweight="bold")
        ax_r.spines[["top", "right"]].set_visible(False)
        fig_r.tight_layout()
        st.pyplot(fig_r)

    with col2:
        avg_rating = df["Rating"].mean()
        rating_pct = df["Rating"].value_counts(normalize=True).sort_index() * 100
        st.markdown(f"""
        <div class="kpi-card" style="margin-top:1rem;">
            <h2>{avg_rating:.2f} / 5</h2>
            <p>Average Rating</p>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("**Rating Breakdown:**")
        for r in sorted(df["Rating"].unique()):
            pct = rating_pct.get(r, 0)
            st.progress(pct / 100, text=f"{r} - {pct:.1f}% ({rating_counts.get(r, 0)} participants)")

    #Event-wise Avg Rating
    st.markdown('<div class="section-header">Event-wise Average Rating</div>', unsafe_allow_html=True)
    event_avg = df.groupby("Event Name")["Rating"].mean().sort_values(ascending=True)
    fig_ea, ax_ea = plt.subplots(figsize=(8, 4))
    bar_colors = get_palette(len(event_avg))
    ax_ea.barh(event_avg.index, event_avg.values, color=bar_colors)
    for i, v in enumerate(event_avg.values):
        ax_ea.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9, fontweight="bold")
    ax_ea.set_xlabel("Average Rating")
    ax_ea.set_title("Average Rating per Event", fontweight="bold")
    ax_ea.set_xlim(0, 5.5)
    ax_ea.spines[["top", "right"]].set_visible(False)
    fig_ea.tight_layout()
    st.pyplot(fig_ea)

    #College-wise Avg Rating
    st.markdown('<div class="section-header">College-wise Average Rating</div>', unsafe_allow_html=True)
    college_avg = df.groupby("College")["Rating"].mean().sort_values(ascending=True)
    fig_ca, ax_ca = plt.subplots(figsize=(8, 5))
    ax_ca.barh(college_avg.index, college_avg.values, color=get_palette(len(college_avg)))
    for i, v in enumerate(college_avg.values):
        ax_ca.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8, fontweight="bold")
    ax_ca.set_xlabel("Average Rating")
    ax_ca.set_title("Average Rating per College", fontweight="bold")
    ax_ca.set_xlim(0, 5.5)
    ax_ca.spines[["top", "right"]].set_visible(False)
    fig_ca.tight_layout()
    st.pyplot(fig_ca)

    #Rating vs Event heatmap
    st.markdown('<div class="section-header">Rating x Event Heatmap</div>', unsafe_allow_html=True)
    pivot = df.pivot_table(index="Event Name", columns="Rating", values="Student Name", aggfunc="count", fill_value=0)
    fig_hm, ax_hm = plt.subplots(figsize=(8, 4))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", linewidths=0.5, ax=ax_hm)
    ax_hm.set_title("Participant Count: Event × Rating", fontweight="bold")
    ax_hm.set_ylabel("")
    fig_hm.tight_layout()
    st.pyplot(fig_hm)

    #  Word Cloud
    st.markdown('<div class="section-header">Feedback Word Cloud</div>', unsafe_allow_html=True)
    all_feedback = " ".join(df["Feedback on Fest"].dropna().astype(str))
    wc = WordCloud(
        width=900, height=400,
        background_color="white",
        colormap="cool",
        max_words=100,
        contour_width=2,
        contour_color="#2e7d32",
    ).generate(all_feedback)
    fig_wc, ax_wc = plt.subplots(figsize=(10, 4))
    ax_wc.imshow(wc, interpolation="bilinear")
    ax_wc.axis("off")
    ax_wc.set_title("Most Frequent Words in Participant Feedback", fontweight="bold", fontsize=13)
    fig_wc.tight_layout()
    st.pyplot(fig_wc)

    #Top Feedback Phrases
    st.markdown('<div class="section-header">Top Feedback Phrases</div>', unsafe_allow_html=True)
    phrase_counts = df["Feedback on Fest"].value_counts().head(10).sort_values(ascending=True)
    fig_ph, ax_ph = plt.subplots(figsize=(8, 4))
    ax_ph.barh(phrase_counts.index, phrase_counts.values, color=get_palette(len(phrase_counts)))
    for i, v in enumerate(phrase_counts.values):
        ax_ph.text(v + 0.2, i, str(v), va="center", fontweight="bold", fontsize=9)
    ax_ph.set_xlabel("Frequency")
    ax_ph.set_title("Most Common Feedback Phrases", fontweight="bold")
    ax_ph.spines[["top", "right"]].set_visible(False)
    fig_ph.tight_layout()
    st.pyplot(fig_ph)

    # Feedback Sentiment Categorisation
    st.markdown('<div class="section-header">Feedback Sentiment Categories</div>', unsafe_allow_html=True)
    positive_kw = ["excellent", "good", "creative", "engaging", "informative", "fun", "well", "interesting", "practical"]
    neutral_kw = ["challenging", "useful"]
    negative_kw = ["improvement", "needs"]

    def classify(text):
        t = str(text).lower()
        if any(w in t for w in negative_kw):
            return "Needs Improvement"
        if any(w in t for w in positive_kw):
            return "Positive"
        return "Neutral"

    df["Sentiment"] = df["Feedback on Fest"].apply(classify)
    sent_counts = df["Sentiment"].value_counts()
    fig_s, ax_s = plt.subplots(figsize=(5, 5))
    colors_s = {"Positive": "#43e97b", "Neutral": "#fee140", "Needs Improvement": "#f5576c"}
    ax_s.pie(
        sent_counts.values, labels=sent_counts.index,
        autopct="%1.1f%%", startangle=140,
        colors=[colors_s.get(s, "#ccc") for s in sent_counts.index],
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11},
    )
    ax_s.set_title("Feedback Sentiment Breakdown", fontweight="bold")
    fig_s.tight_layout()
    st.pyplot(fig_s)


# PAGE 3 — Interactive Dashboard
else:
    st.markdown(
        '<div class="main-header"><h1>Interactive Dashboard</h1>'
        '<p>Filter, explore &amp; derive actionable insights</p></div>',
        unsafe_allow_html=True,
    )

    #Sidebar Filters
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Filters")

    sel_states = st.sidebar.multiselect("State", sorted(df["State"].unique()), default=sorted(df["State"].unique()))
    sel_colleges = st.sidebar.multiselect("College", sorted(df["College"].unique()), default=sorted(df["College"].unique()))
    sel_events = st.sidebar.multiselect("Event", sorted(df["Event Name"].unique()), default=sorted(df["Event Name"].unique()))
    sel_types = st.sidebar.multiselect("Event Type", sorted(df["Event Type"].unique()), default=sorted(df["Event Type"].unique()))
    rating_range = st.sidebar.slider("Rating Range", 1, 5, (1, 5))

    fdf = df[
        (df["State"].isin(sel_states))
        & (df["College"].isin(sel_colleges))
        & (df["Event Name"].isin(sel_events))
        & (df["Event Type"].isin(sel_types))
        & (df["Rating"].between(rating_range[0], rating_range[1]))
    ]

    # ── KPI Cards ───────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f'<div class="kpi-card"><h2>{len(fdf)}</h2><p>Participants</p></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card"><h2>{fdf["Event Name"].nunique()}</h2><p>Events</p></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi-card"><h2>{fdf["College"].nunique()}</h2><p>Colleges</p></div>', unsafe_allow_html=True)
    with k4:
        avg = fdf["Rating"].mean() if len(fdf) else 0
        st.markdown(f'<div class="kpi-card"><h2>{avg:.2f}</h2><p>Avg Rating</p></div>', unsafe_allow_html=True)
    with k5:
        rev = int(fdf["Amount Paid"].sum())
        st.markdown(f'<div class="kpi-card"><h2>₹{rev:,}</h2><p>Revenue</p></div>', unsafe_allow_html=True)

    st.write("")

    if len(fdf) == 0:
        st.warning("No data matches the selected filters. Please adjust the filters.")
    else:
        #Dynamic Charts
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-header">Event-wise Participation</div>', unsafe_allow_html=True)
            ev = fdf["Event Name"].value_counts()
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            bars1 = ax1.bar(ev.index, ev.values, color=get_palette(len(ev)))
            ax1.set_xticklabels(ev.index, rotation=35, ha="right", fontsize=8)
            ax1.set_ylabel("Participants")
            ax1.set_title("Filtered: Participants per Event", fontweight="bold")
            for b, v in zip(bars1, ev.values):
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, str(v), ha="center", fontsize=8, fontweight="bold")
            ax1.spines[["top", "right"]].set_visible(False)
            fig1.tight_layout()
            st.pyplot(fig1)

        with col2:
            st.markdown('<div class="section-header">State-wise Participation</div>', unsafe_allow_html=True)
            sv = fdf["State"].value_counts().sort_values(ascending=True)
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.barh(sv.index, sv.values, color=get_palette(len(sv)))
            for i, v in enumerate(sv.values):
                ax2.text(v + 0.2, i, str(v), va="center", fontsize=8, fontweight="bold")
            ax2.set_xlabel("Participants")
            ax2.set_title("Filtered: Participants per State", fontweight="bold")
            ax2.spines[["top", "right"]].set_visible(False)
            fig2.tight_layout()
            st.pyplot(fig2)

        #Revenue Analysis
        st.markdown('<div class="section-header">Revenue Analysis</div>', unsafe_allow_html=True)
        col3, col4 = st.columns(2)

        with col3:
            rev_event = fdf.groupby("Event Name")["Amount Paid"].sum().sort_values(ascending=True)
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            ax3.barh(rev_event.index, rev_event.values, color=get_palette(len(rev_event)))
            for i, v in enumerate(rev_event.values):
                ax3.text(v + 20, i, f"₹{int(v):,}", va="center", fontsize=8, fontweight="bold")
            ax3.set_xlabel("Revenue (₹)")
            ax3.set_title("Revenue per Event", fontweight="bold")
            ax3.spines[["top", "right"]].set_visible(False)
            fig3.tight_layout()
            st.pyplot(fig3)

        with col4:
            rev_college = fdf.groupby("College")["Amount Paid"].sum().sort_values(ascending=True)
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            ax4.barh(rev_college.index, rev_college.values, color=get_palette(len(rev_college)))
            for i, v in enumerate(rev_college.values):
                ax4.text(v + 20, i, f"₹{int(v):,}", va="center", fontsize=8, fontweight="bold")
            ax4.set_xlabel("Revenue (₹)")
            ax4.set_title("Revenue per College", fontweight="bold")
            ax4.spines[["top", "right"]].set_visible(False)
            fig4.tight_layout()
            st.pyplot(fig4)

        # Avg Rating per Event (filtered)
        st.markdown('<div class="section-header">Average Rating per Event (Filtered)</div>', unsafe_allow_html=True)
        avg_ev = fdf.groupby("Event Name")["Rating"].mean().sort_values(ascending=True)
        fig5, ax5 = plt.subplots(figsize=(8, 4))
        ax5.barh(avg_ev.index, avg_ev.values, color=get_palette(len(avg_ev)))
        for i, v in enumerate(avg_ev.values):
            ax5.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9, fontweight="bold")
        ax5.set_xlabel("Average Rating")
        ax5.set_xlim(0, 5.5)
        ax5.set_title("Event-wise Average Rating", fontweight="bold")
        ax5.spines[["top", "right"]].set_visible(False)
        fig5.tight_layout()
        st.pyplot(fig5)

        # ── Data Table ──────────────────────
        st.markdown('<div class="section-header">Filtered Participant Data</div>', unsafe_allow_html=True)
        st.dataframe(
            fdf[["Student Name", "College", "State", "Event Name", "Event Type", "Amount Paid", "Feedback on Fest", "Rating"]],
            use_container_width=True,
            height=350,
        )

