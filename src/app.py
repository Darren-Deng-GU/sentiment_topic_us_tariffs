import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import torch
import random

# Page Config
st.set_page_config(
    page_title="Tariff Pulse: Policy Monitoring",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    /* Force text color for metrics to be dark */
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
        color: #2c3e50 !important;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
</style>
""", unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("data/tournament_results.csv")
    df['date'] = pd.to_datetime(df['date']) # Ensure date is datetime
    with open("data/evaluation_report.json", "r") as f:
        metrics = json.load(f)
    disagreements = pd.read_csv("data/disagreements.csv")
    return df, metrics, disagreements

try:
    df, metrics, disagreements = load_data()
except FileNotFoundError:
    st.error("Data files not found. Please run the data pipeline first.")
    st.stop()

# Sidebar
st.sidebar.title("Tariff Pulse")
st.sidebar.markdown("Multi-Modal NLP Policy Monitoring System")
st.sidebar.markdown("**Author:** Darren Deng")

# --- Global Filters ---
st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
# Date Filter
min_date = df['date'].min().date()
max_date = df['date'].max().date()
date_range = st.sidebar.date_input("Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

# Source Filter
all_sources = sorted(df['source'].unique().tolist())
selected_sources = st.sidebar.multiselect("Select Sources", all_sources, default=[], help="Leave empty to select all sources")

# Apply Filters
if len(date_range) == 2:
    df_filtered = df[(df['date'].dt.date >= date_range[0]) & (df['date'].dt.date <= date_range[1])]
else:
    df_filtered = df

if selected_sources:
    df_filtered = df_filtered[df_filtered['source'].isin(selected_sources)]

st.sidebar.markdown(f"*Showing {len(df_filtered)} articles*")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", ["About", "Dashboard", "The Arena", "Deep Analysis", "Conclusion"])

# --- About ---
if page == "About":
    st.title("About Tariff Pulse")
    
    st.markdown("""
    ### Project Overview
    **Tariff Pulse** is a graduate-level research project designed to evaluate the performance of different NLP models in monitoring US Trade Policy. 
    It compares "Classic" rule-based models (VADER, NMF) against "Modern" Transformer-based models (FinBERT, BERTopic), using an LLM (Gemini) as the "Ground Truth" judge.
    
    ### Author
    **Darren Deng**  
    *PPOL 5205 - Advanced Model Techniques*  
    *Georgetown University*

    ---

    ### How to Use This Dashboard
    
    1.  **Dashboard**: View high-level metrics, including a "Market Sentiment Gauge" that aggregates the LLM's assessment of current trade news.
    2.  **The Arena**: Test your own text! Enter a headline to see how VADER, FinBERT, and the LLM score it side-by-side.
    3.  **Deep Analysis**: Dive into the data. Compare topic clusters (NMF vs. BERTopic) and analyze where the models disagree (The "Insight Gap").
    4.  **Conclusion**: Read the final takeaways and future work recommendations.
    
    ### Methodology
    *   **Data Source**: NewsAPI (700+ articles on US Tariffs & Trade).
    *   **Ground Truth**: Gemini-3-Pro-Preview (acting as an Economic Expert).
    *   **Models**: VADER (Lexicon), FinBERT (Financial Transformer), NMF (Matrix Factorization), BERTopic (Embeddings).
    """)

# --- Dashboard ---
elif page == "Dashboard":
    st.title("Executive Dashboard")
    
    # Top Metrics
    col1, col2, col3 = st.columns(3)
    
    total_articles = len(df_filtered)
    if total_articles > 0:
        positive_pct = (df_filtered['LLM_Sentiment'] == 'Positive').mean() * 100
        negative_pct = (df_filtered['LLM_Sentiment'] == 'Negative').mean() * 100
    else:
        positive_pct = 0
        negative_pct = 0
    
    col1.metric("Total Articles Analyzed", f"{total_articles}")
    col2.metric("Bullish Sentiment (LLM)", f"{positive_pct:.1f}%")
    col3.metric("Bearish Sentiment (LLM)", f"{negative_pct:.1f}%")
    
    st.markdown("---")
    
    col_left, col_right = st.columns([1, 2])
    
    with col_left:
        # Market Sentiment Gauge
        st.subheader("Market Sentiment Gauge")
        
        sentiment_counts = df_filtered['LLM_Sentiment'].value_counts()
        # Calculate a simple score: Positive (+1), Neutral (0), Negative (-1)
        if total_articles > 0:
            score = (sentiment_counts.get('Positive', 0) - sentiment_counts.get('Negative', 0)) / total_articles
        else:
            score = 0
        
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Net Sentiment Score"},
            delta = {'reference': 0},
            gauge = {
                'axis': {'range': [-1, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [-1, -0.2], 'color': "lightcoral"},
                    {'range': [-0.2, 0.2], 'color': "lightgray"},
                    {'range': [0.2, 1], 'color': "lightgreen"}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': score}}))
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
    with col_right:
        # Time Series Chart
        st.subheader("Sentiment Over Time")
        if total_articles > 0:
            # Aggregate by day
            daily_sentiment = df_filtered.groupby([pd.Grouper(key='date', freq='D'), 'LLM_Sentiment']).size().reset_index(name='Count')
            fig_ts = px.line(daily_sentiment, x='date', y='Count', color='LLM_Sentiment',
                             color_discrete_map={"Positive": "green", "Negative": "red", "Neutral": "gray"},
                             markers=True)
            fig_ts.update_traces(line_shape='spline')
            st.plotly_chart(fig_ts, use_container_width=True)
        else:
            st.info("No data available for selected filters.")
    
    # Recent Headlines
    st.subheader("Latest Headlines")
    st.dataframe(df_filtered[['date', 'title', 'source', 'LLM_Sentiment']].sort_values('date', ascending=False).head(10), use_container_width=True)

# --- The Arena ---
elif page == "The Arena":
    st.title("The Arena: Model Face-off")
    st.markdown("Test a custom sentence against VADER, FinBERT, and the 'Gold Standard' logic.")
    
    col_input, col_btn = st.columns([4, 1])
    
    with col_btn:
        st.write("") # Spacer
        st.write("")
        if st.button("Random Example"):
            random_article = df.sample(1).iloc[0]
            st.session_state.random_text = random_article['title'] + " " + random_article['description']
    
    default_text = st.session_state.get('random_text', "The US is considering imposing new tariffs on imported steel to protect domestic industries.")
    
    user_input = st.text_area("Enter a headline or snippet about US Trade Policy:", value=default_text, height=150)
    
    if st.button("Analyze"):
        col1, col2, col3 = st.columns(3)
        
        # VADER
        analyzer = SentimentIntensityAnalyzer()
        vader_score = analyzer.polarity_scores(user_input)
        vader_label = "Positive" if vader_score['compound'] >= 0.05 else "Negative" if vader_score['compound'] <= -0.05 else "Neutral"
        
        col1.info(f"**VADER**")
        col1.write(f"Label: **{vader_label}**")
        col1.write(f"Score: {vader_score['compound']:.2f}")
        
        # FinBERT
        try:
            finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")
            finbert_result = finbert(user_input)[0]
            finbert_label = finbert_result['label'].capitalize()
            finbert_score = finbert_result['score']
        except Exception as e:
            finbert_label = "Error"
            finbert_score = 0.0
            
        col2.success(f"**FinBERT**")
        col2.write(f"Label: **{finbert_label}**")
        col2.write(f"Confidence: {finbert_score:.2f}")
        
        # LLM Placeholder
        col3.warning(f"**LLM (Gemini)**")
        col3.write("To see LLM reasoning, run the pipeline script. In this demo, we compare the local models.")
        
        st.markdown("---")
        st.subheader("Why the difference?")
        st.write("VADER relies on a dictionary of words. FinBERT uses context and is trained on financial text.")

# --- Deep Analysis ---
elif page == "Deep Analysis":
    st.title("Deep Analysis")
    
    # Model Performance
    st.subheader("Model Performance vs. LLM Ground Truth")
    
    perf_data = {
        "Model": ["VADER", "FinBERT"],
        "Accuracy": [metrics['VADER']['Accuracy'], metrics['FinBERT']['Accuracy']],
        "F1 Score": [metrics['VADER']['F1_Weighted'], metrics['FinBERT']['F1_Weighted']]
    }
    st.table(pd.DataFrame(perf_data))
    
    # Heatmap: Sentiment vs Topic
    st.subheader("Sentiment by Topic (LLM)")
    
    if len(df_filtered) > 0:
        heatmap_data = df_filtered.groupby(['LLM_Topic', 'LLM_Sentiment']).size().reset_index(name='Count')
        fig_heatmap = px.bar(heatmap_data, x="LLM_Topic", y="Count", color="LLM_Sentiment", 
                             title="Sentiment Distribution per Topic",
                             color_discrete_map={"Positive": "green", "Negative": "red", "Neutral": "gray"})
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    st.markdown("---")
    
    # Topic Modeling Section
    st.subheader("Topic Modeling: Classic (NMF) vs. Modern (BERTopic)")
    
    col_topic1, col_topic2 = st.columns(2)
    
    with col_topic1:
        st.markdown("### NMF Topics (Classic)")
        nmf_counts = df_filtered['NMF_Topic'].value_counts().head(10).reset_index()
        nmf_counts.columns = ['Topic Keywords', 'Count']
        st.dataframe(nmf_counts, use_container_width=True)
        
    with col_topic2:
        st.markdown("### BERTopic Clusters (Modern)")
        bertopic_counts = df_filtered['BERTopic_Topic'].value_counts().head(10).reset_index()
        bertopic_counts.columns = ['Topic Name', 'Count']
        
        # Rename -1 to "Outliers/Noise" for clarity
        bertopic_counts['Topic Name'] = bertopic_counts['Topic Name'].apply(lambda x: "Outliers/Noise" if str(x).startswith("-1_") else x)
        
        fig_bertopic = px.bar(bertopic_counts, x='Count', y='Topic Name', orientation='h', 
                              title="Top BERTopic Themes", color='Count')
        fig_bertopic.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_bertopic, use_container_width=True)

    st.markdown("---")

    # The Insight Gap Explanation
    # The Insight Gap Explanation
    st.subheader("The Insight Gap: Context & Perspective")
    
    col_gap1, col_gap2 = st.columns(2)
    
    with col_gap1:
        st.info("""
        **1. The Perspective Gap (Stance)**
        *   **Gemini (Ground Truth)**: explicitly analyzes from a **US Economic Interest** perspective.
        *   **FinBERT & VADER**: analyze from a **General/Financial** perspective.
        
        *Example*: "New Tariffs on China"
        *   **US Interest**: Positive (Protectionism).
        *   **General**: Negative (Trade War/Cost).
        
        This explains why *both* models have low absolute accuracy against the LLM.
        """)
        
    with col_gap2:
        st.success("""
        **2. Why FinBERT > VADER? (Capability)**
        Despite the perspective gap, **FinBERT outperforms VADER by ~10%** (Accuracy: 50% vs 40%).
        
        *   **VADER (Classic)**: Counts "good" or "bad" words. It fails on complex sentences like *"The tariff is not unjustified."*
        *   **FinBERT (Modern)**: Uses **Attention Mechanisms** to understand context. It knows that *"volatility"* is bad for markets, but *"sanctions"* might be neutral in a news report.
        
        **Conclusion**: Modern models capture *more* nuance, even without specific political alignment.
        """)

    # Disagreements
    st.subheader("Major Disagreements (Polarity Flips)")
    st.markdown("Cases where models completely disagreed with the Ground Truth.")
    st.dataframe(disagreements[disagreements['Type'] == 'Polarity Flip'], use_container_width=True)
    
    # Drill Down
    st.markdown("---")
    st.subheader("Drill Down: Explore Articles by Topic")
    selected_topic = st.selectbox("Select a Topic to View Articles:", ["All"] + sorted(df_filtered['BERTopic_Topic'].unique().tolist()))
    
    if selected_topic != "All":
        st.dataframe(df_filtered[df_filtered['BERTopic_Topic'] == selected_topic][['date', 'title', 'LLM_Sentiment', 'LLM_Reasoning']], use_container_width=True)
    else:
        st.dataframe(df_filtered[['date', 'title', 'LLM_Sentiment', 'LLM_Reasoning']], use_container_width=True)

# --- Conclusion ---
elif page == "Conclusion":
    st.title("Conclusion")
    
    st.markdown("""
    ### Key Takeaways
    1.  **Modern vs. Classic**: FinBERT generally outperforms VADER in financial contexts, capturing nuance that rule-based systems miss.
    2.  **The "Insight Gap"**: While classic models are fast, they often fail to grasp the *economic implication* of a policy (e.g., a tariff might be "negative" sentiment linguistically but "positive" for a specific domestic industry).
    3.  **LLM as Judge**: Using an LLM as a ground truth generator is a scalable way to create labeled datasets for specialized domains.
    
    ### Future Work
    *   Expand the dataset to 10k+ articles.
    *   Fine-tune a BERT model specifically on Trade Policy texts.
    *   Integrate real-time market data to correlate sentiment with price action.
    """)
