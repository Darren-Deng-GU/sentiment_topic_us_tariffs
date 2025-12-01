import pandas as pd
import json
import os
import plotly.express as px

# Configuration
INPUT_FILE = "data/clean_articles.csv"
OUTPUT_JSON = "data/data_stats.json"
OUTPUT_CHART_DIR = "data/charts"

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Input file {INPUT_FILE} not found.")
        return

    if not os.path.exists(OUTPUT_CHART_DIR):
        os.makedirs(OUTPUT_CHART_DIR)

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} articles.")
    
    stats = {}
    
    # 1. Total Count
    stats['total_articles'] = len(df)
    
    # 2. Source Distribution
    source_counts = df['source'].value_counts().to_dict()
    stats['source_counts'] = source_counts
    print("\nTop 10 Sources:")
    print(df['source'].value_counts().head(10))
    
    # 3. Date Distribution
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        date_counts = df['date'].dt.date.value_counts().sort_index().to_dict()
        # Convert keys to string for JSON serialization
        stats['date_counts'] = {str(k): v for k, v in date_counts.items()}
        print("\nArticles per day (last 5 days):")
        print(df['date'].dt.date.value_counts().sort_index().tail(5))
    
    # Save stats to JSON
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(stats, f, indent=4)
    print(f"\nStatistics saved to {OUTPUT_JSON}")
    
    # Generate basic charts (static images for report)
    # Source Distribution Bar Chart
    top_sources = df['source'].value_counts().head(15).reset_index()
    top_sources.columns = ['Source', 'Count']
    fig_sources = px.bar(top_sources, x='Count', y='Source', orientation='h', title='Top 15 News Sources',
                         color='Count', color_continuous_scale='Viridis')
    fig_sources.update_layout(yaxis={'categoryorder':'total ascending'})
    fig_sources.write_image(f"{OUTPUT_CHART_DIR}/source_distribution.png")
    print(f"Source distribution chart saved to {OUTPUT_CHART_DIR}/source_distribution.png")
    
    # Time Series Chart
    daily_counts = df['date'].dt.date.value_counts().sort_index().reset_index()
    daily_counts.columns = ['Date', 'Count']
    fig_time = px.line(daily_counts, x='Date', y='Count', title='Articles Over Time', markers=True)
    fig_time.write_image(f"{OUTPUT_CHART_DIR}/articles_over_time.png")
    print(f"Time series chart saved to {OUTPUT_CHART_DIR}/articles_over_time.png")

if __name__ == "__main__":
    main()
