import requests
import pandas as pd
import datetime
import os
import Levenshtein

# Configuration
API_KEY = "4e37ff89293444e297419f86f9a1465c"
BASE_URL = "https://newsapi.org/v2/everything"
OUTPUT_FILE = "data/clean_articles.csv"
RAW_OUTPUT_FILE = "data/raw_articles.json" # Saving raw data as requested

def fetch_articles():
    """
    Fetches articles from NewsAPI based on a complex query strategy.
    """
    # Query Strategy: Multiple queries to maximize recall and get around potential single-query limits
    queries = [
        '(tariff OR "trade war") AND (US OR USA OR "United States") AND (economy OR inflation)',
        '(tariff OR "trade war") AND (US OR USA OR "United States") AND (prices OR "supply chain")',
        '"import duty" AND (US OR USA OR "United States")',
        '"trade policy" AND (US OR USA OR "United States")',
        'tariff AND (Trump OR Biden) AND (trade OR economy)',
        '"protectionism" AND (US OR USA) AND trade'
    ]
    
    # Calculate date range (last 30 days)
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=29)
    
    all_articles = []
    
    for query in queries:
        print(f"Fetching articles for query: {query}")
        page = 1
        
        while True:
            params = {
                'q': query,
                'from': start_date.isoformat(),
                'to': end_date.isoformat(),
                'language': 'en',
                'sortBy': 'relevancy',
                'pageSize': 100,
                'page': page,
                'apiKey': API_KEY
            }
            
            try:
                response = requests.get(BASE_URL, params=params)
                response.raise_for_status()
                data = response.json()
                
                if data['status'] != 'ok':
                    print(f"Error from API: {data.get('message', 'Unknown error')}")
                    break
                    
                articles = data.get('articles', [])
                if not articles:
                    break
                    
                all_articles.extend(articles)
                print(f"  Page {page}: Fetched {len(articles)} articles. Total so far: {len(all_articles)}")
                
                if len(articles) < 100:
                    break
                    
                page += 1
                
                # Limit depth per query to avoid too much noise, but try to get enough
                if page > 3: 
                    break
                    
            except Exception as e:
                print(f"An error occurred: {e}")
                break
                
    return all_articles

def process_articles(articles):
    """
    Cleans and deduplicates articles.
    """
    print(f"Processing {len(articles)} raw articles...")
    
    cleaned_data = []
    for art in articles:
        source = art.get('source', {}).get('name', 'Unknown')
        title = art.get('title')
        description = art.get('description')
        date = art.get('publishedAt')
        url = art.get('url')
        content = art.get('content')
        
        if not title or not description:
            continue
            
        cleaned_data.append({
            'title': title,
            'description': description,
            'date': date,
            'source': source,
            'url': url,
            'content': content
        })
        
    df = pd.DataFrame(cleaned_data)
    
    if df.empty:
        print("No valid articles found after initial cleaning.")
        return df
        
    # Deduplication
    print("Deduplicating...")
    # 1. Exact duplicates on URL
    df = df.drop_duplicates(subset=['url']).reset_index(drop=True)
    
    # 2. Fuzzy deduplication on Title + Description
    # We'll use a simple approach: sort by date, then check similarity with previous kept item?
    # Or O(N^2) comparison is too slow for 800 items? 800^2 is 640,000, doable.
    
    df['text_for_dedup'] = df['title'].fillna('') + " " + df['description'].fillna('')
    
    indices_to_drop = set()
    articles_list = df.to_dict('records')
    
    for i in range(len(articles_list)):
        if i in indices_to_drop:
            continue
            
        for j in range(i + 1, len(articles_list)):
            if j in indices_to_drop:
                continue
                
            text_i = articles_list[i]['text_for_dedup']
            text_j = articles_list[j]['text_for_dedup']
            
            # Quick length check optimization
            if abs(len(text_i) - len(text_j)) > 50: # If lengths differ significantly, probably not dupes
                continue

            ratio = Levenshtein.ratio(text_i, text_j)
            
            if ratio > 0.90:
                indices_to_drop.add(j)
                
    df_final = df.drop(index=list(indices_to_drop)).drop(columns=['text_for_dedup'])
    
    print(f"Deduplication complete. Removed {len(indices_to_drop)} duplicates. Final count: {len(df_final)}")
    
    return df_final

if __name__ == "__main__":
    # Ensure data directory exists
    if not os.path.exists('data'):
        os.makedirs('data')
        
    articles = fetch_articles()
    
    # Save raw data for reporting purposes
    import json
    with open(RAW_OUTPUT_FILE, 'w') as f:
        json.dump(articles, f, indent=4)
    print(f"Raw articles saved to {RAW_OUTPUT_FILE}")
    
    if articles:
        df_clean = process_articles(articles)
        df_clean.to_csv(OUTPUT_FILE, index=False)
        print(f"Cleaned articles saved to {OUTPUT_FILE}")
    else:
        print("No articles fetched.")
