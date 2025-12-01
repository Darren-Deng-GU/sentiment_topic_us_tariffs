import pandas as pd
import google.generativeai as genai
import os
import json
import time
from tqdm import tqdm

# Configuration
API_KEY = "AIzaSyB_MkQYES72sp1t7XbZx_aQvaTxXASDHBQ"
INPUT_FILE = "data/clean_articles.csv"
OUTPUT_FILE = "data/ground_truth.csv"
SAMPLE_SIZE = 100

# Configure Gemini
genai.configure(api_key=API_KEY)

def get_gemini_analysis(text):
    """
    Sends text to Gemini for analysis.
    """
    # User requested gemini-3, and it is available as 'gemini-3-pro-preview'
    model_name = 'gemini-3-pro-preview'
    
    prompt = f"""
    You are an expert Economic Analyst specializing in US Trade Policy.
    Analyze the following news article text and provide a structured assessment.
    
    Text: "{text[:4000]}" (truncated if too long)
    
    Return a valid JSON object with exactly these keys:
    - "Sentiment": "Positive", "Negative", or "Neutral" (regarding US economic interests)
    - "Topic": A single category (e.g., "Agriculture", "Tech", "Macro-Economy", "Automotive", "Energy", "Geopolitics", "Consumer Goods")
    - "Reasoning": A concise explanation (max 1 sentence)
    
    JSON Output:
    """
    
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt, generation_config={"response_mime_type": "application/json"})
        return json.loads(response.text)
    except Exception as e:
        print(f"Error analyzing text with {model_name}: {e}")
        # Fallback or debug
        try:
            print("Attempting to list available models...")
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    print(m.name)
        except:
            pass
            
        return {"Sentiment": "Error", "Topic": "Error", "Reasoning": str(e)}

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Input file {INPUT_FILE} not found.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} articles.")
    
    # Stratified Sampling by Source
    # If we have fewer than SAMPLE_SIZE, take all.
    if len(df) <= SAMPLE_SIZE:
        sampled_df = df.copy()
    else:
        # Stratified sample
        # We want to maintain the distribution of sources but cap it so one source doesn't dominate if possible?
        # Or just simple stratified sampling.
        # Let's do simple stratified sampling.
        try:
            sampled_df = df.groupby('source', group_keys=False).apply(lambda x: x.sample(min(len(x), int(SAMPLE_SIZE / len(df['source'].unique()) + 1))))
            
            # If we still have too many or too few, adjust.
            if len(sampled_df) < SAMPLE_SIZE:
                remaining = SAMPLE_SIZE - len(sampled_df)
                # Sample more from the rest
                rest = df.drop(sampled_df.index)
                if not rest.empty:
                    more = rest.sample(min(len(rest), remaining))
                    sampled_df = pd.concat([sampled_df, more])
            elif len(sampled_df) > SAMPLE_SIZE:
                sampled_df = sampled_df.sample(SAMPLE_SIZE)
                
        except Exception as e:
            print(f"Sampling error: {e}. Falling back to random sample.")
            sampled_df = df.sample(min(len(df), SAMPLE_SIZE))

    print(f"Sampled {len(sampled_df)} articles for Ground Truth generation.")
    
    results = []
    
    for index, row in tqdm(sampled_df.iterrows(), total=len(sampled_df)):
        text = str(row['title']) + " " + str(row['description'])
        if pd.notna(row.get('content')):
             text += " " + str(row['content'])
             
        analysis = get_gemini_analysis(text)
        
        results.append({
            'title': row['title'],
            'description': row['description'],
            'date': row['date'],
            'source': row['source'],
            'url': row['url'],
            'content': row['content'], # Keep content for later steps if needed
            'LLM_Sentiment': analysis.get('Sentiment', 'Error'),
            'LLM_Topic': analysis.get('Topic', 'Error'),
            'LLM_Reasoning': analysis.get('Reasoning', 'Error')
        })
        
        time.sleep(1) # Rate limiting
        
    ground_truth_df = pd.DataFrame(results)
    ground_truth_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Ground Truth saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
