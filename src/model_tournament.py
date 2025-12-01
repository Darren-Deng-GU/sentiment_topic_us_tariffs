import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from bertopic import BERTopic
import torch
from tqdm import tqdm

# Configuration
INPUT_FILE = "data/ground_truth.csv"
OUTPUT_FILE = "data/tournament_results.csv"

def run_vader(df):
    print("Running VADER...")
    analyzer = SentimentIntensityAnalyzer()
    vader_scores = []
    
    for text in df['combined_text']:
        score = analyzer.polarity_scores(str(text))
        # VADER compound score: >= 0.05 positive, <= -0.05 negative, else neutral
        compound = score['compound']
        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"
        vader_scores.append(label)
        
    df['VADER_Sentiment'] = vader_scores
    return df

def run_finbert(df):
    print("Running FinBERT...")
    # Use a pipeline for ease of use
    # device=0 if GPU available, else -1
    device = 0 if torch.cuda.is_available() else -1
    print(f"Using device: {device}")
    
    finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=device)
    
    finbert_labels = []
    
    # Batch processing could be faster, but let's do simple loop for clarity and progress tracking
    for text in tqdm(df['combined_text']):
        # FinBERT has a token limit (512). We should truncate.
        try:
            result = finbert(str(text)[:512], truncation=True, max_length=512)
            label = result[0]['label']
            # FinBERT labels: positive, negative, neutral. Capitalize to match others.
            finbert_labels.append(label.capitalize())
        except Exception as e:
            print(f"FinBERT error: {e}")
            finbert_labels.append("Error")
            
    df['FinBERT_Sentiment'] = finbert_labels
    return df

def run_nmf(df):
    print("Running NMF...")
    tfidf_vectorizer = TfidfVectorizer(max_df=0.95, min_df=2, stop_words='english')
    tfidf = tfidf_vectorizer.fit_transform(df['combined_text'].astype(str))
    
    # Assume 5 topics for now, or maybe more? Let's try 5.
    n_topics = 5
    nmf = NMF(n_components=n_topics, random_state=1, l1_ratio=.5, init='nndsvd').fit(tfidf)
    
    # Get dominant topic for each article
    nmf_output = nmf.transform(tfidf)
    dominant_topic_indices = np.argmax(nmf_output, axis=1)
    
    # Map indices to top words
    feature_names = tfidf_vectorizer.get_feature_names_out()
    topic_labels = {}
    for topic_idx, topic in enumerate(nmf.components_):
        top_words = [feature_names[i] for i in topic.argsort()[:-4:-1]]
        topic_labels[topic_idx] = ", ".join(top_words)
        
    df['NMF_Topic'] = [topic_labels[i] for i in dominant_topic_indices]
    return df

from sklearn.feature_extraction.text import CountVectorizer

def run_bertopic(df):
    print("Running BERTopic...")
    # Use CountVectorizer to remove stopwords
    vectorizer_model = CountVectorizer(stop_words="english", ngram_range=(1, 2))
    
    # BERTopic might be slow on CPU.
    topic_model = BERTopic(
        language="english", 
        calculate_probabilities=False, 
        verbose=True,
        vectorizer_model=vectorizer_model,
        min_topic_size=3 # Reduced from default 10 to get more topics from small sample
    )
    topics, probs = topic_model.fit_transform(df['combined_text'].astype(str).tolist())
    
    # Get topic info
    topic_info = topic_model.get_topic_info()
    # Map topic ID to name
    topic_map = {row['Topic']: row['Name'] for index, row in topic_info.iterrows()}
    
    df['BERTopic_Topic'] = [topic_map.get(t, "Outlier") for t in topics]
    return df

def main():
    if not pd.io.common.file_exists(INPUT_FILE):
        print(f"Input file {INPUT_FILE} not found.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} articles.")
    
    # Create combined text for analysis
    df['combined_text'] = df['title'].fillna('') + " " + df['description'].fillna('')
    
    # Run Models
    df = run_vader(df)
    df = run_finbert(df)
    df = run_nmf(df)
    df = run_bertopic(df)
    
    # Save results
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Tournament results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
