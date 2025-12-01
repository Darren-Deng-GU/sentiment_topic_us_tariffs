import pandas as pd
import json
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Configuration
INPUT_FILE = "data/tournament_results.csv"
METRICS_FILE = "data/evaluation_report.json"
DISAGREEMENTS_FILE = "data/disagreements.csv"

def calculate_metrics(df):
    print("Calculating metrics...")
    
    # Normalize labels just in case
    df['LLM_Sentiment'] = df['LLM_Sentiment'].str.capitalize()
    df['VADER_Sentiment'] = df['VADER_Sentiment'].str.capitalize()
    df['FinBERT_Sentiment'] = df['FinBERT_Sentiment'].str.capitalize()
    
    # Filter out Errors
    valid_df = df[(df['LLM_Sentiment'].isin(['Positive', 'Negative', 'Neutral'])) & 
                  (df['VADER_Sentiment'].isin(['Positive', 'Negative', 'Neutral'])) & 
                  (df['FinBERT_Sentiment'].isin(['Positive', 'Negative', 'Neutral']))]
    
    print(f"Valid records for evaluation: {len(valid_df)}")
    
    metrics = {}
    
    # VADER vs LLM
    metrics['VADER'] = {
        'Accuracy': accuracy_score(valid_df['LLM_Sentiment'], valid_df['VADER_Sentiment']),
        'F1_Weighted': f1_score(valid_df['LLM_Sentiment'], valid_df['VADER_Sentiment'], average='weighted'),
        'Report': classification_report(valid_df['LLM_Sentiment'], valid_df['VADER_Sentiment'], output_dict=True)
    }
    
    # FinBERT vs LLM
    metrics['FinBERT'] = {
        'Accuracy': accuracy_score(valid_df['LLM_Sentiment'], valid_df['FinBERT_Sentiment']),
        'F1_Weighted': f1_score(valid_df['LLM_Sentiment'], valid_df['FinBERT_Sentiment'], average='weighted'),
        'Report': classification_report(valid_df['LLM_Sentiment'], valid_df['FinBERT_Sentiment'], output_dict=True)
    }
    
    return metrics, valid_df

def analyze_disagreements(df):
    print("Analyzing disagreements...")
    
    # Find cases where VADER and FinBERT disagree with LLM
    # Specifically interesting: Polarity Flips (Positive <-> Negative)
    
    disagreements = []
    
    for index, row in df.iterrows():
        llm = row['LLM_Sentiment']
        vader = row['VADER_Sentiment']
        finbert = row['FinBERT_Sentiment']
        
        # Check for major disagreement
        if llm != vader or llm != finbert:
            type_disagreement = "Minor"
            if (llm == "Positive" and (vader == "Negative" or finbert == "Negative")) or \
               (llm == "Negative" and (vader == "Positive" or finbert == "Positive")):
                type_disagreement = "Polarity Flip"
            
            disagreements.append({
                'Title': row['title'],
                'LLM': llm,
                'VADER': vader,
                'FinBERT': finbert,
                'Type': type_disagreement,
                'Reasoning': row.get('LLM_Reasoning', '')
            })
            
    return pd.DataFrame(disagreements)

def main():
    if not pd.io.common.file_exists(INPUT_FILE):
        print(f"Input file {INPUT_FILE} not found.")
        return

    df = pd.read_csv(INPUT_FILE)
    
    metrics, valid_df = calculate_metrics(df)
    
    # Save metrics
    with open(METRICS_FILE, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {METRICS_FILE}")
    
    # Analyze disagreements
    disagreements_df = analyze_disagreements(valid_df)
    disagreements_df.to_csv(DISAGREEMENTS_FILE, index=False)
    print(f"Disagreements saved to {DISAGREEMENTS_FILE}")

if __name__ == "__main__":
    main()
