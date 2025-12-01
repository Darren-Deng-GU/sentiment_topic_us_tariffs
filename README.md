# Tariff Pulse 🇺🇸
**Multi-Modal NLP Policy Monitoring System**

## Overview
Tariff Pulse is a graduate-level research project designed to evaluate the performance of different NLP models in monitoring US Trade Policy. It compares "Classic" rule-based models (VADER, NMF) against "Modern" Transformer-based models (FinBERT, BERTopic), using an LLM (Gemini) as the "Ground Truth" judge.

## Features
*   **Executive Dashboard**: Real-time metrics and market sentiment gauge.
*   **The Arena**: Interactive model comparison tool.
*   **Deep Analysis**: Visualizing the "Insight Gap" between general and policy-specific sentiment.
*   **Interactive Charts**: Built with Plotly and Streamlit.

## How to Run Locally
1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the app:
    ```bash
    streamlit run src/app.py
    ```

## Author
**Darren Deng**  
Georgetown University  
PPOL 5205 - Advanced Model Techniques
