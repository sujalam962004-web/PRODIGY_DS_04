# Social Media Sentiment Analysis Dashboard

This project provides a comprehensive pipeline for analyzing and visualizing sentiment patterns in social media data. By processing raw text data (specifically the Twitter Entity Sentiment Dataset), it quantifies public opinion toward various topics and brands, offering actionable insights through static visual reports and an interactive web-based dashboard.

## 🚀 Features

*   **Sentiment Processing:** Cleans and categorizes raw tweet data into Positive, Negative, Neutral, and Irrelevant sentiments.
*   **Automated Analysis:** Uses a Python-based pipeline to aggregate data, calculate sentiment rates, and identify top keywords driving public discourse.
*   **Visual Insights:** Generates high-quality statistical plots highlighting keyword frequency and sentiment distribution.
*   **Interactive Dashboard:** Includes a D3.js-powered HTML dashboard for dynamic exploration of topic rankings and sentiment scores.

## 📂 Project Structure

*   `twitter_training.csv` — Primary dataset for model/analysis training.
*   `twitter_validation.csv` — Dataset for validation and testing.
*   `sentiment_analysis.py` — Core Python script for data processing and visualization.
*   `sentiment_dashboard.html` — Interactive D3.js web dashboard.
*   `sentiment_analysis.jpg` & `sentiment_analysis_2.jpg` — Reference images for project visualizations.
*   `README.md` — Project documentation.

## 🛠 Prerequisites

Ensure you have Python installed along with the following libraries:

```bash
pip install pandas numpy matplotlib seaborn
