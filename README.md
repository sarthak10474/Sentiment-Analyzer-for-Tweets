# Tweet Sentiment Analysis Application

A comprehensive Python application that classifies tweets as positive, negative, or neutral using TextBlob sentiment analysis. Perfect for demonstrating data science and NLP skills in interviews and projects.

## 🚀 Features

- **Sentiment Classification**: Automatically classifies tweets as Positive, Negative, or Neutral
- **Text Preprocessing**: Cleans tweets by removing URLs, mentions, hashtags, and special characters
- **Multiple Data Sources**: Supports both CSV files and sample data generation
- **Rich Visualizations**: Creates charts, graphs, and word clouds
- **Export Functionality**: Saves results to CSV for further analysis
- **Professional Code Structure**: Well-documented, object-oriented design

## 📋 Requirements

- Python 3.7+
- pandas
- textblob
- matplotlib
- seaborn
- numpy
- wordcloud

## 🛠️ Installation

1. Clone or download this project
2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download TextBlob corpora (first time only):
```python
import nltk
nltk.download('punkt')
nltk.download('brown')
```

## 🎯 Usage

### Quick Start
```python
python tweet_sentiment_analyzer.py
```

### Using with Your Own Data
```python
from tweet_sentiment_analyzer import TweetSentimentAnalyzer

# Initialize analyzer
analyzer = TweetSentimentAnalyzer()

# Load your CSV file (must have 'tweet' column)
analyzer.load_csv_data('your_tweets.csv')

# Analyze sentiment
results = analyzer.analyze_sentiment()

# Generate visualizations
analyzer.visualize_results()

# Export results
analyzer.export_results('my_results.csv')
```

## 📊 What You'll Get

1. **Sentiment Distribution**: Pie chart showing percentage of positive/negative/neutral tweets
2. **Polarity Scores**: Histogram of sentiment intensity scores
3. **Word Clouds**: Visual representation of most common words
4. **Detailed Results**: CSV export with original tweets, cleaned text, and sentiment scores
5. **Summary Statistics**: Overall sentiment breakdown and key metrics

## 🎨 Sample Output

The application will generate:
- Interactive matplotlib visualizations
- Word clouds for different sentiment categories
- Detailed console output with analysis progress
- CSV file with complete results

## 📁 Project Structure

```
tweet-sentiment-analyzer/
├── tweet_sentiment_analyzer.py    # Main application
├── sample_tweets.csv             # Sample data for testing
├── requirements.txt              # Python dependencies
└── README.md                    # This file
```

## 🔧 Customization

### Adding New Features
- Modify the `get_sentiment_textblob()` method to use VADER instead
- Add more text preprocessing steps in `clean_tweet()`
- Create additional visualization types
- Implement real-time Twitter API integration

### Adjusting Sentiment Thresholds
```python
def get_sentiment_textblob(self, text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    
    # Customize these thresholds
    if polarity > 0.1:      # More positive threshold
        return 'Positive', polarity
    elif polarity < -0.1:   # More negative threshold
        return 'Negative', polarity
    else:
        return 'Neutral', polarity
```

## 🎓 Learning Objectives

This project demonstrates:
- **Object-Oriented Programming**: Clean class structure and methods
- **Data Processing**: pandas for data manipulation
- **Natural Language Processing**: TextBlob for sentiment analysis
- **Data Visualization**: matplotlib and seaborn for charts
- **File I/O**: CSV reading and writing
- **Error Handling**: Robust exception management
- **Code Documentation**: Professional commenting and docstrings

## 🚀 Interview Tips

When presenting this project:
1. **Explain the Business Value**: Sentiment analysis helps companies understand customer feedback
2. **Discuss Technical Choices**: Why TextBlob over VADER? How did you handle edge cases?
3. **Show Code Quality**: Point out error handling, documentation, and modularity
4. **Demonstrate Results**: Walk through the visualizations and explain insights
5. **Discuss Improvements**: What would you add for production use?

## 🔮 Future Enhancements

- Integration with Twitter API for real-time analysis
- VADER sentiment analysis comparison
- Machine learning model training
- Web interface using Flask/Streamlit
- Database storage for large datasets
- Sentiment trend analysis over time

## 📝 License

This project is open source and available under the MIT License.

---

**Created for educational and interview purposes. Perfect for demonstrating Python, NLP, and data science skills!**