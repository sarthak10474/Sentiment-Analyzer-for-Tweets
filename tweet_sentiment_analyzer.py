import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import re
import numpy as np
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

class TweetSentimentAnalyzer:
    def __init__(self):
        """Initialize the sentiment analyzer"""
        self.tweets_df = None
        self.results_df = None
        
    def clean_tweet(self, tweet):
        """
        Clean tweet text by removing URLs, mentions, hashtags, and special characters
        """
        # Remove URLs
        tweet = re.sub(r'http\S+|www\S+|https\S+', '', tweet, flags=re.MULTILINE)
        # Remove user mentions and hashtags
        tweet = re.sub(r'@\w+|#\w+', '', tweet)
        # Remove extra whitespace
        tweet = re.sub(r'\s+', ' ', tweet).strip()
        return tweet
    
    def get_sentiment_textblob(self, text):
        """
        Analyze sentiment using TextBlob
        Returns: sentiment label and polarity score
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            return 'Positive', polarity
        elif polarity < -0.1:
            return 'Negative', polarity
        else:
            return 'Neutral', polarity
    
    def load_sample_data(self):
        """
        Create sample tweet data for demonstration
        """
        sample_tweets = [
            "I love this new product! It's amazing and works perfectly!",
            "This is the worst service I've ever experienced. Terrible!",
            "The weather is okay today, nothing special.",
            "Absolutely fantastic! Best purchase I've made this year!",
            "I hate waiting in long lines. So frustrating!",
            "The movie was decent, not great but not bad either.",
            "Incredible experience! Highly recommend to everyone!",
            "This app keeps crashing. Very disappointing.",
            "Just had lunch. It was fine.",
            "Outstanding customer service! They went above and beyond!",
            "Traffic is horrible today. Stuck for an hour!",
            "The book was interesting but could be better.",
            "Perfect weather for a picnic! So happy!",
            "My phone battery died again. This is annoying.",
            "The presentation was informative and well-structured."
        ]
        
        self.tweets_df = pd.DataFrame({
            'tweet': sample_tweets,
            'tweet_id': range(1, len(sample_tweets) + 1)
        })
        
        print(f" Loaded {len(sample_tweets)} sample tweets for analysis")
        return self.tweets_df
    
    def load_csv_data(self, file_path):
        """
        Load tweets from CSV file
        Expected columns: 'tweet' (required), 'tweet_id' (optional)
        """
        try:
            self.tweets_df = pd.read_csv(file_path)
            if 'tweet' not in self.tweets_df.columns:
                raise ValueError("CSV must contain a 'tweet' column")
            
            if 'tweet_id' not in self.tweets_df.columns:
                self.tweets_df['tweet_id'] = range(1, len(self.tweets_df) + 1)
            
            print(f"Loaded {len(self.tweets_df)} tweets from {file_path}")
            return self.tweets_df
        
        except Exception as e:
            print(f" Error loading CSV: {e}")
            return None
    
    def analyze_sentiment(self):
        """
        Perform sentiment analysis on loaded tweets
        """
        if self.tweets_df is None:
            print(" No tweets loaded. Please load data first.")
            return None
        
        print(" Analyzing sentiment...")
        
        # Clean tweets and analyze sentiment
        results = []
        for idx, row in self.tweets_df.iterrows():
            original_tweet = row['tweet']
            cleaned_tweet = self.clean_tweet(original_tweet)
            sentiment, polarity = self.get_sentiment_textblob(cleaned_tweet)
            
            results.append({
                'tweet_id': row['tweet_id'],
                'original_tweet': original_tweet,
                'cleaned_tweet': cleaned_tweet,
                'sentiment': sentiment,
                'polarity_score': polarity
            })
        
        self.results_df = pd.DataFrame(results)
        print(f" Sentiment analysis completed for {len(results)} tweets")
        return self.results_df
    
    def get_summary_stats(self):
        """
        Generate summary statistics of sentiment analysis
        """
        if self.results_df is None:
            print(" No analysis results available. Run analyze_sentiment() first.")
            return None
        
        summary = {
            'total_tweets': len(self.results_df),
            'positive_count': len(self.results_df[self.results_df['sentiment'] == 'Positive']),
            'negative_count': len(self.results_df[self.results_df['sentiment'] == 'Negative']),
            'neutral_count': len(self.results_df[self.results_df['sentiment'] == 'Neutral']),
            'avg_polarity': self.results_df['polarity_score'].mean(),
            'most_positive': self.results_df.loc[self.results_df['polarity_score'].idxmax()],
            'most_negative': self.results_df.loc[self.results_df['polarity_score'].idxmin()]
        }
        
        return summary   
 
    def visualize_results(self):
        """
        Create visualizations of sentiment analysis results
        """
        if self.results_df is None:
            print(" No analysis results available. Run analyze_sentiment() first.")
            return
        
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Tweet Sentiment Analysis Results', fontsize=16, fontweight='bold')
        
        # 1. Sentiment Distribution (Pie Chart)
        sentiment_counts = self.results_df['sentiment'].value_counts()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']  # Green, Red, Gray
        axes[0, 0].pie(sentiment_counts.values, labels=sentiment_counts.index, 
                       autopct='%1.1f%%', colors=colors, startangle=90)
        axes[0, 0].set_title('Sentiment Distribution')
        
        # 2. Sentiment Count (Bar Chart)
        sns.barplot(data=self.results_df, x='sentiment', y=self.results_df.index, 
                   estimator=len, ax=axes[0, 1], palette=['#2ecc71', '#e74c3c', '#95a5a6'])
        axes[0, 1].set_title('Sentiment Counts')
        axes[0, 1].set_ylabel('Number of Tweets')
        
        # 3. Polarity Score Distribution
        axes[1, 0].hist(self.results_df['polarity_score'], bins=20, 
                       color='skyblue', alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.7, label='Neutral Line')
        axes[1, 0].set_title('Polarity Score Distribution')
        axes[1, 0].set_xlabel('Polarity Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        
        # 4. Sentiment vs Polarity Score
        sentiment_colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'}
        for sentiment in self.results_df['sentiment'].unique():
            data = self.results_df[self.results_df['sentiment'] == sentiment]
            axes[1, 1].scatter(data.index, data['polarity_score'], 
                             label=sentiment, color=sentiment_colors[sentiment], alpha=0.7)
        
        axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        axes[1, 1].set_title('Tweet Index vs Polarity Score')
        axes[1, 1].set_xlabel('Tweet Index')
        axes[1, 1].set_ylabel('Polarity Score')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def generate_word_cloud(self, sentiment_filter=None):
        """
        Generate word cloud for tweets
        sentiment_filter: 'Positive', 'Negative', 'Neutral', or None for all
        """
        if self.results_df is None:
            print(" No analysis results available. Run analyze_sentiment() first.")
            return
        
        # Filter tweets based on sentiment
        if sentiment_filter:
            filtered_tweets = self.results_df[self.results_df['sentiment'] == sentiment_filter]['cleaned_tweet']
            title = f'{sentiment_filter} Tweets Word Cloud'
        else:
            filtered_tweets = self.results_df['cleaned_tweet']
            title = 'All Tweets Word Cloud'
        
        # Combine all tweets into one text
        text = ' '.join(filtered_tweets.astype(str))
        
        if len(text.strip()) == 0:
            print(f" No text available for {sentiment_filter or 'all'} tweets")
            return
        
        # Generate word cloud
        wordcloud = WordCloud(width=800, height=400, 
                             background_color='white',
                             colormap='viridis',
                             max_words=100).generate(text)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def export_results(self, filename='sentiment_analysis_results.csv'):
        """
        Export analysis results to CSV file
        """
        if self.results_df is None:
            print(" No analysis results available. Run analyze_sentiment() first.")
            return
        
        try:
            self.results_df.to_csv(filename, index=False)
            print(f" Results exported to {filename}")
        except Exception as e:
            print(f" Error exporting results: {e}")
    
    def print_sample_results(self, n=5):
        """
        Print sample results for review
        """
        if self.results_df is None:
            print(" No analysis results available. Run analyze_sentiment() first.")
            return
        
        print(f"\n Sample Results (showing {n} tweets):")
        print("=" * 80)
        
        for idx, row in self.results_df.head(n).iterrows():
            print(f"\nTweet {row['tweet_id']}:")
            print(f"Original: {row['original_tweet']}")
            print(f"Sentiment: {row['sentiment']} (Score: {row['polarity_score']:.3f})")
            print("-" * 40)


def main():
    """
    Main function to demonstrate the sentiment analyzer
    """
    print(" Tweet Sentiment Analysis Application")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = TweetSentimentAnalyzer()
    
    # Load sample data (you can replace this with CSV loading)
    print("\n1. Loading sample data...")
    analyzer.load_sample_data()
    
    # Analyze sentiment
    print("\n2. Performing sentiment analysis...")
    results = analyzer.analyze_sentiment()
    
    # Show sample results
    print("\n3. Sample Results:")
    analyzer.print_sample_results(5)
    
    # Generate summary statistics
    print("\n4. Summary Statistics:")
    summary = analyzer.get_summary_stats()
    if summary:
        print(f"Total Tweets: {summary['total_tweets']}")
        print(f"Positive: {summary['positive_count']} ({summary['positive_count']/summary['total_tweets']*100:.1f}%)")
        print(f"Negative: {summary['negative_count']} ({summary['negative_count']/summary['total_tweets']*100:.1f}%)")
        print(f"Neutral: {summary['neutral_count']} ({summary['neutral_count']/summary['total_tweets']*100:.1f}%)")
        print(f"Average Polarity: {summary['avg_polarity']:.3f}")
    
    # Create visualizations
    print("\n5. Generating visualizations...")
    analyzer.visualize_results()
    
    # Generate word cloud
    print("\n6. Generating word cloud...")
    analyzer.generate_word_cloud()
    
    # Export results
    print("\n7. Exporting results...")
    analyzer.export_results()
    
    print("\n Analysis complete! Check the generated files and visualizations.")


if __name__ == "__main__":
    main()