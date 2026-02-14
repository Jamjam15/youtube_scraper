import pandas as pd
import re
from youtube_comment_downloader import YoutubeCommentDownloader
from itertools import islice

def clean_for_sentiment(text):
    """
    Cleans text specifically for XLM-RoBERTa Sentiment Analysis.
    """
    if not isinstance(text, str):
        return ""

    # 1. Remove URLs and User Mentions (Noise)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\S+', '', text)

    # 2. Keep Emojis (Important for sentiment), but clean whitespace
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = re.sub(r'\s+', ' ', text).strip()

    return text

def is_transport_relevant(text):
    """
    Filters for anything related to Philippine Public Utility Vehicles (PUVs).
    """
    # Broad keywords covering vehicles, routes, and commuter experiences
    transport_keywords = [
        # Vehicle Types
        'jeep', 'puj', 'bus', 'pub', 'uv express', 'van', 'tricycle', 'trike', 
        'e-jeep', 'modern jeep', 'traditional jeep', 'lrt', 'mrt', 'pnr', 'taxi',
        
        # General PUV / Transport Terms
        'puv', 'public transport', 'transpo', 'pasahero', 'commuter', 'biyahe', 
        'pasada', 'driver', 'operator', 'terminal', 'fare', 'pamasahe', 'bayad',
        
        # Modernization & Regulation
        'puvmp', 'modernization', 'phaseout', 'ltfrb', 'dotr', 'carousel', 'beeps',
        
        # Service Quality (Common Filipino feedback terms)
        'trapik', 'traffic', 'siksikan', 'pila', 'hulas', 'sakay', 'baba', 'para po'
    ]
    
    text_lower = text.lower()
    
    # Filter 1: Basic Word Count (Prevents single-word spam like "Amen" or "Idol")
    if len(text_lower.split()) < 3:
        return False
        
    # Filter 2: Relevant Keyword Check
    return any(keyword in text_lower for keyword in transport_keywords)

def categorize_puv(text):
    """
    Automatically assigns a category (Jeepney, Bus, UV, Tricycle, Train, or General)
    based on keywords found in the text.
    """
    text = str(text).lower()
    
    # 1. Jeepney Keywords
    if re.search(r'\b(jeep|jeeps|jeepney|puj|modern|traditional|phaseout|e-jeep|sarao)\b', text):
        return 'Jeepney'
    
    # 2. Bus Keywords
    elif re.search(r'\b(bus|buses|pub|carousel|victory|liner|pitx)\b', text):
        return 'Bus'
    
    # 3. UV Express Keywords
    elif re.search(r'\b(uv|fx|van|gt express|vhire)\b', text):
        return 'UV Express'
    
    # 4. Tricycle Keywords
    elif re.search(r'\b(trike|tricycle|pedicab|toda|padyak)\b', text):
        return 'Tricycle'
    
    # 5. Train Keywords
    elif re.search(r'\b(mrt|lrt|pnr|train|subway)\b', text):
        return 'Train'
        
    # 6. Default if no specific vehicle is mentioned
    else:
        return 'General'

def scrape_youtube_comments(video_urls, max_comments=500):
    downloader = YoutubeCommentDownloader()
    all_data = []

    print(f" Starting scrape for {len(video_urls)} videos...")

    for url in video_urls:
        try:
            print(f"   ...scraping: {url}")
            # Note: You might need to adjust arguments based on the library version
            comments = downloader.get_comments_from_url(url, sort_by=0) 
            
            for comment in islice(comments, max_comments):
                cleaned = clean_for_sentiment(comment['text'])

                # Apply Filtering
                if cleaned and is_transport_relevant(cleaned):
                    
                    # Apply Categorization Logic HERE
                    category_label = categorize_puv(cleaned)
                    
                    all_data.append({
                        'text': cleaned,
                        'category': category_label,  # This is the new column
                        'votes': comment['votes'],
                        'time': comment['time'],
                        'video_url': url
                    })
        except Exception as e:
            print(f"  Error with {url}: {e}")

    if all_data:
        df = pd.DataFrame(all_data)

        # Remove Exact Duplicates (Vital for training data integrity)
        initial_count = len(df)
        df = df.drop_duplicates(subset=['text'])
        
        # Save to CSV
        filename = "puv_comprehensive_sentiment.csv"
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        
        print(f"\n SUCCESS!")
        print(f" Total raw relevant comments: {initial_count}")
        print(f" Unique comments for XLM-R: {len(df)}")
        print(f" Saved to: {filename}")
        
        # Show breakdown of categories found
        print("\n Category Breakdown:")
        print(df['category'].value_counts())
    else:
        print("No relevant PUV comments found.")

if __name__ == "__main__":
    # Add your target videos here
    target_videos = [
        "https://www.youtube.com/watch?v=Px4aPguNHCU",
        # Add more URLs for Bus, UV, Tricycle related videos here
    ]
    
    scrape_youtube_comments(target_videos)