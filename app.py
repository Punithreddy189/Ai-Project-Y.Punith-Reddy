from flask import Flask, request, jsonify, render_template
from transformers import pipeline
import os
import requests
from bs4 import BeautifulSoup
import nltk

# ======================================================================
# Manually specify the NLTK data path
# ======================================================================
nltk_data_path = os.path.join(os.getenv('APPDATA'), 'nltk_data')
if os.path.exists(nltk_data_path):
    nltk.data.path.append(nltk_data_path)
    print(f"==> Manually added NLTK data path: {nltk_data_path}")
# ======================================================================

app = Flask(__name__)

# --- Load Your ENGLISH Model ---
model_path = "./bart-cnn-finetuned-final" 
if not os.path.exists(model_path):
    raise OSError(f"Model directory not found at '{model_path}'.")

print("Loading English summarizer model...")
summarizer = pipeline("summarization", model=model_path, tokenizer=model_path)
print("Model loaded successfully!")


# --- Helper Function to get text from a URL ---
def get_text_from_url(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'lxml')
        
        paragraphs = soup.find_all('p')
        article_text = ' '.join([p.get_text() for p in paragraphs])
        
        if len(article_text.strip()) < 200:
            return None, "Failed to extract a meaningful article from this URL."

        return article_text, None
    except Exception as e:
        return None, f"An error occurred while fetching the URL: {e}"


# --- Helper Function for summarization with better error handling ---
def generate_summary(text, length='medium'):
    try:
        length_config = { "short": (20, 60), "medium": (60, 160), "long": (160, 250) }
        min_len, max_len = length_config.get(length, (60, 160))
        
        summary_list = summarizer(text, max_length=max_len, min_length=min_len, do_sample=False)
        
        if not summary_list:
            raise ValueError("Model returned an empty result.")
            
        return summary_list[0]['summary_text']
    except IndexError:
        # This specifically catches the 'index out of range' error
        raise ValueError("The model failed to process the text from this URL due to its format.")
    except Exception as e:
        # Catch any other potential errors during summarization
        raise ValueError(f"An error occurred in the summarization model: {e}")


@app.route('/')
def home():
    return render_template('index.html')


# --- Route for summarizing pasted text ---
@app.route('/summarize', methods=['POST'])
def summarize_text_route():
    try:
        data = request.get_json()
        article = data.get('article_text', '')
        length = data.get('length', 'medium')
        
        if not article or len(article.strip()) < 50:
            return jsonify({'error': 'Please provide an article with at least 50 characters.'}), 400

        final_summary = generate_summary(article, length)
        return jsonify({'summary': final_summary})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# --- Route for summarizing from a URL ---
@app.route('/summarize-url', methods=['POST'])
def summarize_url_route():
    try:
        data = request.get_json()
        url = data.get('article_url', '')
        length = data.get('length', 'medium')

        if not url:
            return jsonify({'error': 'Please provide a URL.'}), 400
        
        article, error = get_text_from_url(url)
        if error:
            return jsonify({'error': error}), 400

        final_summary = generate_summary(article, length)
        return jsonify({'summary': final_summary})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    try:
        nltk.data.find("tokenizers/punkt")
    except (OSError, LookupError):
        nltk.download("punkt")
    app.run(host='0.0.0.0', port=5000)