from flask import Flask, render_template, request
import pickle
import pytesseract
from PIL import Image
import requests
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ✅ Load trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# 🔑 Add your News API key here
API_KEY = "your_api_key_here"


# ✅ 1. Prediction function
def predict_news(text):
    text_vec = vectorizer.transform([text])

    prediction = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0]

    real_percent = round(prob[1] * 100, 2)
    fake_percent = round(prob[0] * 100, 2)

    return prediction, real_percent, fake_percent


# ✅ 2. Fetch related news from API
def check_news_api(query):
    url = f"https://newsapi.org/v2/everything?q={query}&apiKey={API_KEY}"
    response = requests.get(url)
    data = response.json()

    articles = []
    if data.get("status") == "ok":
        for article in data["articles"][:3]:
            articles.append(article["title"])

    return articles


# ✅ 3. Similarity check
def check_similarity(input_text, articles):
    scores = []
    input_vec = vectorizer.transform([input_text])

    for art in articles:
        art_vec = vectorizer.transform([art])
        score = cosine_similarity(input_vec, art_vec)[0][0]
        scores.append(score)

    return max(scores) if scores else 0


# ✅ 4. Home route
@app.route('/')
def home():
    return render_template('index.html')


# ✅ 5. Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    text = request.form.get('news')
    file = request.files.get('image')

    # 🖼️ If image uploaded → OCR
    if file and file.filename != "":
        img = Image.open(file)
        text = pytesseract.image_to_string(img)

    # 🤖 ML prediction
    prediction, real_percent, fake_percent = predict_news(text)

    # 🌐 Fetch real news + similarity
    articles = check_news_api(text)
    similarity = check_similarity(text, articles)

    # 🎯 Final decision
    if similarity > 0.3:
        final_result = "REAL (Verified by News)"
    else:
        final_result = prediction

    # 📤 Send to frontend
    return render_template(
        'index.html',
        prediction=final_result,
        real_percent=real_percent,
        fake_percent=fake_percent,
        articles=articles,
        input_text=text
    )


# ✅ 6. Run app
if __name__ == "__main__":
    app.run(debug=True)
