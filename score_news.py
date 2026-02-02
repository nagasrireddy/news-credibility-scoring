import joblib
from preprocess import clean_text

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def get_credibility_score(news_text):
    clean = clean_text(news_text)
    vec = vectorizer.transform([clean])

    prob_real = model.predict_proba(vec)[0][1]
    score = round(prob_real * 100, 2)

    return score

# Test
sample_news = input("Enter news text: ")
score = get_credibility_score(sample_news)


def get_credibility_band(score):
    if score >= 70:
        return "High Credibility"
    elif score >= 40:
        return "Medium Credibility"
    else:
        return "Low Credibility"
score = get_credibility_score(sample_news)
band = get_credibility_band(score)
print(f"Credibility Score: {score}/100 ({band})")

