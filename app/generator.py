import random, uuid, json
from datetime import datetime, timedelta

SOURCES = ["twitter","news","blog"]
SENTIMENTS = ["positive","negative","neutral"]
THEMES = ["product launch","pricing","customer service","layoffs"]

def random_date():
    return (datetime.now()-timedelta(days=random.randint(0,60))).isoformat()

def generate_doc():
    theme = random.choice(THEMES)

    # Contradictions
    if random.random() < 0.2:
        sentiment = "positive"
        body = f"Acme {theme} received excellent feedback from users."
    else:
        sentiment = random.choice(SENTIMENTS)
        body = f"Acme {theme} faced {sentiment} reactions from customers."

    return {
        "id": str(uuid.uuid4()),
        "source": random.choice(SOURCES),
        "posted_at": random_date(),
        "author": "user",
        "body": body,
        "url": f"https://acme.fake/{uuid.uuid4()}",
        "sentiment": sentiment
    }

docs = [generate_doc() for _ in range(1500)]
json.dump(docs, open("data/raw_docs.json","w"), indent=2)