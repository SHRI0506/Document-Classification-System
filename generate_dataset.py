import pandas as pd
import random

classes = ["invoice", "resume", "report", "letter", "research"]

templates = {
    "invoice": [
        "Invoice ID {} total amount {} rupees GST included payment due",
        "Billing statement invoice {} amount {} paid or pending",
        "Tax invoice {} total payable {} rupees"
    ],
    "resume": [
        "Experienced software engineer with {} years in Python Java SQL",
        "Skilled developer with expertise in AI ML cloud computing",
        "Graduate with knowledge of algorithms data structures"
    ],
    "report": [
        "This report analyzes system performance and evaluation metrics",
        "Detailed report on implementation results and analysis",
        "Annual performance report with insights and conclusions"
    ],
    "letter": [
        "Dear sir I am writing this letter regarding my application",
        "Respected madam please approve my request for leave",
        "Formal letter requesting permission for submission"
    ],
    "research": [
        "This research paper discusses machine learning deep learning models",
        "Study on artificial intelligence and neural networks",
        "Analysis of NLP transformer models performance"
    ]
}

data = []

for label in classes:
    for _ in range(300):   # 🔥 300 per class = 1500 total
        text = random.choice(templates[label])
        text = text.format(random.randint(1,9999), random.randint(1000,50000))
        data.append([text, label])

df = pd.DataFrame(data, columns=["text", "label"])
df.to_csv("dataset.csv", index=False)

print("Dataset created:", len(df))