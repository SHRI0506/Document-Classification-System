import pandas as pd
import random

classes = ["invoice", "resume", "report", "letter", "research"]

invoice_samples = [
    "Invoice number {} with total amount {} rupees including GST",
    "Payment due for invoice {} amount {}",
    "Billing statement invoice {} total {}",
    "Invoice {} generated for purchase amount {}",
    "Tax invoice {} amount payable {} rupees"
]

resume_samples = [
    "Experienced software engineer with {} years of experience in Python and Java",
    "Skilled data analyst with expertise in machine learning and data visualization",
    "Seeking position as developer with knowledge of cloud computing and AI",
    "Graduate with strong background in algorithms and problem solving",
    "Resume of candidate with skills in programming and software development"
]

report_samples = [
    "This report analyzes the performance of the system over the past year",
    "Detailed report on project implementation and evaluation results",
    "The report provides insights into market trends and analysis",
    "Performance report including metrics, graphs, and observations",
    "Annual report summarizing activities and achievements"
]

letter_samples = [
    "Dear Sir, I am writing to inform you about the meeting scheduled tomorrow",
    "Respected Madam, please consider my request for leave approval",
    "This letter is to notify you about the upcoming event",
    "Formal letter requesting permission for project submission",
    "I hope this letter finds you well and in good health"
]

research_samples = [
    "This research paper explores deep learning techniques for image classification",
    "Study on artificial intelligence and its applications in healthcare",
    "Research on machine learning algorithms and performance evaluation",
    "Analysis of neural networks for predictive modeling",
    "Paper discussing advancements in natural language processing"
]

def generate_text(samples):
    text = random.choice(samples)
    return text.format(random.randint(100,9999), random.randint(1000,50000))


data = []

for label in classes:
    for _ in range(200):

        if label == "invoice":
            text = generate_text(invoice_samples)

        elif label == "resume":
            text = generate_text(resume_samples)

        elif label == "report":
            text = generate_text(report_samples)

        elif label == "letter":
            text = generate_text(letter_samples)

        elif label == "research":
            text = generate_text(research_samples)

        data.append([text, label])


df = pd.DataFrame(data, columns=["text", "label"])

df = df.sample(frac=1).reset_index(drop=True)

df.to_csv("dataset/dataset.csv", index=False)

print("Dataset generated successfully with", len(df), "samples")