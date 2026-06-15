from huggingface_hub import HfApi

api = HfApi()
H
# Create repository on HuggingFace
api.create_repo(
    repo_id="Hariharan1604/legal-complaint-classifier",
    exist_ok=True
)

# Upload category model
api.upload_file(
    path_or_fileobj="model/category_classifier.joblib",
    path_in_repo="category_classifier.joblib",
    repo_id="Hariharan1604/legal-complaint-classifier"
)

# Upload urgency model
api.upload_file(
    path_or_fileobj="model/urgency_classifier.joblib",
    path_in_repo="urgency_classifier.joblib",
    repo_id="ariharan1604/legal-complaint-classifier"
)

print("Done. Model is live on HuggingFace.")