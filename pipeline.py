import spacy
import joblib

nlp = spacy.load("en_core_web_sm")

category_model = joblib.load("model/category_classifier.joblib")
urgency_model = joblib.load("model/urgency_classifier.joblib")

def run_pipeline(text: str) -> dict:
    doc = nlp(text)

    tokens = [token.text for token in doc if not token.is_space]

    entities = [
        {"text": ent.text, "label": ent.label_}
        for ent in doc.ents
    ]

    keywords = list(set([
        token.lemma_.lower()
        for token in doc
        if token.pos_ in ("NOUN", "VERB", "PROPN")
        and not token.is_stop
        and not token.is_punct
        and len(token.text) > 2
    ]))

    category = category_model.predict([text])[0]
    category_proba = dict(zip(
        category_model.classes_,
        category_model.predict_proba([text])[0].round(3).tolist()
    ))

    urgency_raw = urgency_model.predict([text])[0]
    urgency_flag = bool(urgency_raw)

    return {
        "token_count": len(tokens),
        "named_entities": entities,
        "keywords": keywords,
        "complaint_category": category,
        "category_confidence": category_proba,
        "urgency_flag": urgency_flag
    }