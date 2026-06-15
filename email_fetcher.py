import imaplib
import email
from email.header import decode_header
import os
from dotenv import load_dotenv

load_dotenv()

def fetch_emails(limit: int = 10, folder: str = "INBOX") -> list:
    EMAIL = os.getenv("EMAIL_ADDRESS")
    PASSWORD = os.getenv("EMAIL_PASSWORD")
    SERVER = os.getenv("IMAP_SERVER", "imap.gmail.com")
    PORT = int(os.getenv("IMAP_PORT", 993))

    mail = imaplib.IMAP4_SSL(SERVER, PORT)
    mail.login(EMAIL, PASSWORD)
    mail.select(folder)

    _, message_ids = mail.search(None, "ALL")
    ids = message_ids[0].split()
    latest_ids = ids[-limit:]

    emails = []

    for msg_id in reversed(latest_ids):
        _, msg_data = mail.fetch(msg_id, "(RFC822)")
        raw = msg_data[0][1]
        msg = email.message_from_bytes(raw)

        subject, encoding = decode_header(msg["Subject"])[0]
        if isinstance(subject, bytes):
            subject = subject.decode(encoding or "utf-8", errors="ignore")

        sender = msg.get("From", "")
        date = msg.get("Date", "")

        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body = part.get_payload(decode=True).decode(
                        errors="ignore"
                    )
                    break
        else:
            body = msg.get_payload(decode=True).decode(errors="ignore")

        emails.append({
            "id": msg_id.decode(),
            "from": sender,
            "date": date,
            "subject": subject,
            "body": body.strip()
        })

    mail.logout()
    return emails