import os
import smtplib
from email.message import EmailMessage


def send_email_alert(subject: str, body: str) -> tuple[bool, str]:
    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    sender = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    recipient = os.getenv("ALERT_EMAIL")

    if not all([host, sender, password, recipient]):
        return False, "Email alert is not configured. Set SMTP_HOST, SMTP_USER, SMTP_PASSWORD, and ALERT_EMAIL."

    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)

    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            server.starttls()
            server.login(sender, password)
            server.send_message(message)
        return True, "Alert email sent successfully."
    except Exception as error:
        return False, f"Alert email failed: {error}"
