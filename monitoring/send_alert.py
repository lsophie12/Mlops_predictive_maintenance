import os
import smtplib
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path


def send_alert(
    alert_text: str,
    drifted_columns: int,
    report_path: str | Path,
) -> None:
    """Envoie l'alerte avec le rapport HTML en pièce jointe."""
    sender_email = os.environ["SMTP_USER"]
    app_password = os.environ["SMTP_PASSWORD"]
    receiver_email = os.environ["ALERT_EMAIL"]
    report_file = Path(report_path)

    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = receiver_email
    message["Subject"] = f"Drift détecté sur {drifted_columns} variable(s)"
    message.attach(MIMEText(alert_text, "plain"))

    attachment = MIMEApplication(report_file.read_bytes(), _subtype="html")
    attachment.add_header(
        "Content-Disposition",
        "attachment",
        filename=report_file.name,
    )
    message.attach(attachment)

    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.starttls()
        server.login(sender_email, app_password)
        server.sendmail(
            sender_email,
            receiver_email,
            message.as_string(),
        )

    print("Alerte e-mail envoyée.")
