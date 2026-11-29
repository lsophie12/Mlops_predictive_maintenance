from email import message_from_string
from email.header import decode_header, make_header

from monitoring.send_alert import send_alert


def test_send_alert_sends_html_report(tmp_path, monkeypatch):
    report_path = tmp_path / "data_drift_report.html"
    report_path.write_text("<html><body>Rapport</body></html>", encoding="utf-8")

    for variable, value in {
        "SMTP_HOST": "smtp.example.com",
        "SMTP_USER": "sender@example.com",
        "SMTP_PASSWORD": "secret",
        "ALERT_EMAIL": "recipient@example.com",
    }.items():
        monkeypatch.setenv(variable, value)

    class FakeSMTP:
        sent = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def starttls(self):
            pass

        def login(self, user, password):
            assert user == "sender@example.com"
            assert password == "secret"

        def sendmail(self, sender, receiver, text):
            self.sent = True
            assert sender == "sender@example.com"
            assert receiver == "recipient@example.com"
            message = message_from_string(text)
            subject = str(make_header(decode_header(message["Subject"])))
            assert subject == "Drift détecté sur 2 variable(s)"
            assert any(
                part.get_filename() == "data_drift_report.html"
                for part in message.walk()
            )

    smtp = FakeSMTP()
    monkeypatch.setattr("monitoring.send_alert.smtplib.SMTP", lambda *args: smtp)

    send_alert(
        alert_text="Dérive détectée sur 2 variable(s)",
        drifted_columns=2,
        report_path=report_path,
    )

    assert smtp.sent is True
