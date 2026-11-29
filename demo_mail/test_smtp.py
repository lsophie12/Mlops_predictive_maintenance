import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# Informations d'authentification
sender_email = "votremail@gmail.com"
app_password = "votre mot de passe d'application"
receiver_email = "ledestinataire@gmail.com"

# Créer l'objet de message
msg = MIMEMultipart()
msg["From"] = sender_email
msg["To"] = receiver_email
msg["Subject"] = "Test d'envoi via SMTP"

# Corps du mail
body = "Bonjour,\nCeci est un test d'envoi d'un e-mail via SMTP."
msg.attach(MIMEText(body, "plain"))

try:
    # Connexion au serveur SMTP de Gmail
    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()  # Sécuriser la connexion
    server.login(sender_email, app_password)  # Authentification

    # Envoi du mail
    text = msg.as_string()
    server.sendmail(sender_email, receiver_email, text)

    print("E-mail envoyé avec succès!")
except Exception as e:
    print(f"Erreur lors de l'envoi : {e}")
finally:
    server.quit()  # Fermer la connexion
