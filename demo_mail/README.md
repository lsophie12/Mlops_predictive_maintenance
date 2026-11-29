# 📧 Envoi d'e-mails avec Gmail et Python (SMTP)

Ce script Python (`test_smtp.py`) permet d’envoyer des e-mails automatiquement à l’aide de la bibliothèque standard `smtplib` de Python. Il est compatible avec les comptes Gmail, à condition d’utiliser une **clé d’application** (App Password) pour des raisons de sécurité.

---

## 🔐 Étape 1 : Activer la vérification en deux étapes sur votre compte Google

Avant de créer une clé d’application, vous devez activer la **vérification en deux étapes** sur votre compte Google :

1. Accédez à [https://myaccount.google.com/security](https://myaccount.google.com/security)
2. Dans la section **"Connexion à Google"**, cliquez sur **"Validation en deux étapes"**
3. Activez-la et suivez les instructions (numéro de téléphone requis)

---

## 🔑 Étape 2 : Générer une clé d'application (App Password)

1. Toujours sur [https://myaccount.google.com/security](https://myaccount.google.com/security), descendez jusqu'à **"Mots de passe des applications"**
2. Si l'option n’apparaît pas, c’est que la validation en deux étapes n’est pas encore activée
3. Cliquez sur **"Mots de passe des applications"**
4. Sélectionnez :
   - **Application** : _Mail_
   - **Appareil** : _Autre (donnez un nom, par exemple `python-script`)_
5. Cliquez sur **Générer**
6. Un mot de passe à 16 caractères apparaît. **Copiez-le et conservez-le dans un endroit sûr**. Ce sera votre `app_password`.

---

## ✏️ Étape 3 : Modifier le script Python

Dans `test_smtp.py`, modifiez les lignes suivantes :

```python
# Remplacez par votre adresse Gmail
sender_email = "votre_adresse@gmail.com"

# Remplacez par le mot de passe de l'application (pas votre vrai mot de passe Gmail)
password = "votre_clé_d_application"

# Remplacez par le destinataire de l’e-mail
receiver_email = "destinataire@gmail.com"
```

---

## 🚀 Étape 4 : Lancer le script

Lancez le script via un terminal :

```bash
python test_smtp.py
```

Si tout est correctement configuré, un email est envoyé depuis votre compte Gmail au destinataire.
PS: dans le cadre du projet fraud detection, vous pouvez vous envoyez le mail à vous même !
