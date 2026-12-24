import os
import sys
from pathlib import Path

if __package__:
    from ChatBot import mailer
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import mailer


def main() -> None:
    mail_from = os.getenv("MAIL_FROM")
    if not mail_from:
        print("MailError")
        return

    try:
        mailer.send_email(
            mail_from,
            "RAG Chatbot test mail",
            "<p>This is a test message from RAG Chatbot.</p>",
        )
    except mailer.MailError as exc:
        if exc.status_code is None:
            print(type(exc).__name__)
        else:
            print(f"{type(exc).__name__} {exc.status_code}")
    else:
        print("sent")


if __name__ == "__main__":
    main()
