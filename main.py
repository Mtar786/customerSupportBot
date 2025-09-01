"""Command‑line interface for the FAQ chatbot.

Run this script to interact with the chatbot from your terminal. The
chatbot will load FAQs from ``data/faqs.json`` and documentation from
``docs/`` relative to the location of this script. To exit the chat,
type ``exit`` or press Ctrl‑C.
"""

import os
from chatbot.faq_chatbot import FAQChatbot


def run_cli() -> None:
    """Start a command‑line session with the FAQ chatbot."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    faq_file = os.path.join(base_dir, "data", "faqs.json")
    docs_dir = os.path.join(base_dir, "docs")
    # Instantiate the bot with a context window of 2 and a modest similarity threshold
    bot = FAQChatbot(faq_file, docs_dir=docs_dir, context_window=2, threshold=0.2)
    print("Welcome to the Customer Support FAQ Chatbot!")
    print("Ask a question or type 'exit' to quit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()  # Move to next line on EOF or interrupt
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            break
        answer, score = bot.answer(user_input)
        if answer:
            print(f"Bot: {answer}")
        else:
            print("Bot: I'm sorry, I don't know the answer to that question yet. Please try rephrasing or check our documentation.")
    print("Goodbye!")


if __name__ == "__main__":
    run_cli()