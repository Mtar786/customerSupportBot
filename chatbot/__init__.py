"""Top-level package for the Customer Support FAQ Chatbot.

This package exposes the :class:`FAQChatbot` class that loads FAQs
and documentation, builds a TF–IDF similarity index and returns answers to
user queries. See `faq_chatbot.py` for the implementation.
"""

from .faq_chatbot import FAQChatbot  # noqa: F401