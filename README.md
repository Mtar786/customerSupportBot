# Customer Support FAQ Chatbot

This project implements a simple yet effective customer support chatbot that answers user
queries by retrieving information from pre‑defined FAQs and documentation. It is designed
to demonstrate a **retrieval‑based** approach: instead of generating responses from
scratch, the chatbot searches a knowledge base of questions and answers or relevant
documentation and returns the most appropriate answer.

## Features

- **Retrieval‑based FAQ matching** – The chatbot uses TF–IDF vectorisation and
  cosine similarity to match user queries to existing FAQs and documentation.
- **Extensible knowledge base** – FAQs are stored in a JSON file
  (`data/faqs.json`) and additional text documentation can be placed in the
  `docs/` directory. You can extend either of these to teach the bot about
  new subjects.
- **Contextual responses** – The bot remembers the last few user queries and
  includes them when matching the current question, improving its ability to
  resolve pronouns or follow‑up questions.
- **Command‑line interface** – A simple interactive CLI (`main.py`) allows you
  to chat with the bot from your terminal and view responses in real time.

## Why a retrieval‑based chatbot?

Chatbots generally fall into two broad categories: **retrieval‑based** and
**generative**. A retrieval‑based chatbot stores a set of possible responses and
looks up the best one when a question is asked. Generative chatbots, by
contrast, use large language models to create new responses on the fly. Retrieval‑
based bots are attractive because they are lightweight and safe; they do not
invent new information. As noted in an overview of chatbot types, retrieval‑
based chatbots “retrieve responses from a predefined set of responses on a
lookup table,” whereas generative bots “are capable of generating new
responses on their own without a lookup table”【207960241002439†L81-L85】.
Generative models also require much more data and compute to train【207960241002439†L87-L90】,
while a retrieval‑based bot can be built from small datasets and run quickly on
modest hardware.

The data used by a retrieval‑based system can come from many sources; for
example, datasets may be stored in JSON, CSV or HTML, and they often contain
questions paired with tags or intents that map to responses【207960241002439†L127-L133】.
Before training or vectorising the data, it is important to preprocess it by
removing punctuation, converting text to lower‑case and applying stemming or
lemmatisation【207960241002439†L166-L168】. This project follows similar
principles when loading and preparing the knowledge base.

## Getting started

1. **Clone the repository**  
   Download or clone this project to your local machine.

2. **Create a virtual environment (recommended)**  
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the chatbot**  
   ```bash
   python main.py
   ```
   The bot will load the FAQs from `data/faqs.json` and any text files in the
   `docs/` directory. Type your question and press Enter to receive a response.
   Type `exit` or press `Ctrl‑C` to quit.

## Project structure

```
customer_support_faq_chatbot/
├── chatbot/
│   ├── __init__.py            – Package definition
│   ├── data_loader.py         – Functions to load FAQs and documentation
│   ├── similarity.py          – TF–IDF vectoriser and similarity search
│   └── faq_chatbot.py         – Chatbot class with contextual matching
├── data/
│   └── faqs.json              – Sample FAQs with questions and answers
├── docs/
│   └── sample_docs.txt        – Example text documentation
├── main.py                    – Command‑line interface for interacting with the bot
├── README.md                  – Project overview and instructions (this file)
├── requirements.txt           – Python dependencies
└── .gitignore                 – Files and directories to exclude from git
```

## Customising the knowledge base

### Adding new FAQs

The file `data/faqs.json` contains a list of question–answer pairs. Each entry has
two keys:

```json
{
  "question": "How do I reset my password?",
  "answer": "To reset your password, click 'Forgot password' on the login page and follow the instructions."
}
```

To add a new FAQ, insert a new object into the JSON array with your own
question and answer. After editing, restart the bot to reload the data.

### Adding documentation

Place `.txt` or `.md` files in the `docs/` directory. Each file can contain
multiple paragraphs. The bot splits the file into paragraphs on blank lines and
indexes each paragraph separately. Make sure to remove any confidential or
sensitive information before adding it to the docs folder.

## How it works

1. **Loading data** – The `data_loader.py` module reads the FAQs from the JSON
   file and splits each document in `docs/` into paragraphs.
2. **Preprocessing** – Text is lowercased, stop‑words are removed and simple
   punctuation is stripped to reduce noise.
3. **Vectorisation** – All questions and document paragraphs are converted to
   TF–IDF vectors using Scikit‑learn’s `TfidfVectorizer`. This creates a
   high‑dimensional representation of each text snippet.
4. **Similarity search** – When a user submits a query, the bot combines it
   with the last few questions in the conversation to capture context. The same
   vectoriser transforms this combined query into a vector. Cosine similarity is
   then computed between the query vector and the vectors of all knowledge base
   entries. The entry with the highest similarity above a threshold is returned
   as the answer; otherwise, the bot apologises and asks the user to rephrase.

This approach is simple but effective for small datasets. You can improve
accuracy by increasing the size of the FAQ list, cleaning the text more
thoroughly, or experimenting with different vectorisation methods such as word
embeddings or transformer‑based encoders. See the reference article on
retrieval‑based chatbots for additional improvement ideas like adjusting
n‑gram ranges or increasing dataset size【207960241002439†L242-L247】.

## Limitations and future work

- **Limited knowledge base** – The bot cannot answer questions outside of its
  knowledge base. If no entry surpasses the similarity threshold, it will
  politely refuse.
- **Simple context tracking** – Context tracking is rudimentary; pronoun
  resolution and multi‑turn dialogues may require more sophisticated
  techniques.
- **Standalone script** – This implementation runs entirely offline and does
  not integrate with messaging platforms. You can adapt it into a web API or
  chatbot interface using frameworks like Flask or FastAPI.

Feel free to fork this project and extend it. Contributions and suggestions
are welcome!