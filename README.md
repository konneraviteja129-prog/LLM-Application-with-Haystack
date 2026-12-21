# Haystack FAQ Assistant

## Week 1 Output
This project uses Haystack to answer questions from a set of college FAQs. The data is a sample dataset of 10 made-up question-and-answer pairs. It retrieves the closest FAQs with BM25 and passes them to an OpenAI model to write the answer (see results/week1_results.csv).

## Run
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    export OPENAI_API_KEY="your-key"
    python src/app.py

## Structure
- src/ : application code (app.py is the entry point)
- data/ : input FAQs
- results/ : pipeline output
- Configuration: the OPENAI_API_KEY environment variable

## Data flow
    CSV -> Documents -> InMemoryDocumentStore
                              |
    Question -----------> BM25 Retriever -> Prompt -> Generator -> Answer
