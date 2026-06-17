# Release Notes

## v1.0.0

Final prototype release for the Diyanet-sourced semantic fetva search demo.

This version closes the project as a source-grounded retrieval system rather than a fatwa-generating chatbot.

### Included

* FastAPI backend with category-aware semantic search.
* Hybrid TF-IDF and embedding retrieval.
* Cross-encoder reranking for candidate fetva records.
* User-facing source links and snippets.
* Safety language that avoids producing new religious rulings.
* No-result regression tests for out-of-dataset queries.
* Small manual benchmark against Diyanet search results.

### Out of Scope

* Generative fatwa answers.
* LLM agent behavior.
* Religious interpretation beyond the indexed source texts.
* Claims that the prototype represents the full Diyanet corpus.

