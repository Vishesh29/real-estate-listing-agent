# Egypt Real Estate Listing agent

A Gradio app that searches the local Egypt listings CSV and streams buyer-focused
responses from Gemini.

## Structure

```text
app.py
real_estate_agent/
	assistant.py  # Listing context and streamed Gemini responses
	config.py     # Gemini client and environment configuration
	data.py       # CSV loading, location parsing, filtering, and dropdown data
	ui.py         # Gradio interface
tests/
	test_data.py
```

## Run

Install dependencies and provide a Gemini API key:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
python app.py
```

The app reads `egypt_real_estate_listings.csv` from the project directory.

Run the data tests with `python -m pytest -q`.
