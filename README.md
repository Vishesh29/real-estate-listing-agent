# Egypt Real Estate Listing agent

A Gradio app that uses a LangGraph workflow to extract buyer requirements, find
matching Egypt listings, and stream a buyer-focused response from Gemini.

## Structure

```text
app.py
real_estate_agent/
		assistant.py  # LangGraph search workflow and streamed Gemini responses
	config.py     # Gemini client and environment configuration
		data.py       # CSV loading, location parsing, requirement filters, and dropdown data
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

The app reads `egypt_real_estate_listings.csv` from the project directory. The
workflow extracts bedroom/BHK, bathroom, budget, property type, must-have terms,
and softer preferences from each request. It applies available structured
filters to the selected city and region before sending matching listing details
to Gemini. Price, type, bedrooms, bathrooms, and description columns are used
when present in the CSV.

Run the data tests with `python -m pytest -q`.
