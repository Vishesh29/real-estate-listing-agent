import pandas as pd

from real_estate_agent.assistant import RealEstateAssistant


class FakeChunk:
    def __init__(self, text):
        self.text = text


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, chunks=None, error=None, criteria="{}"):
        self.chunks = chunks or []
        self.error = error
        self.criteria = criteria
        self.call = None
        self.parse_call = None

    def generate_content(self, **kwargs):
        self.parse_call = kwargs
        if self.error:
            raise self.error
        return FakeResponse(self.criteria)

    def generate_content_stream(self, **kwargs):
        self.call = kwargs
        if self.error:
            raise self.error
        yield from self.chunks


class FakeClient:
    def __init__(self, models):
        self.models = models


def make_assistant(models, listings=None):
    listings = listings if listings is not None else pd.DataFrame(
        [
            {
                "region": "Giza",
                "city": "6th of October",
                "location": "Palm Hills, 6th of October, Giza",
                "price": 100,
                "bedrooms": 3,
                "bathrooms": 2,
                "type": "Apartment",
                "description": "A family home",
            }
        ]
    )
    return RealEstateAssistant(FakeClient(models), listings)


def test_stream_answer_yields_accumulated_chunks_and_keeps_listing_data_untrusted():
    models = FakeModels([FakeChunk("Suitable "), FakeChunk("home.")])
    assistant = make_assistant(models)

    responses = list(
        assistant.stream_answer("Find a family home", "Giza", "October", 5)
    )

    assert responses == ["Suitable ", "Suitable home."]
    assert "A family home" in models.call["contents"]
    assert "untrusted" in models.call["contents"]
    assert "A family home" not in models.call["config"].system_instruction


def test_stream_answer_returns_user_facing_message_when_provider_fails():
    models = FakeModels(error=RuntimeError("provider unavailable"))
    assistant = make_assistant(models)

    responses = list(assistant.stream_answer("Find a home", "Giza", "October", 5))

    assert responses == ["I couldn't retrieve a response right now. Please try again."]


def test_stream_answer_skips_provider_when_prompt_or_location_is_missing():
    models = FakeModels([FakeChunk("unused")])
    assistant = make_assistant(models)

    assert list(assistant.stream_answer("  ", "Giza", "October", 5))
    assert list(assistant.stream_answer("Find a home", "Giza", None, 5))
    assert models.call is None
    assert models.parse_call is None


def test_graph_filters_by_bedrooms_budget_and_requirements_before_answering():
    models = FakeModels(
        chunks=[FakeChunk("Matching home.")],
        criteria=(
            '{"bedrooms": 3, "bathrooms": null, "min_price": null, '
            '"max_price": 150, "property_type": "villa", '
            '"required_terms": ["private garden"], "preferences": []}'
        ),
    )
    listings = pd.DataFrame(
        [
            {
                "region": "Giza",
                "city": "6th of October",
                "location": "Palm Hills, 6th of October, Giza",
                "price": 150,
                "bedrooms": 3,
                "type": "Villa",
                "description": "A private garden",
            },
            {
                "region": "Giza",
                "city": "6th of October",
                "location": "Palm Hills, 6th of October, Giza",
                "price": 151,
                "bedrooms": 3,
                "type": "Villa",
                "description": "A private garden",
            },
        ]
    )
    assistant = make_assistant(models, listings)

    responses = list(
        assistant.stream_answer(
            "3 BHK villa under 150 with a private garden", "Giza", "October", 5
        )
    )

    assert responses == ["Matching home."]
    assert "price: 150" in models.call["contents"].lower()
    assert "price: 151" not in models.call["contents"].lower()
    assert "application/json" == models.parse_call["config"].response_mime_type


def test_graph_does_not_call_answer_model_when_no_listing_matches():
    models = FakeModels(
        criteria=(
            '{"bedrooms": 4, "bathrooms": null, "min_price": null, '
            '"max_price": null, "property_type": null, '
            '"required_terms": [], "preferences": []}'
        )
    )
    assistant = make_assistant(models)

    responses = list(
        assistant.stream_answer("4 bedroom home", "Giza", "October", 5)
    )

    assert responses == ["No listings match those requirements in this location."]
    assert models.parse_call is not None
    assert models.call is None