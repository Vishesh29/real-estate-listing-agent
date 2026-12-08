import pandas as pd

from real_estate_agent.assistant import RealEstateAssistant


class FakeChunk:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, chunks=None, error=None):
        self.chunks = chunks or []
        self.error = error
        self.call = None

    def generate_content_stream(self, **kwargs):
        self.call = kwargs
        if self.error:
            raise self.error
        yield from self.chunks


class FakeClient:
    def __init__(self, models):
        self.models = models


def make_assistant(models):
    listings = pd.DataFrame(
        [
            {
                "region": "Giza",
                "city": "6th of October",
                "location": "Palm Hills, 6th of October, Giza",
                "price": 100,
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