from pathlib import Path

from real_estate_agent.assistant import RealEstateAssistant
from real_estate_agent.config import create_gemini_client
from real_estate_agent.data import load_listings
from real_estate_agent.ui import create_app


def main() -> None:
    project_root = Path(__file__).resolve().parent
    listings = load_listings(project_root / "egypt_real_estate_listings.csv")
    assistant = RealEstateAssistant(create_gemini_client(), listings)
    app = create_app(assistant, listings)
    app.launch()


if __name__ == "__main__":
    main()