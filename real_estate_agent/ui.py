import gradio as gr
import pandas as pd

from real_estate_agent.assistant import RealEstateAssistant
from real_estate_agent.data import get_cities, get_regions


def create_app(assistant: RealEstateAssistant, listings: pd.DataFrame) -> gr.Blocks:
    regions = get_regions(listings)
    initial_region = (
        "Cairo" if "Cairo" in regions else regions[0] if regions else None
    )
    initial_cities = get_cities(listings, initial_region)

    def update_cities(region: str | None) -> gr.Dropdown:
        cities = get_cities(listings, region)
        return gr.Dropdown(choices=cities, value=cities[0] if cities else None)

    with gr.Blocks() as app:
        gr.Markdown("# Real Estate Assistant")

        with gr.Row():
            region_input = gr.Dropdown(
                choices=regions,
                label="Region",
                value=initial_region,
            )
            city_input = gr.Dropdown(
                choices=initial_cities,
                label="City / District",
                value=initial_cities[0] if initial_cities else None,
            )
            listing_count_input = gr.Dropdown(
                choices=list(range(1, 20)), label="Listings to consider", value=5
            )

        prompt_input = gr.Textbox(
            label="What are you looking for?",
            placeholder="Describe your budget, property type, and requirements.",
            lines=3,
        )
        response_output = gr.Markdown(label="Response")
        submit_button = gr.Button("Search listings")

        region_input.change(
            fn=update_cities,
            inputs=region_input,
            outputs=city_input,
        )
        submit_button.click(
            fn=assistant.stream_answer,
            inputs=[
                prompt_input,
                region_input,
                city_input,
                listing_count_input,
            ],
            outputs=response_output,
        )

    return app