import asyncio
import os
from typing import Literal

from utils.log import logger
from pydantic import BaseModel, field_validator

from skills.transportation.ors_client import format_directions, geocode, get_directions
from skills.transportation.prompts import TRANSPORTATION_INTENT_PROMPT
from utils.llm_structured_output import generate_structured_output

_UNKNOWN_SENTINEL = {"unknown", "n/a", "none", "unspecified", "not specified", "not provided"}


class TransportationIntent(BaseModel):
    origin: str = "London"
    destination: str
    mode: Literal["driving-car", "foot-walking", "cycling-regular"] = "driving-car"
    public_transport_requested: bool = False

    @field_validator("origin")
    @classmethod
    def origin_not_unknown(cls, v: str) -> str:
        if v.strip().lower() in _UNKNOWN_SENTINEL:
            return "London"
        return v

    @field_validator("destination")
    @classmethod
    def destination_not_unknown(cls, v: str) -> str:
        if v.strip().lower() in _UNKNOWN_SENTINEL:
            raise ValueError("Destination could not be determined from the query")
        return v


async def handle_transportation(query: str) -> str:
    logger.debug(f"TRANSPORTATION: {query}")

    try:
        intent: TransportationIntent = await asyncio.to_thread(
            generate_structured_output,
            model_name=os.environ["MODEL_GENERALIST"],
            user_prompt=query,
            system_prompt=TRANSPORTATION_INTENT_PROMPT,
            pydantic_model=TransportationIntent,
        )
    except Exception as e:
        logger.error(f"Failed to parse transportation intent: {e}")
        return "I couldn't understand the origin and destination from your query. Please try rephrasing."

    logger.debug(f"Route: {intent.origin!r} → {intent.destination!r} via {intent.mode}")

    if intent.public_transport_requested:
        return (
            "Public transport routing isn't currently available. "
            "I can give you driving, walking, or cycling directions instead — just let me know which you'd prefer."
        )

    try:
        origin_coords, dest_coords = await asyncio.gather(
            geocode(intent.origin),
            geocode(intent.destination),
        )
    except ValueError as e:
        logger.error(e)
        return f"I couldn't find that location: {e}"

    try:
        data = await get_directions(origin_coords, dest_coords, intent.mode)
    except Exception as e:
        logger.error(f"Directions request failed: {e!r}")
        return f"I couldn't retrieve directions ({e}). Please check your ORS API key or try again."

    return format_directions(intent.origin, intent.destination, data)
