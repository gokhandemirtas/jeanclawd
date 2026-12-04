TRANSPORTATION_INTENT_PROMPT = """Extract the origin, destination, and travel mode from the user's navigation query.

Defaults (apply when not explicitly stated):
- origin: London
- mode: driving-car

Travel modes (supported):
- driving-car: driving, by car, or any unspecified/public transport request
- foot-walking: walking, on foot
- cycling-regular: cycling, by bike

If the user asks about public transport (buses, tubes, trains, transit), set mode to driving-car and set public_transport_requested to true.

Examples:
- "how do I get to Chelsea" → origin: London, destination: Chelsea, mode: driving-car, public_transport_requested: false
- "how do I get from Putney to Chelsea by tube" → origin: Putney, destination: Chelsea, mode: driving-car, public_transport_requested: true
- "drive from Manchester to Leeds" → origin: Manchester, destination: Leeds, mode: driving-car, public_transport_requested: false
- "walk from Victoria station to Buckingham Palace" → origin: Victoria station, destination: Buckingham Palace, mode: foot-walking, public_transport_requested: false
- "cycle from Shoreditch to London Bridge" → origin: Shoreditch, destination: London Bridge, mode: cycling-regular, public_transport_requested: false
- "directions to Heathrow" → origin: London, destination: Heathrow airport, mode: driving-car, public_transport_requested: false
"""
