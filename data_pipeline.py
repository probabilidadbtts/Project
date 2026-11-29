import pandas as pd
import asyncio
from utils import concurrent_requests

def load_daily_matches(api_key):
    endpoints = ["/football/matches/today"]
    data = asyncio.run(concurrent_requests(endpoints, api_key))
    return pd.DataFrame(data[0]["matches"])

def load_historical_data(api_key, league_ids):
    endpoints = [f"/football/league/{lid}/history" for lid in league_ids]
    data = asyncio.run(concurrent_requests(endpoints, api_key))
    frames = [pd.DataFrame(d["history"]) for d in data]
    return pd.concat(frames, ignore_index=True)

def load_contextual_data(api_key, match_ids):
    endpoints = []
    for mid in match_ids:
        endpoints.append(f"/football/match/{mid}/injuries")
        endpoints.append(f"/football/match/{mid}/lineups")
    data = asyncio.run(concurrent_requests(endpoints, api_key))
    return data
