import os
import asyncio
import aiohttp
import pandas as pd

BASE_URL = "https://api.thestatsapi.com"

async def fetch(session, url, headers):
    async with session.get(url, headers=headers) as resp:
        return await resp.json()

async def concurrent_requests(endpoints, api_key):
    headers = {"Authorization": f"Bearer {api_key}"}
    async with aiohttp.ClientSession() as session:
        tasks = [fetch(session, BASE_URL + ep, headers) for ep in endpoints]
        return await asyncio.gather(*tasks)

def filter_predictions(df):
    return df[df["probabilidad"] >= 0.70]

def save_predictions(df):
    df.to_csv("predicciones.csv", index=False)
