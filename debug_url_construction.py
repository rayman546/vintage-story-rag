#!/usr/bin/env python3
"""
Debug URL construction for LM Studio API.
"""

from urllib.parse import urljoin

base_urls = [
    "http://localhost:1234/v1",
    "http://localhost:1234/v1/",
    "http://localhost:1234",
    "http://localhost:1234/"
]

for base_url in base_urls:
    models_url = urljoin(base_url, "models")
    print(f"Base: {base_url} -> Models: {models_url}")