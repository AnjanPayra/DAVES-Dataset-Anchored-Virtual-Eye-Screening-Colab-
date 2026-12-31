#!/usr/bin/env python3
"""Download UWHVF (about 53 MB) to data/alldata.json and print its SHA-256. Usage: python data/download_data.py"""
import hashlib
import os
import urllib.request

URL = "https://raw.githubusercontent.com/uw-biomedical-ml/uwhvf/master/alldata.json"
PAPER_SHA256 = "0ac2e6059daa9158912092b8ebd0852be719950b3e87b8be827524bb12271d74"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alldata.json")

if not os.path.exists(OUT):
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, OUT)
h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
print("Saved", OUT)
print("SHA-256", h, "(matches the paper's file)" if h == PAPER_SHA256 else "(differs from the file used in the paper)")
