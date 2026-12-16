import os
from pathlib import Path
from dotenv import load_dotenv
BASE = Path(__file__).resolve().parent
load_dotenv(BASE / '.env')
DATA = BASE / 'data'
DATA.mkdir(exist_ok=True)
