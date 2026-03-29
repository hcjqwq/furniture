try:
    from .env import *
    from .env.models import agent_names, background_names, furniture_names
except ModuleNotFoundError as e:
    if e.name != "gym":
        raise
    agent_names = []
    background_names = []
    furniture_names = []
