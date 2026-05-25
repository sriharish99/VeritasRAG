"""
Why empty __init__.py files? 
Python needs them to treat a directory as a package so you can write

from config.settings import get_settings

Without it, import config fails. Every folder in our project that contains Python modules needs one.
"""