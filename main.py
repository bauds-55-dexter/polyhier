#!/usr/bin/env python3
"""
Entry point for polyhier - Context augmentation plugin for AI agents.
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.examples.movie_classifier import main

if __name__ == "__main__":
    main()