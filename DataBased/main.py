#!/usr/bin/env python
"""Convenience entry point for the continuous live prediction loop.

Usage examples:
  python main.py                               # run with defaults
  python main.py --retrain-on-new              # retrain when new live bars arrive
  python main.py --threshold 0.0003 --interval 30

This simply delegates to src.main_live.main().
"""
from src.main_live import main

if __name__ == "__main__":  # pragma: no cover
    main()
