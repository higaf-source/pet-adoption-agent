"""Allow running with `python -m pet_adoption_agent`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
