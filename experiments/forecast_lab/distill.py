"""Run the paired synthetic forecast experiment from the repository root."""

import json

from workshop.forecast_distill import run

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
