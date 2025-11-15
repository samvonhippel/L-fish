# BEAST CPR Parser

Parse BEAST event recorder files (.CPR) from 1990s fish behavior research.

## Quick Start

```bash
# Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Pretty print a file
uv run parse_cpr.py -p "floppy-disks/folder2/untitled folder/F1T164.CPR"
```

## Usage

```bash
# Pretty print
uv run parse_cpr.py -p <file.CPR>

# Export to JSON
uv run parse_cpr.py <file.CPR> -o output.json
```

Each event number = different behavior. Map to actual behaviors using keyboard photos.