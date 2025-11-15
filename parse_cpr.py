#!/usr/bin/env python3
"""
CPR File Parser for BEAST event recorder data

Parses CPR files from the BEAST software (1990s ethology research tool)
into a readable JSON format.

File Format:
- Header line: metadata (tank, subject, date, time)
- TIME= line: time units per second
- Events: each event_number represents a different key/behavior
  - event_number: the key identifier (e.g., 17.00 = one behavior, 18.00 = another)
  - data_point_count: how many key presses for this behavior
  - key_presses: all instances when this particular key was pressed
"""

import json
import re
import sys
import os
import argparse


def parse_cpr_file(filepath, event_map=None):
    """
    Parse a CPR file and return structured data.
    
    Args:
        filepath: Path to the CPR file
        event_map: Optional dict mapping event numbers to behavior names
                   e.g., {17.0: "swim_left", 18.0: "fan", ...}
        
    Returns:
        Dictionary containing parsed data
    """
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # Split by line breaks (handle both CRLF and LF)
    lines = content.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    
    # Parse header (first line, in quotes)
    header_match = re.match(r'"(.+)"', lines[0])
    header = header_match.group(1) if header_match else lines[0]
    
    # Parse TIME= line
    time_match = re.search(r'TIME=\s*(\d+)', lines[0] if 'TIME=' in lines[0] else (lines[1] if len(lines) > 1 else ''))
    time_units_per_second = int(time_match.group(1)) if time_match else None
    
    # Find where events start (after TIME=)
    event_text = content
    if 'TIME=' in content:
        event_text = content.split('TIME=')[1]
        # Remove the time value line
        event_text = re.sub(r'^\s*\d+\s*', '', event_text)
    
    # Parse events
    events = []
    # Pattern: event_number followed by count, then pairs of numbers
    event_pattern = r'(\d+\.\d+)\s+(\d+)\s+((?:[-\d]+\s+)*)'
    
    for match in re.finditer(event_pattern, event_text):
        event_num = float(match.group(1))
        count = int(match.group(2))
        data_str = match.group(3).strip()
        
        # Parse the data points (on/off pairs)
        numbers = [int(x) for x in data_str.split() if x]
        
        # Group into key press events (on/off pairs)
        key_presses = []
        i = 0
        while i < len(numbers):
            if i + 1 < len(numbers):
                on_time = abs(numbers[i])
                off_time = abs(numbers[i + 1])
                duration = off_time - on_time
                key_presses.append({
                    'start': on_time,
                    'end': off_time,
                    'duration': duration
                })
                i += 2
            else:
                # Odd number, might be a zero or end marker
                i += 1
        
        event_data = {
            'event_number': event_num,
            'data_point_count': count,
            'key_presses': key_presses
        }
        
        # Add behavior name - either from mapping or generate generic label
        if event_map and event_num in event_map:
            event_data['behavior'] = event_map[event_num]
        else:
            # Generate generic behavior label from event number
            event_data['behavior'] = f"behavior_{int(event_num)}"
        
        events.append(event_data)
    
    return {
        'filename': os.path.basename(filepath),
        'header': header,
        'time_units_per_second': time_units_per_second,
        'events': events
    }


def print_timeline(data):
    """Print a chronological timeline of all events."""
    time_per_second = data['time_units_per_second'] or 1
    
    # Collect all events with their times
    timeline_events = []
    for event in data['events']:
        behavior = event.get('behavior', f"Event {event['event_number']}")
        presses = [kp for kp in event['key_presses'] if kp['start'] != 0 or kp['end'] != 0]
        
        for kp in presses:
            timeline_events.append({
                'start': kp['start'],
                'end': kp['end'],
                'behavior': behavior,
                'event_num': event['event_number']
            })
    
    if not timeline_events:
        return
    
    # Sort by start time
    timeline_events.sort(key=lambda x: x['start'])
    
    # Find total duration
    max_time = max(evt['end'] for evt in timeline_events)
    max_seconds = max_time / time_per_second
    
    print("=" * 80)
    print("CHRONOLOGICAL TIMELINE")
    print("=" * 80)
    print()
    
    # Create timeline with 60 rows (representing time intervals)
    timeline_height = 60
    chars_per_row = 70
    
    # Calculate time per row
    time_per_row = max_seconds / timeline_height
    
    # Build behavior label mapping
    behaviors = {}
    symbols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, event in enumerate(data['events']):
        behavior = event.get('behavior', f"Event {event['event_number']}")
        if i < len(symbols):
            behaviors[behavior] = symbols[i]
    
    # Print legend
    print("Legend:")
    for event in data['events']:
        behavior = event.get('behavior', f"Event {event['event_number']}")
        symbol = behaviors.get(behavior, "?")
        print(f"  [{symbol}] {behavior}")
    print()
    
    # Build the timeline
    timeline_grid = [[' ' for _ in range(chars_per_row)] for _ in range(timeline_height)]
    
    for evt in timeline_events:
        start_sec = evt['start'] / time_per_second
        end_sec = evt['end'] / time_per_second
        behavior = evt['behavior']
        symbol = behaviors.get(behavior, "?")
        
        # Calculate row positions
        start_row = int(start_sec / time_per_row)
        end_row = int(end_sec / time_per_row)
        
        # Clamp to timeline height
        start_row = min(start_row, timeline_height - 1)
        end_row = min(end_row, timeline_height - 1)
        
        # Fill in the timeline
        for row in range(start_row, end_row + 1):
            # Try to place symbol in first available column
            for col in range(chars_per_row):
                if timeline_grid[row][col] == ' ':
                    timeline_grid[row][col] = symbol
                    break
    
    # Print the timeline
    print(f"Time  {'0':<{chars_per_row}}")
    print(f"(sec) {'|' + '-' * (chars_per_row - 1)}")
    
    for row in range(timeline_height):
        current_time = row * time_per_row
        time_label = f"{current_time:5.0f}"
        line = ''.join(timeline_grid[row])
        print(f"{time_label} |{line}")
    
    print(f"      |")
    print(f"{max_seconds:5.0f} (end)")
    print()


def pretty_print_data(data):
    """Print data in a human-readable format for terminal viewing."""
    print("=" * 80)
    print(f"FILE: {data['filename']}")
    print(f"INFO: {data['header']}")
    print(f"TIME UNITS: {data['time_units_per_second']} per second")
    print("=" * 80)
    print()
    
    for event in data['events']:
        behavior = event.get('behavior', f"Event {event['event_number']}")
        count = event['data_point_count']
        presses = [kp for kp in event['key_presses'] if kp['start'] != 0 or kp['end'] != 0]
        
        print(f"[{behavior.upper()}] - Event {event['event_number']}")
        print(f"  Total occurrences: {len(presses)}")
        
        if presses:
            # Calculate total duration
            total_duration = sum(kp['duration'] for kp in presses)
            time_per_second = data['time_units_per_second']
            total_seconds = total_duration / time_per_second if time_per_second else 0
            
            print(f"  Total duration: {total_duration} time units ({total_seconds:.1f} seconds)")
            print(f"  Timeline:")
            
            for i, kp in enumerate(presses[:10], 1):  # Show first 10
                start_sec = kp['start'] / time_per_second if time_per_second else 0
                end_sec = kp['end'] / time_per_second if time_per_second else 0
                dur_sec = kp['duration'] / time_per_second if time_per_second else 0
                print(f"    {i:2d}. {start_sec:7.1f}s - {end_sec:7.1f}s  (duration: {dur_sec:5.1f}s)")
            
            if len(presses) > 10:
                print(f"    ... and {len(presses) - 10} more occurrences")
        else:
            print(f"  No recorded presses")
        
        print()
    
    # Print chronological timeline
    print_timeline(data)


def main():
    parser = argparse.ArgumentParser(
        description='Parse BEAST CPR files into readable format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Pretty print to terminal
  python3 parse_cpr.py -p "folder/file.CPR"
  
  # Output JSON to stdout
  python3 parse_cpr.py "folder/file.CPR"
  
  # Save JSON to file
  python3 parse_cpr.py "folder/file.CPR" -o output.json

Note: Each event_number represents a different key/behavior.
        '''
    )
    
    parser.add_argument('input_file', help='Path to CPR file to parse')
    parser.add_argument('-o', '--output', help='Output JSON file (default: print to stdout)')
    parser.add_argument('-p', '--pretty', action='store_true', 
                       help='Pretty print to terminal instead of JSON')
    
    args = parser.parse_args()
    
    # Example event mapping (user should customize based on their key labels)
    # event_map = {
    #     17.0: "swim_left",
    #     18.0: "fan",
    #     21.0: "zig_zag",
    #     # ... etc
    # }
    event_map = None
    
    try:
        data = parse_cpr_file(args.input_file, event_map)
        
        if args.pretty:
            # Pretty print to terminal
            pretty_print_data(data)
        elif args.output:
            # Write JSON to file
            with open(args.output, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Parsed data written to {args.output}")
        else:
            # Print JSON to stdout
            print(json.dumps(data, indent=2))
            
    except Exception as e:
        print(f"Error parsing file: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()