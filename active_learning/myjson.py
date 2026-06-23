import json
from typing import Any


def load_json(file_path: str) -> dict:
    """
    Load a JSON configuration file and return it as a Python dictionary.

    Args:
        file_path (str): Path to the JSON file.

    Returns:
        dict: Parsed JSON content.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


import json
from typing import Any


def load_json(file_path: str) -> dict:
    """
    Load a JSON configuration file and return it as a Python dictionary.

    Args:
        file_path (str): Path to the JSON file.

    Returns:
        dict: Parsed JSON content.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def modify_json(file_path: str, modifications: list[tuple[list[str], Any]] = None, **single_modification) -> None:
    """
    Modify specific keys in the JSON file given nested key paths.
    Supports both multiple modifications and single modification.

    Args:
        file_path (str): Path to the JSON file.
        modifications (list[tuple[list[str], Any]], optional): List of (key_path, new_value) tuples.
        **single_modification: For single modification: key_path_as_string=new_value
                              Example: modify_json("config.json", ["global", "T_VALUES"]=300)
    """
    if modifications is None:
        modifications = []

    # Convert single modification kwargs to the list format
    for key_path_str, new_value in single_modification.items():
        # Convert string like "global.T_VALUES" to list ["global", "T_VALUES"]
        key_path = key_path_str.split('.')
        modifications.append((key_path, new_value))

    if not modifications:
        raise ValueError("No modifications provided.")

    # Load existing data
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Apply all modifications
    for key_path, new_value in modifications:
        # Traverse into nested structure
        current = data
        for key in key_path[:-1]:
            if key not in current:
                raise KeyError(f"Key '{key}' not found in JSON structure.")
            current = current[key]

        # Modify value
        final_key = key_path[-1]
        if final_key not in current:
            raise KeyError(f"Key '{final_key}' not found in JSON structure.")

        current[final_key] = new_value

    # Save updated JSON back to file
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)


# === Example Usage ===
if __name__ == "__main__":
    config_path = "config.json"

    # Load JSON
    config = load_json(config_path)
    print("Before modification:", config["gmx"]["nvt_steps"])

    # Modify a nested key value
    modify_json(config_path, ["gmx", "nvt_steps"], 20000)

    # Verify change
    config = load_json(config_path)
    print("After modification:", config["gmx"]["nvt_steps"])



# === Example Usage ===
if __name__ == "__main__":
    config_path = "config.json"

    # Load JSON
    config = load_json(config_path)
    print("Before modification:", config["gmx"]["nvt_steps"])

    # Modify a nested key value
    modify_json(config_path, ["gmx", "nvt_steps"], 20000)

    # Verify change
    config = load_json(config_path)
    print("After modification:", config["gmx"]["nvt_steps"])
