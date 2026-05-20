import argparse
import json
from copy import deepcopy
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a solve_from_input JSON file from a template and a set of overrides. "
            "Override paths use dot notation, with optional list indices such as "
            "'phonon.N=1000' or 'phonon.dimension[2]=157435.80811158'."
        )
    )
    parser.add_argument("template", type=str, help="Path to the template JSON file.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write the generated JSON. Defaults to <template>_generated.json.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help=(
            "Override a parameter using dot notation. VALUE is parsed as JSON when possible, "
            "so numbers, booleans, null, arrays, and objects are supported."
        ),
    )
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_override(override):
    if "=" not in override:
        raise ValueError(f"Override must be PATH=VALUE, got: {override}")

    raw_path, raw_value = override.split("=", 1)
    path = raw_path.strip()
    if not path:
        raise ValueError(f"Override path cannot be empty: {override}")

    raw_value = raw_value.strip()
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        value = raw_value

    return path, value


def tokenize_path(path):
    tokens = []
    buf = []
    i = 0

    while i < len(path):
        char = path[i]

        if char == ".":
            if not buf:
                raise ValueError(f"Invalid empty path component in: {path}")
            tokens.append("".join(buf))
            buf = []
            i += 1
            continue

        if char == "[":
            if buf:
                tokens.append("".join(buf))
                buf = []

            end = path.find("]", i)
            if end == -1:
                raise ValueError(f"Missing closing ']' in path: {path}")

            index_text = path[i + 1 : end].strip()
            if not index_text.isdigit():
                raise ValueError(f"List index must be a non-negative integer in path: {path}")

            tokens.append(int(index_text))
            i = end + 1
            continue

        buf.append(char)
        i += 1

    if buf:
        tokens.append("".join(buf))

    if not tokens:
        raise ValueError(f"Path cannot be empty: {path}")

    return tokens


def set_nested_value(data, path, value):
    tokens = tokenize_path(path)
    cursor = data

    for idx, token in enumerate(tokens[:-1]):
        next_token = tokens[idx + 1]

        if isinstance(token, str):
            if not isinstance(cursor, dict):
                raise TypeError(f"Expected dict at '{token}' while setting '{path}'")

            if token not in cursor:
                cursor[token] = [] if isinstance(next_token, int) else {}

            cursor = cursor[token]
            continue

        if not isinstance(cursor, list):
            raise TypeError(f"Expected list at index [{token}] while setting '{path}'")
        if token >= len(cursor):
            raise IndexError(f"List index [{token}] out of range while setting '{path}'")

        cursor = cursor[token]

    last = tokens[-1]
    if isinstance(last, str):
        if not isinstance(cursor, dict):
            raise TypeError(f"Expected dict before final key '{last}' while setting '{path}'")
        cursor[last] = value
        return

    if not isinstance(cursor, list):
        raise TypeError(f"Expected list before final index [{last}] while setting '{path}'")
    if last >= len(cursor):
        raise IndexError(f"Final list index [{last}] out of range while setting '{path}'")
    cursor[last] = value


def default_output_path(template_path):
    return template_path.with_name(f"{template_path.stem}_generated.json")


def main():
    args = parse_args()
    template_path = Path(args.template).resolve()
    output_path = (
        Path(args.output).resolve() if args.output is not None else default_output_path(template_path)
    )

    config = deepcopy(load_json(template_path))

    for override in args.overrides:
        path, value = parse_override(override)
        set_nested_value(config, path, value)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")

    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
