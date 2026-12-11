import pandas as pd


def build_input(title, location, text):
    lines = []
    if pd.notna(title) and str(title).strip():
        lines.append(f"Title: {str(title).strip()}")
    if pd.notna(location) and str(location).strip():
        lines.append(f"Location: {str(location).strip()}")
    header = "\n".join(lines)
    return f"{header}\n\n{text}" if header else text
