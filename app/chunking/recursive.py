
import re

DEFAULT_SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
    ""
]

def split_text(
    text: str,
    separators: list[str],
    chunk_size: int
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    if not separators:
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
        ]

    separator = separators[0]

    if separator == "":
        parts = list(text)
    else:
        parts = re.split(
            f"(?<={re.escape(separator)})",
            text
        )

    chunks = []
    current_chunk = ""

    for part in parts:

        if not part:
            continue

        if len(part) > chunk_size:

            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            sub_chunks = split_text(
                part,
                separators[1:],
                chunk_size
            )

            chunks.extend(sub_chunks)
            continue

        candidate = current_chunk + part

        if len(candidate) <= chunk_size:
            current_chunk = candidate

        else:
            if current_chunk:
                chunks.append(current_chunk)

            current_chunk = part

    if current_chunk:
        chunks.append(current_chunk)

    return chunks

def recursive_chunk_text(
    text: str,
    chunk_size: int = 500
) -> list[str]:

    return split_text(
        text=text,
        separators=DEFAULT_SEPARATORS,
        chunk_size=chunk_size
    )