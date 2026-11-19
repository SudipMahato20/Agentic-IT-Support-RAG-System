from dataclasses import dataclass
import re

@dataclass
class Chunk:
    text: str
    metadata: dict

def heading_chunks(text: str, metadata: dict, max_chars: int = 1800):
    # Simple heading-aware starter chunker. Replace with token-aware splitting for production.
    sections = re.split(r"(?=^#{1,3}\s)", text, flags=re.M)
    output, buffer = [], ""
    for section in sections:
        if buffer and len(buffer) + len(section) > max_chars:
            output.append(Chunk(buffer.strip(), metadata.copy()))
            buffer = ""
        buffer += section + "\n"
    if buffer.strip():
        output.append(Chunk(buffer.strip(), metadata.copy()))
    return output
