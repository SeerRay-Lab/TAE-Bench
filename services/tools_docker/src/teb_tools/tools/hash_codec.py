"""Hashes and byte encodings over inline text (encoded) or raw file bytes."""

import base64
import binascii
import codecs
import hashlib
import urllib.parse
import zlib
from typing import Annotated, Literal

from pydantic import Field

from teb_tools.core.errors import ToolError, require
from teb_tools.core.registry import tool
from teb_tools.core.workspace import output_path, relative, resolve_path

MAX_BYTES = 200_000_000
PREVIEW_BYTES = 4096


def _decoded_payload(data: bytes, encoding: str, save_to: str | None) -> dict:
    out: dict = {"byte_length": len(data)}
    try:
        out["text"] = data.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        out["text"] = None
    out["hex_preview"] = data[:PREVIEW_BYTES].hex()
    out["hex_truncated"] = len(data) > PREVIEW_BYTES
    if save_to:
        target = output_path(save_to, "decoded", ".bin")
        target.write_bytes(data)
        out["saved_to"] = relative(target)
    return out


@tool("hash_codec", """
Hash or encode/decode bytes. Input is either `text` (encoded with `encoding`) or `path` (raw file bytes).
Hashes: md5 sha1 sha256 sha512 sha3_256 crc32 (lowercase hex). Encodings: base64_encode/base64_decode
(standard or url-safe, padding optional), base32_encode/base32_decode, hex_encode/hex_decode,
url_encode/url_decode, unicode_escape/unicode_unescape, rot13. Decoded bytes can be saved to a file.
""")
def hash_codec(
    op: Annotated[Literal["md5", "sha1", "sha256", "sha512", "sha3_256", "crc32",
                          "base64_encode", "base64_decode", "base32_encode", "base32_decode",
                          "hex_encode", "hex_decode", "url_encode", "url_decode",
                          "unicode_escape", "unicode_unescape", "rot13"], Field(description="Operation")],
    text: Annotated[str | None, Field(description="Inline input (mutually exclusive with path)")] = None,
    path: Annotated[str | None, Field(description="Workspace file; hashed/encoded as raw bytes")] = None,
    encoding: Annotated[str, Field(description="Text encoding for inline input and decoded output")] = "utf-8",
    url_safe: Annotated[bool, Field(description="base64: use the URL-safe alphabet")] = False,
    save_to: Annotated[str | None, Field(description="decode ops: write decoded bytes to this workspace path")] = None,
) -> dict:
    require((text is None) != (path is None), "provide exactly one of text or path")
    if path is not None:
        file_path = resolve_path(path)
        require(file_path.stat().st_size <= MAX_BYTES, f"file larger than {MAX_BYTES} bytes")
        data = file_path.read_bytes()
    else:
        try:
            data = text.encode(encoding)
        except (LookupError, UnicodeEncodeError) as exc:
            raise ToolError("INVALID_ARGS", f"cannot encode text as {encoding}: {exc}") from exc
    result: dict = {"op": op, "input_bytes": len(data)}

    if op in ("md5", "sha1", "sha256", "sha512", "sha3_256"):
        result["digest"] = hashlib.new(op, data).hexdigest()
    elif op == "crc32":
        value = zlib.crc32(data) & 0xFFFFFFFF
        result.update(digest=f"{value:08x}", value=value)
    elif op == "base64_encode":
        result["output"] = (base64.urlsafe_b64encode if url_safe else base64.b64encode)(data).decode("ascii")
    elif op == "base64_decode":
        cleaned = b"".join(data.split())
        cleaned += b"=" * (-len(cleaned) % 4)
        try:
            decoded = (base64.urlsafe_b64decode(cleaned) if url_safe
                       else base64.b64decode(cleaned, validate=True))
        except (binascii.Error, ValueError) as exc:
            raise ToolError("INVALID_ARGS", f"invalid base64: {exc}") from exc
        result.update(_decoded_payload(decoded, encoding, save_to))
    elif op == "base32_encode":
        result["output"] = base64.b32encode(data).decode("ascii")
    elif op == "base32_decode":
        cleaned = b"".join(data.split()).upper()
        cleaned += b"=" * (-len(cleaned) % 8)
        try:
            result.update(_decoded_payload(base64.b32decode(cleaned), encoding, save_to))
        except (binascii.Error, ValueError) as exc:
            raise ToolError("INVALID_ARGS", f"invalid base32: {exc}") from exc
    elif op == "hex_encode":
        result["output"] = data.hex()
    elif op == "hex_decode":
        cleaned = b"".join(data.split()).removeprefix(b"0x")
        try:
            result.update(_decoded_payload(bytes.fromhex(cleaned.decode("ascii")), encoding, save_to))
        except ValueError as exc:
            raise ToolError("INVALID_ARGS", f"invalid hex: {exc}") from exc
    elif op in ("url_encode", "url_decode", "unicode_escape", "unicode_unescape", "rot13"):
        try:
            source = data.decode(encoding)
        except UnicodeDecodeError as exc:
            raise ToolError("INVALID_ARGS", f"{op} needs text input decodable as {encoding}") from exc
        if op == "url_encode":
            result["output"] = urllib.parse.quote(source, safe="", encoding=encoding)
        elif op == "url_decode":
            result["output"] = urllib.parse.unquote(source, encoding=encoding)
        elif op == "unicode_escape":
            result["output"] = source.encode("unicode_escape").decode("ascii")
        elif op == "unicode_unescape":
            try:
                result["output"] = codecs.decode(source.encode("latin-1", "backslashreplace"), "unicode_escape")
            except UnicodeDecodeError as exc:
                raise ToolError("INVALID_ARGS", f"invalid escape sequence: {exc}") from exc
        else:
            result["output"] = codecs.encode(source, "rot13")
    else:
        raise ToolError("INVALID_ARGS", f"unknown op {op}")
    return result
