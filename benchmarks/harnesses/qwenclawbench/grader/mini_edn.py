"""Minimal EDN reader (enough for Spell's trace.edn): maps, vectors, lists, sets, strings, chars,
numbers, keywords, symbols, nil/true/false, #tag forms, comments, discard (#_)."""
import re

_WS = set(" \t\r\n,")
_DELIM = set("()[]{}\"; \t\r\n,")
_ESC = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "b": "\b", "f": "\f"}


class Keyword(str):
    pass


class Symbol(str):
    pass


class Tagged:
    def __init__(self, tag, value):
        self.tag, self.value = tag, value

    def __repr__(self):
        return f"#{self.tag} {self.value!r}"


def loads(s: str):
    i = _skip(s, 0)
    if i >= len(s):
        return None
    v, i = _read(s, i)
    return v


def _skip(s, i):
    n = len(s)
    while i < n:
        c = s[i]
        if c in _WS:
            i += 1
        elif c == ";":
            j = s.find("\n", i)
            i = n if j < 0 else j + 1
        else:
            break
    return i


def _read_coll(s, i, end):
    out = []
    i = _skip(s, i)
    while i < len(s) and s[i] != end:  # lenient: EOF closes open collections (Spell .spl files)
        if s.startswith("#_", i):
            _, i = _read(s, _skip(s, i + 2))
            i = _skip(s, i)
            continue
        v, i = _read(s, i)
        out.append(v)
        i = _skip(s, i)
    return out, min(i + 1, len(s))


def _read(s, i):
    c = s[i]
    if c == '"':
        buf = []
        i += 1
        while True:
            if i >= len(s):
                return "".join(buf), i
            c = s[i]
            if c == '"':
                return "".join(buf), i + 1
            if c == "\\":
                e = s[i + 1]
                if e == "u":
                    buf.append(chr(int(s[i + 2:i + 6], 16)))
                    i += 6
                    continue
                buf.append(_ESC.get(e, e))
                i += 2
                continue
            buf.append(c)
            i += 1
    if c == "{":
        items, i = _read_coll(s, i + 1, "}")
        d = {}
        for k, v in zip(items[::2], items[1::2]):
            try:
                d[k] = v
            except TypeError:
                d[repr(k)] = v
        return d, i
    if c == "[":
        return _read_coll(s, i + 1, "]")
    if c == "(":
        items, i = _read_coll(s, i + 1, ")")
        return tuple(items), i
    if c == "'" or c == "`":
        v, j = _read(s, _skip(s, i + 1))
        return (Symbol("quote"), v), j
    if c == "~" or c == "@":
        j = i + 1 + (1 if s.startswith("~@", i) else 0)
        v, j = _read(s, _skip(s, j))
        return (Symbol("unquote"), v), j
    if c == "#":
        if s[i + 1] == "{":
            items, i = _read_coll(s, i + 2, "}")
            return items, i
        if s[i + 1] == "_":
            _, i = _read(s, _skip(s, i + 2))
            return _read(s, _skip(s, i))
        j = i + 1
        while s[j] not in _DELIM:
            j += 1
        tag = s[i + 1:j]
        v, j = _read(s, _skip(s, j))
        return Tagged(tag, v), j
    if c == "\\":
        j = i + 2
        while j < len(s) and s[j] not in _DELIM:
            j += 1
        return s[i + 1:j], j
    j = i
    while j < len(s) and s[j] not in _DELIM:
        j += 1
    tok = s[i:j]
    if tok == "nil":
        return None, j
    if tok == "true":
        return True, j
    if tok == "false":
        return False, j
    if tok.startswith(":"):
        return Keyword(tok[1:]), j
    if re.fullmatch(r"[+-]?\d+N?", tok):
        return int(tok.rstrip("N")), j
    if re.fullmatch(r"[+-]?(\d+\.\d*|\d*\.\d+|\d+)([eE][+-]?\d+)?M?", tok):
        return float(tok.rstrip("M")), j
    return Symbol(tok), j
