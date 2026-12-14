"""Small stdlib helpers shared by the schema checks, so a broken upstream export fails with a clear message."""


class SchemaError(RuntimeError):
    """An input or output file is missing a required field, has the wrong shape, or holds implausible values."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def columns(df, needed, source: str) -> None:
    missing = [c for c in needed if c not in df.columns]
    require(not missing, f"{source}: missing column(s) {missing} (upstream schema changed, or the file is truncated)")
