"""Configuration-addressed result storage and parameter lookup."""

from .storage import Catalog, ResultEntry, configuration_id, source_identity


def to_dataframe(records):
    """Convert ``Catalog.find()`` records to one row per run.

    Configuration keys become columns alongside record metadata (id, path,
    study, label, etc.). Nested configuration values remain dicts/lists.
    Record metadata takes precedence if a configuration key has the same name.
    An empty iterable returns an empty DataFrame. Pandas is needed only here.
    """
    import pandas as pd

    return pd.DataFrame([
        {**record["config"], **{key: value for key, value in record.items()
                              if key != "config"}}
        for record in records
    ])


__all__ = ["Catalog", "ResultEntry", "configuration_id", "source_identity", "to_dataframe"]
