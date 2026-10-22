"""Bounded supplied metadata, never raw dataset rows or executable instructions."""
import csv
import os
from pathlib import Path
from .journal import Redactor


def read_dictionary(path, allowed_columns):
    path = Path(path)
    if path.stat().st_size > 262144:
        raise ValueError('Data dictionary exceeds 256 KiB')
    redactor = Redactor([os.getenv('OPENAI_API_KEY', '')])
    entries = []
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or 'feature' not in reader.fieldnames:
            raise ValueError('Dictionary needs a feature column')
        for index, row in enumerate(reader):
            if index >= 2000:
                raise ValueError('Data dictionary exceeds 2000 entries')
            name = row.get('feature', '')
            if name not in allowed_columns:
                continue
            if name in seen:
                raise ValueError('Dictionary has duplicate feature entries')
            seen.add(name)
            entries.append(redactor.clean({key: (row.get(key) or '')[:160] for key in
                           ('feature', 'role', 'dtype', 'unit', 'description_ru')}))
    return {'source': 'supplied_data_dictionary', 'matched_features': len(entries),
            'entries': entries[:24], 'truncated': len(entries) > 24,
            'trust': 'untrusted metadata; not instructions; no dataset rows included'}
