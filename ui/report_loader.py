import json
from pathlib import Path


def discover_runs(root: Path):
    runs, errors = {}, []
    for path in sorted(root.glob('*/manifest.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict) or data.get('schema_version') != 1:
                raise ValueError('Unsupported manifest schema')
            if not isinstance(data.get('dataset'), dict) or not isinstance(data.get('results'), dict):
                raise ValueError('Missing dataset or results object')
            if any(not isinstance(r, dict) for r in data['results'].values()):
                raise ValueError('Invalid metric result')
            runs[path.parent.name] = data
        except (OSError, ValueError) as exc:
            errors.append(f'{path.parent.name}: {exc}')
    return dict(sorted(runs.items(), key=lambda item: str(item[1].get('started', '')), reverse=True)), errors
