'''Run Stanford Stages on a directory of EDF recordings.'''
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pyedflib


ROOT = Path(__file__).resolve().parent
CHANNEL_ROLES = {
    'central': ('C3',), 'central3': ('C3',), 'central4': ('C4',),
    'centrals': ('C3', 'C4'), 'occipital': ('O1',),
    'occipital1': ('O1',), 'occipital2': ('O2',), 'occipitals': ('O1', 'O2'),
    'eog_l': ('EOG-L',), 'eog_r': ('EOG-R',), 'eogs': ('EOG-L', 'EOG-R'),
    'chin_emg': ('EMG',),
}
RESULT_SUFFIXES = ('.diagnosis.txt', '.hypnogram.txt', '.hypnodensity.txt', '.hypnodensity.png')


def resolve_channels(edf, mapping):
    with pyedflib.EdfReader(str(edf)) as reader:
        labels = reader.getSignalLabels()

    indices = {}
    assigned = {}
    for key, value in mapping.items():
        if key not in CHANNEL_ROLES:
            raise ValueError(f'Unknown channel role {key!r}')
        roles = CHANNEL_ROLES[key]
        if len(roles) == 1:
            values = [value]
        else:
            if not isinstance(value, list) or not 1 <= len(value) <= len(roles):
                raise ValueError(f'{key} requires a list of one or two channels')
            values = value

        resolved = []
        for role, item in zip(roles, values):
            if isinstance(item, str):
                matches = [i for i, label in enumerate(labels) if label == item]
                if len(matches) != 1:
                    raise ValueError(f'{key}: label {item!r} matches {len(matches)} channels; available labels: {labels}')
                index = matches[0]
            elif type(item) is int and 0 <= item < len(labels):
                index = item
            else:
                raise ValueError(f'{key}: invalid channel {item!r}; available labels: {labels}')
            if role in assigned:
                raise ValueError(f'Channel role {role} was assigned twice')
            assigned[role] = index
            resolved.append(index)
        indices[key] = resolved if len(roles) > 1 else resolved[0]

    if not ({'C3', 'C4'} & assigned.keys() and {'O1', 'O2'} & assigned.keys()
            and {'EOG-L', 'EOG-R', 'EMG'} <= assigned.keys()):
        raise ValueError('Specify at least one central EEG, one occipital EEG, both EOG channels, and chin EMG')
    if len(set(assigned.values())) != len(assigned):
        raise ValueError('Each channel must map to a distinct channel index')
    return indices


def process_file(edf, output, mapping):
    indices = resolve_channels(edf, mapping)
    target = output / edf.stem
    stat = edf.stat()
    run = {'filename': edf.name, 'source': str(edf), 'size': stat.st_size,
           'mtime_ns': stat.st_mtime_ns, 'channel_indices': indices}
    if target.exists():
        manifest = target / 'run.json'
        if (manifest.is_file() and json.loads(manifest.read_text()) == run
                and all((target / (edf.stem + suffix)).is_file() for suffix in RESULT_SUFFIXES)):
            print(f'Skipping completed {edf.name}', flush=True)
            return
        raise ValueError(f'Output directory already exists with different or incomplete results: {target}. Choose a new output directory or move the existing results.')

    # The original CLI writes alongside the EDF. A temporary symlink lets it
    # use the existing pipeline and keep all generated files in the output tree.
    work = Path(tempfile.mkdtemp(prefix=f'.{edf.stem}-', dir=output))
    input_link = work / edf.name
    input_link.symlink_to(edf)
    config = {'channel_indices': indices, 'show': {'plot': False},
              'save': {'plot': True, 'hypnogram': True, 'hypnodensity': True, 'diagnosis': True}}
    print(f'Processing {edf.name} with {indices}', flush=True)
    try:
        with (work / 'processing.log').open('w') as log:
            subprocess.run([sys.executable, '-u', str(ROOT / 'inf_narco_app.py'), str(input_link), json.dumps(config)],
                           cwd=ROOT, env={**os.environ, 'MPLBACKEND': 'Agg'}, stdout=log, stderr=subprocess.STDOUT, check=True)
        for suffix in RESULT_SUFFIXES:
            if not (work / (edf.stem + suffix)).is_file():
                raise RuntimeError(f'Missing expected result {suffix}')
        read_diagnosis(work / (edf.stem + '.diagnosis.txt'))
        (work / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    except Exception as error:
        raise RuntimeError(f'{error}; see {work / "processing.log"}') from error
    finally:
        input_link.unlink()
    work.rename(target)
    print(f'Completed {edf.name} -> {target}', flush=True)


def read_diagnosis(path):
    fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
    score = fields['Score'].strip()
    diagnosis = fields['Diagnosis'].strip()
    if not diagnosis:
        raise ValueError(f'Empty diagnosis in {path}')
    float(score)
    return score, diagnosis


def write_summary(output):
    rows = []
    errors = []
    for folder in sorted(output.iterdir()):
        if not folder.is_dir() or folder.name.startswith('.'):
            continue
        for path in sorted(folder.glob('*.diagnosis.txt')):
            try:
                score, diagnosis = read_diagnosis(path)
                manifest = folder / 'run.json'
                filename = path.name.removesuffix('.diagnosis.txt') + '.edf'
                if manifest.is_file():
                    filename = json.loads(manifest.read_text())['filename']
                rows.append((filename, score, diagnosis))
            except (OSError, ValueError, KeyError) as error:
                errors.append(f'{path}: {error}')
    with tempfile.NamedTemporaryFile(mode='w', newline='', dir=output, delete=False) as file:
        writer = csv.writer(file)
        writer.writerow(['filename', 'score', 'diagnosis'])
        writer.writerows(rows)
        temporary = Path(file.name)
    temporary.replace(output / 'summary.csv')
    print(f'Wrote {len(rows)} diagnoses to {output / "summary.csv"}', flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Directory containing EDF files')
    parser.add_argument('output', type=Path, help='Directory for per-EDF results and summary.csv')
    parser.add_argument('--channels', required=True, type=Path, help='JSON mapping of channel roles to EDF labels or zero-based indices')
    args = parser.parse_args()
    input_dir = args.input.resolve()
    output = args.output.resolve()
    if not input_dir.is_dir():
        parser.error(f'Input directory does not exist: {input_dir}')
    mapping = json.loads(args.channels.read_text())
    if not isinstance(mapping, dict) or not mapping:
        parser.error('Channel mapping must be a non-empty JSON object')
    mapping = mapping.get('channel_indices', mapping)
    edfs = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == '.edf')
    if len({path.stem.casefold() for path in edfs}) != len(edfs):
        parser.error('Input EDF filenames have conflicting output directory names')
    output.mkdir(parents=True, exist_ok=True)
    failures = []
    for edf in edfs:
        try:
            process_file(edf, output, mapping)
        except Exception as error:
            failures.append(f'{edf.name}: {error}')
            print(f'Failed: {failures[-1]}', file=sys.stderr, flush=True)
    summary_errors = write_summary(output)
    for error in summary_errors:
        print(f'Summary error: {error}', file=sys.stderr)
    print(f'{len(edfs) - len(failures)}/{len(edfs)} recordings completed or already processed', flush=True)
    return int(bool(failures or summary_errors))


if __name__ == '__main__':
    sys.exit(main())
