"""Reconcile sparse update metrics with the selected checkpoint under the writer lock."""

import hashlib
import json
import os
from pathlib import Path
import uuid


def _persist_directory(path):
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _replace_bytes(path, payload):
    temp = path.with_name(f'.{uuid.uuid4().hex}.tmp')
    try:
        with temp.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _persist_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _interval(line, number):
    value = json.loads(line.decode('utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Invalid metrics object on line {number}')
    first, final, length = (value.get(key) for key in ('first_step', 'step', 'interval_steps'))
    if any(type(item) is not int for item in (first, final, length)) or first < 1 or final < first:
        raise ValueError(f'Invalid metrics interval on line {number}')
    if final - first + 1 != length:
        raise ValueError(f'Inconsistent metrics interval on line {number}')
    return first, final


def reconcile_metrics(run, committed_step):
    """Keep committed rows and preserve discarded bytes before replacing the active log.

    Call from rank zero while holding the run's writer lock, after selecting a checkpoint.
    Returns the path of the archived tail when rows or partial bytes were removed.
    """
    if type(committed_step) is not int or committed_step < 1:
        raise ValueError('Expected a positive committed checkpoint step')
    run = Path(run)
    active = run / 'metrics.jsonl'
    try:
        original = active.read_bytes()
    except FileNotFoundError:
        return None

    offset = 0
    cut = None
    last_committed = 0
    lines = original.splitlines(keepends=True)
    for number, line in enumerate(lines, 1):
        try:
            first, final = _interval(line, number)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if number != len(lines) or line.endswith(b'\n'):
                raise ValueError(f'Corrupt metrics JSON on line {number} of {active}') from exc
            cut = offset if cut is None else cut
            break
        if final > committed_step:
            if cut is None:
                cut = offset
        else:
            if cut is not None or first <= last_committed:
                raise ValueError(f'Out-of-order committed metrics on line {number} of {active}')
            last_committed = final
        offset += len(line)

    if cut is None:
        if original and not original.endswith(b'\n'):
            _replace_bytes(active, original + b'\n')
        return None

    tail = original[cut:]
    history = run / 'metrics_history'
    history.mkdir(exist_ok=True)
    _persist_directory(run)
    digest = hashlib.sha256(original).hexdigest()
    archived = history / f'rollback-step-{committed_step:07d}-{digest}.jsonl'
    if archived.exists():
        if archived.read_bytes() != tail:
            raise ValueError(f'Conflicting metrics archive {archived}')
    else:
        _replace_bytes(archived, tail)
    _replace_bytes(active, original[:cut])
    return archived
