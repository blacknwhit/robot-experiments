"""Validate the single audited R3 measurement reuse scope."""

import ast
import hashlib
from pathlib import Path, PurePosixPath
import re


EXP = 'experiments/exp010_robonly_suffix_70k'
MANIFEST = 'provenance/source_files.sha256'
CODE = f'{EXP}/assets/training_code.sha256'
RUN = f'{EXP}/run.py'
ENGINEERING = f'{EXP}/engineering.py'
THIS_FILE = f'{EXP}/acceptance_provenance.py'
R3_MANIFEST = 'c8df15915204f7e622034f498c755cec683d0baff31c9fb2c91002956401b6ad'
R3_CODE = '0b0e6c085e4a265a7ee29a05209b01c90279184d7ed11e981c40dd427ba6f5cf'


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sealed_payloads(root):
    raw = (root / MANIFEST).read_bytes()
    payloads = {}
    for row in raw.decode('ascii').splitlines():
        digest, separator, name = row.partition('  ')
        relative = PurePosixPath(name)
        if (not separator or not re.fullmatch('[0-9a-f]{64}', digest) or not name or
                relative.is_absolute() or relative.as_posix() != name or '..' in relative.parts or
                '\\' in name or ':' in name or name in payloads):
            raise ValueError(f'Invalid provenance entry in {root}: {row!r}')
        path = root / name
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f'Invalid sealed payload: {path}')
        actual = _sha(resolved.read_bytes())
        if actual != digest:
            raise ValueError(f'Sealed payload SHA mismatch: {path}')
        payloads[name] = actual
    return _sha(raw), payloads


def _named_function(tree, name):
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(functions) != 1:
        raise ValueError(f'Expected one top-level {name} function')
    return functions[0]


def _without_profile_guard(path, expression):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    body = _named_function(tree, 'main').body
    allowed = ast.dump(ast.parse(expression, mode='eval').body)
    guards = [
        (i, node) for i, node in enumerate(body)
        if isinstance(node, ast.If) and ast.dump(node.test) == allowed
    ]
    if len(guards) != 1:
        raise ValueError(f'Unexpected profile-only steps guard: {path}')
    index, guard = guards[0]
    if len(guard.body) != 1 or guard.orelse:
        raise ValueError(f'Unexpected statements in profile-only guard: {path}')
    failure = guard.body[0]
    if (not isinstance(failure, ast.Raise) or failure.cause is not None or
            not isinstance(failure.exc, ast.Call) or not isinstance(failure.exc.func, ast.Name) or
            failure.exc.func.id != 'ValueError' or failure.exc.keywords or len(failure.exc.args) != 1 or
            not isinstance(failure.exc.args[0], ast.Constant) or
            not isinstance(failure.exc.args[0].value, str)):
        raise ValueError(f'Profile-only guard must only raise a literal ValueError: {path}')
    del body[index]
    return index, ast.dump(tree)


def verify_measurement_source(measurement_repo, deployed_repo, deployed_code, computed_code):
    """Verify all sealed payloads and the permitted R3-to-final changes."""
    old = Path(measurement_repo).resolve(strict=True)
    new = Path(deployed_repo).resolve(strict=True)
    if old == new:
        raise ValueError('Measurement checkout must be the separate sealed R3 checkout')
    if _sha((old / MANIFEST).read_bytes()) != R3_MANIFEST:
        raise ValueError('Measurement checkout provenance must be the pinned R3 seal')
    old_seal, old_files = _sealed_payloads(old)
    new_seal, new_files = _sealed_payloads(new)
    removed = old_files.keys() - new_files.keys()
    added = new_files.keys() - old_files.keys()
    changed = {name for name in old_files.keys() & new_files.keys() if old_files[name] != new_files[name]}
    if removed or added != {THIS_FILE} or changed != {ENGINEERING, RUN, CODE}:
        raise ValueError(f'Unexpected measurement reuse scope: removed={sorted(removed)}, '
                         f'added={sorted(added)}, changed={sorted(changed)}')
    if (old / CODE).read_text(encoding='ascii').strip() != R3_CODE:
        raise ValueError('Unexpected R3 training code identity')
    if (new / CODE).read_text(encoding='ascii').strip() != deployed_code or computed_code != deployed_code:
        raise ValueError('Deployment training code does not match its sealed identity')
    before = _without_profile_guard(old / RUN, "a.profile_only and (c['mode'] != 'smoke' or stop != 3)")
    after = _without_profile_guard(new / RUN, "a.profile_only and (c['mode'] != 'smoke' or stop not in (3, 12))")
    if before != after:
        raise ValueError('Launcher AST changed outside the permitted profile-only guard')
    old_stats = _named_function(ast.parse((old / ENGINEERING).read_bytes()), 'stats')
    new_stats = _named_function(ast.parse((new / ENGINEERING).read_bytes()), 'stats')
    if ast.dump(old_stats) != ast.dump(new_stats):
        raise ValueError('Measurement statistics AST changed')
    return dict(
        accepted=True, measured_code=R3_CODE, deployed_code=deployed_code,
        changed_files={name: dict(measured_sha256=old_files.get(name), deployed_sha256=new_files[name])
                       for name in sorted(changed | added)},
        trace=dict(measurement_repo=str(old), deployed_repo=str(new), measured_provenance_sha256=old_seal,
                   deployed_provenance_sha256=new_seal, measured_payloads=len(old_files),
                   deployed_payloads=len(new_files), launcher_ast_equal_except_guard=True,
                   measured_profile_only_steps=[3], deployed_profile_only_steps=[3, 12],
                   stats_ast_equal=True),
    )
