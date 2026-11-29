"""Load code data in logical label order, independently of circuit routing.

Add a JSON file alongside steane.json/golay.json, or pass --code-config PATH.
Required keys: name, n, k, distance, css, stabilizer_generators (Pauli strings),
and logical_operators (zero=logical Z, plus=logical X). This verifier currently
supports one encoded qubit per block. Distance sets the permitted output error
weight t=(distance-1)//2. Only single faults are injected; a complete t-fault
verification for codes with t>1 is outside the current checker.

Examples:
    python verify_ft_quantum_circuit.py --target-path steane_code_circuits --recursive
    python verify_ft_quantum_circuit.py --target-path circuits --code-config my_code.json

Optional preparation_label_aliases maps a canonical block prefix to alternative
prefixes used by input files, e.g. {"ancilla": ["syndrome"]} for Steane Arch-0.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


DEFINITION_DIRECTORY = Path(__file__).resolve().parent / "code_definitions"


def pauli_matrix(generators, number_qubits):
    """Validate commuting Pauli generators without enumerating their group."""
    generators = list(generators)
    if not generators:
        return np.zeros((0, 2 * number_qubits), dtype=np.uint8)
    if all(isinstance(generator, str) for generator in generators):
        rows = []
        for generator in generators:
            if len(generator) != number_qubits or set(generator) - set("IXYZ"):
                raise ValueError("Stabilizers must be I/X/Y/Z strings of length number_qubits")
            rows.append([int(p in "XY") for p in generator]
                        + [int(p in "ZY") for p in generator])
        generators = rows
    matrix = np.asarray(generators)
    if matrix.ndim != 2 or matrix.shape[1] != 2 * number_qubits:
        raise ValueError("Stabilizer generators must have shape (m, 2 * number_qubits)")
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError("Stabilizer generators must be binary")
    matrix = matrix.astype(np.uint8)
    x, z = matrix[:, :number_qubits], matrix[:, number_qubits:]
    if np.any((x @ z.T + z @ x.T) % 2):
        raise ValueError("Stabilizer generators must commute")
    return matrix


def row_basis(rows):
    """Independent reduced basis over GF(2)."""
    rows = rows.copy()
    rank = 0
    for column in range(rows.shape[1]):
        candidates = np.flatnonzero(rows[rank:, column])
        if not candidates.size:
            continue
        pivot = rank + int(candidates[0])
        rows[[rank, pivot]] = rows[[pivot, rank]]
        others = np.flatnonzero(rows[:, column])
        others = others[others != rank]
        rows[others] ^= rows[rank]
        rank += 1
        if rank == len(rows):
            break
    return rows[:rank]


@lru_cache(maxsize=None)
def _load_definition(path):
    with path.open() as source:
        spec = json.load(source)
    if not isinstance(spec, dict):
        raise ValueError("Code definition must be a JSON object")
    for key in ("name", "n", "k", "distance", "css", "stabilizer_generators", "logical_operators"):
        if key not in spec:
            raise ValueError("Code definition is missing: " + key)
    if not isinstance(spec['name'], str) or not spec['name']:
        raise ValueError("Code name must be a nonempty string")
    for key in ('n', 'k', 'distance'):
        if type(spec[key]) is not int or spec[key] < 1:
            raise ValueError("Code {} must be a positive integer".format(key))
    n = spec['n']
    if spec['k'] != 1 or spec['distance'] > n:
        raise ValueError("Code must have k=1 and distance <= n")
    if type(spec['css']) is not bool:
        raise ValueError("Code css must be true or false")
    if not isinstance(spec['stabilizer_generators'], list) or not all(
            isinstance(generator, str) for generator in spec['stabilizer_generators']):
        raise ValueError("Code stabilizer_generators must be a list of Pauli strings")
    aliases = spec.get('preparation_label_aliases', {})
    if not isinstance(aliases, dict) or any(
            not isinstance(prefix, str) or not prefix or not isinstance(values, list)
            or not all(isinstance(value, str) and value for value in values)
            for prefix, values in aliases.items()):
        raise ValueError("preparation_label_aliases must map prefixes to lists of prefixes")
    matrix = pauli_matrix(spec['stabilizer_generators'], n)
    if len(row_basis(matrix)) != n - spec['k']:
        raise ValueError("Code stabilizers must have rank n-k")
    if spec['css']:
        basis = row_basis(matrix)
        if np.any(np.any(basis[:, :n], axis=1) & np.any(basis[:, n:], axis=1)):
            raise ValueError("CSS code must have independent pure X and Z generators")
    logicals = spec['logical_operators']
    if not isinstance(logicals, dict) or not {'zero', 'plus'} <= logicals.keys():
        raise ValueError("logical_operators must define zero (Z) and plus (X)")
    logical_rows = []
    for state in ('zero', 'plus'):
        operator = logicals[state]
        if not isinstance(operator, str):
            raise ValueError("Logical operators must be Pauli strings")
        rows = pauli_matrix(list(spec['stabilizer_generators']) + [operator], n)
        if len(row_basis(rows)) != n - spec['k'] + 1:
            raise ValueError("Logical operator must be independent of stabilizers")
        logical_rows.append(rows[-1])
    a, b = logical_rows
    if (int(a[:n] @ b[n:]) + int(a[n:] @ b[:n])) % 2 != 1:
        raise ValueError("Logical X and Z must anticommute")
    return spec


def load_code_definition(name=None, *, path=None):
    """Return a validated definition; resolve built-ins relative to this module."""
    if path is None:
        name = 'steane' if name is None else name
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Invalid code name; use --code-config for a file path")
        path = DEFINITION_DIRECTORY / (name.lower() + '.json')
    return _load_definition(Path(path).expanduser().resolve())
