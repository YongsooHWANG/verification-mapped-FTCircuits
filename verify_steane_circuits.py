
import argparse
import copy
import json
import re
import sys
from pathlib import Path
import numpy as np
from pprint import pprint
from icecream import ic
from code_definitions import load_code_definition, pauli_matrix, row_basis

ic.enable()

# Identity : (0,0)
# Pauli-X : (1,0)
# Pauli-Z : (0,1)
# Pauli-Y : (1,1)

list_error = {
	1: [((1,0),), ((0,1),), ((1,1),)],
	2: [((0,0), (1,0)), ((0,0), (0,1)), ((0,0), (1,1)),
		((1,0), (0,0)), ((1,0), (0,1)), ((1,0), (1,1)),
		((0,1), (0,0)), ((0,1), (1,0)), ((0,1), (1,1)),
		((1,1), (0,0)), ((1,1), (1,0)), ((1,1), (0,1)),
		((1,0), (1,0)), ((0,1), (0,1)), ((1,1), (1,1))]
}

def _preparation_from_name(name, code="steane"):
    match = re.search(r"(?:^|[_-])(data|anc|ancilla)[_-](zero|plus)(?=[_.-]|$)",
                      name, re.IGNORECASE)
    if match:
        target, state = (part.lower() for part in match.groups())
        return {"target": "ancilla" if target == "anc" else target,
                "state": state, "code": "golay" if "golay" in name.lower() else code}
    return None


def manage_circuits_investigate(directory, stabilizer_generators=None, *,
                                code_definition=None, recursive=False):
    """Check JSON circuits; explicit code settings override filename inference."""
    target = Path(directory).expanduser()
    list_circuit_files = ([target] if target.is_file() else
                          sorted(target.rglob("*.json") if recursive else target.glob("*.json")))
    if not list_circuit_files:
        raise ValueError("No circuit JSON files found in {}; use --recursive for subdirectories".format(target))
    list_circuits_failed = []

    for file in list_circuit_files:
        with file.open() as circuit_file:
            circuit_data = json.load(circuit_file)

        system_code = circuit_data["result"]["system_code"]
        number_qubits = circuit_data["result"]["analysis"]["Qubit"]["Qubit"]
        ic("circuit name : ", file.name)
        inferred_code = "golay" if "golay" in str(file).lower() else "steane"
        preparation = system_code.get("preparation")
        code_name = system_code.get("code", inferred_code)
        if isinstance(preparation, dict):
            code_name = preparation.get("code", code_name)
        definition = code_definition
        if definition is None and (code_name in {"steane", "golay"}
                                   or not isinstance(preparation, dict)):
            definition = load_code_definition(code_name)
        system_code = dict(system_code)
        if definition is not None:
            system_code["_code_definition"] = definition
            code_name = definition["name"]
        if preparation is None:
            preparation = _preparation_from_name(file.name, code_name)
        if preparation is not None and definition is not None:
            preparation = (_preparation_from_name(preparation, code_name)
                           if isinstance(preparation, str) else dict(preparation))
            if preparation is None:
                raise ValueError("Invalid preparation metadata in {}".format(file))
            preparation["code"] = code_name
            prefix = preparation["target"]
            prefix = "ancilla" if prefix == "anc" else prefix
            mapping = system_code.get("initial_mapping", system_code["final_mapping"])
            aliases = definition.get("preparation_label_aliases", {}).get(prefix, [])
            if not any(re.fullmatch(re.escape(prefix) + r"\d+", name) for name in mapping):
                for alias in aliases:
                    expected = {alias + str(i) for i in range(definition["n"])}
                    if expected <= mapping.keys():
                        for key in ("initial_mapping", "final_mapping"):
                            if key in system_code:
                                system_code[key] = {
                                    prefix + name[len(alias):] if name in expected else name: q
                                    for name, q in system_code[key].items()}
                        break
        passed = check_circuit_ft(system_code, number_qubits, stabilizer_generators,
                                  preparation=preparation)
        display_name = str(file.relative_to(target)) if target.is_dir() else file.name
        print("{}: {} (code={}, t={})".format(
            "PASS" if passed else "FAIL", display_name, code_name,
            _correctable_errors(system_code, preparation)))
        if not passed:
            list_circuits_failed.append(display_name)

    return list_circuits_failed


def _build_stabilizer_group(stabilizer_generators, number_qubits):
    """Enumerate the binary stabilizer group, including identity (no phases)."""
    matrix = pauli_matrix(stabilizer_generators, number_qubits)
    return _enumerate_binary_span(matrix)


def _enumerate_binary_span(rows):
    """Enumerate a binary span, including projections of commuting stabilizers."""
    group = np.zeros((1, rows.shape[1]), dtype=np.uint8)
    for row in row_basis(rows):
        group = np.concatenate((group, group ^ row), axis=0)
    return group


def _final_error_groups(final_mapping):
    """Group live dataN/ancillaN by (block prefix, N), ignoring dummy outputs."""
    groups = {}
    for name, position in final_mapping.items():
        if ("dummy" in name or re.search(r"\(M[zx]\)$", name)
                or not ("data" in name or "ancilla" in name)):
            continue
        match = re.fullmatch(r"(.*?)(?:data|ancilla)(\d+)", name)
        key = ("index", match[1], int(match[2])) if match else ("name", name)
        groups.setdefault(key, set()).add(position)
    positions = sorted(set().union(*groups.values()) if groups else set())
    columns = {position: index for index, position in enumerate(positions)}
    return positions, [[columns[position] for position in sorted(group)]
                       for group in groups.values()]


def _output_error_groups(final_mapping):
    """Check two-block circuits per LQ using only their live data qubits."""
    blocks = {}
    for name, position in final_mapping.items():
        match = re.fullmatch(r"(LQ\d+)-data\d+(?:\(M[zx]\))?", name)
        if match:
            blocks.setdefault(match[1], {})[name] = position
    # Logical CNOT/SWAP circuits have data labels for both LQ1 and LQ2.
    # Keep the existing data/ancilla index criterion for single-block circuits.
    if len(blocks) < 2:
        return {None: _final_error_groups(final_mapping)}
    return {block: _final_error_groups(mapping) for block, mapping in sorted(blocks.items())}


def _css_error_weights(error_vectors, column_groups=None):
    """Count X (X/Y) and Z (Z/Y) components independently."""
    size = error_vectors.shape[1] // 2
    x, z = error_vectors[:, :size], error_vectors[:, size:]
    if column_groups is None:
        return np.column_stack((np.count_nonzero(x, axis=1), np.count_nonzero(z, axis=1)))
    weights = np.zeros((len(error_vectors), 2), dtype=int)
    for columns in column_groups:
        weights[:, 0] += np.any(x[:, columns], axis=1)
        weights[:, 1] += np.any(z[:, columns], axis=1)
    return weights


def _selected_code(system_code, preparation=None):
    if "_code_definition" in system_code:
        return system_code["_code_definition"]
    if preparation is None:
        preparation = system_code.get("preparation")
    if isinstance(preparation, str):
        preparation = _preparation_from_name(preparation)
    name = (preparation.get("code", "steane") if preparation is not None
            else system_code.get("code"))
    if name in {"steane", "golay"}:
        return load_code_definition(name)
    return None


def _preparation_uses_css_weights(system_code, preparation):
    definition = _selected_code(system_code, preparation)
    if definition is not None:
        return definition["css"]
    if preparation is None:
        preparation = system_code.get("preparation")
    if preparation is None:
        return False
    return False


def _correctable_errors(system_code, preparation):
    definition = _selected_code(system_code, preparation)
    return (definition["distance"] - 1) // 2 if definition is not None else 1


def _error_weights(error_vectors, column_groups=None, *, css=False):
    if css:
        return np.max(_css_error_weights(error_vectors, column_groups), axis=1)
    number_qubits = error_vectors.shape[1] // 2
    support = error_vectors[:, :number_qubits] | error_vectors[:, number_qubits:]
    if column_groups is None:
        return np.count_nonzero(support, axis=1)
    weights = np.zeros(len(error_vectors), dtype=int)
    for columns in column_groups:
        weights += np.any(support[:, columns], axis=1)
    return weights


def _minimum_weight_in_group(error_vector, stabilizer_group, column_groups=None, *, css=False):
    if isinstance(stabilizer_group, _StabilizerSpace):
        return stabilizer_group.minimum(error_vector, column_groups, css=css)
    equivalents = stabilizer_group ^ error_vector
    # Minimize max(w_X, w_Z) on the SAME representative, so both components
    # must be correctable simultaneously, including when generators mix X/Z.
    weights = _error_weights(equivalents, column_groups, css=css)
    index = int(np.argmin(weights))
    return int(weights[index]), equivalents[index].copy()


class _StabilizerSpace:
    """Keep generators, factoring CSS minimization instead of expanding 2**23 rows."""

    def __init__(self, rows):
        self.rows = row_basis(rows)
        self._components = None

    def __len__(self):
        return 2 ** len(self.rows)

    def minimum(self, error_vector, column_groups=None, *, css=False):
        n = len(error_vector) // 2
        has_x = np.any(self.rows[:, :n], axis=1)
        has_z = np.any(self.rows[:, n:], axis=1)
        if css and not np.any(has_x & has_z):
            # Pure X and pure Z generators can be chosen independently.
            # min max(wX,wZ) = max(min wX, min wZ), including grouped columns.
            if self._components is None:
                self._components = [
                    _enumerate_binary_span(self.rows[has_x])[:, :n],
                    _enumerate_binary_span(self.rows[has_z])[:, n:],
                ]
            representative = error_vector.copy()
            minima = []
            for component, group in enumerate(self._components):
                part = slice(component * n, (component + 1) * n)
                candidates = group ^ error_vector[part]
                if column_groups is None:
                    weights = np.count_nonzero(candidates, axis=1)
                else:
                    weights = np.zeros(len(candidates), dtype=int)
                    for columns in column_groups:
                        weights += np.any(candidates[:, columns], axis=1)
                index = int(np.argmin(weights))
                minima.append(int(weights[index]))
                representative[part] = candidates[index]
            return max(minima), representative
        # General stabilizers: exact enumeration in bounded-memory batches.
        # Runtime remains exponential, but no full group is held in memory.
        batch_rank = min(12, len(self.rows))
        batch = _enumerate_binary_span(self.rows[:batch_rank])
        remaining = self.rows[batch_rank:]
        offset = np.zeros(2 * n, dtype=np.uint8)
        best = (int(_error_weights(error_vector[None, :], column_groups, css=css)[0]),
                error_vector.copy())
        for index in range(2 ** len(remaining)):
            if index:
                offset ^= remaining[(index & -index).bit_length() - 1]
            weight, candidate = _minimum_weight_in_group(
                error_vector ^ offset, batch, column_groups, css=css)
            if weight < best[0]:
                best = weight, candidate
            if best[0] == 0:
                break
        return best


def minimum_weight_mod_stabilizer(error_vector, stabilizer_generators):
    """Return (minimum Pauli weight, representative) of E modulo <generators>.

    error_vector uses [x0, ..., xN-1, z0, ..., zN-1]. Generators can be binary
    rows in that format or N-character I/X/Y/Z strings in physical qubit order.
    All products of generators are considered, not just individual generators.
    Runtime grows exponentially with the number of independent rows;
    candidates are evaluated in bounded-memory batches.
    """
    error_vector = np.asarray(error_vector)
    if error_vector.ndim != 1 or len(error_vector) % 2:
        raise ValueError("Error vector must be one-dimensional with even length")
    if not np.all((error_vector == 0) | (error_vector == 1)):
        raise ValueError("Error vector must be binary")
    error_vector = error_vector.astype(np.uint8)
    group = _StabilizerSpace(pauli_matrix(stabilizer_generators, len(error_vector) // 2))
    return _minimum_weight_in_group(error_vector, group)


def _preparation_generators(preparation, final_mapping, number_qubits, definition=None):
    """Embed code stabilizers and the harmless logical Pauli in output positions.

    Strings data_zero/data_plus/anc_zero/anc_plus default to Steane. A dict
    selects a code definition and may override stabilizer_generators and
    logical_operator. Custom Pauli strings
    use the target's logical index order, not physical position order.
    """
    if isinstance(preparation, str):
        spec = _preparation_from_name(preparation)
        if spec is None:
            raise ValueError("Preparation must specify data/ancilla and zero/plus")
    else:
        spec = dict(preparation)
    target, state = spec.get("target"), spec.get("state")
    if target == "anc":
        target = "ancilla"
    if not isinstance(target, str) or not re.fullmatch(r"(?:LQ\d+-)?(?:data|ancilla)", target):
        raise ValueError("Preparation target must be data or ancilla (optionally LQn- prefixed)")
    if state not in {"zero", "plus"}:
        raise ValueError("Prepared state must be zero or plus")
    code = spec.get("code", "steane")
    generators = spec.get("stabilizer_generators")
    logical = spec.get("logical_operator")
    if definition is None and code in {"steane", "golay"}:
        definition = load_code_definition(code)
    if definition is not None:
        if generators is None:
            generators = definition["stabilizer_generators"]
        if logical is None:
            logical = definition["logical_operators"][state]
    if generators is None or logical is None:
        raise ValueError("Custom preparation requires code stabilizers and a logical_operator")
    if not isinstance(logical, str) or not logical or set(logical) - set("IXYZ"):
        raise ValueError("Logical operator must be a nonempty I/X/Y/Z string")
    if set(logical) == {"I"}:
        raise ValueError("Logical operator must not be identity")
    size = len(logical)
    expected_labels = {target + str(i) for i in range(size)}
    actual_labels = {name for name in final_mapping
                     if re.fullmatch(re.escape(target) + r"\d+(?:\(M[zx]\))?", name)}
    if actual_labels != expected_labels:
        raise ValueError("Preparation requires live {}0..{}{} labels matching the code".format(
            target, target, size - 1))
    positions = [final_mapping[target + str(i)] for i in range(size)]
    # Validate both the code's commutation relations and the logical Pauli's
    # commutation with the code before embedding through the tracked mapping.
    local_generators = list(generators) + [logical]
    if not all(isinstance(generator, str) for generator in local_generators):
        raise ValueError("Preparation generators must be I/X/Y/Z strings in logical index order")
    pauli_matrix(local_generators, size)
    rows = np.zeros((len(local_generators), 2 * number_qubits), dtype=np.uint8)
    for row, pauli in zip(rows, local_generators):
        for position, p in zip(positions, pauli):
            row[position] = p in "XY"
            row[position + number_qubits] = p in "ZY"
    return rows


def _output_checks(system_code, final_mapping, number_qubits, stabilizer_generators,
                   preparation):
    if stabilizer_generators is None:
        stabilizer_generators = system_code.get("stabilizer_generators", [])
    generators = pauli_matrix(stabilizer_generators, number_qubits)
    if preparation is None:
        preparation = system_code.get("preparation")
    definition = _selected_code(system_code, preparation)
    if preparation is not None:
        prepared_generators = _preparation_generators(
            preparation, final_mapping, number_qubits, definition)
        generators = pauli_matrix(np.concatenate((generators, prepared_generators)), number_qubits)
    elif definition is not None:
        # Embed each block in logical index order, independently of routing.
        blocks = {}
        for name, position in final_mapping.items():
            match = re.fullmatch(r"((?:LQ\d+-)?(?:data|ancilla))(\d+)(\(M[zx]\))?", name)
            if match:
                blocks.setdefault(match[1], {})[int(match[2])] = (position, bool(match[3]))
        embedded = []
        for prefix, block in blocks.items():
            if set(block) != set(range(definition["n"])):
                raise ValueError("Code {} requires {}0..{}{}; check code metadata/path or use --code-config".format(
                    definition["name"], prefix, prefix, definition["n"] - 1))
            if any(measured for _, measured in block.values()):
                continue
            local = pauli_matrix(definition["stabilizer_generators"], definition["n"])
            rows = np.zeros((len(local), 2 * number_qubits), dtype=np.uint8)
            positions = [block[i][0] for i in range(definition["n"])]
            rows[:, positions + [q + number_qubits for q in positions]] = local
            embedded.extend(rows)
        if embedded:
            generators = pauli_matrix(np.vstack((generators, embedded)), number_qubits)
    # Measured output columns are ignored; dummy/checkup columns must not
    # occur in a user-supplied output stabilizer.
    output_positions, _ = _final_error_groups({
        re.sub(r"\(M[zx]\)$", "", name): q for name, q in final_mapping.items()
    })
    outside_positions = sorted(set(range(number_qubits)) - set(output_positions))
    if np.any(generators[:, outside_positions]) or np.any(
        generators[:, [q + number_qubits for q in outside_positions]]
    ):
        raise ValueError("Output stabilizers must act only on final data/ancilla positions")
    checks = []
    for block, (positions, column_groups) in _output_error_groups(final_mapping).items():
        frame_indices = positions + [q + number_qubits for q in positions]
        checks.append((block, positions, column_groups, frame_indices,
                       _StabilizerSpace(generators[:, frame_indices])))
    return checks


def _circuit_instructions(system_code, number_qubits):
    """Validate and flatten instructions in execution order."""
    gate_arity = {
        "H": 1, "Hadamard": 1, "CNOT": 2, "SWAP": 2,
        "MeasZ": 1, "MeasX": 1, "PrepZ": 1, "PrepX": 1,
        "Waiting": 1, "I": 1, "X": 1, "Z": 1,
    }
    instructions = []
    # Flatten in numeric layer order, preserving order within each layer.
    for layer_idx, layer in sorted(
        (int(key), value) for key, value in system_code["circuit"].items()
    ):
        for instruction_idx, instruction in enumerate(layer):
            parts = instruction.split()
            if not parts:
                raise ValueError("Empty instruction at {}".format((layer_idx, instruction_idx)))
            realized_gate = parts[0]
            if realized_gate in {"Barrier", "Barrier-All"}:
                continue
            gate = realized_gate.rsplit("-", 1)[-1]
            if gate not in gate_arity:
                raise ValueError("Unsupported gate: {}".format(realized_gate))
            if len(parts) < 2:
                raise ValueError("Missing qubits: {}".format(instruction))
            qubits = tuple(map(int, parts[1].split(",")))
            if len(qubits) != gate_arity[gate] or len(set(qubits)) != len(qubits):
                raise ValueError("Invalid gate operands: {}".format(instruction))
            if any(q < 0 or q >= number_qubits for q in qubits):
                raise ValueError("Qubit index out of range: {}".format(instruction))
            instructions.append(((layer_idx, instruction_idx), instruction, gate, qubits))

    return instructions


def _initial_qubit_mapping(system_code, instructions, number_qubits):
    """Recover and validate starting positions without modifying the input."""
    initial_mapping = system_code.get("initial_mapping")
    if initial_mapping is None:
        # Older callers only supply final_mapping. Undo routing to recover the
        # starting positions before tracking measurements in execution order.
        initial_mapping = dict(system_code["final_mapping"])
        for _, _, gate, qubits in reversed(instructions):
            if gate == "SWAP":
                a, b = qubits
                initial_mapping = {name: b if q == a else a if q == b else q
                                   for name, q in initial_mapping.items()}
    if any(not isinstance(q, int) or q < 0 or q >= number_qubits
           for q in initial_mapping.values()):
        raise ValueError("Qubit mapping contains a qubit index out of range")
    if len(set(initial_mapping.values())) != len(initial_mapping):
        raise ValueError("Qubit mapping must assign distinct physical positions")
    return dict(initial_mapping)


def _checkup_measurements(system_code, instructions, number_qubits, preparation):
    """Locate preparation verification measurements using the routed labels."""
    if preparation is None:
        preparation = system_code.get("preparation")
    if preparation is None:
        return {}
    mapping = _initial_qubit_mapping(system_code, instructions, number_qubits)
    labels = {position: name for name, position in mapping.items()}
    measurements = {}
    for location, _, gate, qubits in instructions:
        if gate == "SWAP":
            a, b = qubits
            label_a, label_b = labels.pop(a, None), labels.pop(b, None)
            if label_a is not None:
                labels[b] = label_a
            if label_b is not None:
                labels[a] = label_b
        elif gate in {"MeasZ", "MeasX"}:
            name = labels.get(qubits[0], "")
            if re.fullmatch(r"(?:.*-)?checkup\d+(?:\(M[zx]\))?", name):
                measurements[location] = name
    return measurements


def _measurement_flipped(gate, x_error, z_error):
    # XOR propagation already encodes parity: Z measurements detect X/Y,
    # whereas X measurements detect Z/Y. A commuting Pauli does not reject.
    return bool(x_error if gate == "MeasZ" else z_error)


def _row_basis(rows):
    """Reduced GF(2) row basis; no stabilizer-group enumeration is needed."""
    return row_basis(rows)


def _local_pauli_states(instructions, number_qubits):
    """Track known one-qubit Pauli eigenstates after each ideal instruction.

    Inputs are unknown until prepared or measured. A partial stabilizer tableau
    preserves correlations, so CNOT entanglement and later disentanglement are
    handled exactly. Signs do not matter: either eigenstate of a Pauli is
    unaffected by that Pauli up to global phase. Values are 0=unknown/entangled,
    1=X eigenstate, 2=Z eigenstate, 3=Y eigenstate.
    """
    rows = np.zeros((0, 2 * number_qubits), dtype=np.uint8)
    states_after = {}
    for location, _, gate, qubits in instructions:
        if gate in {"H", "Hadamard"}:
            q = qubits[0]
            rows[:, [q, number_qubits + q]] = rows[:, [number_qubits + q, q]]
        elif gate == "CNOT":
            control, target = qubits
            rows[:, target] ^= rows[:, control]
            rows[:, number_qubits + control] ^= rows[:, number_qubits + target]
        elif gate == "SWAP":
            a, b = qubits
            columns = [a, b, number_qubits + a, number_qubits + b]
            rows[:, columns] = rows[:, [b, a, number_qubits + b, number_qubits + a]]
        elif gate in {"PrepZ", "PrepX", "MeasZ", "MeasX"}:
            q = qubits[0]
            pauli = np.zeros(2 * number_qubits, dtype=np.uint8)
            pauli[q if gate.endswith("X") else number_qubits + q] = 1
            if gate.startswith("Prep"):
                # Trace out the old operand first. Retain products of old
                # generators which act as identity on it, then add its reset.
                for column in [q, number_qubits + q]:
                    affected = np.flatnonzero(rows[:, column])
                    if affected.size:
                        pivot = int(affected[0])
                        rows[affected[1:]] ^= rows[pivot]
                        rows = np.delete(rows, pivot, axis=0)
                rows = np.vstack((rows, pauli))
            else:
                column = number_qubits + q if gate.endswith("X") else q
                anticommuting = np.flatnonzero(rows[:, column])
                if anticommuting.size:
                    pivot = int(anticommuting[0])
                    rows[anticommuting[1:]] ^= rows[pivot]
                    rows[pivot] = pauli
                else:
                    rows = np.vstack((rows, pauli))
        # Waiting and Pauli gates preserve the unsigned state stabilizers.
        rows = _row_basis(rows)
        local_states = np.zeros(number_qubits, dtype=np.uint8)
        support = rows[:, :number_qubits] | rows[:, number_qubits:]
        for row in rows[np.count_nonzero(support, axis=1) == 1]:
            q = int(np.flatnonzero(row[:number_qubits] | row[number_qubits:])[0])
            local_states[q] = row[q] + 2 * row[number_qubits + q]
        states_after[location] = local_states
    return states_after


def _remove_local_state_errors(error_vector, local_states):
    """Remove harmless one-qubit state stabilizers, preserving other errors."""
    if not local_states.any():
        return
    size = len(local_states)
    x, z = error_vector[..., :size], error_vector[..., size:]
    x_states = (local_states & 1) != 0
    # For X eigenstates, Y reduces to Z; a Y eigenstate uses Z as its
    # representative for both X and Z faults. Z eigenstates drop only Z.
    z[..., x_states] ^= x[..., x_states] & (local_states[x_states] >> 1)
    x[..., x_states] = 0
    z[..., local_states == 2] = 0


def _single_fault_frames(instructions, number_qubits, local_states, checkup_measurements):
    """Propagate all single-fault trials in parallel, with independent Pauli rows."""
    count = sum(len(list_error[len(qubits)]) for _, _, _, qubits in instructions)
    frames = np.zeros((count, 2 * number_qubits), dtype=np.uint8)
    rejected = np.zeros(count, dtype=bool)
    trials = []
    active = 0
    for location, instruction, gate, qubits in instructions:
        x, z = frames[:active, :number_qubits], frames[:active, number_qubits:]
        if gate in {"H", "Hadamard"}:
            q = qubits[0]
            old_x = x[:, q].copy()
            x[:, q], z[:, q] = z[:, q], old_x
        elif gate == "CNOT":
            control, target = qubits
            x[:, target] ^= x[:, control]
            z[:, control] ^= z[:, target]
        elif gate == "SWAP":
            a, b = qubits
            x[:, [a, b]] = x[:, [b, a]]
            z[:, [a, b]] = z[:, [b, a]]
        elif gate in {"MeasZ", "MeasX", "PrepZ", "PrepX"}:
            q = qubits[0]
            if location in checkup_measurements:
                flips = x[:, q] if gate == "MeasZ" else z[:, q]
                rejected[:active] |= flips != 0
            x[:, q] = z[:, q] = 0
        # Inject after the ideal gate. Each new row is one separate trial.
        for pauli_error in list_error[len(qubits)]:
            for q, (x_error, z_error) in zip(qubits, pauli_error):
                frames[active, q] = x_error
                frames[active, number_qubits + q] = z_error
            trials.append((location, instruction, pauli_error))
            active += 1
        _remove_local_state_errors(frames[:active], local_states[location])
    return frames, rejected, trials


def _mapping_after_instructions(system_code, instructions, number_qubits):
    """Track logical labels, including measurement status, through the circuit."""
    initial_mapping = _initial_qubit_mapping(system_code, instructions, number_qubits)
    labels = {position: name for name, position in initial_mapping.items()}
    for _, _, gate, qubits in instructions:
        if gate == "SWAP":
            a, b = qubits
            label_a, label_b = labels.pop(a, None), labels.pop(b, None)
            if label_a is not None:
                labels[b] = label_a
            if label_b is not None:
                labels[a] = label_b
        elif gate in {"MeasZ", "MeasX", "PrepZ", "PrepX"}:
            q = qubits[0]
            if q in labels:
                name = re.sub(r"\(M[zx]\)$", "", labels[q])
                if gate.startswith("Meas"):
                    name += "(M{})".format(gate[-1].lower())
                labels[q] = name
    return {name: position for position, name in labels.items()}


def track_qubit_mapping(system_code, number_qubits):
    """Return labels/positions after SWAP, measurement and preparation.

    Start from initial_mapping. MeasZ/MeasX append (Mz)/(Mx) to the label;
    this status travels with SWAP and is cleared only by PrepZ/PrepX.
    The input circuit and its mappings are left unchanged.
    """
    instructions = _circuit_instructions(system_code, number_qubits)
    return _mapping_after_instructions(system_code, instructions, number_qubits)


def check_circuit_ft(system_code, number_qubits, stabilizer_generators=None, *, preparation=None):
    """Check final error weight for every single fault location.

    Inject each error in list_error immediately AFTER its instruction, with
    a fresh Pauli frame for each trial. Barriers are not fault locations;
    waiting instructions are. Return False at the first trial leaving an
    output weight above t=(distance-1)//2 (default 1 without a code definition).
    For two-block circuits (LQ1-dataN/LQ2-dataN), check data errors separately
    in each LQ: up to t errors in each block are allowed.
    For single-block circuits, dataN and ancillaN in the same named block count
    as one affected index, regardless of Pauli types. Track initial_mapping through
    SWAPs, marking measured outputs (Mz)/(Mx) until preparation. Dummy and
    measured-qubit errors are ignored at the output.
    For raw weight > t, minimize this index count modulo output stabilizers.
    Preparation adds logical Z for zero or logical X for plus to the group.
    CSS definitions use CSS correction: up to t X components and t Z
    components are allowed, on either the same or different qubits. Minimize
    max(w_X, w_Z) over the prepared-state stabilizers; Y counts in both.
    Other codes retain the total Pauli-weight criterion. This is a single-fault
    correctability check, not a complete t-fault verification for t > 1.
    Set preparation='data_zero', 'data_plus', 'anc_zero' or 'anc_plus' for
    Steane; a custom-code dict is also supported (see _preparation_generators).
    The same metadata can be provided as system_code['preparation'].

    PrepZ/PrepX erase both X and Z errors already present on their operand,
    including ancilla faults from before initialization. Faults in the
    preparation itself are injected after the reset; their harmful components
    still propagate.
    Errors already copied to other qubits are not erased by this reset.
    Track the ideal state throughout: X on a known X eigenstate and Z on a
    known Z eigenstate are harmless, including faults after preparation and
    waiting. H/SWAP/CNOT update that knowledge; entangled qubits are not treated
    as unchanged single-qubit preparation states. Y retains its harmful part.

    In preparation circuits, a flipped checkup measurement rejects that trial
    (discard and retry) before testing its output weight. Check the Pauli frame
    immediately before each measurement, in its actual basis, following SWAPs.
    Other classical feedback is not modeled. A measurement-location fault is
    still injected AFTER that measurement; it cannot change a recorded result.
    """
    instructions = _circuit_instructions(system_code, number_qubits)
    final_mapping = _mapping_after_instructions(system_code, instructions, number_qubits)
    output_checks = _output_checks(system_code, final_mapping, number_qubits,
                                   stabilizer_generators, preparation)
    checkup_measurements = _checkup_measurements(
        system_code, instructions, number_qubits, preparation)
    local_states = _local_pauli_states(instructions, number_qubits)
    css_weights = _preparation_uses_css_weights(system_code, preparation)

    max_errors = _correctable_errors(system_code, preparation)
    frames, rejected, trials = _single_fault_frames(
        instructions, number_qubits, local_states, checkup_measurements)
    weights_per_check = [
        _error_weights(frames[:, frame_indices], column_groups, css=css_weights)
        for _, _, column_groups, frame_indices, _ in output_checks
    ]
    for trial_index, (location, faulty_instruction, pauli_error) in enumerate(trials):
        if rejected[trial_index]:
            continue
        error_vector = frames[trial_index]
        x, z = error_vector[:number_qubits], error_vector[number_qubits:]
        for check, weights in zip(output_checks, weights_per_check):
            block, positions, column_groups, frame_indices, output_stabilizers = check
            error_weight = int(weights[trial_index])
            if error_weight <= max_errors:
                continue
            affected_qubits = [q for q in positions if x[q] or z[q]]
            final_error = error_vector[frame_indices]
            representative = final_error
            if len(output_stabilizers) > 1:
                error_weight, representative = _minimum_weight_in_group(
                    final_error, output_stabilizers, column_groups, css=css_weights)
                ic("weight modulo stabilizer", location,
                   len(affected_qubits), error_weight, representative)
            if error_weight > max_errors:
                if css_weights:
                    wx, wz = _css_error_weights(representative[None, :], column_groups)[0]
                    ic("uncorrectable single fault", location, faulty_instruction,
                       pauli_error, affected_qubits, block,
                       {"X": int(wx), "Z": int(wz)}, max_errors)
                else:
                    ic("uncorrectable single fault", location, faulty_instruction,
                       pauli_error, affected_qubits, block, error_weight, max_errors)
                return False

    return True


def manage_circuit_check(system_code, number_qubits, stabilizer_generators=None, *, preparation=None):
	error_vector = np.zeros(2*number_qubits, dtype=np.uint8)
	circuit = system_code["circuit"]
	circuit = {int(k): v for k, v in circuit.items()}
	
	circuit_depth = len(circuit.keys())

	final_mapping = track_qubit_mapping(system_code, number_qubits)
	output_checks = _output_checks(system_code, final_mapping, number_qubits,
								  stabilizer_generators, preparation)
	instructions = _circuit_instructions(system_code, number_qubits)
	checkup_measurements = _checkup_measurements(system_code, instructions, number_qubits, preparation)
	local_states = _local_pauli_states(instructions, number_qubits)
	css_weights = _preparation_uses_css_weights(system_code, preparation)
	max_errors = _correctable_errors(system_code, preparation)
	ic([(block, positions) for block, positions, _, _, _ in output_checks])


	def check_circuit(circuit, error_injection_idx):
		ic(error_injection_idx)
		circuit_layer_idx = error_injection_idx[0]
		# 오류 주입할 fault location 지점
		faulty_instruction = circuit[circuit_layer_idx][error_injection_idx[1]]
		ic("fault location : ", faulty_instruction)

		realized_gate, *args = faulty_instruction.split(" ")

		if realized_gate in ["Barrier", "Barrier-All"]: return True

		list_qubits = list(map(int, args[0].split(",")))
		ic(error_vector)

		for pauli_error in list_error[len(list_qubits)]:
			# pauli error injection
			ic("injected error : ", pauli_error)
			error_vector.fill(0)
			rejected = False
			for a in range(len(list_qubits)):
				error_vector[list_qubits[a]] = pauli_error[a][0]
				error_vector[list_qubits[a]+number_qubits] = pauli_error[a][1]
			_remove_local_state_errors(error_vector, local_states[error_injection_idx])
			ic("error vector : ", error_vector)

			# 오류 주입한 이후에 대해서 clifford gate
			for layer_idx in range(circuit_layer_idx, circuit_depth):
				ic("layer index : ", layer_idx)

				# 주입된 time index 
				if layer_idx == circuit_layer_idx:
					list_instructions = circuit[layer_idx][error_injection_idx[1]+1:]
				else:
					list_instructions = circuit[layer_idx]
				
				ic(list_instructions)
				start_idx = error_injection_idx[1]+1 if layer_idx == circuit_layer_idx else 0
				for instruction_idx, instruction in enumerate(list_instructions, start=start_idx):
					realized_gate, *args = instruction.split(" ")
					if realized_gate in ["Barrier", "Barrier-All"]: 
						continue

					*direction, gate = realized_gate.split("-")
					qubits = list(map(int, args[0].split(",")))

					ic(instruction, gate, qubits)
					ic("before : ", error_vector)

					if gate in ["H", "Hadamard"]:
						error_vector[qubits[0]], error_vector[qubits[0]+number_qubits]=\
							error_vector[qubits[0]+number_qubits], error_vector[qubits[0]]
					
					elif gate == "CNOT":
						if error_vector[qubits[0]]: error_vector[qubits[1]] ^= 1
						if error_vector[qubits[1] + number_qubits]: error_vector[qubits[0] + number_qubits] ^= 1
					
					elif gate == "SWAP":
						error_vector[qubits[0]], error_vector[qubits[1]] =\
							error_vector[qubits[1]], error_vector[qubits[0]]

						error_vector[qubits[0]+number_qubits], error_vector[qubits[1]+number_qubits] =\
							error_vector[qubits[1]+number_qubits], error_vector[qubits[0]+number_qubits]

					elif gate in ["MeasZ", "MeasX"]:
						measurement_location = (layer_idx, instruction_idx)
						q = qubits[0]
						if (measurement_location in checkup_measurements
								and _measurement_flipped(gate, error_vector[q], error_vector[number_qubits+q])):
							ic("postselected fault", error_injection_idx, faulty_instruction, pauli_error,
							   measurement_location, checkup_measurements[measurement_location], gate)
							rejected = True
							break
						# ancilla qubit 을 측정하고 나면, deactivated 가 되고.. 따라서, 오류가 발생해도 의미가 없음
						error_vector[qubits[0]] = 0
						error_vector[number_qubits+qubits[0]] = 0

					elif gate in ["PrepZ", "PrepX"]:
						# Erase pre-initialization X/Z errors in either basis.
						error_vector[qubits[0]] = 0
						error_vector[number_qubits+qubits[0]] = 0

					elif gate in ["Waiting", "I", "X", "Z"]:
						continue

					else:
						raise ValueError("gate : {} error".format(gate))
					_remove_local_state_errors(error_vector, local_states[(layer_idx, instruction_idx)])
					ic("after : ", error_vector)
				if rejected:
					break

			if rejected:
				continue

			error_count = 0
			ic("after circuit : ", error_vector)
			ic("final mapping : ", final_mapping.items())

			for block, positions, column_groups, frame_indices, stabilizers in output_checks:
				final_error = error_vector[frame_indices]
				representative = final_error
				error_count = int(_error_weights(final_error[None, :], column_groups, css=css_weights)[0])
				if error_count > max_errors:
					error_count, representative = _minimum_weight_in_group(
						final_error, stabilizers, column_groups, css=css_weights)
				if css_weights:
					wx, wz = _css_error_weights(representative[None, :], column_groups)[0]
					ic(block, {"X": int(wx), "Z": int(wz)})
				else:
					ic(block, error_count)
				if error_count > max_errors:
					raise Exception("stop : ", faulty_instruction, pauli_error, block, error_count)

		return True

	for a_idx in range(circuit_depth):
		for b_idx in range(len(circuit[a_idx])):
			error_injection_idx = (a_idx, b_idx)
			ret = check_circuit(circuit, error_injection_idx)
			
			if not ret: 
				raise ValueError("fault location {} is not good".format((a_idx, b_idx)))

	return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Check whether each single fault leaves correctable output errors (t=(distance-1)//2).",
        epilog="Example: python %(prog)s --target-path steane_code_circuits --recursive. "
               "Only single faults are injected; combinations of multiple faults are not tested.")
    parser.add_argument("--target-path", "--target", dest="target", type=Path, required=True,
                        help="Circuit JSON file or directory containing *.json files (non-recursive)")
    parser.add_argument("--code-config", type=Path,
                        help="Custom code definition JSON file (default: infer from path/metadata)")
    parser.add_argument("--recursive", action="store_true", help="Include circuit JSON files in subdirectories")
    parser.add_argument("--verbose", action="store_true", help="Print fault propagation diagnostics")
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        parser.print_help()
        return
    args = parser.parse_args(argv)
    target = args.target.expanduser()

    if not target.exists():
        parser.error("경로 오류: 입력한 경로가 존재하지 않습니다: {}".format(target))
    if not target.is_dir() and not (target.is_file() and target.suffix.lower() == ".json"):
        parser.error("경로 오류: 디렉터리 또는 JSON 파일을 지정해야 합니다: {}".format(target))

    if args.verbose:
        ic.enable()
    else:
        ic.disable()
    try:
        definition = (load_code_definition(path=args.code_config)
                      if args.code_config is not None else None)
        list_circuits_failed = manage_circuits_investigate(
            target, code_definition=definition, recursive=args.recursive)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print("Single-fault verification: output weight <= (distance-1)//2 per block (CSS: X/Z separately).")
    print("Circuits that failed verification: {}".format(list_circuits_failed))


if __name__ == "__main__":
    main()
