"""Write the models of the tests of the deck writer, and others like them, with their solutions."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tests/io/esatan")
import pycanha_core as pcc
import test_deck_writer as t

from pycanha.io.esatan import run, write_analysis_file

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
DUMP = "      CALL DMPTMD(' ', 'NODES, CONDUCTORS, CONSTANTS', CURRENT, ' ')"
INTER, EXTRA = t.INTERPOLATION, t.EXTRAPOLATION


def one_way():
    """One-way couplings, labels, constants of each type, names that are taken and steps."""
    model = t.chain("one way")
    tmm = model.tmm
    tmm.one_way_couplings.add_coupling(1, 2, 0.08)
    tmm.one_way_couplings.add_coupling(2, 3, 0.04)
    params = tmm.parameters
    for name, value in (("COND", 0.6), ("QI1", 2.5), ("n", 3.0), ("count", 7), ("title", "it's a test")):
        params.add_parameter(name, value)
    tmm.add_time_variable("low", [0.0, 1200.0, 4000.0], [0.5, 3.0, 1.0], INTER.NEAREST_LOWER)
    tmm.add_time_variable("up", [0.0, 1200.0, 4000.0], [0.5, 3.0, 1.0], INTER.NEAREST_UPPER)
    t.add_formulas(model, {"QS1": "low * COND", "QS3": "up / n", "QR2": "COND * n / 2"})
    return model


def functions():
    model = t.chain("functions")
    model.tmm.parameters.add_parameter("a", 0.3)
    names = "exp log ln sqrt abs sin cos tan asin acos atan sinh cosh tanh"
    terms = [f"{name}(a)" for name in names.split()]
    terms += ["max(a, 1)", "min(a, T1)", "atan2(a, 2)"]
    t.add_formulas(model, {"QI1": " + ".join(terms)})
    return model


def repeats():
    model = t.chain("repeats")
    model.tmm.add_time_variable(
        "sun", [500.0, 1500.0, 3500.0], [1.0, 6.0, 1.0], INTER.LINEAR, EXTRA.PERIODIC
    )
    t.add_formulas(
        model, {"QI1": "sun(time - 7200)", "QI2": "sun(time)", "QI3": "0.1 * sun(-3 * T1)"}
    )
    return model


def long_name():
    model = t.chain("long_name")
    name = "a_very_long_name_" * 9
    model.tmm.parameters.add_parameter(name, 16.0)
    t.add_formulas(model, {"QI1": f"sqrt({name}) + 1"})
    return model


def name_of_40():
    model = t.chain("name_40")
    name = "a_name_with_forty_characters_in_all_1234"
    model.tmm.parameters.add_parameter(name, 16.0)
    t.add_formulas(model, {"QI1": f"{name} / 4"})
    return model


def mean_in_operations():
    model = t.chain("mean")
    model.tmm.add_temperature_variable("prop", [200.0, 400.0], [0.1, 0.2])
    t.add_formulas(model, {"QI1": "exp(10 * prop(T1, T2))"})
    return model


def order():
    """Formulas that read what an earlier one gives, in an order the file does not have."""
    model = t.chain("order")
    model.tmm.parameters.add_parameter("K", 2.0)
    t.add_formulas(
        model,
        {
            "QI3": "0.2 * K",
            "GL(2,3)": "0.05 + 0.1 * QI3",
            "QI1": "10 * GL(2,3) + T3 / 1000",
            "QE1": "QI1 / 2",
        },
    )
    return model


def long_names():
    """Names, labels and an expression longer than ESATAN takes."""
    model = t.chain("the_name_of_the_model_is_a_long_one")
    names = [f"a_name_of_twenty_{end}" for end in ("two_1", "two_2", "tw")]
    for name, value in zip(names, (2.0, 0.3, 0.5), strict=True):
        model.tmm.parameters.add_parameter(name, value)
    model.tmm.add_temperature_variable("conductivity_of_the_panel", [200.0, 400.0], [1.0, 3.0])
    ids = [model.tmm.add_submodel(f"the_panel_of_the_side_plus_{side}") for side in "xy"]
    for number, submodel in enumerate(ids, start=1):
        model.tmm.add_node(7, submodel=submodel)
        model.tmm.nodes.set_T(7, 280.0 + number, submodel=submodel)
        model.tmm.nodes.set_C(7, 1.0, submodel=submodel)
        ends = {"submodel_1": t.keys.ROOT, "submodel_2": submodel}
        model.tmm.add_conductive_coupling(number, 7, 0.1 * number, **ends)
    one = "GL(1,2)"
    t.add_formulas(
        model,
        {
            one: " * ".join(names),
            "QI2": "conductivity_of_the_panel(T3)",
            "QI3": " + ".join(["a_name_of_twenty_tw * 0.02"] * 60),
            f"QI:{'the_panel_of_the_side_plus_y'}:7": "0.1 * conductivity_of_the_panel(T1, T3)",
        },
    )
    return model


def at_the_limit():
    """The longest expressions of a data block that the writer leaves there."""
    model = t.chain("limit")
    model.tmm.parameters.add_parameter("power", 0.5)
    t.add_formulas(
        model,
        {
            "QI1": " + ".join(["power * 0.05"] * 38),
            "GL(1,2)": " + ".join(["power * 0.02"] * 38),
            "GR(3,99)": " + ".join(["T3 * 0.0000001"] * 20),
        },
    )
    return model


CASES = {
    "long_names": long_names,
    "limit": at_the_limit,
    "chain": t.chain,
    "panel": t.with_panel,
    "formulas": t.with_formulas,
    "orbit": t.orbit,
    "one_way": one_way,
    "functions": functions,
    "repeats": repeats,
    "long_name": long_name,
    "name_of_40": name_of_40,
    "mean": mean_in_operations,
    "order": order,
}
found = {}
for name, make in CASES.items():
    for units in ("C", "K"):
        for kind, block, solve in (("SS", t.STEADY, t.steady), ("TR", t.TRANSIENT, t.transient)):
            tag = f"{name}_{units}_{kind}"
            one = {}
            try:
                labels = {1: "PANEL, it's", 2: "the box of the electronics, " * 9} if name == "one_way" else None
                report = write_analysis_file(
                    make(),
                    OUT / f"{tag}.deck",
                    temperature_units=units,
                    labels=labels,
                    blocks={"$EXECUTION": block, "$OUTPUTS": DUMP},
                )
                one["diagnostics"] = [f"{d.severity.name} {d.code}: {d.message}" for d in report]
                solution = solve(make())
                one["model"] = {k: np.atleast_1d(v).tolist() for k, v in solution.items()}
            except Exception as error:
                one["error"] = f"{type(error).__name__}: {error}"
            try:
                (OUT / "again.d").write_text((OUT / f"{tag}.deck").read_text())
                (result,) = run(OUT / "again.d", OUT / "run").solutions.values()
                labels = t.keys.column_labels(result)
                values = zip(labels, result.T.values.T, strict=True)
                one["run"] = {k: np.asarray(v).tolist() for k, v in values}
            except Exception as error:
                one["run_error"] = f"{type(error).__name__}: {error}"
            found[tag] = one
            print(tag, sorted(one), one.get("error", ""), one.get("run_error", "")[:120])
(OUT / "again.d").unlink(missing_ok=True)
(OUT / "solutions.json").write_text(json.dumps(found, indent=1))
print("core", pcc.__file__)
