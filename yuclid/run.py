from yuclid.log import LogLevel, report
from yuclid.plan import Plan
from datetime import datetime
import concurrent.futures
import yuclid.workspace as workspace
import yuclid.control as control
import threading
import pandas as pd
import subprocess
import itertools
import json
import csv
import select
import signal
import shutil
import sys
import time
import re
import os


# Where this run keeps its state, as a variable. Held here rather than passed
# through every substitution because it belongs to the invocation rather than
# to the point: it is the same string everywhere, in every scope, and threading
# it through would touch every call site to say one thing.
WORKSPACE = None


def substitute_workspace(x):
    """`${yuclid.workspace}`, in whichever scope it is written.

    A configuration that generates data, builds binaries or writes anything it
    means to keep beside the runs needs to name that directory, and `--workspace`
    can move it. Available everywhere, because the answer does not depend on the
    point, the dimension or the phase.
    """
    if WORKSPACE is None:
        return x
    return re.sub(r"\$\{yuclid\.workspace\}", lambda m: WORKSPACE, x)


def substitute_point_yvars(x, point_map, point_id, repeat=None):
    # replace ${yuclid.<name>} and ${yuclid.@} with point values, and
    # ${yuclid.repeat} with how many repetitions a `repeats` trial is to make
    if repeat is not None:
        x = re.sub(r"\$\{yuclid\.repeat\}", str(repeat), x)
    value_pattern = r"\$\{yuclid\.([a-zA-Z0-9_]+)(?:\.value)?\}"
    name_pattern = r"\$\{yuclid\.([a-zA-Z0-9_]+)\.name\}"
    matches = re.findall(name_pattern, x)
    for name in matches:
        if name not in point_map:
            report(
                LogLevel.FATAL,
                f"point variable '{name}' not found in point_map",
                hint=f"available variables: {', '.join(point_map.keys())}",
            )
    x = substitute_workspace(x)
    y = re.sub(value_pattern, lambda m: str(point_map[m.group(1)]["value"]), x)
    y = re.sub(name_pattern, lambda m: str(point_map[m.group(1)]["name"]), y)
    y = re.sub(ATTR_PATTERN, lambda m: str(point_attr(point_map, *m.groups())), y)
    if point_id is not None:
        value_pattern = r"\$\{yuclid\.\@\}"
        y = re.sub(value_pattern, lambda m: f"{point_id}", y)
    return y


# ${yuclid.<dim>.<attr>}: an attribute the point's value of that dimension
# carries under `attrs`. The suffixes yuclid already gives a meaning to are not
# attributes, and cannot be declared as one
ATTR_PATTERN = r"\$\{yuclid\.([a-zA-Z0-9_]+)\.(?!(?:name|value|names|values)\})([a-zA-Z0-9_]+)\}"
RESERVED_ATTRS = {"name", "value", "names", "values"}


def point_attr(point_map, dim, attr):
    if dim not in point_map:
        report(
            LogLevel.FATAL,
            f"point variable '{dim}' not found in point_map",
            hint=f"available variables: {', '.join(point_map.keys())}",
        )
    attrs = point_map[dim].get("attrs", {})
    if attr not in attrs:
        report(
            LogLevel.FATAL,
            "value '{}' of {} has no attribute '{}'".format(
                point_map[dim]["name"], dim, attr
            ),
            hint="add it to that value's attrs, or condition the command away "
            "from the values that lack it",
        )
    return attrs[attr]


def substitute_global_yvars(x, subspace):
    # replace ${yuclid.<name>.values} and ${yuclid.<name>.names}
    x = substitute_workspace(x)
    subspace_values = {k: [str(x["value"]) for x in v] for k, v in subspace.items()}
    subspace_names = {k: {x["name"] for x in v} for k, v in subspace.items()}
    pattern = r"\$\{yuclid\.([a-zA-Z0-9_]+)\.values\}"
    y = re.sub(pattern, lambda m: " ".join(subspace_values[m.group(1)]), x)
    pattern = r"\$\{yuclid\.([a-zA-Z0-9_]+)\.names\}"
    y = re.sub(pattern, lambda m: " ".join(subspace_names[m.group(1)]), y)
    return y


def validate_point_yvars(space, exp):
    matches = re.findall(
        r"\$\{yuclid\.([a-zA-Z0-9_@]+)(?:\.(?:name|value|names|values))?\}", exp
    )
    for dim in matches:
        if dim not in space and dim not in ("@", "workspace"):
            report(LogLevel.FATAL, f"invalid variable 'yuclid.{dim}'", exp)
    for dim, attr in re.findall(ATTR_PATTERN, exp):
        validate_attr(space, dim, attr, exp)


def validate_attr(space, dim, attr, exp):
    """An attribute must be declared by at least one value of its dimension.

    Not necessarily by all of them: a command conditioned away from the values
    that lack it never asks for it. Which points do ask is known once the space
    is, and `validate_execution` checks them before anything runs.
    """
    if dim not in space:
        report(LogLevel.FATAL, f"invalid variable 'yuclid.{dim}.{attr}'", exp)
    if not any(attr in x.get("attrs", {}) for x in space[dim] or []):
        report(
            LogLevel.FATAL,
            "no value of {} has attribute '{}'".format(dim, attr),
            exp,
            hint="declare it under attrs, e.g. "
            '{{"value": ..., "attrs": {{"{}": ...}}}}'.format(attr),
        )


def validate_global_yvars(space, exp):
    exp = str(exp)
    for dim, attr in re.findall(ATTR_PATTERN, exp):
        report(
            LogLevel.FATAL,
            "wrong use of yuclid point variable 'yuclid.{}.{}'".format(dim, attr),
            hint="attributes belong to a point, and global commands have none",
        )
    point_matches = re.findall(
        r"\$\{yuclid\.([a-zA-Z0-9_@]+)(?:\.(?:name|value))?\}", exp
    )
    # the one point-shaped variable that is not about a point
    point_matches = [dim for dim in point_matches if dim != "workspace"]
    for dim in point_matches:
        hint = "maybe you meant ${{yuclid.{}.names}} or ${{yuclid.{}.values}}?".format(
            dim, dim
        )
        report(
            LogLevel.FATAL,
            "wrong use of yuclid point variable 'yuclid.{}'".format(dim),
            hint=hint,
        )
    global_matches = re.findall(
        r"\$\{yuclid\.([a-zA-Z0-9_@]+)\.(?:names|values)\}", exp
    )
    for dim in global_matches:
        if dim not in space:
            report(LogLevel.FATAL, f"invalid variable 'yuclid.{dim}'", exp)


def validate_yvars_in_env(space, env):
    for group in env:
        for v in group.values():
            validate_global_yvars(space, v)


def validate_yvars_in_setup(space, setup):
    for command in setup["global"]:
        validate_global_yvars(space, command)

    for point in setup["point"]:
        validate_point_yvars(space, point["command"])


def validate_yvars_in_trials(space, trials):
    for trial in trials:
        if trial["repeats"]:
            # the one variable a trial marked `repeats` must use, since it is
            # how the program learns how many repetitions to make; without it
            # the trial would run once and be recorded as all of them
            if REPEAT not in trial["command"]:
                report(
                    LogLevel.FATAL,
                    "a trial marked repeats must pass {} to its command".format(
                        REPEAT
                    ),
                    trial["command"],
                    hint="the trial runs once for all the repetitions of a "
                    "point, and this is how many it is to make",
                )
            if "repeat" in space:
                report(
                    LogLevel.FATAL,
                    "dimension 'repeat' clashes with {}".format(REPEAT),
                    hint="rename the dimension: a trial marked repeats reads "
                    "that variable as its repetition count",
                )
            validate_point_yvars(space, trial["command"].replace(REPEAT, ""))
        elif REPEAT in trial["command"] and "repeat" not in space:
            report(
                LogLevel.FATAL,
                "{} is only known to a trial marked repeats".format(REPEAT),
                trial["command"],
                hint='add "repeats": true to this trial, so it is run once '
                "with the repetition count instead of once per repetition",
            )
        else:
            validate_point_yvars(space, trial["command"])


def tally_broken_promise(settings, name, printed, count):
    """Remember a metric of a `repeats` trial that printed the wrong count."""
    with settings["broken_lock"]:
        counts = settings["broken"].setdefault(name, [0, 0])
        counts[0 if printed < count else 1] += 1


def report_broken_promises(settings):
    """Say, once, which metrics of `repeats` trials did not keep their promise."""
    broken = settings.get("broken") or {}
    for index, word, hint in (
        (0, "fewer", "the missing values are recorded as null"),
        (1, "more", "the extra values are dropped"),
    ):
        named = [
            "{} ({} point{})".format(name, counts[index], "" if counts[index] == 1 else "s")
            for name, counts in sorted(broken.items())
            if counts[index] > 0
        ]
        if named:
            report(
                LogLevel.WARNING,
                "printed {} values than repetitions".format(word),
                ", ".join(named),
                hint="a trial marked repeats promises one value per repetition "
                "from each of its metrics: {}".format(hint),
            )


DEFAULT_INPUTS = ["yuclid.json", "yuclid.yaml", "yuclid.yml"]
# what a trial marked `repeats` is told: how many repetitions to make
REPEAT = "${yuclid.repeat}"


def record_columns(data, settings, order):
    """Every column a record may hold: the dimensions, then the metrics.

    CSV needs one fixed header for the whole dataset, while conditions make
    the metrics collected at a point vary, so the columns are decided from the
    configuration rather than from the first record.
    """
    selected = settings["metrics"]
    names = remove_duplicates(
        m["name"]
        for m in data["metrics"]
        if selected is None or m["name"] in selected
    )
    return list(order) + names


def flatten_record(record):
    """The CSV rows of one record: row k holds sample k of every array metric.

    A cell holds one value, so a repetition that printed several takes as many
    rows as its longest array. A number belongs to the repetition, not to any
    one sample, so it fills the first row only, and every other cell with no
    sample of its own is left empty. The dimensions, which are text, are what
    tell the rows of one point from another, so they fill every row.
    """
    rows = max([len(v) for v in record.values() if isinstance(v, list)] + [1])
    flat = []
    for k in range(rows):
        row = dict()
        for name, value in record.items():
            if isinstance(value, list):
                row[name] = value[k] if k < len(value) else ""
            elif isinstance(value, str):
                row[name] = value
            else:
                row[name] = value if k == 0 else ""
        flat.append(row)
    return flat


class RecordWriter:
    """Appends records to the result dataset, as JSON Lines or as CSV."""

    def __init__(self, stream, fmt, columns, write_header):
        self.stream = stream
        self.format = fmt
        self.columns = columns
        if fmt == "csv":
            self.writer = csv.DictWriter(
                stream,
                fieldnames=columns,
                extrasaction="ignore",
                restval="",
                # csv defaults to CRLF; stay with the line ending of every
                # other file yuclid writes, including the compiled script's
                lineterminator="\n",
            )
            if write_header:
                self.writer.writeheader()

    def write(self, record):
        if self.format == "csv":
            for row in flatten_record(record):
                self.writer.writerow(row)
        else:
            self.stream.write(json.dumps(record) + "\n")

    def flush(self):
        self.stream.flush()


def load_json(f):
    try:
        return json.load(f)
    except json.JSONDecodeError as e:
        report(
            LogLevel.FATAL,
            "failed to parse JSON",
            f.name,
            f"at line {e.lineno}, column {e.colno}: {e.msg}",
        )


def load_yaml(f):
    try:
        import yaml
    except ImportError:
        report(
            LogLevel.FATAL,
            "reading a YAML configuration requires PyYAML",
            f.name,
            hint="install it with `pip install pyyaml`, or write the "
            "configuration in JSON",
        )
    try:
        return yaml.safe_load(f)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = ""
        if mark is not None:
            where = "at line {}, column {}: ".format(mark.line + 1, mark.column + 1)
        report(
            LogLevel.FATAL,
            "failed to parse YAML",
            f.name,
            where + str(getattr(e, "problem", None) or e),
        )


def load_config(path):
    """Read one configuration document. JSON and YAML are interchangeable."""
    with open(path, "r") as f:
        if path.lower().endswith((".yaml", ".yml")):
            data = load_yaml(f)
        else:
            data = load_json(f)
    if data is None:
        # an empty document contributes nothing
        return dict()
    if not isinstance(data, dict):
        report(
            LogLevel.FATAL,
            "a configuration must be a mapping of sections",
            path,
            hint="available sections: env, setup, space, trials, metrics, "
            "presets, order",
        )
    return data


def aggregate_input_data(settings):
    data = {
        "env": [],
        "setup": {"global": [], "point": []},
        "space": {},
        "trials": [],
        "metrics": [],
        "presets": {},
        "order": [],
    }

    for file in settings["inputs"]:
        current = normalize_data(load_config(file))
        for key, val in current.items():
            if key in ["space", "presets"]:
                data[key].update(val)
            elif key in ["env", "trials", "metrics", "order"]:
                data[key].extend(val)
            elif key == "setup":
                for subkey, subval in val.items():
                    if data[key].get(subkey) is None:
                        # undefined dimensions are overridden
                        data[key][subkey] = subval
                    else:
                        data[key].setdefault(subkey, []).extend(subval)

    data["order"] = remove_duplicates(data["order"])

    if len(data["trials"]) == 0:
        report(LogLevel.FATAL, "no valid trials found")

    if len(data["metrics"]) == 0:
        report(LogLevel.WARNING, "no metrics found. Trials will not be evaluated")

    return data


def remove_duplicates(items):
    seen = set()
    result = []
    for x in items:
        if x not in seen:
            seen.add(x)
            result.append(x)
    return result


# `$$` is a literal dollar, `${NAME}` and `$NAME` are references. Anything else
# a shell would treat specially — `$(...)`, backticks, quotes — is plain text.
ENV_TOKEN = re.compile(r"\$\$|\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)")


def env_references(value):
    """The names a value refers to, ignoring escaped dollars."""
    return [a or b for a, b in ENV_TOKEN.findall(value) if a or b]


def expand_env_value(value, environment):
    """Resolve a value's references against an environment, and nothing else.

    Done here rather than by a shell, so the value survives intact: quotes stay
    quotes, backslashes stay backslashes, trailing spaces are still there, and
    a command substitution is text rather than something that runs. An unset
    name expands to nothing, as it would in a shell.
    """

    def resolve(match):
        if match.group(0) == "$$":
            return "$"
        return environment.get(match.group(1) or match.group(2), "")

    return ENV_TOKEN.sub(resolve, value)


def normalize_env(env):
    """The environment as a list of groups, which is what fixes the order.

    A group is resolved as a whole, so nothing in it can see anything else in
    it: within a group the entries are independent, and one group may refer to
    the groups before it. Order is what the list says it is, rather than an
    accident of how an object happened to be written down — objects have no
    order to rely on, and a formatter is free to rearrange one.

    A plain object is a list of one group, which is what most configurations
    are: a handful of constants that refer to nothing.
    """
    if isinstance(env, dict):
        if len(env) > 1:
            # nothing here can depend on anything else here, and an object
            # gives no way to say otherwise: worth saying before someone
            # writes a reference and watches it resolve to the wrong thing
            report(
                LogLevel.WARNING,
                "env is one group of {} independent variables".format(len(env)),
                hint="turn it into a list of objects, or make sure there are no "
                "dependencies between the variables",
            )
        env = [env]
    if not isinstance(env, list):
        report(
            LogLevel.FATAL,
            "env must be an object, or a list of objects to set in order",
        )

    groups = []
    for group in env:
        if not isinstance(group, dict):
            report(
                LogLevel.FATAL,
                "every element of env must be an object of name/value pairs",
                str(group),
            )
        groups.append({str(k): str(v) for k, v in group.items()})
    return groups


def validate_env_order(groups):
    """Refuse a reference that the order cannot satisfy.

    Referring to a name set later, or set alongside in the same group, would
    silently resolve against the inherited environment instead — the value
    would be wrong rather than missing, and wrong differently on another
    machine. Referring to a name's inherited value is not that: `PATH` built
    from `$PATH` is the ordinary way to extend one.
    """
    for i, group in enumerate(groups):
        later = {name for g in groups[i:] for name in g}
        for key, value in group.items():
            for name in env_references(value):
                if name == key or name not in later:
                    continue
                where = "alongside it" if name in group else "further down"
                report(
                    LogLevel.FATAL,
                    "env: {} refers to {}, which this configuration sets {}".format(
                        key, name, where
                    ),
                    hint="env is a list of groups applied in order, and a group "
                    "cannot see itself. Put {} in an earlier group than {}".format(
                        name, key
                    ),
                )


def build_environment(settings, data):
    resolved_env = os.environ.copy()
    for group in data["env"]:
        # resolved against the environment as it stood before the group, so a
        # group's entries genuinely cannot see one another
        expanded = {
            k: expand_env_value(substitute_workspace(str(v)), resolved_env)
            for k, v in group.items()
        }
        if settings["dry_run"]:
            for key, value in expanded.items():
                report(LogLevel.INFO, "dry env", f'{key}="{value}"')
        resolved_env.update(expanded)

    # a dry run executes nothing, so it hands out no environment either — but
    # it resolves one, which is the only way to see what a value comes to
    return dict() if settings["dry_run"] else resolved_env


# how many resamples the bootstrap draws. Enough that the interval is stable
# between two decisions on the same samples, few enough that deciding costs
# nothing next to the repetition it is deciding about
RESAMPLES = 2000
# the interval the precision rule is about
CONFIDENCE = 95.0


def parse_until(rules):
    """`--until` as something the repetition loop can ask.

    Two kinds: a duration, which is a budget for the point, and `metric±x%`,
    which is how precisely that metric's median has to be known. Several may be
    given, and the first to be satisfied ends the point — so `--until 3s
    --until 'time±5%'` means "three seconds, or sooner if it settles".
    """
    parsed = []
    for rule in rules or []:
        text = rule.strip().replace("+-", "±")
        if "±" in text:
            metric, _, margin = text.partition("±")
            margin = margin.strip().rstrip("%")
            try:
                percent = float(margin)
            except ValueError:
                percent = -1.0
            if not metric.strip() or percent <= 0:
                report(
                    LogLevel.FATAL,
                    "malformed --until rule",
                    rule,
                    hint="a precision rule reads metric±5%",
                )
            parsed.append(
                {"kind": "precision", "metric": metric.strip(), "percent": percent}
            )
            continue
        seconds = parse_duration(text)
        if seconds is None:
            report(
                LogLevel.FATAL,
                "malformed --until rule",
                rule,
                hint="either a duration like 3s, 500ms or 2m, or a precision "
                "like metric±5%",
            )
        parsed.append({"kind": "time", "seconds": seconds})
    return parsed


def parse_duration(text):
    """`3s`, `500ms`, `2m`, `1.5s`, or a bare number of seconds."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*(ms|s|m|h)?\s*", text)
    if match is None:
        return None
    value = float(match.group(1))
    if value <= 0:
        return None
    return value * {"ms": 1e-3, None: 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[
        match.group(2)
    ]


def describe_until(rule):
    if rule["kind"] == "time":
        return format_duration(rule["seconds"])
    return "{}±{:g}%".format(rule["metric"], rule["percent"])


def median_precision(values, seed):
    """How well the median of these values is known, as a fraction of it.

    A percentile bootstrap: resample with replacement, take the median of each
    resample, and measure the middle 95% of those. The median rather than the
    mean because one slow repetition — a page fault, another tenant on the
    machine — moves a mean and leaves a median where it was, and a rule built
    on the mean would keep running because of it.

    Returns (median, relative half-width), or None when there is not enough to
    say anything.
    """
    import numpy as np

    if len(values) < 3:
        return None
    sample = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(sample)):
        sample = sample[np.isfinite(sample)]
        if len(sample) < 3:
            return None
    middle = float(np.median(sample))
    # seeded from the point, so that the same samples always decide the same
    # way and a replay of a run makes the decision it made
    rng = np.random.default_rng(seed)
    draws = rng.choice(sample, size=(RESAMPLES, len(sample)), replace=True)
    medians = np.median(draws, axis=1)
    tail = (100.0 - CONFIDENCE) / 2.0
    low, high = np.percentile(medians, [tail, 100.0 - tail])
    half = float(high - low) / 2.0
    if half == 0.0:
        return middle, 0.0
    if middle == 0.0:
        # no relative precision to speak of: the ceiling decides instead
        return middle, float("inf")
    return middle, half / abs(middle)


def satisfied_rule(settings, entry):
    """The first rule this point now meets, or None.

    Consulted after each repetition, and only once the floor is behind us: a
    rule is about how much measuring is enough, and three repetitions is the
    least that can answer it.
    """
    rules = settings.get("until") or []
    # a resumed point brings repetitions it did not measure here, and the rule
    # can only judge the ones it has the samples and the clock for
    measured = entry["done"] - entry.get("resumed", 0)
    if len(rules) == 0 or measured < settings["min_runs"]:
        return None

    for rule in rules:
        if rule["kind"] == "time":
            if entry["spent"] >= rule["seconds"]:
                return dict(rule, spent=entry["spent"])
            continue
        values = entry["samples"].get(rule["metric"]) or []
        found = median_precision(values, seed=abs(hash(entry["key"])) % (2**32))
        if found is None:
            continue
        middle, relative = found
        if relative * 100.0 <= rule["percent"]:
            return dict(rule, median=middle, relative=relative)
    return None


def parse_coordinates(pairs, what="selector", whole=False):
    """`dim=v1,v2 dim2=v3` as {dim: [values]}, the way every command spells it.

    Where a whole dimension is a thing to name — steering, rather than
    selecting — a bare `dim` means every value it has, and comes through as an
    empty list for whoever knows what those values are.
    """
    coordinates = dict()
    for pair in pairs:
        if "=" not in pair:
            if whole:
                coordinates.setdefault(pair, [])
                continue
            report(
                LogLevel.FATAL,
                "malformed {}".format(what),
                pair,
                hint="write it as dim=value or dim=value1,value2",
            )
        dim, values = pair.split("=", 1)
        coordinates.setdefault(dim, []).extend(values.split(","))
    return coordinates


def load_points(path):
    """The points a run was asked to cover, read from a file.

    A list of coordinate specs, each one a small sub-product; a run covers
    their union. It is the way to run an experiment that is not a product at
    all — a handful of configurations that were interesting, and nothing else.
    """
    if not os.path.isfile(path):
        report(
            LogLevel.FATAL,
            "no such points file",
            path,
            hint="`yuclid describe RESULTS --points` writes one from a result "
            "file, and every run started from one keeps a copy",
        )
    with open(path, "r") as f:
        raw = load_yaml(f) if path.lower().endswith((".yaml", ".yml")) else load_json(f)
    return normalize_points(raw, path)


def normalize_points(raw, where):
    """Check a point list and put every value into the same shape.

    A file that a run wrote wraps the list in an object, so that it can carry
    which run it came from; a file a person wrote is usually just the list.
    """
    hint = (
        'a list of objects, e.g. [{"size": ["*"], "impl": ["dot"]}]: each one '
        "names a set of points, and the run covers all of them"
    )
    if isinstance(raw, dict):
        raw = raw.get("points")
    if not isinstance(raw, list):
        report(LogLevel.FATAL, "malformed points file", where, hint=hint)

    specs = []
    for i, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            report(
                LogLevel.FATAL,
                "point {} of {} is not an object".format(i, where),
                hint=hint,
            )
        spec = dict()
        for dim, values in entry.items():
            if isinstance(values, (str, int, float, bool)):
                # a single value need not be written as a list of one
                values = [values]
            if not isinstance(values, list):
                report(
                    LogLevel.FATAL,
                    "point {} of {}: '{}' must be a value or a list".format(
                        i, where, dim
                    ),
                    hint=hint,
                )
            spec[str(dim)] = [str(v) for v in values]
        specs.append(spec)

    if len(specs) == 0:
        report(LogLevel.FATAL, "no points in {}".format(where), hint=hint)
    return specs


def resolve_points(specs, subspace, order):
    """The points a list of coordinate specs names, in the order given.

    Each spec is a product of its own; the run is their union, so a point named
    twice is run once. A dimension left out, or given `*`, means every value the
    configuration declares for it — the whole of that axis, which is what makes
    a slice short to write.
    """
    known = set(subspace)
    chosen, seen, excluded = [], set(), []

    for i, spec in enumerate(specs, start=1):
        unknown = [dim for dim in spec if dim not in known]
        if unknown:
            report(
                LogLevel.FATAL,
                "point {}: unknown dimension(s) {}".format(i, ", ".join(unknown)),
                hint="this configuration has {}".format(", ".join(sorted(known))),
            )

        axes = []
        for dim in order:
            wanted = spec.get(dim)
            declared = subspace[dim]
            # naming nothing is naming all of it
            whole = wanted is None or any(value == "*" for value in wanted)

            if declared is None:
                if whole:
                    report(
                        LogLevel.FATAL,
                        "point {}: '{}' has no values of its own".format(i, dim),
                        hint="the configuration leaves it open, so a point has "
                        "to supply them: {}=value".format(dim),
                    )
                axes.append([normalize_point(value) for value in wanted])
                continue

            by_name = {str(value["name"]): value for value in declared}
            if whole:
                axes.append(list(declared))
                continue
            missing = [value for value in wanted if value not in by_name]
            if missing:
                report(
                    LogLevel.FATAL,
                    "point {}: {} has no value {}".format(i, dim, ", ".join(missing)),
                    hint="available: {}".format(", ".join(by_name)),
                )
            axes.append([by_name[value] for value in wanted])

        for point in itertools.product(*axes):
            key = tuple(str(value["name"]) for value in point)
            if key in seen:
                continue
            seen.add(key)
            if not valid_conditions(point, order):
                excluded.append(key)
                continue
            chosen.append(point)

    if len(excluded) > 0:
        shown = ", ".join(".".join(key) for key in excluded[:6])
        if len(excluded) > 6:
            shown += ", …"
        report(
            LogLevel.WARNING,
            "{} named point(s) a condition excludes".format(len(excluded)),
            shown,
        )
    if len(chosen) == 0:
        report(LogLevel.FATAL, "the points name nothing this configuration can run")
    return chosen


def subspace_of_points(order, points, declared):
    """The values these points use, in the order the configuration declares.

    Setup commands, `${yuclid.dim}` substitution and the plots downstream all
    read the subspace, and with an explicit point list the subspace is whatever
    those points happen to touch rather than everything on offer.
    """
    used = {dim: set() for dim in order}
    fresh = {dim: [] for dim in order}
    for point in points:
        for dim, value in zip(order, point):
            name = str(value["name"])
            if name in used[dim]:
                continue
            used[dim].add(name)
            fresh[dim].append(value)

    narrowed = dict()
    for dim in order:
        values = declared.get(dim)
        # a dimension the configuration leaves open has no declared order to
        # keep, so the points themselves give it one
        narrowed[dim] = (
            fresh[dim]
            if values is None
            else [v for v in values if str(v["name"]) in used[dim]]
        )
    return narrowed


def record_points(run_dir, order, points):
    """Keep the resolved list with the run, so it says what it covered."""
    if run_dir is None:
        return
    listed = [
        {dim: [str(value["name"])] for dim, value in zip(order, point)}
        for point in points
    ]
    with open(os.path.join(run_dir, workspace.POINTS), "w") as f:
        json.dump({"points": listed}, f, indent=2)
        f.write("\n")


def intended_points(directory):
    """The points a replay of this run should cover.

    The run as it set out to be, less only what was deliberately taken out of
    it: a point somebody dropped while steering, and a point skipped because
    an earlier run had already recorded it.

    Everything else stays. A point that failed, was killed, or never came up is
    still part of the experiment somebody meant to run — a setup that broke
    before the first trial leaves every point in place, and that is the case
    where replaying matters most. Reading what a run *managed* instead would
    quietly turn a run that went wrong into a smaller experiment.
    """
    ordered, seen = [], set()
    status, skipped = dict(), set()
    for record in workspace.read_progress(directory):
        if record["type"] == "plan":
            # a run over several presets writes one plan each, and a point
            # added while it went appears in the snapshot after it: the union
            # is the whole run, and the last word on a point is its status
            for point in record["points"]:
                key = tuple(point["key"])
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
                status[key] = point["status"]
        elif record["type"] == "point.skipped":
            skipped.add(tuple(record.get("key") or ()))

    return [
        key
        for key in ordered
        if status.get(key) != "dropped" and key not in skipped
    ]


def points_of_keys(order, keys):
    """Keys as coordinate specs, which is what a points file holds."""
    return [{dim: [value] for dim, value in zip(order, key)} for key in keys]


def points_of_run(root, run_id):
    """The points a recorded run measured, as a point list.

    This is what replaying one comes to: `--replay` is `--points` with the list
    read from a run rather than from a file, so a replay runs through exactly
    the same machinery as any other explicit set of points.
    """
    directory = workspace.run_directory(root, run_id)
    if workspace.read_manifest(directory) is None:
        report(
            LogLevel.FATAL,
            "no such run",
            run_id,
            hint="`yuclid runs` lists what there is to replay",
        )

    order = None
    for record in workspace.read_progress(directory):
        if record["type"] == "plan":
            order = list(record["order"])
    if order is None:
        report(
            LogLevel.FATAL,
            "run {} never recorded a plan".format(run_id),
            hint="it stopped before it knew what it was going to do, so there "
            "are no points to replay",
        )

    keys = intended_points(directory)
    if len(keys) == 0:
        report(
            LogLevel.FATAL,
            "run {} has no points left to replay".format(run_id),
            hint="`yuclid replay {} --no-steering` runs the command it was "
            "given instead".format(run_id),
        )
    return points_of_keys(order, keys)


def apply_user_selectors(settings, subspace):
    all_selectors = parse_coordinates(settings["select"])
    for dim, selectors in all_selectors.items():
        if dim not in subspace:
            report(
                LogLevel.FATAL,
                "unknown dimension in selector",
                dim,
                hint="available dimensions: {}".format(", ".join(subspace.keys())),
            )
        if subspace[dim] is None:
            selection = [normalize_point(x) for x in selectors]
        else:
            selection = []
            valid = {str(x["name"]) for x in subspace[dim]}
            for selector in selectors:
                if selector in valid:
                    for x in subspace[dim]:
                        if x["name"] == selector:
                            selection.append(x)
                else:
                    # one bad name out of several is not yet the whole story:
                    # what matters is whether anything was selected at all,
                    # which is decided below
                    report(
                        LogLevel.ERROR,
                        "invalid selector",
                        selector,
                        hint="available: {}".format(", ".join(valid)),
                        fatal=False,
                    )

            if len(selection) == 0:
                available = (
                    [str(x["name"]) for x in subspace[dim]]
                    if subspace[dim] is not None
                    else []
                )
                if len(available) == 0:
                    hint = None
                else:
                    hint = "pick from the following values: {}".format(
                        ", ".join(available)
                    )
                report(
                    LogLevel.FATAL,
                    "no valid selection for dimension '{}'".format(dim),
                    hint=hint,
                )
        subspace[dim] = selection
    return subspace


def normalize_metrics(metrics):
    valid = {"name", "command", "condition", "default", "array"}
    declared = []
    if isinstance(metrics, list):
        for metric in metrics:
            if not isinstance(metric, dict):
                report(LogLevel.FATAL, "each metric must be a dict", metric)
            if "name" not in metric:
                report(LogLevel.FATAL, "each metric must have a 'name' field", metric)
            declared.append(metric)
    elif isinstance(metrics, dict):
        for name, command in metrics.items():
            # a bare command is the common case, and an object is how the same
            # short form says anything more about that one metric
            if isinstance(command, dict):
                if "name" in command:
                    report(
                        LogLevel.FATAL,
                        "metric '{}' is already named by its key".format(name),
                        hint="drop the 'name' field, or use the list form",
                    )
                declared.append(dict(command, name=name))
            elif isinstance(command, str):
                declared.append({"name": name, "command": command})
            else:
                report(
                    LogLevel.FATAL,
                    "metric command must be a string or an object",
                    command,
                )

    normalized = []
    for metric in declared:
        if "command" not in metric:
            report(LogLevel.FATAL, "each metric must have a 'command' field", metric)
        if not set(metric.keys()).issubset(valid):
            report(
                LogLevel.WARNING,
                "metric has unexpected fields",
                ", ".join(set(metric.keys()) - valid),
                hint="valid fields: {}".format(", ".join(sorted(valid))),
            )
        array = metric.get("array", False)
        if not isinstance(array, bool):
            report(
                LogLevel.FATAL,
                "metric '{}': array must be true or false".format(metric["name"]),
                repr(array),
            )
        normalized.append(
            {
                "name": metric["name"],
                "command": normalize_command(metric["command"]),
                "condition": metric.get("condition", "True"),
                "default": normalize_default(metric),
                "array": array,
            }
        )
    validate_defaults(normalized)
    return normalized


def array_metrics(data, settings):
    """The metrics recorded as an array even when they printed one value.

    A record's shape otherwise follows what was printed: one value is a number
    and several are an array. A metric that is a series by nature asks to stay
    an array regardless, so that every record holds the same kind of value in
    its column; a name declared several times is an array if any declaration
    says so, since it is still one column.
    """
    if settings["arrays"]:
        return {metric["name"] for metric in data["metrics"]}
    return {metric["name"] for metric in data["metrics"] if metric["array"]}


def shape_metrics(collected, arrays):
    """What a repetition records for each metric: a number, or an array."""
    return {
        name: values if name in arrays or len(values) != 1 else values[0]
        for name, values in collected.items()
    }


def normalize_default(metric):
    """The value to record where a metric's conditions leave a point uncovered.

    A measurement, so it has to be a number: the column it lands in is the same
    column the command's output lands in, and half a column of text is not a
    column anybody can plot.
    """
    if "default" not in metric:
        return None
    value = metric["default"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        report(
            LogLevel.FATAL,
            "metric '{}': default must be a number".format(metric["name"]),
            repr(value),
            hint="it is recorded in place of a measurement, so it has to be one",
        )
    return value


def validate_defaults(metrics):
    """A default that can never be reached is a mistake worth naming.

    It only stands in where no declaration of that name applies, so a name that
    is unconditional somewhere always has a measurement and never a default.
    """
    conditioned = dict()
    defaulted = dict()
    for metric in metrics:
        name = metric["name"]
        conditioned[name] = conditioned.get(name, True) and metric["condition"] != "True"
        if metric["default"] is not None:
            defaulted[name] = metric["default"]
    unreachable = sorted(name for name in defaulted if not conditioned[name])
    if len(unreachable) > 0:
        report(
            LogLevel.WARNING,
            "default will never be used for {}".format(", ".join(unreachable)),
            hint="a default stands in where every condition on that metric is "
            "false, and this one is measured at every point",
        )


def normalize_command(cmd):
    if isinstance(cmd, str):
        return cmd
    elif isinstance(cmd, list):
        return " ".join(cmd)
    else:
        report(LogLevel.FATAL, "command must be a string or a list of strings", cmd)


def normalize_command_list(cl):
    normalized = []
    if isinstance(cl, str):
        normalized = [cl]
    elif isinstance(cl, list):
        for cmd in cl:
            normalized.append(normalize_command(cmd))
    return normalized


def normalize_condition(x):
    if not isinstance(x, str):
        report(LogLevel.FATAL, "condition must be a string", x)
    return x


def normalize_point(x):
    normalized = None
    valid_fields = {"name", "value", "condition", "setup", "attrs"}
    if isinstance(x, (str, int, float)):
        normalized = {"name": str(x), "value": x, "condition": "True", "setup": []}
    elif isinstance(x, dict):
        if not set(x.keys()).issubset(valid_fields):
            report(
                LogLevel.WARNING,
                "point has unexpected fields",
                ", ".join(set(x.keys()) - valid_fields),
                hint="valid fields: {}".format(", ".join(valid_fields)),
            )
        if "value" in x:
            normalized = {
                "name": str(x.get("name", x["value"])),
                "value": x["value"],
                "condition": normalize_condition(x.get("condition", "True")),
                "setup": normalize_command_list(x.get("setup", [])),
            }
            if "attrs" in x:
                normalized["attrs"] = normalize_attrs(x["attrs"], x)
        else:
            report(LogLevel.FATAL, "points must have a 'value' field", x)
    else:
        report(LogLevel.FATAL, "point must be a string, int, float or a dict", x)
    return normalized


def normalize_attrs(attrs, x):
    if not isinstance(attrs, dict):
        report(LogLevel.FATAL, "attrs must be an object", x)
    for key, value in attrs.items():
        if not re.fullmatch(r"[a-zA-Z0-9_]+", key):
            report(
                LogLevel.FATAL,
                "invalid attribute name",
                key,
                hint="letters, digits and underscores only",
            )
        if key in RESERVED_ATTRS:
            report(
                LogLevel.FATAL,
                "attribute name '{}' is reserved".format(key),
                hint="${{yuclid.<dim>.{}}} already means something".format(key),
            )
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            report(
                LogLevel.FATAL,
                "attribute '{}' must be a string, int or float".format(key),
                value,
            )
    return dict(attrs)


def normalize_trials(trial):
    valid = {"command", "condition", "metrics", "repeats"}
    if isinstance(trial, str):
        return [
            {"command": trial, "condition": "True", "metrics": None, "repeats": False}
        ]
    elif isinstance(trial, list):
        items = []
        for item in trial:
            normalized_item = {
                "command": None,
                "condition": "True",
                "metrics": None,
                "repeats": False,
            }
            if isinstance(item, str):
                normalized_item["command"] = normalize_command(item)
            elif isinstance(item, dict):
                # check for invalid fields
                invalid_fields = set(item.keys()) - valid
                if len(invalid_fields) > 0:
                    report(
                        LogLevel.WARNING,
                        "trial item has unexpected fields",
                        ", ".join(invalid_fields),
                        hint="valid fields: {}".format(", ".join(sorted(valid))),
                    )
                if "command" not in item:
                    report(
                        LogLevel.FATAL, "each trial item must have a 'command' field"
                    )
                    return None
                normalized_item["command"] = normalize_command(item["command"])
                normalized_item["condition"] = item.get("condition", "True")
                normalized_item["metrics"] = item.get("metrics", None)
                normalized_item["repeats"] = normalize_repeats(
                    item.get("repeats", False)
                )
            items.append(normalized_item)
        return items
    else:
        report(LogLevel.FATAL, "trial must be a string or a list of strings")
        return None


def normalize_repeats(repeats):
    """Whether a trial makes every repetition of a point in one run.

    Told how many by `${yuclid.repeat}`, it promises that every metric it
    enables prints one value per repetition.
    """
    if not isinstance(repeats, bool):
        report(LogLevel.FATAL, "repeats must be true or false", repr(repeats))
    return repeats


def normalize_space_values(space):
    normalized = dict()
    for key, values in space.items():
        if key.endswith(":py"):
            name = key.split(":")[-2]
            if not isinstance(values, str):
                report(LogLevel.FATAL, "python command must be a string", key)
            result = eval(values)
            if not isinstance(result, list):
                report(
                    LogLevel.FATAL, "python command generated non-list values", values
                )
            normalized[name] = [normalize_point(x) for x in result]
        elif values is not None:
            normalized[key] = []
            for x in values:
                normalized[key].append(normalize_point(x))
        else:
            normalized[key] = None
    return normalized


def normalize_data(json_data):
    valid_fields = {
        "env",
        "setup",
        "space",
        "trials",
        "metrics",
        "presets",
        "order",
    }

    normalized = dict()
    for key in json_data.keys():
        if key in valid_fields:
            normalized[key] = json_data[key]
        else:
            report(
                LogLevel.WARNING,
                "unknown field in configuration",
                key,
                hint="available fields: {}".format(", ".join(valid_fields)),
            )

    space = normalize_space_values(json_data.get("space", {}))

    normalized["space"] = space
    normalized["env"] = normalize_env(json_data.get("env", []))
    normalized["trials"] = normalize_trials(json_data.get("trials", []))
    normalized["setup"] = normalize_setup(json_data.get("setup", {}), space)
    normalized["metrics"] = normalize_metrics(json_data.get("metrics", []))
    normalized["presets"] = json_data.get("presets", dict())

    for trial in normalized["trials"]:
        if trial["metrics"] is not None:
            metric_names = [m["name"] for m in normalized["metrics"]]
            if not all(m in metric_names for m in trial["metrics"]):
                report(
                    LogLevel.FATAL,
                    "trial references unknown metrics",
                    ", ".join(trial["metrics"]),
                    hint="available metrics: {}".format(
                        ", ".join({m["name"] for m in normalized["metrics"]})
                    ),
                )

    return normalized


def reorder_dimensions(dimensions, order):
    reordered = list(dimensions)
    for k in order:
        if k in reordered:
            reordered.append(reordered.pop(reordered.index(k)))
    return reordered


def define_order(settings, data):
    space = data["space"]

    available = space.keys()
    invalid_order_keys = [
        k for k in set(settings["order"] + data["order"]) if k not in available
    ]
    if len(invalid_order_keys) > 0:
        hint = "available values: {}".format(", ".join(available))
        report(
            LogLevel.FATAL,
            "invalid order values",
            ", ".join(invalid_order_keys),
            hint=hint,
        )

    dims = list(space.keys())
    final_order = reorder_dimensions(dims, data["order"])
    final_order = reorder_dimensions(final_order, settings["order"])

    return final_order


def apply_preset(data, preset_name):
    space = data["space"]
    space_names = {
        dim: [x["name"] for x in space[dim]] for dim in space if space[dim] is not None
    }
    preset_space = data["presets"][preset_name]
    subspace = space.copy()

    for dim, space_items in preset_space.items():
        if dim not in space:
            hint = "available dimensions: {}".format(", ".join(space.keys()))
            report(LogLevel.FATAL, "preset dimension not in space", dim, hint=hint)
        new_items = []
        wrong = []
        for item in space_items:
            if not isinstance(item, (str, int, float)):
                report(
                    LogLevel.FATAL, "preset item must be a string, int or float", item
                )
            if space[dim] is None:
                if isinstance(item, str) and "*" in item:
                    # regex definition
                    report(
                        LogLevel.FATAL,
                        "regex cannot be used on undefined dimensions",
                        dim,
                    )
                elif isinstance(item, (str, int, float)):
                    # like a selector, a preset defines an undefined dimension:
                    # the entry becomes both the name and the value
                    new_items.append(normalize_point(item))
                else:
                    report(
                        LogLevel.FATAL,
                        "preset item for undefined dimensions must be a string, int or float",
                        item,
                    )
            elif isinstance(item, str) and "*" in item:
                # definition via regex
                pattern = "^" + re.escape(item).replace("\\*", ".*") + "$"
                regex = re.compile(pattern)
                # every matching value, so duplicated names keep their conditions
                new_items += [x for x in space[dim] if regex.match(x["name"])]
            elif str(item) not in space_names[dim]:
                report(
                    LogLevel.ERROR,
                    "unknown name in preset",
                    hint="in order to use '{}' in preset '{}', define it first in the space".format(
                        item, preset_name
                    ),
                )
            else:
                # definition via name
                new_items.append(next(x for x in space[dim] if x["name"] == str(item)))

        if len(wrong) > 0:
            hint = "available names: {}".format(", ".join(space_names[dim]))
            report(
                LogLevel.FATAL,
                f"unknown name in preset '{preset_name}'",
                ", ".join(wrong),
                hint=hint,
            )
        subspace[dim] = new_items

    for dim, items in subspace.items():
        if items is not None and len(items) == 0:
            report(LogLevel.ERROR, f"empty dimension in preset '{preset_name}'", dim)

    return subspace


EXCERPT = 2000


def excerpt(text):
    """The tail of what a command printed, short enough to record.

    A failure is only useful if you can see what it said, and the person who
    wants to see it is usually not at the terminal the run is printing to. The
    end rather than the beginning: an error message comes last, after whatever
    the command had been saying until it went wrong.
    """
    text = (text or "").strip()
    if len(text) <= EXCERPT:
        return text
    return "…\n" + text[-EXCERPT:]


def run_setup_command(execution, command, label):
    """Run one setup command, keeping what it printed in a file of its own.

    Setup output used to go straight to the terminal, so a configuration with
    a per-point setup produced one stream in which the one that failed could
    not be picked out. Each command writes to a pair of files named after the
    point it belongs to, and a failure says which pair to read.
    """
    directory = execution["setup_dir"]
    os.makedirs(directory, exist_ok=True)
    stem = os.path.join(directory, label)

    result = subprocess.run(
        command,
        shell=True,
        universal_newlines=True,
        capture_output=True,
        env=execution["env"],
    )
    with open(stem + ".out", "w") as f:
        f.write(result.stdout or "")
    with open(stem + ".err", "w") as f:
        f.write(result.stderr or "")

    if result.returncode == 0:
        return True

    execution["progress"].emit(
        "setup.failed",
        label=label,
        command=expand_env_value(command, execution["env"]),
        code=result.returncode,
        log=stem + ".err",
        said=excerpt(result.stderr or result.stdout),
    )
    report(
        LogLevel.ERROR,
        "setup",
        f"'{command}'",
        f"returned {result.returncode}",
        hint="what it printed is in {}.out and {}.err".format(stem, stem),
    )
    return False


def setup_label(prefix, parts):
    """A file name for one setup command, saying which point it belongs to."""
    name = ".".join([prefix] + [str(p) for p in parts if str(p) != ""])
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def run_point_command(command, execution, point, on_dims, label="point"):
    gcommand = substitute_global_yvars(command, execution["subspace"])
    on_dims_0 = [dim.split(".")[0] for dim in on_dims]
    suborder = [d for d in execution["order"] if d in on_dims_0]
    point_map = {key: x for key, x in zip(suborder, point)}
    pcommand = substitute_point_yvars(gcommand, point_map, None)

    if not valid_subpoint_conditions(point, suborder):
        return

    if execution["script"] is not None:
        execution["script"].command(pcommand)
    elif execution["dry_run"]:
        report(
            LogLevel.INFO,
            "dry run",
            pcommand,
        )
    else:
        run_setup_command(
            execution,
            pcommand,
            setup_label(label, [x["name"] for x in point]),
        )


def run_points_sequential(command, item_plan, execution, on_dims, par_config,
                          label="point"):
    sequential_space = item_plan["sequential_space"]
    parallel_dims = item_plan["parallel_dims"]
    seq_points = list(itertools.product(*sequential_space))
    sequential_dims = item_plan["sequential_dims"]
    order = execution["order"]

    named_par_config = [(name, x) for name, x in zip(parallel_dims, par_config)]
    if len(sequential_dims) == 0:
        final_config = [x[1] for x in named_par_config]
        run_point_command(command, execution, final_config, on_dims, label)
        return

    for seq_config in seq_points:
        named_seq_config = [(dim, x) for dim, x in zip(sequential_dims, seq_config)]
        named_ordered_config = sorted(
            named_par_config + named_seq_config, key=lambda x: order.index(x[0])
        )
        final_config = [x[1] for x in named_ordered_config]
        run_point_command(command, execution, final_config, on_dims, label)


def run_point_setup_item(item, execution, label="point"):
    command = item["command"]
    on_dims = item["on"]
    order = execution["order"]
    subspace = execution["subspace"]
    item_plan = get_point_item_plan(item, subspace, order)

    parallel_space = item_plan["parallel_space"]
    parallel_dims = item_plan["parallel_dims"]

    num_parallel_dims = len(parallel_space)
    if num_parallel_dims == 0:
        max_workers = 1
    else:
        max_workers = min(execution["subspace_size"], os.cpu_count() or 1)
    report(LogLevel.INFO, f"using {max_workers} workers for point setup")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        par_points = list(itertools.product(*parallel_space))

        if len(parallel_dims) == 0:
            run_points_sequential(command, item_plan, execution, on_dims, [], label)
        else:
            futures = []
            for j, par_config in enumerate(par_points, start=1):
                future = executor.submit(
                    run_points_sequential,
                    command,
                    item_plan,
                    execution,
                    on_dims,
                    par_config,
                    label,
                )
                futures.append(future)
            for future in concurrent.futures.as_completed(futures):
                exc = future.exception()
                if exc is not None:
                    report(LogLevel.ERROR, "point setup failed", command)


def run_point_setup(data, execution):
    for number, item in enumerate(data["setup"]["point"], start=1):
        if item["on"] is None:
            item["on"] = execution["subspace"].keys()

        # reordering
        item["on"] = [x for x in item["on"] if x.split(".")[0] in execution["order"]]
        if len(item["on"]) == 0:
            report(
                LogLevel.WARNING,
                "point setup item has no valid 'on' dimensions. Skipping",
                item,
            )
        else:
            if execution["script"] is not None:
                execution["script"].section("point setup")
                execution["script"].progress("point setup")
                report(LogLevel.INFO, "compiling point setup")
            elif execution["dry_run"]:
                report(LogLevel.INFO, "starting dry point setup")
            else:
                report(LogLevel.INFO, "starting point setup")

            run_point_setup_item(item, execution, "point{}".format(number))

            if execution["script"] is not None:
                pass
            elif execution["dry_run"]:
                report(LogLevel.INFO, "dry point setup completed")
            else:
                report(LogLevel.INFO, "point setup completed")


def run_global_setup(data, execution):
    subspace = execution["subspace"]
    # a copy: the commands gathered below belong to this subspace only and
    # must not survive into the next preset's setup phase
    setup_commands = list(data["setup"]["global"])
    # gather setup commands from space
    for key, values in subspace.items():
        for value in values:
            if len(value["setup"]) > 0:
                for cmd in value["setup"]:
                    setup_commands.append(cmd)

    if execution["script"] is not None:
        if len(setup_commands) > 0:
            execution["script"].section("global setup")
            execution["script"].progress("global setup")
        report(LogLevel.INFO, "compiling global setup")
    elif execution["dry_run"]:
        report(LogLevel.INFO, "starting dry global setup")
    else:
        report(LogLevel.INFO, "starting global setup")

    errors = False
    for number, command in enumerate(setup_commands, start=1):
        if execution["script"] is not None:
            execution["script"].command(
                substitute_global_yvars(command, subspace)
            )
        elif execution["dry_run"]:
            report(LogLevel.INFO, "dry run", command)
        else:
            command = substitute_global_yvars(command, subspace)
            if not run_setup_command(
                execution, command, setup_label("global", [number])
            ):
                errors = True
    if errors:
        report(LogLevel.WARNING, "errors have occurred during setup")
        report(LogLevel.INFO, "setup failed")
    if execution["script"] is not None:
        pass
    elif execution["dry_run"]:
        report(LogLevel.INFO, "dry setup completed")
    else:
        report(LogLevel.INFO, "setup completed")


def run_setup(settings, data, execution):
    run_global_setup(data, execution)
    run_point_setup(data, execution)


def terminate(process, grace=2.0):
    """End a shell command and everything it started, politely then not."""
    try:
        group = os.getpgid(process.pid)
        os.killpg(group, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return
        time.sleep(0.05)
    try:
        os.killpg(group, signal.SIGKILL)
    except OSError:
        pass


class Trials:
    """The shell commands in flight, so that a kill can reach them.

    Each command runs in a session of its own, so terminating it reaches a whole
    pipeline rather than only the shell that started it. That also detaches it
    from yuclid's own terminal signals, which is why Ctrl-C is handled here
    instead of being left to the kernel.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.active = dict()
        self.abandoned = set()
        self.skipped = set()
        self.held = set()
        self.terminated = set()

    def spawn(self, key, command, env, cwd, capture_paths=None):
        """Run a command, capturing what it prints.

        Ordinarily through a pipe, held in memory until the command ends —
        fine for a metric, which is quick and needs only the final string.
        `capture_paths`, a `(out, err, all)` tuple of paths, is for a trial: it
        writes each stream to its own file as the command runs rather than
        after, so a reader elsewhere can watch it grow, and tees every chunk
        into a third file in the order it actually arrived, which is the only
        way a merged view can be more than a guess reconstructed afterward.
        """
        process = subprocess.Popen(
            command,
            shell=True,
            env=env,
            cwd=cwd,
            universal_newlines=capture_paths is None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        with self.lock:
            self.active.setdefault(key, set()).add(process)
        try:
            if capture_paths is None:
                stdout, stderr = process.communicate()
            else:
                stdout, stderr = self._pump(process, capture_paths)
        finally:
            with self.lock:
                self.active.get(key, set()).discard(process)
                killed = process.pid in self.terminated
                self.terminated.discard(process.pid)
        return stdout, stderr, process.returncode, killed

    def _pump(self, process, capture_paths):
        """Read both pipes as they fill, so a trial's captures are live.

        `select` on both descriptors at once, rather than reading one and then
        the other, is what keeps this from deadlocking on a command that fills
        one pipe while nothing is draining it — the same reason
        `subprocess.communicate()` multiplexes the two internally. Here every
        chunk is also written to a shared file in the order it was seen, which
        is what makes that file a real interleaving rather than two captures
        stitched together after the fact.
        """
        out_path, err_path, all_path = capture_paths
        out_chunks, err_chunks = [], []
        with open(out_path, "wb") as out_f, open(err_path, "wb") as err_f, open(
            all_path, "wb"
        ) as all_f:
            pending = {
                process.stdout.fileno(): (process.stdout, out_f, out_chunks),
                process.stderr.fileno(): (process.stderr, err_f, err_chunks),
            }
            while pending:
                ready, _, _ = select.select(list(pending), [], [])
                for fd in ready:
                    stream, own_file, chunks = pending[fd]
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        stream.close()
                        del pending[fd]
                        continue
                    own_file.write(chunk)
                    own_file.flush()
                    all_f.write(chunk)
                    all_f.flush()
                    chunks.append(chunk)
        process.wait()
        stdout = b"".join(out_chunks).decode("utf-8", errors="replace")
        stderr = b"".join(err_chunks).decode("utf-8", errors="replace")
        return stdout, stderr

    def kill(self, scope, keys=None):
        """End what is running: this repetition of it, the point, or neither.

        'hold' is not abandoning anything — it is a way to bring a pause on
        the point forward without waiting for the command in flight to finish
        on its own; the repetition it reaches is tried again once the run
        resumes. Returns the points it reached, so that whoever asked is told
        what was actually in flight rather than what they hoped was.
        """
        with self.lock:
            targets = [k for k in self.active if self.active[k]]
            if keys is not None:
                targets = [k for k in targets if k in keys]
            if scope == "point":
                self.abandoned.update(targets)
            elif scope == "hold":
                self.held.update(targets)
            else:
                self.skipped.update(targets)
            processes = [p for k in targets for p in self.active.get(k, ())]
            self.terminated.update(p.pid for p in processes)
        for process in processes:
            terminate(process)
        return targets, len(processes)

    def kill_everything(self):
        self.kill("point")

    def is_abandoned(self, key):
        with self.lock:
            return key in self.abandoned

    def take_skip(self, key):
        with self.lock:
            if key in self.skipped:
                self.skipped.discard(key)
                return True
            return False

    def take_held(self, key):
        with self.lock:
            if key in self.held:
                self.held.discard(key)
                return True
            return False


def point_to_string(point):
    return ".".join([str(x["name"]) for x in point])


def metrics_to_string(metric_values):
    return " ".join([f"{m}={v}" for m, v in metric_values.items()])


def get_progress(unit, total):
    """Where a run has got to, counted in repetitions rather than points.

    With -r N every point is N units of work, so the counter and its total
    describe the whole experiment: a point already recorded by a previous run
    consumes its share of the count without being executed again.

    `unit` is always work finished, never work started, and the percentage is
    floored so that it reads 100% only once the run has genuinely got there.
    """
    if total <= 0:
        return "[{}/{}]".format(unit, total)
    return "[{}/{}] {}%".format(unit, total, 100 * unit // total)


def progress_units(execution, entry):
    """The total number of units, and the ones before this point.

    Both are read from the plan rather than from the size of the subspace, so
    they stay truthful once points have been dropped or added.
    """
    plan = execution["plan"]
    total, _ = plan.units()
    return total, plan.units_before(entry)


def run_point(settings, data, execution, writer, entry, file_lock=None):
    """Run a point, and leave the plan saying what became of it either way.

    A worker that raises would otherwise leave its entry marked as running for
    the rest of the run, which is the one status that cannot be true of it.
    """
    try:
        run_point_trials(settings, data, execution, writer, entry, file_lock)
    except Exception:
        execution["plan"].finish(entry, "failed")
        raise


def abandon_repetition(execution, entry, rep, count=1):
    """Give up the round in flight and let the point carry on.

    A round made by one run of a `repeats` trial is abandoned whole: its
    repetitions were one command, and there is no part of it to keep.
    """
    execution["trials"].take_skip(entry["key"])
    for _ in range(count):
        execution["plan"].abandon_repetition(entry)
    report(
        LogLevel.WARNING,
        point_to_string(entry["point"]),
        "repetition abandoned, nothing recorded"
        if count == 1
        else "{} repetitions abandoned, nothing recorded".format(count),
    )
    execution["progress"].emit(
        "point.killed",
        index=entry["seq"],
        key=list(entry["key"]),
        rep=rep,
        scope="rep",
    )


def hold_repetition(execution, entry, rep):
    """End the repetition in flight without giving it up.

    Neither `done` nor `target` moves, so this is not a smaller repetition
    count the way abandoning one is — it is the same repetition, tried again
    once the run resumes. What kills it this way is impatience with a pause:
    the point would have held here anyway once the command finished: killing
    it only brings that moment forward.
    """
    report(
        LogLevel.WARNING,
        point_to_string(entry["point"]),
        "repetition killed, will retry on resume",
    )
    execution["progress"].emit(
        "point.killed",
        index=entry["seq"],
        key=list(entry["key"]),
        rep=rep,
        scope="hold",
    )


def round_size(settings, entry):
    """How many repetitions a point makes in one run of its `repeats` trials.

    All it still needs, normally. A stopping rule only knows whether it has had
    enough after it has seen some: the floor it will not stop before goes in
    one run, since it has to be made anyway, and every repetition past that is
    asked for on its own so that the rule is consulted between them.
    """
    left = entry["target"] - entry["done"]
    if not settings["until"]:
        return left
    floor = settings["min_runs"] - (entry["done"] - entry.get("resumed", 0))
    return max(1, min(left, floor))


def run_trial(settings, execution, entry, j, trial, point_map, point_id, rep, repeat):
    """Run one trial command into its captures.

    True if it succeeded, False if it failed, None if it was killed. `repeat`
    is the repetition count a `repeats` trial is told, None for any other.
    """
    trials = execution["trials"]
    progress = execution["progress"]
    point = entry["point"]
    i = entry["seq"]

    command = substitute_global_yvars(trial["command"], execution["subspace"])
    command = substitute_point_yvars(command, point_map, point_id, repeat=repeat)
    # what is about to run, as it will be run: whoever is watching
    # should not have to work it back out of the configuration. The
    # shell still does its own expansion when it runs — this is only
    # what gets recorded, so a $VAR left for the shell is not left
    # unreadable for a person looking at the progress feed
    shown = expand_env_value(command, execution["env"])
    progress.emit(
        "trial.started",
        index=i,
        key=list(entry["key"]),
        rep=rep,
        trial=j,
        command=shown,
        # where this trial's output is about to land, so that whoever
        # is watching can go and read it without working the name out
        stem=point_id,
    )
    stdout, stderr, returncode, was_killed = trials.spawn(
        entry["key"],
        command,
        execution["env"],
        settings["cwd"],
        capture_paths=(
            f"{point_id}.out",
            f"{point_id}.err",
            f"{point_id}.all",
        ),
    )

    if was_killed:
        # a command we terminated ourselves did not fail: it was
        # abandoned, and saying otherwise would end the run
        return None

    if returncode != 0:
        # what it printed goes into the progress file as well as the
        # terminal: whoever is watching from elsewhere gets the reason
        # rather than only the fact
        progress.emit(
            "trial.failed",
            index=i,
            key=list(entry["key"]),
            rep=rep,
            trial=j,
            command=shown,
            code=returncode,
            log=point_id + ".err",
            said=excerpt(stderr or stdout),
        )
        hint = "check the following files for more details:\n"
        hint += f"{point_id}.out\n{point_id}.err"
        report(
            LogLevel.ERROR,
            point_to_string(point),
            f"failed trial command '{command}' (code {returncode})",
            hint=hint,
            fatal=settings["abort_on_error"],
        )
        return False
    return True


def measure(settings, execution, entry, metric, point_map, metric_point_id, rep):
    """Evaluate one metric against the captures of one trial.

    Returns the values it printed (None if it failed), whether it failed, and
    whether it was killed.
    """
    trials = execution["trials"]
    progress = execution["progress"]
    point = entry["point"]
    i = entry["seq"]

    command = substitute_global_yvars(metric["command"], execution["subspace"])
    command = substitute_point_yvars(command, point_map, metric_point_id)
    shown = expand_env_value(command, execution["env"])
    stdout, stderr, returncode, was_killed = trials.spawn(
        entry["key"], command, execution["env"], settings["cwd"]
    )
    text = stdout.strip()

    if was_killed:
        return None, False, True

    def note(said, command=shown):
        progress.emit(
            "metric.failed",
            index=i,
            key=list(entry["key"]),
            rep=rep,
            metric=metric["name"],
            command=command,
            code=returncode,
            log=metric_point_id + ".err",
            said=said,
        )

    if returncode != 0:
        note(excerpt(stderr or stdout))
        hint = "check the following files for more details:\n"
        hint += f"{metric_point_id}.out\n{metric_point_id}.err\n"
        report(
            LogLevel.ERROR,
            point_to_string(point),
            "metric {} failed with return code {}".format(
                metric["name"], returncode
            ),
            hint=hint,
            fatal=settings["abort_on_error"],
        )
        return None, True, False
    if text == "":
        note("the command printed nothing at all")
        report(
            LogLevel.ERROR,
            point_to_string(point),
            "metric {} generated an empty string".format(metric["name"]),
            fatal=settings["abort_on_error"],
        )
        return None, True, False

    output_elements = re.split("[\n|\r| ]+", text)

    def int_or_float(x):
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                note("printed something that is not a number:\n" + excerpt(text))
                report(
                    LogLevel.ERROR,
                    "cannot parse result of metric {}".format(metric["name"]),
                    text,
                    hint="the command generated '{}'".format(text),
                    fatal=settings["abort_on_error"],
                )
                # the run carries on, so the sample has to be
                # something: a gap, like any other missing one
                return float("nan")

    return [int_or_float(line) for line in output_elements], False, False


def run_point_trials(settings, data, execution, writer, entry, file_lock=None):
    os.makedirs(settings["trials_dir"], exist_ok=True)

    plan = execution["plan"]
    trials = execution["trials"]
    progress = execution["progress"]
    point = entry["point"]
    i = entry["seq"]

    point_map = {key: x for key, x in zip(execution["order"], point)}
    total, base = progress_units(execution, entry)
    report(
        LogLevel.INFO,
        get_progress(base + entry["done"], total),
        point_to_string(point),
        "started",
    )
    progress.emit(
        "point.started",
        index=i,
        key=list(entry["key"]),
        rep=entry["done"],
        completed=base + entry["done"],
        total=total,
    )

    chosen = select_trials(data, point, execution)
    compatible_trials, compatible_metrics = chosen["trials"], chosen["metrics"]
    # what this point gets without being measured for it
    defaults = defaulted_metrics(data, point, execution)

    if len(compatible_metrics) == 0 and len(defaults) == 0:
        report(LogLevel.WARNING, point_to_string(point), "no compatible metrics found")

    if len(compatible_metrics) > 0 and len(compatible_trials) == 0:
        report(
            LogLevel.WARNING,
            point_to_string(point),
            "no compatible trials found",
            hint="try relaxing your trial conditions or adding more trials.",
        )

    i_padded = str(i).zfill(plan.width())
    # with --resume, only the repetitions still missing are run, and their
    # numbering continues where the recorded ones left off
    requested = settings["repeat"]
    killed = False
    # a command that returned non-zero without our having killed it: only
    # --ignore-errors lets the run get past one, and the point should say so
    failed = False

    # a pause takes effect as soon as the command in flight is done: the point
    # keeps the repetitions it managed and goes back into the queue for the rest
    held = False

    def stem_of(rep, j):
        rep_suffix = f"_rep{rep}" if requested > 1 else ""
        return os.path.join(
            settings["trials_dir"],
            f"{i_padded}." + point_to_string(point) + f"{rep_suffix}_trial{j}",
        )

    # every trial gets its own captures, and a metric must be evaluated
    # against the captures of the trial chosen to give it — whose `repeats`
    # also decides how the values it printed are laid out across repetitions
    enabler = chosen["enabler"]
    batched = any(trial["repeats"] for trial in compatible_trials)

    while entry["done"] < entry["target"] and not killed:
        if trials.is_abandoned(entry["key"]):
            break
        if plan.paused:
            held = True
            break
        rep = entry["done"]
        # A round is the repetitions made together: all of them at once when a
        # trial is marked `repeats`, one at a time otherwise. Trials that do not
        # repeat on their own still run once per repetition of the round.
        count = round_size(settings, entry) if batched else 1
        # what this round costs, which is what a time budget is spent on: the
        # trials and the metric commands both
        began = time.monotonic()

        for b in range(count):
            for j, trial in enumerate(compatible_trials):
                if trial["repeats"] and b > 0:
                    continue
                outcome = run_trial(
                    settings,
                    execution,
                    entry,
                    j,
                    trial,
                    point_map,
                    stem_of(rep + b, j),
                    rep + b,
                    count if trial["repeats"] else None,
                )
                if outcome is None:
                    killed = True
                    break
                failed = failed or not outcome
            if killed:
                break

        if killed:
            if trials.is_abandoned(entry["key"]):
                break
            if trials.take_held(entry["key"]):
                hold_repetition(execution, entry, rep)
                killed = False
                # `plan.paused`, checked at the top of the loop, is what turns
                # this into a hold rather than an immediate retry — the same
                # check an ordinary pause already relies on to end the point
                # cleanly
                continue
            abandon_repetition(execution, entry, rep, count)
            killed = False
            continue

        # what each repetition of the round records, metric by metric, as the
        # list of values it printed; None is a value that was promised and not
        # printed, which the record keeps as null
        records = [dict() for _ in range(count)]
        for metric in compatible_metrics:
            name = metric["name"]
            j = enabler[name]
            trial = compatible_trials[j]
            reads = range(1) if trial["repeats"] else range(count)
            for b in reads:
                values, broke, killed = measure(
                    settings, execution, entry, metric, point_map,
                    stem_of(rep + b, j), rep + b,
                )
                failed = failed or broke
                if killed:
                    break
                if values is None:
                    continue
                if not trial["repeats"]:
                    records[b][name] = values
                else:
                    # one value per repetition, as the trial promised. A
                    # promise not kept is the configuration's to fix: what is
                    # missing is recorded as missing, and the run says so once
                    # it is over rather than at every point
                    if len(values) != count:
                        tally_broken_promise(settings, name, len(values), count)
                    values = values + [None] * (count - len(values))
                    for k in range(count):
                        records[k][name] = [values[k]]
            if killed:
                break

        # A default is a constant for the point, recorded once per repetition
        # like any metric that printed a single value.
        for record in records:
            for name, value in defaults.items():
                record[name] = [value]

        if killed or trials.take_skip(entry["key"]):
            # a kill that landed once the commands had already run: the
            # measurement is still one nobody asked to keep
            if trials.is_abandoned(entry["key"]):
                break
            abandon_repetition(execution, entry, rep, count)
            killed = False
            continue

        if file_lock is not None:
            file_lock.acquire()
        try:
            # one record per repetition: each metric keeps exactly the values
            # it printed, however many that was, whatever the others printed.
            # A repetition that measured nothing at all has no record to write
            for record in records:
                if len(record) > 0:
                    result = {k: x["name"] for k, x in point_map.items()}
                    result.update(shape_metrics(record, settings["array_metrics"]))
                    writer.write(result)
            writer.flush()
            # the copy --output asked for stays current with this repetition
            # rather than only with the run as a whole, so it is worth reading
            # from before the run is done with it
            sync_output(settings)
        finally:
            if file_lock is not None:
                file_lock.release()

        # everything the round measured, metric by metric
        collected_metrics = dict()
        for record in records:
            for name, values in record.items():
                kept = collected_metrics.setdefault(name, [])
                kept.extend(v for v in values if v is not None)

        for _ in range(count):
            plan.repetition_done(entry)
        plan.measured(entry, time.monotonic() - began, collected_metrics)
        total, base = progress_units(execution, entry)
        completion = [
            get_progress(base + entry["done"], total),
            point_to_string(point),
            "failed" if failed else "completed",
        ]
        if len(collected_metrics) > 0:
            completion.append(metrics_to_string(collected_metrics))
        report(LogLevel.INFO, *completion)
        progress.emit(
            "point.finished",
            index=i,
            key=list(entry["key"]),
            rep=rep,
            repetitions=count,
            failed=failed,
            metrics={k: v for k, v in collected_metrics.items()},
            completed=base + entry["done"],
            total=total,
        )
        # enough is a property of the measurement, not of the command line:
        # asked after each repetition, and answered from what this point has
        # produced so far
        met = satisfied_rule(settings, entry)
        if met is not None:
            plan.settle(entry)
            said = describe_until(met)
            if met["kind"] == "precision":
                said += " (±{:.1f}%)".format(met["relative"] * 100.0)
            report(
                LogLevel.INFO,
                point_to_string(point),
                "settled after {} of {} run(s)".format(
                    entry["done"] - entry.get("resumed", 0), settings["max_runs"]
                ),
                said,
            )
            progress.emit(
                "point.settled",
                index=i,
                key=list(entry["key"]),
                runs=entry["done"] - entry.get("resumed", 0),
                recorded=entry.get("resumed", 0),
                limit=settings["max_runs"],
                spent=entry["spent"],
                rule=describe_until(met),
                # not `kind`: that is `Progress.emit`'s own first parameter,
                # and a field by that name collides with it
                criterion=met["kind"],
                median=met.get("median"),
                relative=met.get("relative"),
                total=total,
            )

    if killed or trials.is_abandoned(entry["key"]):
        report(LogLevel.WARNING, point_to_string(point), "abandoned")
        progress.emit("point.killed", index=i, key=list(entry["key"]), scope="point")
        plan.finish(entry, "killed")
    elif held:
        # not finished and not abandoned: waiting for the run to carry on, and
        # said out loud so that whoever is watching does not see it hanging
        report(
            LogLevel.INFO,
            point_to_string(point),
            "held after {} of {} repetition(s)".format(entry["done"], entry["target"]),
        )
        progress.emit(
            "point.held",
            index=i,
            key=list(entry["key"]),
            rep=entry["done"],
        )
        plan.hold(entry)
    else:
        for metric_name, values in entry["samples"].items():
            if len(values) > 1:
                samples = pd.Series(values)
                report(
                    LogLevel.INFO,
                    "median",
                    metric_name,
                    f"{samples.median():.3f}",
                )
                report(
                    LogLevel.INFO,
                    "stddev",
                    metric_name,
                    f"{samples.std():.3f}",
                )
        plan.finish(entry, "failed" if failed else "done")


def valid_conditions(point, order):
    point_context = {}
    yuclid = {name: x["value"] for name, x in zip(order, point)}
    point_context["yuclid"] = type("Yuclid", (), yuclid)()
    conditions = [x["condition"] for x in point if "condition" in x]
    return all(eval(c, point_context) for c in conditions)


_undecidable_conditions = set()


def valid_subpoint_conditions(point, suborder):
    # A point setup runs on a sub-point: a point restricted to the 'on'
    # dimensions, standing for every full point that shares those coordinates.
    # A condition mentioning a dimension outside 'on' therefore cannot be
    # decided here — it holds at some of those points and not at others — so
    # the sub-point is kept and the condition is left to the points themselves.
    point_context = {}
    yuclid = {name: x["value"] for name, x in zip(suborder, point)}
    point_context["yuclid"] = type("Yuclid", (), yuclid)()
    for condition in [x["condition"] for x in point if "condition" in x]:
        try:
            if not eval(condition, point_context):
                return False
        except (AttributeError, NameError):
            # not obvious, so say it out loud — but only once per condition
            if condition not in _undecidable_conditions:
                _undecidable_conditions.add(condition)
                report(
                    LogLevel.WARNING,
                    "cannot decide condition during point setup",
                    condition,
                    hint="it refers to dimensions outside 'on' ({}), where it holds "
                    "for some points and not for others. The setup command runs "
                    "anyway".format(", ".join(suborder)),
                )
            continue
    return True


def valid_condition(condition, point, order):
    point_context = {}
    yuclid = {name: x["value"] for name, x in zip(order, point)}
    point_context["yuclid"] = type("Yuclid", (), yuclid)()
    return eval(condition, point_context)


def describe_trial(data, index):
    """A trial as a person finds it in the configuration: where, and what."""
    command = data["trials"][index]["command"]
    if len(command) > 60:
        command = command[:57] + "..."
    return "trial {} ({})".format(index + 1, command)


def validate_execution(execution, data, setup=True):
    # what the choice of trials left to the order they are listed in, said
    # once for the run rather than at every point it happened at
    ties = dict()
    overlaps = dict()
    # (dim, value name, attribute) that a command asks for and the value lacks
    lacking = dict()

    # checking if there's at least of compatible trial command for each point
    for point in execution["subspace_points"]:
        chosen = select_trials(data, point, execution)
        compatible_trials, compatible_metrics = chosen["trials"], chosen["metrics"]
        if chosen["tie"] is not None:
            measured = tuple(sorted(chosen["enabler"]))
            picked = tuple(chosen["indices"])
            ties.setdefault((measured, picked), [chosen["tie"], 0])[1] += 1
        for name, givers in chosen["overlap"].items():
            overlaps.setdefault((name, givers[0]), 0)
            overlaps[(name, givers[0])] += 1
        point_map = dict(zip(execution["order"], point))
        # point setup has no conditions of its own: it runs at every point
        setups = data["setup"]["point"] if setup else []
        for item in compatible_trials + compatible_metrics + setups:
            for dim, attr in re.findall(ATTR_PATTERN, item["command"]):
                value = point_map.get(dim)
                if value is not None and attr not in value.get("attrs", {}):
                    lacking.setdefault((dim, str(value["name"]), attr), point)
        defaults = defaulted_metrics(data, point, execution)
        # a point every one of whose metrics is a default needs no trial: there
        # is nothing to measure, and what to record is already known
        measurable = len(compatible_metrics) > 0
        if len(compatible_trials) == 0 and (measurable or len(defaults) == 0):
            report(
                LogLevel.ERROR,
                "no compatible trials found for point",
                point_to_string(point),
                hint="try relaxing your trial conditions or adding more trials.",
            )
        if len(execution["metrics"] or []) > 0:
            compatible_metric_names = {m["name"] for m in compatible_metrics}
            incompatible = [
                m
                for m in execution["metrics"]
                if m not in compatible_metric_names and m not in defaults
            ]
            if len(incompatible) > 0:
                report(
                    LogLevel.ERROR,
                    "some metrics are not compatible with {}".format(
                        point_to_string(point)
                    ),
                    ", ".join(incompatible),
                    hint="try relaxing your metric conditions or adding more metrics.",
                )

    if lacking:
        report(
            LogLevel.FATAL,
            "these values lack an attribute their commands use",
            ", ".join(
                "{}={} has no '{}' ({})".format(dim, name, attr, point_to_string(point))
                for (dim, name, attr), point in sorted(lacking.items())
            ),
            hint="add it to each value's attrs, or condition the commands away "
            "from those values",
        )

    for (measured, picked), (rivals, points) in sorted(ties.items()):
        report(
            LogLevel.WARNING,
            "{} other choice(s) of trials measure {} equally well".format(
                rivals, ", ".join(measured)
            ),
            hint="using the one listed first, at {} point(s): {}".format(
                points, "; ".join(describe_trial(data, i) for i in picked)
            ),
        )
    for (name, first), points in sorted(overlaps.items()):
        report(
            LogLevel.WARNING,
            "metric {} is given by more than one of the trials chosen to run".format(
                name
            ),
            hint="reading it from the one listed first, at {} point(s): {}".format(
                points, describe_trial(data, first)
            ),
        )


def produced_by(trial, names):
    """The metrics a trial can be read for: its list, or every one."""
    return set(names) if trial["metrics"] is None else set(trial["metrics"])


def select_trials(data, point, execution):
    """The trials to run at a point, and the one each metric is read from.

    A metric may be listed by several trials, each giving it in a different
    company: one command for `time` alone, another for `time` beside the cache
    misses `perf` counts. Which to run follows from what is asked for, so the
    choice is the fewest compatible trials that between them give every
    requested metric, and among those the most specific — the ones giving the
    fewest metrics nobody asked for, which makes a trial without a `metrics`
    list, giving everything, the last resort. When a point is repeated, a
    trial marked `repeats` is preferred over an otherwise equal one. Whatever
    else a chosen trial could give is not measured.

    Two choices left even by that go to the trials listed first, and so does a
    metric two of the chosen trials both give. Both are returned, as `tie` and
    `overlap`, for `validate_execution` to say once before the run.
    """
    order = execution["order"]
    names = {m["name"] for m in data["metrics"]}
    selected = execution["metrics"] or names
    valid_metrics = [
        metric
        for metric in data["metrics"]
        if metric["name"] in selected
        and valid_condition(metric["condition"], point, order)
    ]
    requested = {m["name"] for m in valid_metrics}
    candidates = [
        i
        for i, trial in enumerate(data["trials"])
        if valid_condition(trial["condition"], point, order)
    ]
    if len(requested) == 0:
        # nothing to measure: a trial without a list still runs, as it always
        # has, for whatever else it is there to do
        trials = [data["trials"][i] for i in candidates if data["trials"][i]["metrics"] is None]
        return {
            "trials": trials,
            "indices": [i for i in candidates if data["trials"][i]["metrics"] is None],
            "metrics": [],
            "enabler": {},
            "tie": None,
            "overlap": {},
        }

    useful = [
        i for i in candidates if produced_by(data["trials"][i], names) & requested
    ]
    coverable = set()
    for i in useful:
        coverable |= produced_by(data["trials"][i], names) & requested

    key = (tuple(useful), frozenset(coverable))
    covers = execution.setdefault("covers", dict())
    if key not in covers:
        covers[key] = cheapest_cover(
            data["trials"], useful, coverable, names,
            prefer_repeats=execution.get("repeat", 1) > 1,
        )
    chosen, tie = covers[key]

    trials = [data["trials"][i] for i in chosen]
    enabler, overlap = dict(), dict()
    for name in sorted(coverable):
        givers = [j for j, trial in enumerate(trials) if name in produced_by(trial, names)]
        enabler[name] = givers[0]
        if len(givers) > 1:
            overlap[name] = [chosen[j] for j in givers]
    metrics = [m for m in valid_metrics if m["name"] in coverable]
    return {
        "trials": trials,
        "indices": chosen,
        "metrics": metrics,
        "enabler": enabler,
        "tie": tie,
        "overlap": overlap,
    }


def cheapest_cover(trials, useful, wanted, names, prefer_repeats=False):
    """The fewest of `useful` giving all of `wanted`, the most specific first.

    Searched by size, so it stops at the smallest that works, which is never
    more trials than metrics. Among those, the fewest metrics given that were
    not wanted; then, when a point is repeated, the most trials marked
    `repeats`, which make every repetition in one run rather than one each.
    Combinations come in the order the trials are listed, so the first of
    several still equally good is the one listed first. Returns that choice,
    and how many others were as good (None if none were).
    """
    for size in range(1, len(useful) + 1):
        best, best_score, rivals = None, None, 0
        for combo in itertools.combinations(useful, size):
            given = set()
            for i in combo:
                given |= produced_by(trials[i], names)
            if not wanted <= given:
                continue
            repeating = sum(1 for i in combo if trials[i]["repeats"])
            score = (len(given - wanted), -repeating if prefer_repeats else 0)
            if best is None or score < best_score:
                best, best_score, rivals = combo, score, 0
            elif score == best_score:
                rivals += 1
        if best is not None:
            return list(best), (rivals or None)
    return [], None


def defaulted_metrics(data, point, execution):
    """The metrics this point has no measurement for, and what to record.

    A metric every one of whose declarations is conditioned away here is not
    measured: there is no command to run for it. `default` is what to write in
    the column anyway, so that a point conditions carved out of one metric
    still has a row as complete as the others.

    Nothing in here can cause a trial to run. A default is what a point is
    worth when nothing was executed for it, which is precisely why it needs no
    execution.
    """
    selected = execution["metrics"] or {metric["name"] for metric in data["metrics"]}
    measured, defaults = set(), dict()
    for metric in data["metrics"]:
        name = metric["name"]
        if name not in selected:
            continue
        if valid_condition(metric["condition"], point, execution["order"]):
            measured.add(name)
        elif name not in defaults and metric["default"] is not None:
            defaults[name] = metric["default"]
    return {
        name: value for name, value in defaults.items() if name not in measured
    }


def read_records(path, fmt):
    """Yield the records of a result dataset, or None for an unreadable one."""
    if fmt == "csv":
        with open(path, "r", newline="") as f:
            for row in csv.DictReader(f):
                yield row
        return
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if len(line) == 0:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None


def write_records(destination, fmt, columns, records):
    """`records` written fresh into `destination`, in `fmt`.

    A record that failed to parse is skipped rather than carried over: it was
    never a measurement to begin with, so continuing without it costs nothing
    a resume was there to keep.
    """
    with open(destination, "w", newline="") as f:
        writer = RecordWriter(f, fmt, columns, write_header=(fmt == "csv"))
        for record in records:
            if record is not None:
                writer.write(record)


def prepare_sync(settings):
    """Get results.jsonl and --output's copy started from the same place.

    `settings["synced"]` is how much of results.jsonl the copy already
    reflects — `sync_output` reads from there on, so a rep that adds one
    record appends one record rather than rewriting the whole file behind it.

    A standalone `--resume` seeds results.jsonl from whatever --output already
    held, and what came from there counts as already synced to it: seeding it
    a second time, going the other way, is exactly the duplicate a resume was
    meant not to produce. The seeding itself waits for `seed_live`, once the
    configuration is known: a CSV only becomes records again by knowing which
    of its columns are metrics. `finish` reopening a run's own directory needs
    no seed — results.jsonl is already wherever an earlier attempt left it —
    but still starts synced if --output already has something, since an
    earlier attempt that did keep it current has already put it there.
    """
    settings["synced"] = 0
    settings["seed"] = False
    live = settings["live"]
    if live is None or settings["dry_run"]:
        return
    source, destination = settings["resume"], settings["output"]
    if source is not None and source != live:
        # a source that does not exist yet is `load_recorded_points`'s to
        # warn about, in its turn — there is simply nothing here to seed with
        settings["seed"] = os.path.isfile(source) and not (
            os.path.exists(live) and os.path.getsize(live) > 0
        )
        settings["synced"] = os.path.getsize(live) if os.path.exists(live) else 0
        return
    if (
        os.path.exists(live)
        and os.path.exists(destination)
        and os.path.getsize(destination) > 0
    ):
        settings["synced"] = os.path.getsize(live)


def sync_output(settings):
    """Keep --output (or --output-dir) matching the run's own results.jsonl.

    Called after every repetition, so the copy somebody is looking at never
    lags behind by more than the one that just finished — reading only what
    `prepare_sync` has not already accounted for, appended rather than
    rewritten, so this stays cheap regardless of how large results.jsonl has
    grown. Skipped when nothing asked for a copy at all — always true of a run
    `serve` started, since nobody is necessarily watching that file and
    exporting one is a choice made from the page, not work to do every rep.
    """
    if settings["no_copy_output"] or settings["live"] is None:
        return
    live, destination = settings["live"], settings["output"]
    if os.path.abspath(destination) == os.path.abspath(live):
        return
    if not os.path.isfile(live):
        return
    with open(live, "r") as f:
        f.seek(settings["synced"])
        added = f.read()
        settings["synced"] = f.tell()

    fresh = not os.path.exists(destination) or os.path.getsize(destination) == 0
    if added == "" and not fresh:
        return

    out_dir = os.path.dirname(destination)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    if settings["format"] == "jsonl":
        # opened even with nothing to add, so an empty run still leaves the
        # file --output named, the same as it always has
        with open(destination, "a") as f:
            f.write(added)
        return
    records = (json.loads(line) for line in added.splitlines() if line.strip())
    with open(destination, "a", newline="") as f:
        writer = RecordWriter(f, "csv", settings["columns"], write_header=fresh)
        for record in records:
            writer.write(record)


def number_or_text(text):
    """A CSV cell read back as the number it was written from."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def regroup_rows(rows, metric_names, arrays):
    """The records a CSV's rows were flattened from, one per repetition.

    `flatten_record` lays a repetition out as rows in which every metric
    occupies the first rows and leaves the rest empty. So a row carries on the
    repetition above it when it is the same point and no metric reappears in
    it, and it starts a new one otherwise. The one layout this cannot read is a
    repetition whose every metric printed the same number of values: its rows
    are all full, exactly like repetitions that printed one value each, and are
    read as those. Whether that happened is returned alongside, so the caller
    can say so where it matters.
    """
    records, ambiguous = [], False
    point, first, previous, current = None, None, None, None

    def record_of(point, samples):
        record = dict(point)
        for name, values in samples.items():
            record[name] = (
                values if name in arrays or len(values) != 1 else values[0]
            )
        return record

    for row in rows:
        here = tuple(
            (k, "" if v is None else v)
            for k, v in row.items()
            if k is not None and k not in metric_names
        )
        filled = {
            k: number_or_text(v)
            for k, v in row.items()
            if k in metric_names and v not in (None, "")
        }
        names = set(filled)
        carries_on = (
            current is not None
            and here == point
            and names <= previous
            and names != first
        )
        if carries_on:
            for name, value in filled.items():
                current[name].append(value)
        else:
            if current is not None:
                records.append(record_of(point, current))
                # a full row after a full row of the same point: two
                # repetitions, or one that printed several values everywhere
                if here == point and names == first == previous and names:
                    ambiguous = True
            point, first, current = here, names, {k: [v] for k, v in filled.items()}
        previous = names
    if current is not None:
        records.append(record_of(point, current))
    return records, ambiguous


def owning_run_records(settings, path, rows, order):
    """The records of the run that wrote this CSV, if one here still has them.

    A CSV --output is a copy of a run's own results.jsonl, which keeps every
    repetition as the record it was. That run is only trusted while the CSV
    still says what it wrote, row for row, since the file may have been edited,
    or overwritten by another run since.
    """
    if settings["root"] is None:
        return None
    key = lambda row: tuple(str(row.get(d, "")) for d in order)
    wanted = [key(row) for row in rows]
    absolute = os.path.abspath(path)
    for manifest in workspace.list_runs(settings["root"]):
        if manifest.get("output") != absolute:
            continue
        if os.path.basename(manifest["directory"]) == settings["run_id"]:
            continue
        live = workspace.results_path(manifest["directory"])
        if not os.path.isfile(live):
            continue
        records = list(read_records(live, "jsonl"))
        if any(record is None for record in records):
            continue
        flattened = [key(row) for record in records for row in flatten_record(record)]
        if flattened == wanted:
            return records
    return None


def resume_records(settings, order, metric_names, arrays):
    """The records --resume continues from, one per recorded repetition.

    JSON Lines holds them as they are. A CSV holds them flattened, so they are
    taken from the run that wrote it when there is one, and rebuilt from its
    rows when there is not, which says so if that could miscount.
    """
    path, fmt = settings["resume"], settings["resume_format"]
    if fmt != "csv":
        return list(read_records(path, fmt))
    with open(path, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    records = owning_run_records(settings, path, rows, order)
    if records is not None:
        return records
    records, ambiguous = regroup_rows(rows, metric_names, arrays)
    if ambiguous and settings["repeat"] > 1:
        report(
            LogLevel.WARNING,
            "counting each full row of {} as one repetition".format(path),
            hint="no run in this workspace holds its records, so nothing marks "
            "where a repetition ends: one whose every metric printed several "
            "values is counted as several. Resume from a JSON Lines file to "
            "count exactly",
        )
    return records


def seed_live(settings, records):
    """Start this run's results.jsonl from the records --resume continues."""
    if not settings["seed"]:
        return
    write_records(settings["live"], "jsonl", None, records)
    settings["synced"] = os.path.getsize(settings["live"])


def load_recorded_points(settings, order, metric_names, arrays):
    """Count the repetitions a previous run already recorded for each point.

    A record counts only if its non-metric fields are exactly this run's
    dimensions: anything else was produced by a different space and cannot be
    matched against the points about to run.
    """
    path = settings["resume"]
    recorded = dict()
    if os.path.isdir(path):
        report(LogLevel.FATAL, "--resume needs a file, not a directory", path)
    if not os.path.isfile(path):
        report(
            LogLevel.WARNING,
            "nothing to resume: the file does not exist yet",
            path,
        )
        return recorded

    try:
        records = resume_records(settings, order, metric_names, arrays)
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        report(
            LogLevel.FATAL,
            "cannot read the file given to --resume",
            path,
            hint=str(e),
        )
    seed_live(settings, records)

    dimensions = set(order)
    foreign, unreadable = 0, 0
    for record in records:
        if record is None:
            unreadable += 1
            continue
        if set(record.keys()) - metric_names != dimensions:
            foreign += 1
            continue
        key = tuple(str(record[dim]) for dim in order)
        recorded[key] = recorded.get(key, 0) + 1

    if unreadable > 0:
        report(
            LogLevel.FATAL,
            "the file given to --resume holds {} unreadable record(s)".format(
                unreadable
            ),
            path,
            hint="--resume expects a result dataset written by yuclid. "
            "Repair the file, or drop --resume to start a new one",
        )
    if len(recorded) == 0 and foreign > 0:
        report(
            LogLevel.FATAL,
            "no record in the file given to --resume belongs to this space",
            path,
            hint="its records must carry exactly these dimensions: {}".format(
                ", ".join(order)
            ),
        )
    if foreign > 0:
        report(
            LogLevel.WARNING,
            "ignoring records of a different space",
            foreign,
            hint="a record is matched only when its dimensions are exactly: {}".format(
                ", ".join(order)
            ),
        )
    report(
        LogLevel.INFO,
        "resuming from",
        path,
        "{} points already recorded".format(len(recorded)),
    )
    return recorded


def report_skipped(execution, entry):
    total, base = progress_units(execution, entry)
    report(
        LogLevel.INFO,
        get_progress(base + entry["target"], total),
        point_to_string(entry["point"]),
        "already recorded. Skipping",
    )
    # recorded work is still work done: without this a run that resumed a
    # nearly complete file would look as though it had barely started
    execution["progress"].emit(
        "point.skipped",
        index=entry["seq"],
        key=list(entry["key"]),
        repetitions=entry["done"],
        completed=base + entry["target"],
        total=total,
    )


def run_subspace_trials(settings, data, execution):
    plan = execution["plan"]
    if execution["script"] is not None:
        from yuclid.compile import compile_subspace_trials

        compile_subspace_trials(settings, data, execution, execution["script"])
        return

    for entry in plan.skipped():
        report_skipped(execution, entry)

    if settings["dry_run"]:
        for entry in plan.pending():
            select_trials(data, entry["point"], execution)
            total, base = progress_units(execution, entry)
            report(
                LogLevel.INFO,
                get_progress(base + entry["target"], total),
                "dry run",
                point_to_string(entry["point"]),
            )
            execution["progress"].emit(
                "point.finished",
                index=entry["seq"],
                key=list(entry["key"]),
                repetitions=entry["target"],
                completed=base + entry["target"],
                total=total,
            )
            for _ in range(entry["target"] - entry["done"]):
                plan.repetition_done(entry)
            plan.finish(entry)
    else:
        # every trial appends to results.jsonl directly, in the run's own
        # directory — always JSON Lines, whatever --output eventually asks the
        # finished copy to be written as
        with open(settings["live"], "a") as f:
            writer = RecordWriter(f, "jsonl", settings["columns"], write_header=False)
            if settings["parallel_trials"] != 0:
                if settings["parallel_trials"] < 0:
                    max_workers = execution["subspace_size"]
                else:
                    max_workers = settings["parallel_trials"]
                report(
                    LogLevel.INFO,
                    f"running trials in parallel with {max_workers} workers",
                )
                file_lock = threading.Lock()
                # a point is taken from the plan only when a worker is free for
                # it. `submit` queues without blocking, so without this the loop
                # would claim the whole plan at once and nothing could be paused
                # or dropped before it had already started
                slots = threading.Semaphore(max(1, max_workers))
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(1, max_workers)
                ) as executor:
                    futures = []
                    for entry in plan.pending():
                        slots.acquire()
                        future = executor.submit(
                            run_point,
                            settings,
                            data,
                            execution,
                            writer,
                            entry,
                            file_lock,
                        )
                        future.add_done_callback(lambda _: slots.release())
                        futures.append(future)
                    for future in concurrent.futures.as_completed(futures):
                        exc = future.exception()
                        if exc is not None:
                            report(
                                LogLevel.ERROR,
                                "trial failed",
                                str(exc),
                                fatal=settings["abort_on_error"],
                            )
            else:
                for entry in plan.pending():
                    run_point(settings, data, execution, writer, entry)
                    writer.flush()


def validate_dimensions(subspace):
    undefined = [k for k, v in subspace.items() if v is None]
    if len(undefined) > 0:
        hint = "define dimensions with presets or select them with --select. "
        hint += "E.g. --select {}=value1,value2".format(undefined[0])
        report(LogLevel.FATAL, "dimensions undefined", ", ".join(undefined), hint=hint)


def prepare_subspace_execution(
    subspace, order, env, metrics, dry_run, repeat=1, recorded=None, script=None,
    points=None,
):
    execution = dict()
    if points is None:
        ordered_subspace = [subspace[x] for x in order]
        points = [
            point
            for point in itertools.product(*ordered_subspace)
            if valid_conditions(point, order)
        ]
    # an explicit point list has already been resolved and checked: what is
    # left of the product here is the shape of the space, not what runs
    execution["subspace_points"] = list(points)
    execution["subspace_size"] = len(execution["subspace_points"])

    execution["subspace_values"] = {
        key: [x["value"] for x in subspace[key]] for key in subspace
    }
    execution["subspace_names"] = {
        key: [x["name"] for x in subspace[key]] for key in subspace
    }
    execution["subspace"] = subspace
    execution["order"] = order
    execution["env"] = env
    execution["dry_run"] = dry_run
    execution["metrics"] = metrics
    # how many repetitions a point asks for, which is what makes a trial that
    # makes them all in one run the cheaper of two otherwise equal choices
    execution["repeat"] = repeat
    execution["recorded"] = recorded
    execution["script"] = script

    if execution["subspace_size"] == 0:
        report(LogLevel.WARNING, "empty subspace")
    else:
        report(LogLevel.INFO, "subspace size", execution["subspace_size"])
    return execution


def validate_presets(settings, data):
    available = data["presets"].keys()
    for preset_name in settings["presets"]:
        if preset_name not in available:
            hint = "available presets: {}".format(", ".join(available))
            report(
                LogLevel.FATAL,
                "invalid preset",
                preset_name,
                hint=hint,
            )


def get_point_item_plan(item, subspace, order):
    all_dims = item["on"] or [f"{k}.values" for k in subspace.keys()]

    name_dims = [d.split(".")[0] for d in all_dims if d.endswith(".names")]
    value_dims = [d.split(".")[0] for d in all_dims if d.endswith(".values")]

    if isinstance(item["parallel"], bool):
        if item["parallel"]:
            item["parallel"] = item["on"]
        else:
            item["parallel"] = []

    # collect parallel and sequential dimensions
    parallel_dims = set(item["parallel"])
    sequential_dims = set([x.split(".")[0] for x in all_dims]) - parallel_dims

    # reordering
    parallel_dims = reorder_dimensions(parallel_dims, order)
    sequential_dims = reorder_dimensions(sequential_dims, order)

    # building the plan_subspace which is just the subspace where `name_dims`
    # have items with no conditions and name==value

    plan_subspace = dict()
    plan_subspace.update({k: subspace[k] for k in value_dims})

    subspace_names = {k: {x["name"] for x in subspace[k]} for k in name_dims}
    plan_subspace.update(
        {d: [normalize_point(x) for x in names] for d, names in subspace_names.items()}
    )

    # building space
    parallel_space = [plan_subspace[k] for k in parallel_dims]
    sequential_space = [plan_subspace[k] for k in sequential_dims]

    # name_dims don't need to have conditions, and their name is their value
    return {
        "parallel_dims": parallel_dims,
        "sequential_dims": sequential_dims,
        "parallel_space": parallel_space,
        "sequential_space": sequential_space,
    }


def build_settings(args):
    settings = dict(vars(args))

    # input: a workspace has exactly one configuration, named yuclid.json,
    # yuclid.yaml or yuclid.yml
    found = [name for name in DEFAULT_INPUTS if os.path.isfile(name)]
    if len(found) > 1:
        report(
            LogLevel.WARNING,
            "several default configurations found",
            ", ".join(found),
            hint="reading {}. A workspace has one configuration; remove "
            "the others".format(found[0]),
        )
    requested = found[:1] or DEFAULT_INPUTS[:1]

    settings["inputs"] = []
    for file in requested:
        if not os.path.isfile(file):
            report(LogLevel.ERROR, f"'{file}' does not exist")
        else:
            settings["inputs"].append(file)
    # output
    # `--resume` reads what --output already holds, before this run's own
    # results.jsonl has anything of its own to say
    settings["resume"] = None
    settings["resume_format"] = None
    if args.resume:
        if args.output is None:
            report(
                LogLevel.FATAL,
                "--resume needs --output",
                hint="--resume continues the file given to --output, so there "
                "has to be one",
            )
        settings["resume"] = args.output

    settings["format"] = args.format
    if settings["format"] is None:
        # the extension of a name the user chose decides, jsonl otherwise
        named = args.output
        is_csv = named is not None and named.lower().endswith(".csv")
        settings["format"] = "csv" if is_csv else "jsonl"

    if settings["resume"] is not None:
        settings["resume_format"] = settings["format"]

    settings["now"] = "{:%Y%m%d-%H%M%S}".format(datetime.now())
    filename = "{}.yuclid.{}".format(settings["now"], settings["format"])
    if args.output is None and args.output_dir is None:
        settings["output"] = filename
    elif args.output is not None and args.output_dir is not None:
        report(LogLevel.FATAL, "either --output or --output-dir must be specified")
    elif args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        settings["output"] = os.path.join(args.output_dir, filename)
    else:
        settings["output"] = args.output

    if args.compile is not None:
        ignored = [
            name
            for name, active in [
                ("--dry-run", args.dry_run),
                ("--parallel-trials", args.parallel_trials != 0),
                ("--resume", args.resume),
            ]
            if active
        ]
        if len(ignored) > 0:
            report(
                LogLevel.WARNING,
                "ignoring {}".format(", ".join(ignored)),
                hint="--compile only writes a script: it runs nothing, and the "
                "script it writes is sequential",
            )

    # A stopping rule and a fixed count are answers to different questions:
    # how much measuring is enough, and how much to do regardless.
    settings["until"] = parse_until(getattr(args, "until", None))
    given = lambda name: getattr(args, name, None) is not None
    if settings["until"] and given("repeat"):
        report(
            LogLevel.FATAL,
            "--repeat and --until ask different things",
            hint="--until repeats a point until a rule holds; bound it with "
            "--min-runs and --max-runs",
        )
    if settings["until"]:
        settings["min_runs"] = args.min_runs if given("min_runs") else 3
        settings["max_runs"] = args.max_runs if given("max_runs") else 100
        if settings["min_runs"] < 1 or settings["max_runs"] < settings["min_runs"]:
            report(
                LogLevel.FATAL,
                "--min-runs {} and --max-runs {} leave nothing to run".format(
                    settings["min_runs"], settings["max_runs"]
                ),
            )
        # the ceiling is what the plan is built with: a point starts out asking
        # for the most it could need, and gives back what it turns out not to
        settings["repeat"] = settings["max_runs"]
        report(
            LogLevel.INFO,
            "repeating until",
            " or ".join(describe_until(rule) for rule in settings["until"]),
            hint="between {} and {} runs per point".format(
                settings["min_runs"], settings["max_runs"]
            ),
        )
    else:
        settings["repeat"] = args.repeat if given("repeat") else 1
        settings["min_runs"] = settings["repeat"]
        settings["max_runs"] = settings["repeat"]
        for name in ("min_runs", "max_runs"):
            if given(name):
                report(
                    LogLevel.WARNING,
                    "--{} does nothing without --until".format(name.replace("_", "-")),
                    hint="-r sets the number of repetitions on its own",
                )

    # A run covers a configured space or a list of points, never both: the two
    # answer the same question, and a rule for combining them would be a rule
    # nobody could remember.
    settings["points"] = None
    if getattr(args, "points", None) is not None:
        clashing = [
            name
            for name, given in [
                ("--select", args.select),
                ("--presets", args.presets),
            ]
            if given
        ]
        if len(clashing) > 0:
            report(
                LogLevel.FATAL,
                "--points cannot be combined with {}".format(", ".join(clashing)),
                hint="a run covers either the configured space, narrowed by "
                "those, or the points named in the file — not both",
            )
        settings["points"] = load_points(args.points)

    settings["timing"] = {"setup": 0.0, "experiments": 0.0}
    settings["cwd"] = os.getcwd()
    # set only by `serve`: a run it starts is watched through its own progress
    # file, not through --output, so keeping that copy current is work with no
    # reader — offered instead through the page's own Export, on request
    settings["no_copy_output"] = bool(getattr(args, "no_copy_output", False))
    build_run_directory(settings, args)

    if getattr(args, "continue_run", None) is not None:
        # `finish` reopens this run's own directory, and results.jsonl in it
        # already holds everything an earlier attempt recorded — the file
        # named by --output is only where the copy goes now, not where what
        # is already done gets read back from
        settings["resume"] = settings["live"]
        settings["resume_format"] = "jsonl"
    prepare_sync(settings)

    # `--replay ID` is `--points` with the list taken from a run: the points it
    # measured, whatever it was told along the way. Given both, the file wins —
    # that is a replay somebody has edited, and the id is left as the record of
    # where it came from
    if (
        settings["points"] is None
        and getattr(args, "replay", None) is not None
        and settings["root"] is not None
    ):
        settings["points"] = points_of_run(settings["root"], args.replay)
        report(
            LogLevel.INFO,
            "replaying run {}".format(args.replay),
            "{} point(s)".format(len(settings["points"])),
        )
    settings["steering"] = Steering(settings, settings["progress"])

    report(LogLevel.INFO, "working directory", settings["cwd"])
    report(LogLevel.INFO, "input configuration", ", ".join(requested))
    report(
        LogLevel.INFO,
        "output data",
        settings["live"] if settings["no_copy_output"] else settings["output"],
    )
    report(LogLevel.INFO, "temp directory", settings["trials_dir"])
    return settings


def build_run_directory(settings, args):
    """Give the run a directory of its own to record itself in.

    Compiling writes a script and runs nothing, so it gets no directory: there
    would be no run to describe.
    """
    settings["run_dir"] = None
    settings["run_id"] = None
    settings["root"] = None
    settings["live"] = None
    # `${yuclid.workspace}` is answerable before a directory is claimed, and
    # stays answerable when none is — compiling a script writes no run, and the
    # script it writes still has to name the same place
    global WORKSPACE
    WORKSPACE = workspace.workspace_of(getattr(args, "workspace", None))
    settings["workspace"] = WORKSPACE
    settings["progress"] = workspace.Progress(None)
    settings["setup_dir"] = os.path.join(workspace.DIRNAME, "setup")
    settings["trials"] = Trials()

    if args.compile is not None:
        settings["trials_dir"] = os.path.join(
            args.temp_dir or os.path.join(workspace.DIRNAME, workspace.TRIALS),
            settings["now"],
        )
        return

    if args.name is not None:
        # checked before a directory is claimed, so a name that cannot be used
        # leaves no half-started run behind
        try:
            workspace.check_name(args.name)
        except ValueError as e:
            report(LogLevel.FATAL, "invalid --name", str(e))

    settings["root"] = workspace.open_root(workspace=args.workspace)
    continue_run = getattr(args, "continue_run", None)
    if continue_run is not None:
        # `finish` fills the gaps a run left behind, and that belongs to the
        # run whose gaps they are: reopened rather than recorded as a run of
        # its own, so nothing new appears in `yuclid runs` for it
        settings["run_id"], settings["run_dir"] = workspace.reopen_run(
            settings["root"], continue_run
        )
    else:
        settings["run_id"], settings["run_dir"] = workspace.create_run(
            settings["root"],
            settings["now"],
            # the run this is, not the command that asked for it: `yuclid
            # finish` and `yuclid replay` both come down to a `run`, and
            # recording the wrapper would leave the run they made unable to be
            # finished or replayed in its turn
            argv=getattr(args, "origin_argv", None) or sys.argv[1:],
            inputs=settings["inputs"],
            output=os.path.abspath(settings["output"]),
            replay_of=args.replay,
        )
    if args.name is not None:
        workspace.write_name(settings["run_dir"], args.name)
    # every trial appends here, whatever --output eventually asks the run to
    # also be copied to
    settings["live"] = workspace.results_path(settings["run_dir"])

    if args.temp_dir is None:
        settings["trials_dir"] = os.path.join(settings["run_dir"], workspace.TRIALS)
    else:
        settings["trials_dir"] = os.path.join(args.temp_dir, settings["now"])
    os.makedirs(settings["trials_dir"], exist_ok=True)
    settings["setup_dir"] = os.path.join(settings["run_dir"], "setup")
    settings["progress"] = workspace.Progress(
        os.path.join(settings["run_dir"], workspace.PROGRESS)
    )


def normalize_point_setup(point_setup, space):
    if isinstance(point_setup, str):
        # a bare command is a point setup of one item
        point_setup = [point_setup]

    if not isinstance(point_setup, list):
        report(LogLevel.FATAL, "point setup must be a string or a list")

    normalized_items = []
    for item in point_setup:
        if isinstance(item, (str, list)):
            # an item that is just a command runs on the whole space
            item = {"command": item}
        if not isinstance(item, dict):
            report(LogLevel.FATAL, "point setup must be a string or a list")

        unexpected = [x for x in item if x not in ["command", "on", "parallel"]]
        if len(unexpected) > 0:
            report(
                LogLevel.WARNING,
                "point setup item has unexpected fields",
                ", ".join(unexpected),
                hint="fields: 'command', 'on', 'parallel'",
            )

        if "command" not in item:
            report(
                LogLevel.FATAL,
                "point setup item must have 'command' field",
            )

        normalized_item = {
            "command": normalize_command(item["command"]),
            "on": item.get("on", None),
            "parallel": item.get("parallel", False),
        }
        if normalized_item["on"] is None:
            normalized_item["on"] = list(space.keys())

        # adding .values to 'on' dimensions
        normalized_item["on"] = [
            x if "." in x else x + ".values" for x in normalized_item["on"]
        ]

        if normalized_item["parallel"] == True:
            normalized_item["parallel"] = [
                x.split(".")[0] for x in normalized_item["on"]
            ]
        normalized_items.append(normalized_item)

    # check validity of 'on' fields
    for item in normalized_items:
        if not isinstance(item["on"], (list, type(None))):
            report(LogLevel.FATAL, "point setup 'on' must be a list or None")
        for dim in item["on"]:
            if not isinstance(dim, str):
                report(LogLevel.FATAL, "every 'on' dimension must be a string")
            elif dim.split(".")[0] not in space:
                available = list(space.keys())
                hint = "available dimensions: {}".format(", ".join(available))
                report(
                    LogLevel.FATAL,
                    "point setup 'on' dimension not in space",
                    dim,
                    hint=hint,
                )
        # a `.names` dimension runs once per name, standing for every value by
        # that name, so there is no one value whose attributes it could read
        by_name = {x.split(".")[0] for x in item["on"] if x.endswith(".names")}
        for dim, attr in re.findall(ATTR_PATTERN, item["command"]):
            if dim in by_name:
                report(
                    LogLevel.FATAL,
                    "point setup on {}.names cannot read ${{yuclid.{}.{}}}".format(
                        dim, dim, attr
                    ),
                    hint="put {} in 'on' by value instead".format(dim),
                )

    # check validity of 'parallel' fields
    for item in normalized_items:
        parallel = item["parallel"]
        if not isinstance(parallel, (bool, list)) or (
            isinstance(parallel, list) and any(not isinstance(x, str) for x in parallel)
        ):
            report(
                LogLevel.FATAL,
                "point setup 'parallel' must be a boolean or a list of strings",
            )
        if isinstance(parallel, list):
            for x in parallel:
                if x not in space:
                    report(
                        LogLevel.FATAL,
                        "point setup 'parallel' dimension not in space",
                        x,
                        hint="available dimensions: {}".format(", ".join(space.keys())),
                    )
            wrong = [x for x in parallel if x + ".values" not in item["on"]]
            if len(wrong) > 0:
                hint = "available dimensions: {}".format(", ".join(item["on"]))
                report(
                    LogLevel.FATAL,
                    "invalid parallel dimensions",
                    ", ".join(wrong),
                    hint=hint,
                )

    return normalized_items


def normalize_setup(setup, space):
    normalized = {"global": [], "point": []}

    if not isinstance(setup, dict):
        report(LogLevel.FATAL, "setup must have fields 'global' and/or 'point'")

    if "global" in setup:
        normalized["global"] = normalize_command_list(setup["global"])

    if "point" in setup:
        normalized["point"] = normalize_point_setup(setup["point"], space)

    return normalized


def print_subspace(subspace):
    for dim, values in subspace.items():
        names = remove_duplicates([x["name"] for x in values])
        report(LogLevel.INFO, "subspace.{}: {}".format(dim, ", ".join(names)))


def make_expander(settings, data, execution):
    """Turn coordinates named by a steering command into points to run.

    A value the space never had is admitted here, which is what lets a run be
    extended rather than only pruned. Its own setup commands run at that moment,
    since the setup phase is long past; the global setup is not run again.
    """

    def expand(coords):
        subspace = execution["subspace"]
        order = execution["order"]

        for dim, names in coords.items():
            known = {str(p["name"]) for p in subspace[dim]}
            fresh = [normalize_point(name) for name in names if name not in known]
            if len(fresh) > 0:
                subspace[dim] = list(subspace[dim]) + fresh
                for value in fresh:
                    run_value_setup(execution, value)

        axes = []
        for dim in order:
            values = subspace[dim]
            if coords.get(dim):
                # named with no values means the dimension whole
                values = [p for p in values if str(p["name"]) in coords[dim]]
            axes.append(values)

        execution["subspace_values"] = {
            key: [x["value"] for x in subspace[key]] for key in subspace
        }
        execution["subspace_names"] = {
            key: [x["name"] for x in subspace[key]] for key in subspace
        }
        return [p for p in itertools.product(*axes) if valid_conditions(p, order)]

    return expand


def run_value_setup(execution, value):
    for command in value["setup"]:
        command = substitute_global_yvars(command, execution["subspace"])
        report(LogLevel.INFO, "setup for a value just added", command)
        result = subprocess.run(
            command, shell=True, universal_newlines=True, env=execution["env"]
        )
        if result.returncode != 0:
            report(LogLevel.WARNING, "setup", f"'{command}'", f"returned {result.returncode}")


def describe_op(op, effect):
    """What an operation did, in the words the person who asked would use."""
    kind = op.get("op")
    if kind == "drop":
        return "dropped {} point(s), {} unit(s) remain".format(
            effect.get("dropped", 0), effect["total"] - effect["completed"]
        )
    if kind == "add":
        return "added {} point(s), restored {}".format(
            effect.get("added", 0), effect.get("restored", 0)
        )
    if kind == "kill":
        return "killed {} point(s), {} command(s)".format(
            effect.get("killed", 0), effect.get("commands", 0)
        )
    if kind == "stop":
        return "stopped: {} point(s) abandoned, {} interrupted".format(
            effect.get("abandoned", 0), effect.get("interrupted", 0)
        )
    if kind == "repeat":
        return "{} point(s) now ask for {} repetition(s)".format(
            effect.get("retargeted", 0), effect.get("repeat")
        )
    if kind == "order":
        return "reordered {} pending point(s)".format(effect.get("reordered", 0))
    return kind


class Steering:
    """What the run answers when somebody asks it to change course.

    A run with several presets executes one plan after another, so the current
    one is held here rather than passed around: a command always addresses what
    is running now.
    """

    def __init__(self, settings, progress):
        self.settings = settings
        self.progress = progress
        self.execution = None
        self.server = None
        self.lock = threading.Lock()

    def attach(self, execution):
        self.execution = execution

    def start(self, path):
        self.server = control.Server(path, self.handle)
        failure = self.server.start()
        if failure is not None:
            # a run must never be lost to a socket that could not be bound
            report(LogLevel.WARNING, "this run cannot be steered", failure)

    def close(self):
        # a request being answered outlives the run by a moment: killing the
        # last point ends the run, and whoever asked for it deserves the answer
        with self.lock:
            if self.server is not None:
                self.server.close()
                self.server = None

    def handle(self, message):
        with self.lock:
            if self.server is None:
                raise control.ControlError("the run has ended")
            return self.dispatch(message)

    def dispatch(self, message):
        kind = message.get("op")
        if kind == "status":
            return self.status()
        if self.execution is None:
            raise control.ControlError("this run has not started its experiments yet")
        if kind == "kill":
            effect = self.kill(message)
        else:
            if kind == "stop":
                # asked for, not merely ended: set before anything below can
                # wake the main thread, so it is never read before it is
                # written — applying the op or killing what is running can
                # both let that thread finish and read it immediately
                self.settings["final_state"] = workspace.STOPPED
            effect = self.execution["plan"].apply(message)
            if kind == "stop":
                # stopping ends the run now: nothing new starts, and what is
                # running is taken down rather than waited for
                self.execution["trials"].kill("point")
        report(LogLevel.INFO, "control", describe_op(message, effect))
        self.progress.emit(
            "op.applied", op=message, effect=effect, total=effect.get("total")
        )
        # the plan has just changed shape, so record the new one: readers take
        # the last snapshot rather than replaying what every operation meant
        plan = self.execution["plan"]
        self.progress.emit(
            "plan", preset=self.execution.get("preset"), **plan.snapshot()
        )
        return effect

    def status(self):
        if self.execution is None:
            return {"state": "preparing"}
        plan = self.execution["plan"]
        total, completed = plan.units()
        return {
            "state": "paused" if plan.paused else "running",
            "completed": completed,
            "total": total,
            "in_flight": [list(e["key"]) for e in plan.running()],
        }

    def kill(self, message):
        scope = message.get("scope")
        if scope not in ("point", "rep", "hold"):
            raise control.ControlError(
                "kill needs a scope: 'point' abandons it entirely, 'rep' "
                "abandons only the repetition in flight, 'hold' kills it "
                "without abandoning it — it runs again once a pause on the "
                "point is resumed"
            )
        plan = self.execution["plan"]
        keys = None
        if message.get("coords"):
            coords = message["coords"]
            unknown = [d for d in coords if d not in plan.order]
            if unknown:
                raise control.ControlError(
                    "unknown dimension(s) {}".format(", ".join(unknown))
                )
            keys = {
                e["key"]
                for e in plan.running()
                if all(
                    not values or e["key"][plan.order.index(dim)] in values
                    for dim, values in coords.items()
                )
            }
        targets, commands = self.settings["trials"].kill(scope, keys)
        if len(targets) == 0:
            raise control.ControlError("nothing is running to kill")
        total, completed = plan.units()
        return {
            "killed": len(targets),
            "commands": commands,
            "scope": scope,
            "points": [list(k) for k in targets],
            "completed": completed,
            "total": total,
        }


def run_experiments(
    settings, data, order, env, preset_name=None, recorded=None, script=None
):
    chosen = None
    if settings.get("points") is not None:
        # a list of points instead of a product: the configuration still says
        # what exists, and the points say which of it to run
        subspace = data["space"].copy()
        chosen = resolve_points(settings["points"], subspace, order)
        subspace = subspace_of_points(order, chosen, subspace)
        undefined = []
        report(LogLevel.INFO, "running a list of points", len(chosen))
        record_points(settings.get("run_dir"), order, chosen)
    else:
        if preset_name is None:
            subspace = data["space"].copy()
        else:
            subspace = apply_preset(data, preset_name)

        # Keep this before selectors turn an undefined dimension into its
        # chosen values. It describes the nature of the run, rather than its
        # first set of points, and is persisted in the plan for the web UI to
        # use later.
        undefined = [dim for dim, values in subspace.items() if values is None]
        subspace = apply_user_selectors(settings, subspace)

    validate_dimensions(subspace)
    print_subspace(subspace)
    execution = prepare_subspace_execution(
        subspace, order, env, metrics=settings["metrics"], dry_run=settings["dry_run"],
        repeat=settings["repeat"], recorded=recorded, script=script, points=chosen,
    )
    validate_execution(execution, data, setup=not settings["no_setup"])

    execution["trials"] = settings["trials"]
    execution["progress"] = settings["progress"]
    execution["setup_dir"] = settings["setup_dir"]
    execution["preset"] = preset_name
    execution["plan"] = Plan(
        order,
        execution["subspace_points"],
        settings["repeat"],
        recorded=recorded,
        expand=make_expander(settings, data, execution),
        undefined=undefined,
    )
    settings["steering"].attach(execution)
    execution["progress"].emit(
        "plan", preset=preset_name, **execution["plan"].snapshot()
    )

    if not settings["no_setup"]:
        started = time.monotonic()
        run_setup(settings, data, execution)
        settings["timing"]["setup"] += time.monotonic() - started
    else:
        report(LogLevel.INFO, "skipping setup phase")
    started = time.monotonic()
    try:
        run_subspace_trials(settings, data, execution)
    finally:
        # what every point came to, recorded even if the run is cut short: the
        # last snapshot is what a reader takes as the truth
        execution["progress"].emit(
            "plan", preset=preset_name, **execution["plan"].snapshot()
        )
    settings["timing"]["experiments"] += time.monotonic() - started


def validate_settings(data, settings):
    if "workspace" in data["space"]:
        report(
            LogLevel.FATAL,
            "a dimension cannot be called 'workspace'",
            hint="${yuclid.workspace} already names the directory this run "
            "records itself in, and one of them would shadow the other",
        )

    valid = {x["name"] for x in data["metrics"]}
    if settings["metrics"]:
        wrong = [m for m in settings["metrics"] if m not in valid]
        if len(wrong) > 0:
            hint = "available metrics: {}".format(", ".join(valid))
            report(
                LogLevel.FATAL,
                "invalid metrics",
                ", ".join(wrong),
                hint=hint,
            )

    # a rule watching a metric nothing produces would never be satisfied, and
    # every point would quietly run to the ceiling
    watched = [
        rule["metric"]
        for rule in settings.get("until") or []
        if rule["kind"] == "precision"
    ]
    unknown = [name for name in watched if name not in valid]
    if len(unknown) > 0:
        report(
            LogLevel.FATAL,
            "--until watches a metric that does not exist",
            ", ".join(unknown),
            hint="available metrics: {}".format(", ".join(sorted(valid))),
        )
    # and one that exists but is not being collected is the same trap
    if settings["metrics"]:
        unwatched = [name for name in watched if name not in settings["metrics"]]
        if len(unwatched) > 0:
            report(
                LogLevel.FATAL,
                "--until watches a metric that -m leaves out",
                ", ".join(unwatched),
                hint="add it to -m, or watch one of {}".format(
                    ", ".join(settings["metrics"])
                ),
            )


def format_duration(seconds):
    if seconds < 10:
        return "{:.1f}s".format(seconds)
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes > 0:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def launch(args):
    settings = build_settings(args)
    if settings["run_dir"] is None:
        execute(settings)
        return

    steering = settings["steering"]
    steering.start(os.path.join(settings["run_dir"], workspace.CONTROL))
    previous = install_interrupt_handler(settings["trials"])
    state = workspace.FAILED
    try:
        execute(settings)
        state = settings.get("final_state", workspace.FINISHED)
    except KeyboardInterrupt:
        state = workspace.INTERRUPTED
        raise
    except SystemExit as e:
        state = workspace.FINISHED if not e.code else workspace.FAILED
        raise
    finally:
        settings["progress"].emit("run.finished", state=state)
        steering.close()
        settings["progress"].close()
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
        # a last one, so however this ended, the copy is not missing whatever
        # the very last repetition added
        sync_output(settings)
        # nothing is watching a run, so it records its own ending
        workspace.set_state(settings["run_dir"], state)


def install_interrupt_handler(trials):
    """Take the trials down with the run when Ctrl-C arrives.

    Each trial runs in a session of its own so that a kill can reach a whole
    pipeline, which also means the terminal's own interrupt no longer reaches
    it. Forwarding it here keeps Ctrl-C meaning what it always meant.
    """

    def handler(signum, frame):
        trials.kill_everything()
        raise KeyboardInterrupt

    try:
        return signal.signal(signal.SIGINT, handler)
    except ValueError:
        return None


def execute(settings):
    started = time.monotonic()
    # marks where this process's activity begins in the progress file, which
    # matters when it is not the first: `finish` writes into a run's own
    # file rather than a fresh one, and a reader counting progress needs to
    # know where the count picks back up rather than adding a second attempt
    # on top of the first
    settings["progress"].emit("run.started")
    data = aggregate_input_data(settings)
    validate_settings(data, settings)
    validate_env_order(data["env"])
    env = build_environment(settings, data)
    order = define_order(settings, data)
    # decided once, from the configuration rather than from whatever the
    # first record happens to have, and needed only if --output ends up
    # asking for a CSV copy of results.jsonl
    settings["columns"] = record_columns(data, settings, order)
    settings["array_metrics"] = array_metrics(data, settings)
    settings["broken"] = dict()
    settings["broken_lock"] = threading.Lock()
    validate_yvars_in_env(data["space"], data["env"])
    validate_yvars_in_setup(data["space"], data["setup"])
    validate_yvars_in_trials(data["space"], data["trials"])

    validate_presets(settings, data)

    if settings["compile"] is not None:
        from yuclid.compile import compile_experiments

        compile_experiments(settings, data, order, env)
        report(
            LogLevel.INFO, "finished in", format_duration(time.monotonic() - started)
        )
        return

    recorded = None
    if settings["resume"] is not None:
        metric_names = {m["name"] for m in data["metrics"]}
        recorded = load_recorded_points(
            settings, order, metric_names, settings["array_metrics"]
        )

    if len(settings["presets"]) > 0:
        for preset_name in settings["presets"]:
            report(LogLevel.INFO, "running preset", preset_name)
            run_experiments(settings, data, order, env, preset_name, recorded)
            report(LogLevel.INFO, "completed preset", preset_name)
    else:
        run_experiments(settings, data, order, env, preset_name=None, recorded=recorded)

    report_broken_promises(settings)
    report(
        LogLevel.INFO,
        "finished in",
        "{} (setup {}, experiments {})".format(
            format_duration(time.monotonic() - started),
            format_duration(settings["timing"]["setup"]),
            format_duration(settings["timing"]["experiments"]),
        ),
    )

    if not settings["dry_run"]:
        target = settings["live"] if settings["no_copy_output"] else settings["output"]
        hint = "use `yuclid plot {}` to analyze the results".format(target)
        report(LogLevel.INFO, "output data written to", target, hint=hint)
