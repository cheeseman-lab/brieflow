"""Registration of user-defined phenotype features and secondary objects."""

import hashlib
import inspect
import textwrap
from numbers import Number

import numpy as np

CUSTOM_FEATURE_PREFIX = "custom"
CUSTOM_FEATURE_COMPARTMENTS = ("nucleus", "cell", "cytoplasm")
DEFAULT_CUSTOM_FEATURE_COMPARTMENT = "nucleus"


def custom_feature_column(
    name, source_hash, compartment=DEFAULT_CUSTOM_FEATURE_COMPARTMENT
):
    """Build the namespaced column name for a registered feature.

    Args:
        name (str): Name of the feature function.
        source_hash (str): Short hash of the feature source.
        compartment (str, optional): Compartment the feature is measured on. Default
            is "nucleus".

    Returns:
        str: Column name of the form {compartment}_custom_{name}_{source_hash}.
    """
    return f"{compartment}_{CUSTOM_FEATURE_PREFIX}_{name}_{source_hash}"


def register_custom_features(features, second_obj_names=()):
    """Convert feature functions into config-serializable definitions.

    Each function is stored as its own source text so the workflow, which runs in a
    separate process from the notebook, can rebuild it, and so the definition behind
    a column is recoverable from the config alone. That only holds for a self-contained
    function, so one closing over a notebook name is rejected here rather than on a
    compute node hours later.

    Args:
        features (list): Feature functions taking a regionprops-like region and
            returning a single number, matching the foci_features convention. Each
            must define or import every name it uses. An entry may instead be a
            (function, compartment) pair, where compartment is one of "nucleus",
            "cell", "cytoplasm" or a named secondary object; a bare function is
            measured on the nucleus.
        second_obj_names (sequence, optional): Named secondary objects that may be
            declared as compartments.

    Returns:
        list: Definitions with name, source, hash, compartment, and column keys.

    Raises:
        ValueError: If a function is anonymous, is registered twice on the same
            compartment, declares an unknown compartment, closes over names it does
            not define, or its source cannot be captured.
    """
    definitions = []
    registered = set()

    for entry in features:
        if isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ValueError(
                    "Custom features declared with a compartment must be a "
                    f"(function, compartment) pair, got {entry!r}"
                )
            func, compartment = entry
        else:
            func, compartment = entry, DEFAULT_CUSTOM_FEATURE_COMPARTMENT

        name = getattr(func, "__name__", None)
        if name is None or not name.isidentifier():
            raise ValueError(
                "Custom features must be named functions defined with def, "
                f"got {func!r}"
            )

        compartment = _validated_compartment(name, compartment, second_obj_names)
        if (name, compartment) in registered:
            raise ValueError(
                f"Custom feature '{name}' is registered more than once on the "
                f"{compartment} compartment"
            )
        registered.add((name, compartment))

        source, source_hash = _captured_source("feature", name, func)
        definitions.append(
            {
                "name": name,
                "source": source,
                "hash": source_hash,
                "compartment": compartment,
                "column": custom_feature_column(name, source_hash, compartment),
            }
        )

    return definitions


def register_custom_object(func):
    """Convert a function that builds a secondary object into a config-serializable definition.

    Args:
        func (callable): Takes the phenotype image (CHANNELS, I, J), the parent label
            mask and a dict of source object name to label mask, and returns a label
            mask of the new objects. It must define or import every name it uses.

    Returns:
        dict: Definition with name, source, and hash keys.

    Raises:
        ValueError: If the function is anonymous, closes over names it does not define,
            or its source cannot be captured.
    """
    name = getattr(func, "__name__", None)
    if name is None or not name.isidentifier():
        raise ValueError(
            f"A custom object must be a named function defined with def, got {func!r}"
        )
    source, source_hash = _captured_source("object", name, func)
    return {"name": name, "source": source, "hash": source_hash}


def build_custom_object(definition, image, parent_masks, source_masks):
    """Run a registered object function and check the label mask it returns.

    Args:
        definition (dict): Definition produced by register_custom_object.
        image (numpy.ndarray): Phenotype image (CHANNELS, I, J).
        parent_masks (numpy.ndarray): Parent masks (cells, or nuclei without cells).
        source_masks (dict): Source object name to label mask, in config order.

    Returns:
        numpy.ndarray: Label mask of the custom objects.

    Raises:
        ValueError: If the source does not define the named function, the function
            fails, or it does not return an integer label mask shaped like the parents.
    """
    name = definition["name"]
    namespace = {}
    exec(definition["source"], namespace)
    func = namespace.get(name)
    if not callable(func):
        raise ValueError(
            f"Source of custom object '{name}' does not define a function named '{name}'"
        )

    try:
        labels = np.asarray(func(image, parent_masks, source_masks))
    except Exception as error:
        raise ValueError(f"Custom object '{name}' failed: {error}") from error

    if (
        labels.shape != parent_masks.shape
        or not np.issubdtype(labels.dtype, np.integer)
        or labels.min() < 0
    ):
        raise ValueError(
            f"Custom object '{name}' must return a non-negative integer label mask of "
            f"shape {parent_masks.shape}, got {labels.dtype} of shape {labels.shape}"
        )

    return labels


def load_custom_features(definitions, second_obj_names=()):
    """Rebuild registered features as per-compartment feature dictionaries for extraction.

    Sources are executed in an empty namespace, matching the self-contained definitions
    register_custom_features accepts.

    Args:
        definitions (list or None): Definitions produced by register_custom_features.
        second_obj_names (sequence, optional): Named secondary objects that may be
            declared as compartments.

    Returns:
        dict: Mapping of compartment to a mapping of namespaced column name to feature
            function, in CUSTOM_FEATURE_COMPARTMENTS then second_obj_names order.

    Raises:
        ValueError: If a definition declares an unknown compartment, or its source does
            not define its named function.
    """
    features = {}

    for definition in definitions or []:
        name = definition["name"]
        compartment = _validated_compartment(
            name,
            definition.get("compartment", DEFAULT_CUSTOM_FEATURE_COMPARTMENT),
            second_obj_names,
        )
        namespace = {}
        exec(definition["source"], namespace)

        func = namespace.get(name)
        if not callable(func):
            raise ValueError(
                f"Source of custom feature '{name}' does not define a function "
                f"named '{name}'"
            )

        features.setdefault(compartment, {})[definition["column"]] = _checked_feature(
            name, func
        )

    return {
        compartment: features[compartment]
        for compartment in (*CUSTOM_FEATURE_COMPARTMENTS, *second_obj_names)
        if compartment in features
    }


def _validated_compartment(name, compartment, second_obj_names=()):
    """Check that a declared compartment is one the extraction measures on.

    Args:
        name (str): Name of the feature function.
        compartment (str): Declared compartment.
        second_obj_names (sequence, optional): Named secondary objects also accepted.

    Returns:
        str: The declared compartment.

    Raises:
        ValueError: If the compartment is not a base compartment or named object.
    """
    allowed = [*CUSTOM_FEATURE_COMPARTMENTS, *second_obj_names]
    if compartment not in allowed:
        raise ValueError(
            f"Custom feature '{name}' declares unknown compartment {compartment!r}, "
            f"expected one of {allowed}"
        )

    return compartment


def _captured_source(kind, name, func):
    """Capture a self-contained function's source and its short hash.

    Args:
        kind (str): What the function defines ("feature" or "object"), for messages.
        name (str): Name of the function.
        func (callable): Function to capture.

    Returns:
        tuple: (source, source_hash).

    Raises:
        ValueError: If the source cannot be captured, or the function closes over names
            it does not define.
    """
    try:
        source = textwrap.dedent(inspect.getsource(func))
    except (OSError, TypeError) as error:
        raise ValueError(
            f"Could not capture the source of custom {kind} '{name}'; define it "
            "with def in a notebook cell or module"
        ) from error

    closure = inspect.getclosurevars(func)
    closed_over = sorted(closure.globals) + sorted(closure.nonlocals)
    if closed_over:
        raise ValueError(
            f"Custom {kind} '{name}' uses names it does not define: {closed_over}. "
            "Only the source is carried to the workflow, so inline the values and "
            "move any imports inside the function"
        )

    return source, hashlib.sha256(source.encode()).hexdigest()[:8]


def _checked_feature(name, func):
    """Wrap a feature function so a bad cell names the feature instead of emitting NaN.

    Args:
        name (str): Name of the feature function.
        func (callable): Feature function to wrap.

    Returns:
        callable: Feature function that raises on failure or a non-numeric result.
    """

    def checked(region):
        try:
            value = func(region)
        except Exception as error:
            raise ValueError(
                f"Custom feature '{name}' failed on label {region.label}: {error}"
            ) from error

        if not isinstance(value, (Number, np.bool_)):
            raise ValueError(
                f"Custom feature '{name}' returned {type(value).__name__} on label "
                f"{region.label}, expected a single number"
            )

        return value

    return checked
