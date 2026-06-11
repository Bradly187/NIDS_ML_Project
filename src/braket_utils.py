"""Amazon Braket utility module for quantum ML benchmarking.

Provides helper functions for:
- Loading AWS credentials from .env
- Creating PennyLane devices backed by Braket (local and remote)
- Building variational quantum circuits for classification
- Timing and metrics collection for benchmarking
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Load .env from project root
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Device ARNs for Amazon Braket QPUs
# ---------------------------------------------------------------------------

BRAKET_DEVICES = {
    # Simulators
    "local": "braket.local.qubit",
    "sv1": "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    "dm1": "arn:aws:braket:::device/quantum-simulator/amazon/dm1",
    "tn1": "arn:aws:braket:::device/quantum-simulator/amazon/tn1",
    # QPUs
    "ionq_forte": "arn:aws:braket:us-east-1::device/qpu/ionq/Forte",
    "rigetti_ankaa3": "arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3",
    "iqm_garnet": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
    "quera_aquila": "arn:aws:braket:us-east-1::device/qpu/quera/Aquila",
}

# S3 bucket for Braket task results (user must set this)
BRAKET_S3_BUCKET = os.getenv("BRAKET_S3_BUCKET", "amazon-braket-results")
BRAKET_S3_PREFIX = os.getenv("BRAKET_S3_PREFIX", "nids-benchmark")


def get_pennylane_device(
    device_key: str = "local",
    n_qubits: int = 4,
    shots: int | None = None,
    **kwargs: Any,
):
    """Create a PennyLane device backed by Amazon Braket.

    Parameters
    ----------
    device_key : str
        Key from BRAKET_DEVICES dict, or a full ARN string.
    n_qubits : int
        Number of qubits (wires).
    shots : int | None
        Number of shots. None = analytic (simulator only).
    **kwargs
        Additional kwargs passed to qml.device().

    Returns
    -------
    pennylane.Device
    """
    import pennylane as qml

    device_arn = BRAKET_DEVICES.get(device_key, device_key)

    if device_key == "local":
        return qml.device(
            "braket.local.qubit",
            wires=n_qubits,
            shots=shots,
            **kwargs,
        )
    else:
        s3_dest = (BRAKET_S3_BUCKET, BRAKET_S3_PREFIX)
        return qml.device(
            "braket.aws.qubit",
            device_arn=device_arn,
            wires=n_qubits,
            shots=shots or 1000,
            s3_destination_folder=s3_dest,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Benchmarking utilities
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    """Container for a single model benchmark run."""

    model_name: str
    backend: str
    n_qubits: int | None = None
    circuit_depth: int | None = None
    transpiled_gate_count: int | None = None
    train_size: int = 0
    test_size: int = 0
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    train_time_seconds: float = 0.0
    inference_time_seconds: float = 0.0
    total_cost_usd: float = 0.0
    shots_used: int = 0
    confidence_interval: dict | None = None
    hyperparameters: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return {
            "model_name": self.model_name,
            "backend": self.backend,
            "n_qubits": self.n_qubits,
            "circuit_depth": self.circuit_depth,
            "transpiled_gate_count": self.transpiled_gate_count,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "train_time_seconds": self.train_time_seconds,
            "inference_time_seconds": self.inference_time_seconds,
            "total_cost_usd": self.total_cost_usd,
            "shots_used": self.shots_used,
            "confidence_interval": self.confidence_interval,
            "hyperparameters": self.hyperparameters,
            **self.extra,
        }


class Timer:
    """Simple context manager for timing code blocks."""

    def __init__(self):
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start


def subsample_data(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified subsample for quantum-tractable dataset sizes.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Label vector.
    n_samples : int
        Target number of samples.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Subsampled (X, y).
    """
    from sklearn.utils import resample

    if n_samples >= len(y):
        return X, y

    X_sub, y_sub = resample(
        X, y,
        n_samples=n_samples,
        stratify=y,
        random_state=random_state,
    )
    return X_sub, y_sub

# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


class BraketBenchmarkError(Exception):
    """Base exception for all benchmark errors."""

    pass


class BudgetExceededError(BraketBenchmarkError):
    """Session or per-experiment budget exceeded."""

    pass


class DeviceUnavailableError(BraketBenchmarkError):
    """QPU device is offline or in maintenance."""

    pass


# ---------------------------------------------------------------------------
# QPU device metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QPUDevice:
    """Immutable metadata for a single QPU backend.

    Parameters
    ----------
    key : str
        Short identifier, e.g. "ionq_forte".
    name : str
        Human-readable name, e.g. "IonQ Forte".
    arn : str
        Full AWS device ARN.
    technology : str
        Hardware technology: "trapped_ion" or "superconducting".
    qubit_count : int
        Number of available qubits.
    native_gates : list[str]
        Native gate set supported by the device.
    connectivity : str
        Qubit connectivity topology: "all_to_all", "grid", or "ring".
    region : str
        AWS region where the device is hosted.
    cost_per_shot : float
        Cost in USD per single shot.
    cost_per_task : float
        Cost in USD per task submission (typically $0.30).
    max_shots : int
        Maximum shots allowed per task.
    max_circuit_depth : int | None
        Vendor-recommended maximum circuit depth, or None if unlimited.
    recommended_shots : int
        Default recommended shots for benchmarking.
    """

    key: str
    name: str
    arn: str
    technology: str
    qubit_count: int
    native_gates: list[str]
    connectivity: str
    region: str
    cost_per_shot: float
    cost_per_task: float
    max_shots: int
    max_circuit_depth: int | None
    recommended_shots: int


# ---------------------------------------------------------------------------
# Cost tracking data model
# ---------------------------------------------------------------------------


@dataclass
class CostEntry:
    """Single cost ledger entry.

    Parameters
    ----------
    timestamp : str
        ISO 8601 timestamp of the entry.
    device_key : str
        QPU device key used for the experiment.
    experiment_name : str
        Name of the experiment or task.
    n_shots : int
        Number of shots executed.
    n_tasks : int
        Number of tasks submitted.
    estimated_cost : float
        Pre-execution cost estimate in USD.
    actual_cost : float | None
        Actual cost after completion, or None if not yet completed.
    """

    timestamp: str
    device_key: str
    experiment_name: str
    n_shots: int
    n_tasks: int
    estimated_cost: float
    actual_cost: float | None = None


# ---------------------------------------------------------------------------
# Scaling experiment result
# ---------------------------------------------------------------------------


@dataclass
class ScalingResult:
    """Result of a single scaling experiment configuration.

    Parameters
    ----------
    n_qubits : int
        Number of qubits used in the experiment.
    train_size : int
        Number of training samples used.
    accuracy : float
        Classification accuracy on the test set.
    precision : float
        Precision score on the test set.
    recall : float
        Recall score on the test set.
    f1 : float
        F1 score on the test set.
    train_time_seconds : float
        Wall-clock training time in seconds.
    pca_variance_explained : float
        Cumulative variance explained by PCA components.
    """

    n_qubits: int
    train_size: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    train_time_seconds: float
    pca_variance_explained: float


# ---------------------------------------------------------------------------
# QPU Registry
# ---------------------------------------------------------------------------


class QPURegistry:
    """Registry of available QPU devices with availability checking.

    Provides programmatic access to device metadata, cost estimation,
    and availability status for Amazon Braket QPU backends.
    """

    def __init__(self) -> None:
        """Initialize registry with known QPU device metadata."""
        self._devices: dict[str, QPUDevice] = {}

        # IonQ Forte — trapped ion, 36 qubits, all-to-all connectivity
        self._devices["ionq_forte"] = QPUDevice(
            key="ionq_forte",
            name="IonQ Forte",
            arn="arn:aws:braket:us-east-1::device/qpu/ionq/Forte",
            technology="trapped_ion",
            qubit_count=36,
            native_gates=["GPi", "GPi2", "MS"],
            connectivity="all_to_all",
            region="us-east-1",
            cost_per_shot=0.08,
            cost_per_task=0.30,
            max_shots=10000,
            max_circuit_depth=None,
            recommended_shots=1000,
        )

        # Rigetti Ankaa-3 — superconducting, 84 qubits, grid connectivity
        self._devices["rigetti_ankaa3"] = QPUDevice(
            key="rigetti_ankaa3",
            name="Rigetti Ankaa-3",
            arn="arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3",
            technology="superconducting",
            qubit_count=84,
            native_gates=["RX", "RZ", "CZ", "ISWAP"],
            connectivity="grid",
            region="us-west-1",
            cost_per_shot=0.000425,
            cost_per_task=0.30,
            max_shots=100000,
            max_circuit_depth=200,
            recommended_shots=10000,
        )

        # IQM Garnet — superconducting, 20 qubits, grid connectivity
        self._devices["iqm_garnet"] = QPUDevice(
            key="iqm_garnet",
            name="IQM Garnet",
            arn="arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
            technology="superconducting",
            qubit_count=20,
            native_gates=["PRX", "CZ"],
            connectivity="grid",
            region="eu-north-1",
            cost_per_shot=0.000425,
            cost_per_task=0.30,
            max_shots=100000,
            max_circuit_depth=200,
            recommended_shots=10000,
        )

    def get_device(self, key: str) -> QPUDevice:
        """Return device metadata by key.

        Parameters
        ----------
        key : str
            Device identifier, e.g. "ionq_forte".

        Returns
        -------
        QPUDevice
            Immutable device metadata.

        Raises
        ------
        KeyError
            If the device key is not found in the registry.
        """
        if key not in self._devices:
            raise KeyError(f"Unknown device key: '{key}'")
        return self._devices[key]

    def list_devices(self) -> list[QPUDevice]:
        """Return all registered devices.

        Returns
        -------
        list[QPUDevice]
            List of all QPU device metadata objects.
        """
        return list(self._devices.values())

    def check_availability(self, key: str) -> tuple[bool, str]:
        """Check if a QPU device is currently available.

        This method never raises an exception. If the device key is unknown,
        or if the AWS API cannot be reached, it returns a graceful fallback.

        Parameters
        ----------
        key : str
            Device identifier, e.g. "ionq_forte".

        Returns
        -------
        tuple[bool, str]
            (available, status_message) — True if device is online,
            False with a reason string otherwise.
        """
        if key not in self._devices:
            return (False, f"Unknown device: {key}")

        device = self._devices[key]

        try:
            import boto3

            client = boto3.client("braket", region_name=device.region)
            response = client.get_device(deviceArn=device.arn)
            status = response.get("deviceStatus", "UNKNOWN")

            if status == "ONLINE":
                return (True, f"{device.name} is online")
            else:
                return (False, f"{device.name} status: {status}")
        except ImportError:
            return (True, "Status unknown - boto3 not available")
        except Exception as e:
            return (True, f"Status unknown - boto3 not available")

    def estimate_cost(self, key: str, n_shots: int, n_tasks: int) -> float:
        """Estimate total cost for a workload on the given device.

        Uses the formula:
            cost = n_tasks * cost_per_task + n_shots * n_tasks * cost_per_shot

        Parameters
        ----------
        key : str
            Device identifier, e.g. "ionq_forte".
        n_shots : int
            Number of shots per task.
        n_tasks : int
            Number of tasks to submit.

        Returns
        -------
        float
            Estimated total cost in USD.

        Raises
        ------
        KeyError
            If the device key is not found in the registry.
        """
        device = self.get_device(key)
        return n_tasks * device.cost_per_task + n_shots * n_tasks * device.cost_per_shot


# ---------------------------------------------------------------------------
# Cost Manager
# ---------------------------------------------------------------------------


class CostManager:
    """Session-level cost tracking and budget enforcement.

    Tracks spending across QPU experiments and enforces both per-experiment
    and session-level budget limits to prevent accidental overspend.

    Parameters
    ----------
    session_budget : float
        Maximum total spending allowed for the session in USD.
    per_experiment_budget : float
        Maximum spending allowed for a single experiment in USD.
    auto_confirm : bool
        If True, skip confirmation prompts and auto-approve within budget.
        If False, print the estimate and return True (no interactive prompt).
    """

    def __init__(
        self,
        session_budget: float = 10.0,
        per_experiment_budget: float = 5.0,
        auto_confirm: bool = False,
    ) -> None:
        self.session_budget = session_budget
        self.per_experiment_budget = per_experiment_budget
        self.auto_confirm = auto_confirm
        self._ledger: list[CostEntry] = []

    def estimate(
        self,
        device_key: str,
        n_shots: int,
        n_tasks: int,
        registry: QPURegistry,
    ) -> float:
        """Return estimated cost for a workload. Does not modify ledger.

        Parameters
        ----------
        device_key : str
            QPU device key, e.g. "ionq_forte".
        n_shots : int
            Number of shots per task.
        n_tasks : int
            Number of tasks to submit.
        registry : QPURegistry
            Registry instance for looking up device pricing.

        Returns
        -------
        float
            Estimated total cost in USD.
        """
        return registry.estimate_cost(device_key, n_shots, n_tasks)

    def request_approval(
        self,
        device_key: str,
        n_shots: int,
        n_tasks: int,
        experiment_name: str,
        registry: QPURegistry,
    ) -> bool:
        """Check budget constraints and request approval for an experiment.

        Parameters
        ----------
        device_key : str
            QPU device key, e.g. "ionq_forte".
        n_shots : int
            Number of shots per task.
        n_tasks : int
            Number of tasks to submit.
        experiment_name : str
            Name of the experiment for ledger tracking.
        registry : QPURegistry
            Registry instance for cost estimation.

        Returns
        -------
        bool
            True if the experiment is approved, False if per-experiment
            budget would be exceeded.

        Raises
        ------
        BudgetExceededError
            If cumulative session cost + estimated cost would exceed
            the session budget.
        """
        import datetime

        estimated_cost = self.estimate(device_key, n_shots, n_tasks, registry)

        # Check per-experiment budget first (soft denial)
        if estimated_cost > self.per_experiment_budget:
            return False

        # Check session budget (hard error)
        if self.total_spent + estimated_cost > self.session_budget:
            raise BudgetExceededError(
                f"Session budget would be exceeded: "
                f"${self.total_spent:.4f} spent + ${estimated_cost:.4f} estimated "
                f"> ${self.session_budget:.2f} budget"
            )

        # Approval logic
        if not self.auto_confirm:
            print(
                f"Cost estimate for '{experiment_name}' on {device_key}: "
                f"${estimated_cost:.4f}"
            )

        # Create ledger entry for approved experiment
        entry = CostEntry(
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            device_key=device_key,
            experiment_name=experiment_name,
            n_shots=n_shots,
            n_tasks=n_tasks,
            estimated_cost=estimated_cost,
            actual_cost=None,
        )
        self._ledger.append(entry)

        return True

    def record_completion(
        self,
        experiment_name: str,
        actual_cost: float,
    ) -> None:
        """Log actual cost after a QPU task completes.

        Finds the most recent ledger entry matching experiment_name
        and sets its actual_cost.

        Parameters
        ----------
        experiment_name : str
            Name of the completed experiment.
        actual_cost : float
            Actual cost in USD after completion.

        Raises
        ------
        ValueError
            If actual_cost is negative.
        """
        if actual_cost < 0:
            raise ValueError(
                f"actual_cost must be non-negative, got {actual_cost}"
            )

        # Find the most recent entry matching experiment_name
        for entry in reversed(self._ledger):
            if entry.experiment_name == experiment_name:
                entry.actual_cost = actual_cost
                return

        # If no matching entry found, still record it
        import datetime

        self._ledger.append(
            CostEntry(
                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                device_key="unknown",
                experiment_name=experiment_name,
                n_shots=0,
                n_tasks=0,
                estimated_cost=0.0,
                actual_cost=actual_cost,
            )
        )

    @property
    def total_spent(self) -> float:
        """Cumulative session spending (sum of actual_cost for completed entries).

        Returns
        -------
        float
            Total USD spent across all completed experiments.
        """
        return sum(
            entry.actual_cost
            for entry in self._ledger
            if entry.actual_cost is not None
        )

    @property
    def remaining_budget(self) -> float:
        """Session budget minus total spent.

        Returns
        -------
        float
            Remaining budget in USD.
        """
        return self.session_budget - self.total_spent

    def summary(self) -> dict:
        """Spending breakdown by vendor and by experiment.

        Returns
        -------
        dict
            Dictionary with keys:
            - "by_vendor": dict mapping device_key to total actual_cost
            - "by_experiment": dict mapping experiment_name to total actual_cost
            - "total_spent": float total of all actual costs
        """
        by_vendor: dict[str, float] = {}
        by_experiment: dict[str, float] = {}

        for entry in self._ledger:
            if entry.actual_cost is not None:
                by_vendor[entry.device_key] = (
                    by_vendor.get(entry.device_key, 0.0) + entry.actual_cost
                )
                by_experiment[entry.experiment_name] = (
                    by_experiment.get(entry.experiment_name, 0.0)
                    + entry.actual_cost
                )

        return {
            "by_vendor": by_vendor,
            "by_experiment": by_experiment,
            "total_spent": self.total_spent,
        }

    def to_json(self) -> str:
        """Serialize the ledger to a JSON string.

        Returns
        -------
        str
            JSON string representation of the cost ledger.
        """
        import json

        entries = []
        for entry in self._ledger:
            entries.append({
                "timestamp": entry.timestamp,
                "device_key": entry.device_key,
                "experiment_name": entry.experiment_name,
                "n_shots": entry.n_shots,
                "n_tasks": entry.n_tasks,
                "estimated_cost": entry.estimated_cost,
                "actual_cost": entry.actual_cost,
            })

        return json.dumps(entries, indent=2)


# ---------------------------------------------------------------------------
# Circuit Builder
# ---------------------------------------------------------------------------


class CircuitBuilder:
    """Factory for quantum circuit construction.

    Provides static methods to build PennyLane circuits for:
    - Variational Quantum Classifier (VQC)
    - Quantum kernel (ZZFeatureMap-style fidelity kernel for QSVC)
    - Hybrid quantum neural network layer (TorchLayer)

    All methods import PennyLane and torch inside the function body so that
    the module can be imported even when those packages are not installed.
    """

    _VALID_ENCODINGS = ("angle", "amplitude")
    _VALID_ANSATZES = ("strongly_entangling",)
    _VALID_ENTANGLEMENTS = ("linear", "full", "circular")

    @staticmethod
    def vqc_circuit(
        n_qubits: int,
        n_layers: int = 3,
        encoding: str = "angle",
        ansatz: str = "strongly_entangling",
    ) -> tuple:
        """Return (qnode_fn, weight_shapes) for a Variational Quantum Classifier.

        Parameters
        ----------
        n_qubits : int
            Number of qubits (must be >= 2).
        n_layers : int
            Number of variational layers.
        encoding : str
            Feature encoding strategy: "angle" or "amplitude".
        ansatz : str
            Variational ansatz: "strongly_entangling".

        Returns
        -------
        tuple[callable, dict]
            (qnode_fn, weight_shapes) where qnode_fn has signature
            fn(weights, x) -> float in [-1, 1], and weight_shapes is a dict
            mapping parameter names to their shapes.

        Raises
        ------
        ValueError
            If n_qubits < 2, or encoding/ansatz is not a valid option.
        """
        if n_qubits < 2:
            raise ValueError(
                f"n_qubits must be >= 2, got {n_qubits}"
            )
        if encoding not in CircuitBuilder._VALID_ENCODINGS:
            raise ValueError(
                f"Invalid encoding '{encoding}'. "
                f"Valid options: {CircuitBuilder._VALID_ENCODINGS}"
            )
        if ansatz not in CircuitBuilder._VALID_ANSATZES:
            raise ValueError(
                f"Invalid ansatz '{ansatz}'. "
                f"Valid options: {CircuitBuilder._VALID_ANSATZES}"
            )

        import pennylane as qml

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev)
        def circuit(weights, x):
            # Encoding
            if encoding == "angle":
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            elif encoding == "amplitude":
                qml.AmplitudeEmbedding(
                    x, wires=range(n_qubits), normalize=True, pad_with=0.0
                )

            # Ansatz
            if ansatz == "strongly_entangling":
                qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

            return qml.expval(qml.PauliZ(0))

        # Weight shapes for strongly_entangling ansatz
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        return (circuit, weight_shapes)

    @staticmethod
    def kernel_circuit(
        n_qubits: int,
        reps: int = 2,
        entanglement: str = "linear",
    ) -> callable:
        """Return a kernel function k(x1, x2) -> float.

        Uses ZZFeatureMap-style encoding with configurable entanglement.
        The kernel value is |<0|U†(x2)U(x1)|0>|² (fidelity), computed as
        the probability of measuring the all-zeros state.

        Parameters
        ----------
        n_qubits : int
            Number of qubits (must be >= 2).
        reps : int
            Number of repetitions of the feature map encoding.
        entanglement : str
            Entanglement pattern: "linear", "full", or "circular".

        Returns
        -------
        callable
            A function k(x1, x2) -> float that computes the fidelity kernel.

        Raises
        ------
        ValueError
            If n_qubits < 2 or entanglement is not a valid option.
        """
        if n_qubits < 2:
            raise ValueError(
                f"n_qubits must be >= 2, got {n_qubits}"
            )
        if entanglement not in CircuitBuilder._VALID_ENTANGLEMENTS:
            raise ValueError(
                f"Invalid entanglement '{entanglement}'. "
                f"Valid options: {CircuitBuilder._VALID_ENTANGLEMENTS}"
            )

        import pennylane as qml

        def _get_entanglement_pairs(n_qubits: int, entanglement: str):
            """Return list of (i, j) qubit pairs for entanglement."""
            if entanglement == "linear":
                return [(i, i + 1) for i in range(n_qubits - 1)]
            elif entanglement == "full":
                return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
            elif entanglement == "circular":
                pairs = [(i, i + 1) for i in range(n_qubits - 1)]
                pairs.append((n_qubits - 1, 0))
                return pairs
            return []

        dev = qml.device("default.qubit", wires=n_qubits)
        pairs = _get_entanglement_pairs(n_qubits, entanglement)

        @qml.qnode(dev)
        def _kernel_circuit(x1, x2):
            # Encode x1 (U(x1))
            for _rep in range(reps):
                for i in range(n_qubits):
                    qml.Hadamard(wires=i)
                    qml.RZ(2.0 * x1[i], wires=i)
                for i, j in pairs:
                    qml.CNOT(wires=[i, j])
                    qml.RZ(
                        2.0 * (np.pi - x1[i]) * (np.pi - x1[j]),
                        wires=j,
                    )
                    qml.CNOT(wires=[i, j])

            # Encode x2† (adjoint of U(x2))
            for _rep in reversed(range(reps)):
                for i, j in reversed(pairs):
                    qml.CNOT(wires=[i, j])
                    qml.RZ(
                        -2.0 * (np.pi - x2[i]) * (np.pi - x2[j]),
                        wires=j,
                    )
                    qml.CNOT(wires=[i, j])
                for i in reversed(range(n_qubits)):
                    qml.RZ(-2.0 * x2[i], wires=i)
                    qml.Hadamard(wires=i)

            # Measure probability of |0...0⟩
            return qml.probs(wires=range(n_qubits))

        def kernel_fn(x1, x2) -> float:
            """Compute fidelity kernel value between two feature vectors.

            Parameters
            ----------
            x1 : array-like
                First feature vector of length n_qubits.
            x2 : array-like
                Second feature vector of length n_qubits.

            Returns
            -------
            float
                Kernel value in [0, 1] — probability of all-zeros state.
            """
            probs = _kernel_circuit(
                np.asarray(x1, dtype=float),
                np.asarray(x2, dtype=float),
            )
            # The kernel value is the probability of the all-zeros state
            return float(probs[0])

        return kernel_fn

    @staticmethod
    def hybrid_qnn_layer(
        n_qubits: int,
        n_layers: int = 2,
        device_key: str = "local",
    ):
        """Return a PennyLane TorchLayer for hybrid quantum-classical models.

        Creates a variational quantum circuit with ZZ-style feature map encoding
        followed by StronglyEntanglingLayers, wrapped as a PyTorch-compatible layer.

        Parameters
        ----------
        n_qubits : int
            Number of qubits (must be >= 2).
        n_layers : int
            Number of variational layers in the ansatz.
        device_key : str
            Device key for get_pennylane_device (default "local").

        Returns
        -------
        qml.qnn.TorchLayer
            A PyTorch-compatible quantum layer.

        Raises
        ------
        ValueError
            If n_qubits < 2.
        """
        if n_qubits < 2:
            raise ValueError(
                f"n_qubits must be >= 2, got {n_qubits}"
            )

        import pennylane as qml
        import torch  # noqa: F401 — needed for TorchLayer

        # Use default.qubit for local simulation (no Braket plugin needed),
        # fall back to get_pennylane_device for remote backends.
        if device_key == "local":
            dev = qml.device("default.qubit", wires=n_qubits)
        else:
            dev = get_pennylane_device(
                device_key=device_key,
                n_qubits=n_qubits,
                shots=None,
            )

        @qml.qnode(dev, interface="torch")
        def hybrid_qnn(inputs, weights):
            """Variational circuit for TorchLayer integration.

            Parameters
            ----------
            inputs : tensor
                Input features of shape (..., n_qubits) from classical
                reduction layer. Supports batched inputs.
            weights : tensor
                Trainable weights of shape (n_layers, n_qubits, 3).
            """
            # ZZ-style feature map encoding
            for i in range(n_qubits):
                qml.Hadamard(wires=i)
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Z")
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                qml.RZ(inputs[..., i] * inputs[..., i + 1], wires=i + 1)
                qml.CNOT(wires=[i, i + 1])

            # Variational ansatz
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

            return qml.expval(qml.PauliZ(0))

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        qlayer = qml.qnn.TorchLayer(hybrid_qnn, weight_shapes)

        return qlayer


# ---------------------------------------------------------------------------
# Kernel Evaluator
# ---------------------------------------------------------------------------


class KernelEvaluator:
    """Compute quantum kernel matrices for QSVC.

    Uses CircuitBuilder.kernel_circuit() to obtain a fidelity-based kernel
    function, then evaluates it pairwise to construct the Gram matrix.

    Parameters
    ----------
    circuit_builder : CircuitBuilder
        CircuitBuilder instance used to construct the kernel circuit.
    n_qubits : int
        Number of qubits for the kernel circuit (default 6).
    reps : int
        Number of repetitions of the ZZFeatureMap encoding (default 2).
    device_key : str
        Device key for the PennyLane backend (default "local").
    shots : int | None
        Number of shots for circuit execution. None = analytic simulation.
    """

    def __init__(
        self,
        circuit_builder: CircuitBuilder,
        n_qubits: int = 6,
        reps: int = 2,
        device_key: str = "local",
        shots: int | None = None,
    ) -> None:
        self.circuit_builder = circuit_builder
        self.n_qubits = n_qubits
        self.reps = reps
        self.device_key = device_key
        self.shots = shots
        # Build the kernel function once at init
        self._kernel_fn = self.circuit_builder.kernel_circuit(
            n_qubits=self.n_qubits,
            reps=self.reps,
        )

    def compute_kernel_matrix(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray | None = None,
        timeout_seconds: float | None = None,
    ) -> np.ndarray:
        """Compute the kernel matrix K[i,j] = k(x_i, x_j).

        If X_test is None, computes the square kernel matrix for X_train
        with shape (n, n). If X_test is provided, computes the rectangular
        matrix K[i,j] = k(X_test[i], X_train[j]) with shape (n_test, n_train).

        Parameters
        ----------
        X_train : np.ndarray
            Training feature matrix of shape (n_train, n_features).
        X_test : np.ndarray | None
            Test feature matrix of shape (n_test, n_features). If None,
            computes the square kernel matrix for X_train.
        timeout_seconds : float | None
            Maximum allowed computation time in seconds. If None, no timeout.

        Returns
        -------
        np.ndarray
            Kernel matrix of shape (n, n) or (n_test, n_train).

        Raises
        ------
        ValueError
            If X_train has fewer than 2 samples.
        TimeoutError
            If computation exceeds timeout_seconds.
        """
        X_train = np.asarray(X_train, dtype=float)

        if X_train.shape[0] < 2:
            raise ValueError("Input array must have at least 2 samples")

        start_time = time.perf_counter() if timeout_seconds is not None else None

        if X_test is None:
            # Square kernel matrix: K[i,j] = k(X_train[i], X_train[j])
            n = X_train.shape[0]
            K = np.zeros((n, n))

            for i in range(n):
                for j in range(i, n):
                    K[i, j] = self._kernel_fn(X_train[i], X_train[j])
                    K[j, i] = K[i, j]

                # Check timeout after each row is completed
                if start_time is not None:
                    elapsed = time.perf_counter() - start_time
                    if elapsed > timeout_seconds:
                        raise TimeoutError(
                            f"Kernel matrix computation timed out after "
                            f"{i + 1}/{n} rows completed "
                            f"({elapsed:.1f}s > {timeout_seconds}s)"
                        )

            return K
        else:
            # Rectangular kernel matrix: K[i,j] = k(X_test[i], X_train[j])
            X_test = np.asarray(X_test, dtype=float)
            n_test = X_test.shape[0]
            n_train = X_train.shape[0]
            K = np.zeros((n_test, n_train))

            for i in range(n_test):
                for j in range(n_train):
                    K[i, j] = self._kernel_fn(X_test[i], X_train[j])

                # Check timeout after each row is completed
                if start_time is not None:
                    elapsed = time.perf_counter() - start_time
                    if elapsed > timeout_seconds:
                        raise TimeoutError(
                            f"Kernel matrix computation timed out after "
                            f"{i + 1}/{n_test} rows completed "
                            f"({elapsed:.1f}s > {timeout_seconds}s)"
                        )

            return K

    def ensure_psd(self, K: np.ndarray) -> np.ndarray:
        """Project kernel matrix to nearest positive semi-definite matrix.

        Uses eigendecomposition to clip negative eigenvalues to zero and
        reconstruct the matrix. This is a simple noise mitigation technique
        for kernel matrices that may have small negative eigenvalues due to
        shot noise or numerical errors.

        Parameters
        ----------
        K : np.ndarray
            Kernel matrix of shape (n, n).

        Returns
        -------
        np.ndarray
            Nearest PSD matrix of the same shape.
        """
        K = np.asarray(K, dtype=float)
        # Compute eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(K)
        # Clip negative eigenvalues to 0
        eigenvalues = np.maximum(eigenvalues, 0.0)
        # Reconstruct the matrix
        K_psd = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        return K_psd


# ---------------------------------------------------------------------------
# Scaling Analyzer
# ---------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)


class ScalingAnalyzer:
    """Run VQC at varying qubit counts and dataset sizes.

    Orchestrates scaling experiments to measure how classification accuracy
    and training time change as qubit count and dataset size vary. Also
    provides classical baselines (SVM, MLP) for comparison.

    Parameters
    ----------
    qubit_range : list[int]
        List of qubit counts to test (default [4, 6, 8, 10]).
    size_range : list[int]
        List of training set sizes to test (default [100, 250, 500, 1000, 2000]).
    n_layers : int
        Number of variational layers for VQC (default 3).
    epochs : int
        Number of training epochs (default 30).
    batch_size : int
        Mini-batch size for VQC training (default 25).
    random_seed : int
        Random seed for reproducibility (default 42).
    """

    def __init__(
        self,
        qubit_range: list[int] | None = None,
        size_range: list[int] | None = None,
        n_layers: int = 3,
        epochs: int = 30,
        batch_size: int = 25,
        random_seed: int = 42,
    ) -> None:
        self.qubit_range = qubit_range if qubit_range is not None else [4, 6, 8, 10]
        self.size_range = size_range if size_range is not None else [100, 250, 500, 1000, 2000]
        self.n_layers = n_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_seed = random_seed

    def _train_vqc(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        n_qubits: int,
    ) -> ScalingResult:
        """Train a VQC and evaluate on test set.

        Parameters
        ----------
        X_train : np.ndarray
            Training features, already PCA-reduced and scaled to [0, π].
        y_train : np.ndarray
            Training labels in {-1, +1}.
        X_test : np.ndarray
            Test features, already PCA-reduced and scaled to [0, π].
        y_test : np.ndarray
            Test labels in {-1, +1}.
        n_qubits : int
            Number of qubits for the VQC circuit.

        Returns
        -------
        ScalingResult
            Result containing metrics and timing.
        """
        import pennylane as qml
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        # Build VQC circuit
        circuit, weight_shapes = CircuitBuilder.vqc_circuit(
            n_qubits=n_qubits,
            n_layers=self.n_layers,
            encoding="angle",
            ansatz="strongly_entangling",
        )

        # Initialize weights
        rng = np.random.default_rng(self.random_seed)
        weights = rng.uniform(
            -np.pi, np.pi,
            size=weight_shapes["weights"],
        )

        # Optimizer
        opt = qml.NesterovMomentumOptimizer(stepsize=0.1)

        # Training loop
        train_start = time.perf_counter()

        for epoch in range(self.epochs):
            # Mini-batch sampling
            batch_indices = rng.choice(
                len(y_train),
                size=min(self.batch_size, len(y_train)),
                replace=False,
            )
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            # Define cost function for this batch
            def cost_fn(w):
                predictions = np.array([circuit(w, x) for x in X_batch])
                loss = np.mean((predictions - y_batch) ** 2)
                return loss

            weights = opt.step(cost_fn, weights)

        train_time = time.perf_counter() - train_start

        # Evaluate on test set
        predictions_raw = np.array([circuit(weights, x) for x in X_test])
        predictions = np.sign(predictions_raw)
        # Handle zero predictions (classify as +1)
        predictions[predictions == 0] = 1.0

        # Convert back to {0, 1} for sklearn metrics
        y_test_binary = ((y_test + 1) / 2).astype(int)
        pred_binary = ((predictions + 1) / 2).astype(int)

        accuracy = accuracy_score(y_test_binary, pred_binary)
        precision = precision_score(y_test_binary, pred_binary, zero_division=0)
        recall = recall_score(y_test_binary, pred_binary, zero_division=0)
        f1 = f1_score(y_test_binary, pred_binary, zero_division=0)

        return ScalingResult(
            n_qubits=n_qubits,
            train_size=len(y_train),
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            train_time_seconds=train_time,
            pca_variance_explained=0.0,  # Will be set by caller
        )

    def run_qubit_scaling(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        fixed_train_size: int = 500,
    ) -> list[ScalingResult]:
        """Train VQC for each qubit count, holding dataset size constant.

        For each n_qubits in qubit_range:
        1. Subsample X_train/y_train to fixed_train_size
        2. Apply PCA(n_components=n_qubits) to reduce features
        3. Scale to [0, π] using MinMaxScaler
        4. Train VQC using CircuitBuilder.vqc_circuit() with NesterovMomentumOptimizer
        5. Evaluate accuracy, precision, recall, f1 on test set

        Parameters
        ----------
        X_train : np.ndarray
            Full training feature matrix.
        y_train : np.ndarray
            Full training label vector (binary: 0/1).
        X_test : np.ndarray
            Full test feature matrix.
        y_test : np.ndarray
            Full test label vector (binary: 0/1).
        fixed_train_size : int
            Number of training samples to use (default 500).

        Returns
        -------
        list[ScalingResult]
            One result per qubit count in self.qubit_range.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler

        results = []

        # Subsample training data
        actual_train_size = fixed_train_size
        if fixed_train_size > len(y_train):
            logger.warning(
                f"Requested train_size={fixed_train_size} exceeds available "
                f"data ({len(y_train)}). Using max available."
            )
            actual_train_size = len(y_train)

        X_sub, y_sub = subsample_data(
            X_train, y_train, actual_train_size, random_state=self.random_seed
        )

        for n_qubits in self.qubit_range:
            # PCA reduction
            pca = PCA(n_components=n_qubits, random_state=self.random_seed)
            X_train_pca = pca.fit_transform(X_sub)
            X_test_pca = pca.transform(X_test)
            pca_variance = float(np.sum(pca.explained_variance_ratio_))

            # Scale to [0, π]
            scaler = MinMaxScaler(feature_range=(0, np.pi))
            X_train_scaled = scaler.fit_transform(X_train_pca)
            X_test_scaled = scaler.transform(X_test_pca)

            # Convert labels to {-1, +1}
            y_train_qc = 2 * y_sub.astype(float) - 1
            y_test_qc = 2 * y_test.astype(float) - 1

            # Train and evaluate
            result = self._train_vqc(
                X_train_scaled, y_train_qc,
                X_test_scaled, y_test_qc,
                n_qubits=n_qubits,
            )
            # Update PCA variance
            result = ScalingResult(
                n_qubits=result.n_qubits,
                train_size=result.train_size,
                accuracy=result.accuracy,
                precision=result.precision,
                recall=result.recall,
                f1=result.f1,
                train_time_seconds=result.train_time_seconds,
                pca_variance_explained=pca_variance,
            )
            results.append(result)

        return results

    def run_size_scaling(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        fixed_n_qubits: int = 6,
    ) -> list[ScalingResult]:
        """Train VQC for each dataset size, holding qubit count constant.

        For each size in size_range:
        1. Subsample to that size
        2. Apply PCA(n_components=fixed_n_qubits)
        3. Scale to [0, π]
        4. Train VQC
        5. Evaluate

        Parameters
        ----------
        X_train : np.ndarray
            Full training feature matrix.
        y_train : np.ndarray
            Full training label vector (binary: 0/1).
        X_test : np.ndarray
            Full test feature matrix.
        y_test : np.ndarray
            Full test label vector (binary: 0/1).
        fixed_n_qubits : int
            Number of qubits to use (default 6).

        Returns
        -------
        list[ScalingResult]
            One result per size in self.size_range.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler

        results = []

        for size in self.size_range:
            # Handle dataset too small
            actual_size = size
            if size > len(y_train):
                logger.warning(
                    f"Requested size={size} exceeds available "
                    f"data ({len(y_train)}). Using max available."
                )
                actual_size = len(y_train)

            # Subsample
            X_sub, y_sub = subsample_data(
                X_train, y_train, actual_size, random_state=self.random_seed
            )

            # PCA reduction
            pca = PCA(n_components=fixed_n_qubits, random_state=self.random_seed)
            X_train_pca = pca.fit_transform(X_sub)
            X_test_pca = pca.transform(X_test)
            pca_variance = float(np.sum(pca.explained_variance_ratio_))

            # Scale to [0, π]
            scaler = MinMaxScaler(feature_range=(0, np.pi))
            X_train_scaled = scaler.fit_transform(X_train_pca)
            X_test_scaled = scaler.transform(X_test_pca)

            # Convert labels to {-1, +1}
            y_train_qc = 2 * y_sub.astype(float) - 1
            y_test_qc = 2 * y_test.astype(float) - 1

            # Train and evaluate
            result = self._train_vqc(
                X_train_scaled, y_train_qc,
                X_test_scaled, y_test_qc,
                n_qubits=fixed_n_qubits,
            )
            # Update PCA variance and train_size
            result = ScalingResult(
                n_qubits=result.n_qubits,
                train_size=actual_size,
                accuracy=result.accuracy,
                precision=result.precision,
                recall=result.recall,
                f1=result.f1,
                train_time_seconds=result.train_time_seconds,
                pca_variance_explained=pca_variance,
            )
            results.append(result)

        return results

    def run_classical_baselines(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        sizes: list[int] | None = None,
    ) -> dict[str, list[ScalingResult]]:
        """Train SVM and MLP at each dataset size for comparison.

        For each size in sizes (default self.size_range):
        1. Subsample to that size
        2. Train SVM(kernel='rbf', C=100, gamma='auto')
        3. Train MLP(hidden_layer_sizes=(128, 64))
        4. Evaluate both on test set

        Parameters
        ----------
        X_train : np.ndarray
            Full training feature matrix.
        y_train : np.ndarray
            Full training label vector (binary: 0/1).
        X_test : np.ndarray
            Full test feature matrix.
        y_test : np.ndarray
            Full test label vector (binary: 0/1).
        sizes : list[int] | None
            List of training sizes to evaluate. Defaults to self.size_range.

        Returns
        -------
        dict[str, list[ScalingResult]]
            Dictionary with keys "svm" and "mlp", each containing a list
            of ScalingResult objects (one per size).
        """
        from sklearn.svm import SVC
        from sklearn.neural_network import MLPClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        if sizes is None:
            sizes = self.size_range

        svm_results = []
        mlp_results = []

        for size in sizes:
            # Handle dataset too small
            actual_size = size
            if size > len(y_train):
                logger.warning(
                    f"Requested size={size} exceeds available "
                    f"data ({len(y_train)}). Using max available."
                )
                actual_size = len(y_train)

            # Subsample
            X_sub, y_sub = subsample_data(
                X_train, y_train, actual_size, random_state=self.random_seed
            )

            # --- SVM ---
            svm = SVC(kernel='rbf', C=100, gamma='auto', random_state=self.random_seed)
            svm_start = time.perf_counter()
            svm.fit(X_sub, y_sub)
            svm_time = time.perf_counter() - svm_start

            svm_pred = svm.predict(X_test)
            svm_results.append(ScalingResult(
                n_qubits=0,
                train_size=actual_size,
                accuracy=accuracy_score(y_test, svm_pred),
                precision=precision_score(y_test, svm_pred, zero_division=0),
                recall=recall_score(y_test, svm_pred, zero_division=0),
                f1=f1_score(y_test, svm_pred, zero_division=0),
                train_time_seconds=svm_time,
                pca_variance_explained=0.0,
            ))

            # --- MLP ---
            mlp = MLPClassifier(
                hidden_layer_sizes=(128, 64),
                random_state=self.random_seed,
                max_iter=300,
            )
            mlp_start = time.perf_counter()
            mlp.fit(X_sub, y_sub)
            mlp_time = time.perf_counter() - mlp_start

            mlp_pred = mlp.predict(X_test)
            mlp_results.append(ScalingResult(
                n_qubits=0,
                train_size=actual_size,
                accuracy=accuracy_score(y_test, mlp_pred),
                precision=precision_score(y_test, mlp_pred, zero_division=0),
                recall=recall_score(y_test, mlp_pred, zero_division=0),
                f1=f1_score(y_test, mlp_pred, zero_division=0),
                train_time_seconds=mlp_time,
                pca_variance_explained=0.0,
            ))

        return {"svm": svm_results, "mlp": mlp_results}

    def plot_results(
        self,
        qubit_results: list[ScalingResult],
        size_results: list[ScalingResult],
        classical_results: dict[str, list[ScalingResult]],
        save_dir: str = "figures",
    ) -> None:
        """Generate accuracy vs. qubits and accuracy vs. size plots.

        Produces two matplotlib figures:
        1. "Accuracy vs. Qubit Count" — line plot of VQC accuracy
        2. "Accuracy vs. Dataset Size" — line plot with VQC, SVM, MLP curves

        Parameters
        ----------
        qubit_results : list[ScalingResult]
            Results from run_qubit_scaling().
        size_results : list[ScalingResult]
            Results from run_size_scaling().
        classical_results : dict[str, list[ScalingResult]]
            Results from run_classical_baselines().
        save_dir : str
            Directory to save PNG figures (default "figures").
        """
        import matplotlib.pyplot as plt

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # --- Plot 1: Accuracy vs. Qubit Count ---
        fig, ax = plt.subplots(figsize=(8, 5))
        qubits = [r.n_qubits for r in qubit_results]
        accuracies = [r.accuracy for r in qubit_results]

        ax.plot(qubits, accuracies, 'o-', color='tab:blue', linewidth=2, markersize=8, label='VQC')
        ax.set_xlabel('Number of Qubits')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy vs. Qubit Count')
        ax.set_xticks(qubits)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

        fig.tight_layout()
        fig.savefig(save_path / "accuracy_vs_qubits.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # --- Plot 2: Accuracy vs. Dataset Size ---
        fig, ax = plt.subplots(figsize=(8, 5))

        # VQC curve
        vqc_sizes = [r.train_size for r in size_results]
        vqc_acc = [r.accuracy for r in size_results]
        ax.plot(vqc_sizes, vqc_acc, 'o-', color='tab:blue', linewidth=2, markersize=8, label='VQC')

        # SVM curve
        if "svm" in classical_results:
            svm_sizes = [r.train_size for r in classical_results["svm"]]
            svm_acc = [r.accuracy for r in classical_results["svm"]]
            ax.plot(svm_sizes, svm_acc, 's-', color='tab:orange', linewidth=2, markersize=8, label='SVM')

        # MLP curve
        if "mlp" in classical_results:
            mlp_sizes = [r.train_size for r in classical_results["mlp"]]
            mlp_acc = [r.accuracy for r in classical_results["mlp"]]
            ax.plot(mlp_sizes, mlp_acc, '^-', color='tab:green', linewidth=2, markersize=8, label='MLP')

        ax.set_xlabel('Training Dataset Size')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy vs. Dataset Size')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)

        fig.tight_layout()
        fig.savefig(save_path / "accuracy_vs_size.png", dpi=150, bbox_inches='tight')
        plt.close(fig)


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    """Orchestrate fair benchmarking across quantum and classical models.

    Provides a unified interface for data preparation, VQC inference on
    multiple backends, classical baseline evaluation, confidence interval
    computation, and report generation.

    Parameters
    ----------
    registry : QPURegistry
        Registry instance for device metadata and availability checks.
    cost_manager : CostManager
        Cost manager for budget tracking and approval.
    random_seed : int
        Random seed for reproducibility (default 42).
    n_seeds : int
        Number of seeds for confidence interval computation (default 5).
    test_subset_size : int
        Number of test samples for QPU inference (default 50).
    """

    def __init__(
        self,
        registry: QPURegistry,
        cost_manager: CostManager,
        random_seed: int = 42,
        n_seeds: int = 5,
        test_subset_size: int = 50,
    ) -> None:
        self.registry = registry
        self.cost_manager = cost_manager
        self.random_seed = random_seed
        self.n_seeds = n_seeds
        self.test_subset_size = test_subset_size

    def prepare_data(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        n_qubits: int = 6,
        train_size: int = 500,
        test_size: int = 200,
    ) -> dict[str, np.ndarray]:
        """Apply PCA + scaling with fixed seed. Returns standardized splits.

        Steps:
        1. Subsample X_train/y_train to train_size using self.random_seed
        2. Subsample X_test/y_test to test_size using self.random_seed
        3. Apply PCA(n_components=n_qubits)
        4. Scale to [0, π] using MinMaxScaler

        Parameters
        ----------
        X_train : np.ndarray
            Full training feature matrix.
        y_train : np.ndarray
            Full training label vector.
        X_test : np.ndarray
            Full test feature matrix.
        y_test : np.ndarray
            Full test label vector.
        n_qubits : int
            Number of PCA components / qubits (default 6).
        train_size : int
            Number of training samples to subsample (default 500).
        test_size : int
            Number of test samples to subsample (default 200).

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary with keys: "X_train", "X_test", "y_train", "y_test",
            "pca_variance".
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import MinMaxScaler

        # Subsample
        X_tr, y_tr = subsample_data(X_train, y_train, train_size, random_state=self.random_seed)
        X_te, y_te = subsample_data(X_test, y_test, test_size, random_state=self.random_seed)

        # PCA
        pca = PCA(n_components=n_qubits, random_state=self.random_seed)
        X_tr_pca = pca.fit_transform(X_tr)
        X_te_pca = pca.transform(X_te)
        pca_variance = float(np.sum(pca.explained_variance_ratio_))

        # Scale to [0, π]
        scaler = MinMaxScaler(feature_range=(0, np.pi))
        X_tr_scaled = scaler.fit_transform(X_tr_pca)
        X_te_scaled = scaler.transform(X_te_pca)

        return {
            "X_train": X_tr_scaled,
            "X_test": X_te_scaled,
            "y_train": y_tr,
            "y_test": y_te,
            "pca_variance": np.array([pca_variance]),
        }

    def run_vqc_inference(
        self,
        weights: np.ndarray,
        X_test: np.ndarray,
        device_key: str,
        n_qubits: int = 6,
        shots: int = 1000,
    ) -> BenchmarkResult:
        """Run trained VQC on a specific backend. Records metrics + cost.

        Builds a VQC circuit, creates a qnode on the specified device,
        runs inference on X_test, and returns a BenchmarkResult with
        timing and classification metrics.

        Parameters
        ----------
        weights : np.ndarray
            Trained VQC weights of shape (n_layers, n_qubits, 3).
        X_test : np.ndarray
            Test feature matrix of shape (n_samples, n_qubits).
        device_key : str
            Device key (e.g., "local", "ionq_forte").
        n_qubits : int
            Number of qubits (default 6).
        shots : int
            Number of shots per circuit execution (default 1000).

        Returns
        -------
        BenchmarkResult
            Result containing accuracy, timing, and cost information.
        """
        import pennylane as qml
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        # Build VQC circuit
        n_layers = weights.shape[0] if weights.ndim >= 2 else 3

        # Create device
        if device_key == "local":
            dev = qml.device("default.qubit", wires=n_qubits)
        else:
            dev = get_pennylane_device(
                device_key=device_key,
                n_qubits=n_qubits,
                shots=shots,
            )

        @qml.qnode(dev)
        def circuit(w, x):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(w, wires=range(n_qubits))
            return qml.expval(qml.PauliZ(0))

        # Run inference with timing
        with Timer() as timer:
            predictions_raw = np.array([float(circuit(weights, x)) for x in X_test])

        # Classify with sign
        predictions = np.sign(predictions_raw)
        predictions[predictions == 0] = 1.0

        # Compute cost
        total_cost = 0.0
        if device_key != "local":
            try:
                device_meta = self.registry.get_device(device_key)
                total_cost = (
                    device_meta.cost_per_task * len(X_test)
                    + device_meta.cost_per_shot * shots * len(X_test)
                )
            except KeyError:
                pass

        return BenchmarkResult(
            model_name="VQC",
            backend=device_key,
            n_qubits=n_qubits,
            circuit_depth=n_layers * 2,  # Approximate depth
            test_size=len(X_test),
            accuracy=0.0,  # Caller should compute if y_test available
            inference_time_seconds=timer.elapsed,
            total_cost_usd=total_cost,
            shots_used=shots * len(X_test) if device_key != "local" else 0,
            hyperparameters={
                "n_layers": n_layers,
                "n_qubits": n_qubits,
                "shots": shots,
                "device_key": device_key,
            },
            extra={"predictions": predictions.tolist()},
        )

    def run_multi_vendor(
        self,
        weights: np.ndarray,
        X_test: np.ndarray,
        n_qubits: int = 6,
        devices: list[str] | None = None,
    ) -> list[BenchmarkResult]:
        """Run inference on all available QPUs. Skips unavailable devices.

        For each device:
        1. Check availability via registry
        2. Check cost approval via cost_manager
        3. Run inference via run_vqc_inference
        4. Collect results, continue on failure

        Parameters
        ----------
        weights : np.ndarray
            Trained VQC weights.
        X_test : np.ndarray
            Test feature matrix.
        n_qubits : int
            Number of qubits (default 6).
        devices : list[str] | None
            List of device keys to run on. If None, uses all QPU keys
            from registry: ["ionq_forte", "rigetti_ankaa3", "iqm_garnet"].

        Returns
        -------
        list[BenchmarkResult]
            Results for each successfully executed backend.
        """
        if devices is None:
            devices = ["ionq_forte", "rigetti_ankaa3", "iqm_garnet"]

        results = []

        for device_key in devices:
            # Check availability
            available, status_msg = self.registry.check_availability(device_key)
            if not available:
                logger.warning(
                    f"Device '{device_key}' unavailable: {status_msg}. Skipping."
                )
                continue

            # Check cost approval
            try:
                device_meta = self.registry.get_device(device_key)
                n_tasks = len(X_test)
                shots = device_meta.recommended_shots
                approved = self.cost_manager.request_approval(
                    device_key=device_key,
                    n_shots=shots,
                    n_tasks=n_tasks,
                    experiment_name=f"vqc_inference_{device_key}",
                    registry=self.registry,
                )
                if not approved:
                    logger.warning(
                        f"Cost approval denied for '{device_key}'. Skipping."
                    )
                    continue
            except BudgetExceededError as e:
                logger.warning(
                    f"Budget exceeded for '{device_key}': {e}. Skipping."
                )
                continue
            except KeyError:
                logger.warning(
                    f"Unknown device key '{device_key}'. Skipping."
                )
                continue

            # Run inference
            try:
                result = self.run_vqc_inference(
                    weights=weights,
                    X_test=X_test,
                    device_key=device_key,
                    n_qubits=n_qubits,
                    shots=shots,
                )
                results.append(result)
            except Exception as e:
                logger.warning(
                    f"Inference failed on '{device_key}': {e}. Continuing."
                )
                continue

        return results

    def run_classical_baselines(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> list[BenchmarkResult]:
        """Train and evaluate SVM + MLP on the same subset.

        Trains:
        - SVM with kernel='rbf', C=100, gamma='auto'
        - MLP with hidden_layer_sizes=(128, 64)

        Parameters
        ----------
        X_train : np.ndarray
            Training feature matrix.
        y_train : np.ndarray
            Training label vector.
        X_test : np.ndarray
            Test feature matrix.
        y_test : np.ndarray
            Test label vector.

        Returns
        -------
        list[BenchmarkResult]
            List of 2 BenchmarkResult objects (SVM, MLP).
        """
        from sklearn.svm import SVC
        from sklearn.neural_network import MLPClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        results = []

        # --- SVM ---
        svm = SVC(kernel='rbf', C=100, gamma='auto', random_state=self.random_seed)
        with Timer() as svm_timer:
            svm.fit(X_train, y_train)
        svm_pred = svm.predict(X_test)

        results.append(BenchmarkResult(
            model_name="SVM (RBF)",
            backend="classical",
            train_size=len(y_train),
            test_size=len(y_test),
            accuracy=float(accuracy_score(y_test, svm_pred)),
            precision=float(precision_score(y_test, svm_pred, zero_division=0)),
            recall=float(recall_score(y_test, svm_pred, zero_division=0)),
            f1=float(f1_score(y_test, svm_pred, zero_division=0)),
            train_time_seconds=svm_timer.elapsed,
            hyperparameters={"kernel": "rbf", "C": 100, "gamma": "auto"},
        ))

        # --- MLP ---
        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            random_state=self.random_seed,
            max_iter=300,
        )
        with Timer() as mlp_timer:
            mlp.fit(X_train, y_train)
        mlp_pred = mlp.predict(X_test)

        results.append(BenchmarkResult(
            model_name="MLP",
            backend="classical",
            train_size=len(y_train),
            test_size=len(y_test),
            accuracy=float(accuracy_score(y_test, mlp_pred)),
            precision=float(precision_score(y_test, mlp_pred, zero_division=0)),
            recall=float(recall_score(y_test, mlp_pred, zero_division=0)),
            f1=float(f1_score(y_test, mlp_pred, zero_division=0)),
            train_time_seconds=mlp_timer.elapsed,
            hyperparameters={
                "hidden_layer_sizes": (128, 64),
                "max_iter": 300,
            },
        ))

        return results

    def compute_confidence_intervals(
        self,
        model_fn: callable,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, tuple[float, float]]:
        """Run model_fn with n_seeds different random seeds.

        Calls model_fn(random_seed) for each seed in range(self.n_seeds),
        collects the returned metric dicts, and computes mean and std
        (ddof=1) for each metric.

        Parameters
        ----------
        model_fn : callable
            Function with signature model_fn(random_seed: int) -> dict[str, float].
            The returned dict should have keys like "accuracy", "precision",
            "recall", "f1".
        X_train : np.ndarray
            Training feature matrix (passed for context, not used directly).
        y_train : np.ndarray
            Training label vector (passed for context, not used directly).
        X_test : np.ndarray
            Test feature matrix (passed for context, not used directly).
        y_test : np.ndarray
            Test label vector (passed for context, not used directly).

        Returns
        -------
        dict[str, tuple[float, float]]
            Dictionary mapping metric names to (mean, std) tuples.
        """
        all_metrics: dict[str, list[float]] = {}

        for seed in range(self.n_seeds):
            metrics = model_fn(seed)
            for key, value in metrics.items():
                if key not in all_metrics:
                    all_metrics[key] = []
                all_metrics[key].append(value)

        # Compute mean and std for each metric
        result = {}
        for key, values in all_metrics.items():
            arr = np.array(values)
            result[key] = (float(np.mean(arr)), float(np.std(arr, ddof=1)))

        return result

    def generate_report(
        self,
        results: list[BenchmarkResult],
        save_path: str = "models/benchmark_report.json",
    ) -> dict:
        """Produce final comparison table and save as JSON.

        Converts all results to dicts, adds timestamp, config metadata,
        and cost summary. Saves to save_path.

        Parameters
        ----------
        results : list[BenchmarkResult]
            List of benchmark results to include in the report.
        save_path : str
            Path to save the JSON report (default "models/benchmark_report.json").

        Returns
        -------
        dict
            The complete report dictionary.
        """
        import json
        import datetime

        # Convert results to dicts
        results_dicts = [r.to_dict() for r in results]

        # Build report
        report = {
            "experiment": "benchmark_comparison",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "config": {
                "random_seed": self.random_seed,
                "n_seeds": self.n_seeds,
                "test_subset_size": self.test_subset_size,
            },
            "results": results_dicts,
            "cost_summary": self.cost_manager.summary(),
        }

        # Save to file
        save_file = Path(save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        with open(save_file, "w") as f:
            json.dump(report, f, indent=2, default=str)

        return report
