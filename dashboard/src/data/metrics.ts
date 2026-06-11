export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface ModelEntry {
  name: string;
  category: "classical" | "deep-learning" | "quantum";
  binary: ModelMetrics;
  multi?: ModelMetrics; // not every model was evaluated on the 5-class task
  description: string;
}

export const models: ModelEntry[] = [
  {
    name: "SVM (RBF)",
    category: "classical",
    binary: {
      accuracy: 0.7756,
      precision: 0.9646,
      recall: 0.6288,
      f1: 0.7614,
    },
    multi: {
      accuracy: 0.7402,
      precision: 0.7866,
      recall: 0.7402,
      f1: 0.6942,
    },
    description: "PCA + SVM with RBF kernel, GridSearchCV (C=100, gamma=auto)",
  },
  {
    name: "MLP",
    category: "deep-learning",
    binary: {
      accuracy: 0.7991,
      precision: 0.9721,
      recall: 0.6661,
      f1: 0.7905,
    },
    multi: {
      accuracy: 0.7817,
      precision: 0.8016,
      recall: 0.7817,
      f1: 0.7456,
    },
    description: "PyTorch MLP classifier with hidden layers",
  },
  {
    name: "Braket VQC",
    category: "quantum",
    binary: {
      accuracy: 0.775,
      precision: 0.9726,
      recall: 0.6228,
      f1: 0.7594,
    },
    description:
      "6-qubit variational classifier — AngleEmbedding (RY) + StronglyEntanglingLayers, PennyLane on Braket simulator (500/200 subset)",
  },
  {
    name: "Quantum Transfer",
    category: "quantum",
    binary: {
      accuracy: 0.43,
      precision: 0.0,
      recall: 0.0,
      f1: 0.0,
    },
    multi: {
      accuracy: 0.43,
      precision: 0.0,
      recall: 0.0,
      f1: 0.0,
    },
    description:
      "Hybrid classical-quantum (frozen MLP + 4-qubit variational layer) — negative result: failed to learn a decision boundary",
  },
];

export const quantumConfig = {
  n_qubits: 4,
  train_size: 2000,
  test_size: 500,
  epochs: 20,
  batch_size: 32,
  training_time_seconds: 884.8,
  trainable_params: 274,
  frozen_params: 24256,
  feature_map: "zz_feature_map (reps=1)",
  ansatz: "real_amplitudes (reps=2)",
};
