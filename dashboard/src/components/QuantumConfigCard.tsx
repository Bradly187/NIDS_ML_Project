import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { quantumConfig } from "@/data/metrics";

export function QuantumConfigCard() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Quantum Circuit Configuration</CardTitle>
        <CardDescription>
          Hybrid classical-quantum transfer learning setup
        </CardDescription>
      </CardHeader>
      <CardContent>
        <dl className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <dt className="text-muted-foreground">Qubits</dt>
            <dd className="text-lg font-semibold">{quantumConfig.n_qubits}</dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Training Time</dt>
            <dd className="text-lg font-semibold">
              {(quantumConfig.training_time_seconds / 60).toFixed(1)} min
            </dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Trainable Params</dt>
            <dd className="text-lg font-semibold">{quantumConfig.trainable_params}</dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Frozen Params</dt>
            <dd className="text-lg font-semibold">
              {quantumConfig.frozen_params.toLocaleString()}
            </dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Feature Map</dt>
            <dd className="font-mono text-xs">{quantumConfig.feature_map}</dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Ansatz</dt>
            <dd className="font-mono text-xs">{quantumConfig.ansatz}</dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Train / Test Size</dt>
            <dd className="text-lg font-semibold">
              {quantumConfig.train_size} / {quantumConfig.test_size}
            </dd>
          </div>
          <div>
            <dt className="text-muted-foreground">Epochs</dt>
            <dd className="text-lg font-semibold">{quantumConfig.epochs}</dd>
          </div>
        </dl>
      </CardContent>
    </Card>
  );
}
