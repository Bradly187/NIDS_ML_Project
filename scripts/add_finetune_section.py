"""Add QPU fine-tuning section to notebook 17."""
import json


def make_md(source):
    lines = [line + "\n" for line in source.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def make_code(source):
    lines = [line + "\n" for line in source.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


MD_FINETUNE = """---
## 17.6b QPU Fine-Tuning (Noise-Aware Training)

**Strategy:** Train locally with Aer MPS (free, fast), then fine-tune 5-10 SPSA
steps on the real QPU. This adapts the model to hardware-specific noise patterns
(gate errors, crosstalk, decoherence) without burning through your full allocation.

**Why this works:**
- Local training finds a good parameter region in the loss landscape
- QPU fine-tuning adjusts parameters to compensate for real noise
- Only 2 circuit evaluations per SPSA step (regardless of 640 parameters)
- 10 steps x 2 batches x 20 samples = 400 circuits ~ 15-20 min QPU time

**Uncomment during Qiskit Summer School 2026 when you have QPU access.**"""

CODE_FINETUNE = '''# # --- QPU FINE-TUNING (UNCOMMENT DURING SUMMER SCHOOL) ---
# #
# # Load locally-trained parameters (from section 17.4)
# # params already contains the locally-trained weights
#
# QPU_FINETUNE_STEPS = 10
# QPU_FINETUNE_BATCH = 20  # Smaller batch for QPU (cost management)
# QPU_LR = 0.02            # Smaller learning rate for fine-tuning
#
# # Select backend
# TARGET_BACKEND = "ibm_fez"  # Heron r2, 156 qubits
# backend = service.backend(TARGET_BACKEND)
#
# # Transpile circuit once for the target backend
# pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
# transpiled_circuit = pm.run(vqc_circuit)
# print(f"Transpiled circuit: depth={transpiled_circuit.depth()}")
#
# # Fine-tune on QPU using SPSA
# print(f"\\nQPU Fine-tuning: {QPU_FINETUNE_STEPS} steps, batch={QPU_FINETUNE_BATCH}")
# print(f"Backend: {TARGET_BACKEND}, resilience_level=2")
# print()
#
# qpu_finetune_losses = []
# params_qpu = params.copy()  # Start from locally-trained params
#
# with Session(service=service, backend=backend) as session:
#     qpu_estimator = EstimatorV2(mode=session)
#     qpu_estimator.options.resilience_level = 2
#     qpu_estimator.options.default_shots = 4000
#
#     for step in range(QPU_FINETUNE_STEPS):
#         # Sample a mini-batch
#         indices = rng.choice(len(X_train_enc), size=QPU_FINETUNE_BATCH, replace=False)
#         X_batch = X_train_enc[indices]
#         y_batch = y_train_q[indices]
#
#         # SPSA perturbation
#         epsilon = 0.05
#         delta = rng.choice([-1, 1], size=n_params)
#         params_plus = params_qpu + epsilon * delta
#         params_minus = params_qpu - epsilon * delta
#
#         # Evaluate perturbed parameters on QPU
#         pubs_plus = [(transpiled_circuit, observable, np.concatenate([x, params_plus]))
#                      for x in X_batch]
#         pubs_minus = [(transpiled_circuit, observable, np.concatenate([x, params_minus]))
#                       for x in X_batch]
#
#         # Submit both batches
#         job_plus = qpu_estimator.run(pubs_plus)
#         job_minus = qpu_estimator.run(pubs_minus)
#         results_plus = job_plus.result()
#         results_minus = job_minus.result()
#
#         # Compute losses
#         preds_plus = np.array([float(r.data.evs) for r in results_plus])
#         preds_minus = np.array([float(r.data.evs) for r in results_minus])
#         loss_plus = np.mean((preds_plus - y_batch) ** 2)
#         loss_minus = np.mean((preds_minus - y_batch) ** 2)
#
#         # SPSA gradient estimate and update
#         grad_estimate = (loss_plus - loss_minus) / (2 * epsilon) * delta
#         params_qpu = params_qpu - QPU_LR * grad_estimate
#
#         current_loss = (loss_plus + loss_minus) / 2
#         qpu_finetune_losses.append(current_loss)
#         print(f"  Step {step+1}/{QPU_FINETUNE_STEPS} | Loss: {current_loss:.4f}")
#
# print(f"\\nQPU fine-tuning complete!")
# print(f"  Loss before: {qpu_finetune_losses[0]:.4f}")
# print(f"  Loss after:  {qpu_finetune_losses[-1]:.4f}")
#
# # Save QPU-finetuned parameters
# np.save(os.path.join(MODELS_DIR, 'ibm_vqc_params_qpu_finetuned.npy'), params_qpu)
# print(f"  Saved: models/ibm_vqc_params_qpu_finetuned.npy")

print("QPU fine-tuning skipped (uncomment during Qiskit Summer School 2026)")
print()
print("Estimated QPU usage for fine-tuning:")
print("  10 steps x 2 batches x 20 samples = 400 circuit executions")
print("  At 4000 shots each with resilience_level=2")
print("  Estimated runtime: ~15-20 minutes")'''

MD_EVAL = """---
## 17.6c Evaluate QPU-Finetuned Model

Compare the locally-trained model vs the QPU-finetuned model to measure
the benefit of noise-aware training."""

CODE_EVAL = '''# # --- EVALUATE QPU-FINETUNED MODEL (UNCOMMENT AFTER FINE-TUNING) ---
# #
# # Run inference with both param sets on QPU for fair comparison
# X_qpu_eval = X_test_enc[:QPU_TEST_SIZE]
# y_qpu_eval = y_test_sub[:QPU_TEST_SIZE]
#
# with Session(service=service, backend=backend) as session:
#     qpu_estimator = EstimatorV2(mode=session)
#     qpu_estimator.options.resilience_level = 2
#     qpu_estimator.options.default_shots = 4000
#
#     # Inference with locally-trained params
#     pubs_local = [(transpiled_circuit, observable, np.concatenate([x, params]))
#                   for x in X_qpu_eval]
#     job_local = qpu_estimator.run(pubs_local)
#     results_local = job_local.result()
#     preds_local = np.array([float(r.data.evs) for r in results_local])
#
#     # Inference with QPU-finetuned params
#     pubs_ft = [(transpiled_circuit, observable, np.concatenate([x, params_qpu]))
#                for x in X_qpu_eval]
#     job_ft = qpu_estimator.run(pubs_ft)
#     results_ft = job_ft.result()
#     preds_ft = np.array([float(r.data.evs) for r in results_ft])
#
# # Compare
# y_pred_local = ((np.sign(preds_local) + 1) / 2).astype(int)
# y_pred_ft = ((np.sign(preds_ft) + 1) / 2).astype(int)
#
# acc_local = accuracy_score(y_qpu_eval, y_pred_local)
# acc_ft = accuracy_score(y_qpu_eval, y_pred_ft)
# f1_local = f1_score(y_qpu_eval, y_pred_local, zero_division=0)
# f1_ft = f1_score(y_qpu_eval, y_pred_ft, zero_division=0)
#
# print("--- QPU Inference: Local-trained vs QPU-finetuned ---")
# print(f"  {'Metric':<10} {'Local':>10} {'Finetuned':>10} {'Improvement':>12}")
# print(f"  {'-'*44}")
# print(f"  {'Accuracy':<10} {acc_local:>10.4f} {acc_ft:>10.4f} {acc_ft-acc_local:>+12.4f}")
# print(f"  {'F1':<10} {f1_local:>10.4f} {f1_ft:>10.4f} {f1_ft-f1_local:>+12.4f}")

print("QPU evaluation skipped (uncomment after QPU fine-tuning)")
print()
print("Expected improvement from QPU fine-tuning: +3-8% accuracy")
print("The model learns to compensate for hardware-specific noise patterns")'''


def main():
    with open("notebooks/17_ibm_qpu.ipynb", encoding="utf-8") as f:
        nb = json.load(f)

    # Find section 17.7 to insert before it
    insert_idx = None
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "markdown":
            src = "".join(cell["source"])
            if "## 17.7" in src:
                insert_idx = i
                break

    if insert_idx is None:
        print("ERROR: Could not find section 17.7")
        return

    # Insert 4 new cells
    new_cells = [
        make_md(MD_FINETUNE),
        make_code(CODE_FINETUNE),
        make_md(MD_EVAL),
        make_code(CODE_EVAL),
    ]

    for i, cell in enumerate(new_cells):
        nb["cells"].insert(insert_idx + i, cell)

    with open("notebooks/17_ibm_qpu.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"Inserted 4 cells at index {insert_idx}")
    print("Added: 17.6b QPU Fine-Tuning + 17.6c Evaluate Finetuned Model")


if __name__ == "__main__":
    main()
