import math
import numpy as np

# ──────────────────────────────────────────────
# Activation Functions
# ──────────────────────────────────────────────

def step_function(y_in, theta, input_type):
    if y_in >= theta:
        return 1
    else:
        return -1 if input_type == 'bipolar' else 0

def sigmoid_function(y_in):
    return 1 / (1 + math.exp(-y_in))

def tanh_function(y_in):
    return math.tanh(y_in)

# ──────────────────────────────────────────────
# Perceptron Training
# ──────────────────────────────────────────────

def train_perceptron(gate_name, x, t, w_init, b_init, alpha, theta, act_fun, input_type, max_epoch):
    w = np.array(w_init, dtype=float)
    b = float(b_init)
    num_features = len(w)

    act_names = {'1': 'Step', '2': 'Sigmoid', '3': 'Tanh'}

    print("\n" + "=" * 65)
    print(f"  Gate          : {gate_name}")
    print(f"  Input Type    : {input_type}")
    print(f"  Activation    : {act_names[act_fun]}")
    print(f"  Learning Rate : {alpha}  |  Theta : {theta}  |  Max Epochs : {max_epoch}")
    print("=" * 65)
    print(f"  Initial Weights : w = {list(w)}  b = {b}")
    print("=" * 65)

    # Table header
    w_headers  = "  ".join([f"{'x'+str(i+1):>6}"  for i in range(num_features)])
    dw_headers = "  ".join([f"{'Δw'+str(i+1):>6}" for i in range(num_features)])
    uw_headers = "  ".join([f"{'w'+str(i+1):>6}"  for i in range(num_features)])
    print(f"\n{'Ep':>3} | {w_headers}  {'t':>4} | {'yin':>8} | {'y':>8} | {dw_headers}  {'Δb':>6} | {uw_headers}  {'b':>6}")
    print("-" * 130)

    for epoch in range(1, max_epoch + 1):
        epoch_converged = True

        for i, sample in enumerate(x):
            xi = np.array(sample, dtype=float)
            ti = t[i]

            # Net input
            y_in = round(float(b + np.dot(xi, w)), 6)

            # Activation
            if act_fun == '1':
                y_out = step_function(y_in, theta, input_type)
            elif act_fun == '2':
                y_out = round(sigmoid_function(y_in), 6)
            else:
                y_out = round(tanh_function(y_in), 6)

            error = round(ti - y_out, 6)

            # Weight update only if error exists
            if abs(error) > 1e-6:
                dw = np.round(alpha * xi * error, 6)
                db = round(alpha * error, 6)
                w  = np.round(w + dw, 6)
                b  = round(b + db, 6)
                epoch_converged = False
            else:
                dw = np.zeros(num_features)
                db = 0.0

            # Print row
            xi_str = "  ".join([f"{v:>6}" for v in xi])
            dw_str = "  ".join([f"{v:>6}" for v in dw])
            uw_str = "  ".join([f"{v:>6}" for v in w])
            print(f"{epoch:>3} | {xi_str}  {ti:>4} | {y_in:>8} | {y_out:>8} | {dw_str}  {db:>6} | {uw_str}  {b:>6}")

        if epoch_converged:
            print("-" * 130)
            print(f"\n  ✔ Training Converged at Epoch {epoch}!")
            break
    else:
        print("-" * 130)
        print(f"\n  ✘ Max epoch ({max_epoch}) reached without full convergence.")

    print(f"\n  Final Weights : {list(w)}")
    print(f"  Final Bias    : {b}")
    print("=" * 65 + "\n")

    return w, b

# ──────────────────────────────────────────────
# Predefined Gate Data
# ──────────────────────────────────────────────

def get_gate_data(gate_name, input_type):
    if input_type == 'binary':
        gates = {
            'AND':  {'x': [[0,0],[0,1],[1,0],[1,1]], 't': [0,0,0,1]},
            'OR':   {'x': [[0,0],[0,1],[1,0],[1,1]], 't': [0,1,1,1]},
            'NAND': {'x': [[0,0],[0,1],[1,0],[1,1]], 't': [1,1,1,0]},
            'NOR':  {'x': [[0,0],[0,1],[1,0],[1,1]], 't': [1,0,0,0]},
            'NOT':  {'x': [[0],[1]],                 't': [1,0]},
        }
    else:
        gates = {
            'AND':  {'x': [[-1,-1],[-1,1],[1,-1],[1,1]], 't': [-1,-1,-1,1]},
            'OR':   {'x': [[-1,-1],[-1,1],[1,-1],[1,1]], 't': [-1,1,1,1]},
            'NAND': {'x': [[1,1],[1,-1],[-1,1],[-1,-1]], 't': [-1,1,1,1]},
            'NOR':  {'x': [[-1,-1],[-1,1],[1,-1],[1,1]], 't': [1,-1,-1,-1]},
            'NOT':  {'x': [[-1],[1]],                    't': [1,-1]},
        }

    return gates[gate_name]['x'], gates[gate_name]['t']

# ──────────────────────────────────────────────
# User-defined Input Table
# ──────────────────────────────────────────────

def get_user_input_table(input_type):
    print("\n  Enter the number of training samples (rows) and features (columns):")
    rows = int(input("    Number of rows    (samples)  : "))
    cols = int(input("    Number of columns (features) : "))

    valid = {0, 1} if input_type == 'binary' else {-1, 1}
    hint  = "0 or 1"  if input_type == 'binary' else "-1 or 1"

    print(f"\n  Enter each row of inputs ({hint}) and its target ({hint}):")
    x, t = [], []
    for r in range(rows):
        while True:
            try:
                raw = input(f"    Row {r+1} — {cols} input(s) then target (space-separated): ").split()
                vals = [float(v) for v in raw]
                if len(vals) != cols + 1:
                    print(f"    ✘ Need exactly {cols + 1} values. Try again.")
                    continue
                x.append(vals[:cols])
                t.append(vals[cols])
                break
            except ValueError:
                print("    ✘ Invalid input. Use numbers only.")

    return x, t, cols

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

if __name__ == '__main__':

    print("\n" + "=" * 65)
    print("       PERCEPTRON TRAINING — LOGIC GATE SIMULATOR")
    print("=" * 65)

    # ── Step 1: Input / Target Type ──
    print("\n  [1] Input / Target Type:")
    print("       1. Binary  (0 / 1)")
    print("       2. Bipolar (-1 / 1)")
    ch = input("  Choice (1/2): ").strip()
    input_type = 'binary' if ch == '1' else 'bipolar'

    # ── Step 2: Activation Function ──
    print("\n  [2] Activation Function:")
    print("       1. Step")
    print("       2. Sigmoid")
    print("       3. Tanh")
    act_fun = input("  Choice (1/2/3): ").strip()
    if act_fun not in ('1', '2', '3'):
        act_fun = '1'

    # ── Step 3: Gate / Data Source ──
    print("\n  [3] Select Gate / Data Source:")
    print("       1. AND")
    print("       2. OR")
    print("       3. NAND")
    print("       4. NOR")
    print("       5. NOT")
    print("       6. User Input  (enter your own table)")
    gate_ch = input("  Choice (1-6): ").strip()

    gate_map = {'1':'AND', '2':'OR', '3':'NAND', '4':'NOR', '5':'NOT'}

    if gate_ch == '6':
        gate_name = 'User Input'
        x, t, num_features = get_user_input_table(input_type)
    elif gate_ch in gate_map:
        gate_name = gate_map[gate_ch]
        x, t = get_gate_data(gate_name, input_type)
        num_features = len(x[0])
    else:
        print("  Invalid choice — defaulting to AND.")
        gate_name = 'AND'
        x, t = get_gate_data(gate_name, input_type)
        num_features = len(x[0])

    # ── Step 4: Hyperparameters ──
    print("\n  [4] Hyperparameters:")
    alpha     = float(input("    Learning Rate (alpha) [e.g. 0.1] : "))
    theta     = float(input("    Threshold     (theta) [e.g. 0.5] : "))
    max_epoch = int(input(  "    Max Epochs           [e.g. 100]  : "))

    # ── Step 5: Initial Weights ──
    print(f"\n  [5] Initial Weights — {num_features} weight(s) + bias (press Enter for 0):")
    w_init = []
    for i in range(num_features):
        val = input(f"    w{i+1} [default=0]: ").strip()
        w_init.append(float(val) if val else 0.0)
    b_val  = input("    b   [default=0]: ").strip()
    b_init = float(b_val) if b_val else 0.0

    # ── Train ──
    train_perceptron(
        gate_name, x, t,
        w_init, b_init,
        alpha, theta,
        act_fun, input_type,
        max_epoch
    )

	
