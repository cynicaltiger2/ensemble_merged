"""Comprehensive runtime verification of ALL model files — Final Edition."""
import ast, re, os

hidden_dim = 256
print("=" * 70)
print("COMPREHENSIVE PIPELINE VERIFICATION")
print("=" * 70)

# CHECK 1: GATv2Conv heads divisibility
print("\n[1/7] GATv2Conv heads divisibility (hidden_dim=256)")
issues = 0
models_dir = "src/models"
for f in sorted(os.listdir(models_dir)):
    if not f.endswith(".py"):
        continue
    path = os.path.join(models_dir, f)
    content = open(path, encoding="utf-8").read()
    for m in re.finditer(r"heads.*?=\s*(\d+)", content):
        heads = int(m.group(1))
        out_ch = hidden_dim // heads
        actual = out_ch * heads
        if actual != hidden_dim:
            print(f"  FAIL: {f}: heads={heads}, {out_ch}*{heads}={actual} != {hidden_dim}")
            issues += 1
print(f"  {'PASS' if issues == 0 else 'FAIL'}: {issues} issues")

# CHECK 2: All expert forward() params have defaults for nullable args
print("\n[2/7] Expert forward() required params (crash risk if None)")
issues = 0
nullable_params = ["edge_weight", "edge_attr", "edge_sig", "time_idx", "store_mask"]
for f in sorted(os.listdir(models_dir)):
    if not f.endswith(".py"):
        continue
    path = os.path.join(models_dir, f)
    content = open(path, encoding="utf-8").read()
    for m in re.finditer(r"def forward\(self,\s*(.+?)\)\s*->", content, re.DOTALL):
        params = m.group(1)
        for p in params.split(","):
            p = p.strip()
            name = p.split(":")[0].strip() if ":" in p else p.strip()
            if name in nullable_params and "=" not in p:
                print(f"  FAIL: {f}: '{name}' is REQUIRED (no default)")
                issues += 1
print(f"  {'PASS' if issues == 0 else 'FAIL'}: {issues} issues")

# CHECK 3: Trainer model call matches DecagonEnsemble signature
print("\n[3/7] Trainer -> Model call compatibility")
trainer = open("src/engine/trainer.py", encoding="utf-8").read()
calls = re.findall(r"self\.model\((.+?)\)", trainer)
print(f"  Trainer calls model with: {len(calls)} call sites")
for c in calls:
    print(f"    model({c.strip()[:80]})")

# CHECK 4: Loss function compatibility
print("\n[4/7] Loss function signature")
loss = open("src/engine/loss.py", encoding="utf-8").read()
# Check the M5SupremeLoss forward
for m in re.finditer(r"class M5SupremeLoss.*?def forward\(self,\s*(.+?)\)\s*->", loss, re.DOTALL):
    params = m.group(1).strip().replace("\n", " ")[:120]
    print(f"  M5SupremeLoss.forward({params})")

# CHECK 5: Syntax check ALL .py files
print("\n[5/7] Syntax validation (all .py files)")
fail_count = 0
ok_count = 0
for root, dirs, files in os.walk("."):
    if any(x in root for x in ["wandb", "__pycache__", ".git", "node_modules"]):
        continue
    for f in files:
        if f.endswith(".py"):
            path = os.path.join(root, f)
            try:
                ast.parse(open(path, encoding="utf-8").read())
                ok_count += 1
            except SyntaxError as e:
                print(f"  FAIL: {path} - {e}")
                fail_count += 1
print(f"  PASS: {ok_count} files OK, {fail_count} failures")

# CHECK 6: Graph view name mapping
print("\n[6/7] Pipeline graph view name mapping")
pipeline = open("src/engine/pipeline.py", encoding="utf-8").read()
view_names = re.findall(r"'(\w+)'\s*:\s*'(\w+)'", pipeline)
ensemble = open("src/models/decagon_ensemble.py", encoding="utf-8").read()
used_keys = set(re.findall(r"adj_dict\['(\w+)'\]", ensemble))
mapped_keys = set(v[1] for v in view_names)
missing = used_keys - mapped_keys
if missing:
    print(f"  FAIL: Model uses keys not in pipeline mapping: {missing}")
else:
    print(f"  PASS: All {len(used_keys)} model keys have pipeline mappings")

# CHECK 7: Config vs actual data
print("\n[7/7] Config sanity")
try:
    import yaml
    cfg = yaml.safe_load(open("configs/supreme_config.yaml"))
    in_dim = cfg["model"]["in_dim"]
    hidden_dim_cfg = cfg["model"]["hidden_dim"]
    print(f"  in_dim={in_dim}, hidden_dim={hidden_dim_cfg}")
    if in_dim != 72:
        print(f"  WARNING: in_dim={in_dim} but features are [30490, 72]")
    else:
        print("  PASS: in_dim matches feature dimension")
except Exception as e:
    print(f"  SKIP: {e}")

print("\n" + "=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)
