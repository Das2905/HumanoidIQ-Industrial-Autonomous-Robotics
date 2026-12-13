"""Train InspectNet on the synthetic wrist-camera crops and evaluate it on held-out images (Sim).

Split: 2,000 test / 1,500 validation / the rest train (fixed seed). Augmentation: the four 90-degree turns and the
mirror image (no defect depends on them), shifts of up to +-8 px, brightness, contrast, colour noise.

Decision threshold: a part is called defective when p(defective) = 1 - p(ok) >= t. A missed defect (escape) costs
more than a good part thrown away, so t is the lowest value that keeps false rejects at or below 1 % on the
validation set. The test set is used once, after training, for the reported numbers.

    uv run python tools/make_inspect_data.py
    uv run python tools/train_inspect.py [--epochs 30]   -> models/inspectnet.pt, results/inspect_offline.{json,txt}
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from perception.inspect import InspectNet, SIZE  # noqa: E402
from perception.net import to_tensor  # noqa: E402

MAX_FALSE_REJECT = 0.01


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load(path):
    z = np.load(path)
    data = {k: z[k] for k in z.files}
    idx = np.random.default_rng(0).permutation(len(data["label"]))
    return data, dict(test=idx[:2000], val=idx[2000:3500], train=idx[3500:])


def augment(x, rng):
    k = int(rng.integers(4))
    x = torch.rot90(x, k, (2, 3))
    if rng.random() < 0.5:
        x = torch.flip(x, (3,))
    dx, dy = rng.integers(-8, 9, 2)
    x = F.pad(x, (8, 8, 8, 8), mode="constant")[:, :, 8 - dy:8 - dy + SIZE, 8 - dx:8 - dx + SIZE]
    B = x.shape[0]
    gain = torch.as_tensor(rng.uniform(0.75, 1.25, (B, 1, 1, 1)), dtype=x.dtype, device=x.device)
    bias = torch.as_tensor(rng.normal(0, 0.2, (B, 3, 1, 1)), dtype=x.dtype, device=x.device)
    x = x.clone()
    x[:, :3] = x[:, :3] * gain + bias + torch.randn_like(x[:, :3]) * 0.08
    return x


def batches(idx, bs, rng=None):
    idx = rng.permutation(idx) if rng is not None else idx
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


@torch.no_grad()
def predict(model, data, idx, dev, bs=256):
    model.eval()
    out = []
    for b in batches(idx, bs):
        x = to_tensor(data["rgb"][b], data["height"][b]).to(dev)
        out.append(torch.softmax(model(x), 1).cpu().numpy())
    return np.concatenate(out)


def pick_threshold(p_def, defective):
    """Lowest threshold with at most MAX_FALSE_REJECT of the good parts called defective."""
    good = np.sort(p_def[~defective])
    k = int(np.floor(MAX_FALSE_REJECT * len(good)))
    return float(np.nextafter(good[-k - 1], 1.0)) if k < len(good) else 0.5


def evaluate(prob, data, idx, labels, classes, t):
    y = data["label"][idx]; part = data["part"][idx]
    ok = labels.index("ok")
    p_def = 1 - prob[:, ok]; flag = p_def >= t; defective = y != ok
    q = prob.copy(); q[:, ok] = -1
    named = np.where(flag, q.argmax(1), ok)
    conf = np.zeros((len(labels), len(labels)), int)
    for a, b in zip(y, named):
        conf[a, b] += 1
    per_defect = {labels[i]: dict(n=int((y == i).sum()), caught=float(flag[y == i].mean()))
                  for i in range(len(labels)) if i != ok}
    per_part = {}
    for j, c in enumerate(classes):
        s = part == j
        per_part[c] = dict(n_good=int((s & ~defective).sum()), n_defective=int((s & defective).sum()),
                           false_reject=float(flag[s & ~defective].mean()), caught=float(flag[s & defective].mean()))
    return dict(n=len(idx), threshold=t, recall=float(flag[defective].mean()),
                false_reject=float(flag[~defective].mean()), binary_accuracy=float((flag == defective).mean()),
                label_accuracy=float((named == y).mean()), per_defect=per_defect, per_part=per_part,
                confusion=conf.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "inspect", "inspect.npz"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    dev = device()
    data, split = load(a.data)
    labels = [str(c) for c in data["labels"]]; classes = [str(c) for c in data["classes"]]
    ok = labels.index("ok")
    model = InspectNet(len(labels)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(split["train"]) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.15)
    t0 = time.time(); best = None; history = []
    for ep in range(a.epochs):
        model.train(); losses = []
        for b in batches(split["train"], a.bs, rng):
            x = augment(to_tensor(data["rgb"][b], data["height"][b]).to(dev), rng)
            y = torch.as_tensor(data["label"][b], dtype=torch.long, device=dev)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        pv = predict(model, data, split["val"], dev)
        yv = data["label"][split["val"]]
        t = pick_threshold(1 - pv[:, ok], yv != ok)
        v = evaluate(pv, data, split["val"], labels, classes, t)
        history.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_recall=v["recall"],
                            val_false_reject=v["false_reject"], val_label_acc=v["label_accuracy"]))
        score = v["recall"] + 0.1 * v["label_accuracy"]
        if best is None or score > best[0]:
            best = (score, ep + 1, t, {k: w.detach().cpu().clone() for k, w in model.state_dict().items()})
        print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.3f}  val: defects caught {v['recall'] * 100:.1f} % at "
              f"{v['false_reject'] * 100:.1f} % false rejects (t {t:.3f}), label acc {v['label_accuracy'] * 100:.1f} %"
              f"  ({time.time() - t0:.0f} s)", flush=True)
    model.load_state_dict(best[3])
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    torch.save(dict(state=best[3], labels=labels, threshold=best[2], epoch=best[1]),
               os.path.join(ROOT, "models", "inspectnet.pt"))
    test = evaluate(predict(model, data, split["test"], dev), data, split["test"], labels, classes, best[2])
    res = dict(label="Sim (synthetic wrist-camera crops, held-out test set)", params=n_par, best_epoch=best[1],
               train_s=round(time.time() - t0), device=str(dev), n_train=len(split["train"]), test=test,
               history=history)
    with open(os.path.join(ROOT, "results", "inspect_offline.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = [f"InspectNet on held-out synthetic wrist-camera crops (Sim): {test['n']} test images (half good), model "
             f"from epoch {best[1]} of {a.epochs}, {n_par:,} parameters, trained in {res['train_s']} s on {dev}",
             f"threshold p(defective) >= {best[2]:.3f}, set on the validation set for <= {MAX_FALSE_REJECT:.0%} "
             f"false rejects", "",
             f"defective parts caught   {test['recall'] * 100:.1f} %",
             f"good parts rejected      {test['false_reject'] * 100:.1f} %",
             f"good/defective correct   {test['binary_accuracy'] * 100:.1f} %",
             f"defect named correctly   {test['label_accuracy'] * 100:.1f} % (all six labels, ok included)", "",
             f"{'defect':14s} {'n':>5s} {'caught %':>9s}"]
    lines += [f"{k:14s} {v['n']:5d} {v['caught'] * 100:9.1f}" for k, v in test["per_defect"].items()]
    lines += ["", f"{'part':8s} {'good':>5s} {'rejected %':>11s} {'defective':>10s} {'caught %':>9s}"]
    lines += [f"{k:8s} {v['n_good']:5d} {v['false_reject'] * 100:11.1f} {v['n_defective']:10d} {v['caught'] * 100:9.1f}"
              for k, v in test["per_part"].items()]
    lines += ["", "confusion (rows true, columns decided): " + " ".join(labels)]
    lines += [f"{c:13s} " + " ".join(f"{n:5d}" for n in row) for c, row in zip(labels, test["confusion"])]
    open(os.path.join(ROOT, "results", "inspect_offline.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
