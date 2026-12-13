"""Train PartNet on the synthetic head-camera data and evaluate it on held-out images (Sim).

Split: 10,000 train / 1,000 validation / 1,000 test (fixed seed). Augmentation: shifts of up to +-8 px (labels moved
with the image), brightness and contrast, colour noise. The test set is used once, after training, for the reported
numbers: class accuracy, centre error in pixels and in millimetres on the belt (through the nominal camera pose, so
it includes the camera calibration error), heading error for the long parts.

    uv run python tools/make_vision_data.py
    uv run python tools/train_vision.py [--epochs 40]   -> models/partnet.pt, results/vision_offline.{json,txt}
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cad import params as P  # noqa: E402
from perception.net import PartNet, to_tensor, yaw_from_vec, ROUND, SIZE  # noqa: E402


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load(path):
    z = np.load(path)
    data = {k: z[k] for k in z.files}
    n = len(data["cls"])
    idx = np.random.default_rng(0).permutation(n)
    split = dict(test=idx[:1000], val=idx[1000:2000], train=idx[2000:])
    return data, split


def augment(x, uv, rng):
    """x: B x 4 x H x W (normalised colour, height); uv: B x 2. Same shift for the batch, per-image photometrics."""
    B = x.shape[0]
    dx, dy = rng.integers(-8, 9, 2)
    x = F.pad(x, (8, 8, 8, 8), mode="replicate")[:, :, 8 - dy:8 - dy + SIZE, 8 - dx:8 - dx + SIZE]
    uv = uv + torch.tensor([dx, dy], dtype=uv.dtype, device=uv.device)
    gain = torch.as_tensor(rng.uniform(0.75, 1.25, (B, 1, 1, 1)), dtype=x.dtype, device=x.device)
    bias = torch.as_tensor(rng.normal(0, 0.25, (B, 3, 1, 1)), dtype=x.dtype, device=x.device)
    x[:, :3] = x[:, :3] * gain + bias + torch.randn_like(x[:, :3]) * 0.08
    return x, uv


def batches(idx, bs, rng=None):
    idx = rng.permutation(idx) if rng is not None else idx
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def tensors(data, b, dev):
    x = to_tensor(data["rgb"][b], data["height"][b]).to(dev)
    cls = torch.as_tensor(data["cls"][b], dtype=torch.long, device=dev)
    uv = torch.as_tensor(data["uv"][b], device=dev)
    a = data["yaw"][b] * 2
    yv = torch.as_tensor(np.stack([np.cos(a), np.sin(a)], 1), dtype=torch.float32, device=dev)
    return x, cls, uv, yv


def loss_fn(out, cls, uv, yv, long_mask):
    logits, uv_p, y_p = out
    l_cls = F.cross_entropy(logits, cls)
    l_uv = F.smooth_l1_loss(uv_p, uv)
    l_yaw = ((y_p - yv) ** 2).sum(1)
    l_yaw = (l_yaw * long_mask).sum() / long_mask.sum().clamp(min=1)
    return l_cls + 0.5 * l_uv + l_yaw, (l_cls.item(), l_uv.item(), l_yaw.item())


@torch.no_grad()
def predict(model, data, idx, dev, bs=256):
    model.eval()
    cl, uvs, ys = [], [], []
    for b in batches(idx, bs):
        x = to_tensor(data["rgb"][b], data["height"][b]).to(dev)
        logits, uv, y = model(x)
        cl.append(torch.softmax(logits, 1).cpu().numpy()); uvs.append(uv.cpu().numpy()); ys.append(y.cpu().numpy())
    return np.concatenate(cl), np.concatenate(uvs), np.concatenate(ys)


def world_xy(data, idx, uv_net, cls_idx, classes):
    """Predicted crop pixel -> point on the plane of the part centre (nominal camera pose)."""
    from sim.camera import W, H, FOVY
    from sim.pick_place import GEOM
    f = H / 2 / np.tan(np.radians(FOVY) / 2)
    out = np.zeros((len(idx), 3))
    for k, (i, u, c) in enumerate(zip(idx, uv_net, cls_idx)):
        uv = data["roi"][i] + 2 * u
        p, Rm = data["cam_p"][i].astype(float), data["cam_R"][i].astype(float)
        dw = Rm @ np.array([(uv[0] - W / 2) / f, -(uv[1] - H / 2) / f, -1.0])
        z = P.SURFACE_Z + GEOM[classes[c]]["half_h"]
        out[k] = p + dw * (z - p[2]) / dw[2]
    return out


def evaluate(model, data, idx, dev, classes):
    prob, uv, y = predict(model, data, idx, dev)
    pred = prob.argmax(1); true = data["cls"][idx]
    acc = float((pred == true).mean())
    e_px = np.linalg.norm(uv - data["uv"][idx], axis=1) * 2                  # full-resolution pixels
    xyz = world_xy(data, idx, uv, pred, classes)
    e_mm = np.linalg.norm(xyz[:, :2] - data["pos"][idx][:, :2], axis=1) * 1000
    xyz_o = world_xy(data, idx, data["uv"][idx], true, classes)              # perfect pixel: calibration error only
    e_cal = np.linalg.norm(xyz_o[:, :2] - data["pos"][idx][:, :2], axis=1) * 1000
    longp = np.isin(true, [classes.index(c) for c in classes if c not in ROUND])
    da = yaw_from_vec(y[longp]) - data["yaw"][idx][longp]
    e_deg = np.degrees(np.abs((da + np.pi / 2) % np.pi - np.pi / 2))
    conf = np.zeros((len(classes), len(classes)), int)
    for t, p_ in zip(true, pred):
        conf[t, p_] += 1
    per = {c: dict(n=int((true == i).sum()), acc=float((pred[true == i] == i).mean()),
                   e_mm_median=float(np.median(e_mm[true == i])), e_mm_p95=float(np.percentile(e_mm[true == i], 95)))
           for i, c in enumerate(classes)}
    for i, c in enumerate(classes):
        if c not in ROUND:
            sel = true[longp] == i
            per[c]["yaw_deg_median"] = float(np.median(e_deg[sel])); per[c]["yaw_deg_p95"] = float(np.percentile(e_deg[sel], 95))
    return dict(n=len(idx), accuracy=acc, e_px_median=float(np.median(e_px)), e_mm_median=float(np.median(e_mm)),
                e_mm_p95=float(np.percentile(e_mm, 95)), e_mm_max=float(e_mm.max()),
                calib_mm_median=float(np.median(e_cal)), calib_mm_p95=float(np.percentile(e_cal, 95)),
                yaw_deg_median=float(np.median(e_deg)), yaw_deg_p95=float(np.percentile(e_deg, 95)),
                yaw_deg_max=float(e_deg.max()), per_class=per, confusion=conf.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "vision", "parts.npz"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    dev = device()
    data, split = load(a.data)
    classes = [str(c) for c in data["classes"]]
    long_ids = torch.tensor([classes.index(c) for c in classes if c not in ROUND], device=dev)
    model = PartNet(len(classes)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(split["train"]) / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.15)
    t0 = time.time(); best = None; history = []
    for ep in range(a.epochs):
        model.train(); parts = []
        for b in batches(split["train"], a.bs, rng):
            x, cls, uv, yv = tensors(data, b, dev)
            x, uv = augment(x, uv, rng)
            loss, comp = loss_fn(model(x), cls, uv, yv, torch.isin(cls, long_ids).float())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            parts.append(comp)
        v = evaluate(model, data, split["val"], dev, classes)
        history.append(dict(epoch=ep + 1, train=np.mean(parts, 0).round(4).tolist(), val_acc=v["accuracy"],
                            val_mm=v["e_mm_median"], val_yaw=v["yaw_deg_median"]))
        score = (1 - v["accuracy"]) * 100 + v["e_mm_median"] + v["yaw_deg_median"] / 5
        if best is None or score < best[0]:
            best = (score, ep + 1, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
        print(f"epoch {ep + 1:2d}  loss cls/uv/yaw {np.mean(parts, 0).round(3)}  val acc {v['accuracy']:.3f}  "
              f"centre {v['e_mm_median']:.2f} mm  heading {v['yaw_deg_median']:.2f} deg  ({time.time() - t0:.0f} s)",
              flush=True)
    model.load_state_dict(best[2])
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    torch.save(dict(state=best[2], classes=classes, epoch=best[1]), os.path.join(ROOT, "models", "partnet.pt"))
    test = evaluate(model, data, split["test"], dev, classes)
    res = dict(label="Sim (synthetic head-camera images, held-out test set)", params=n_par, best_epoch=best[1],
               train_s=round(time.time() - t0), device=str(dev), n_train=len(split["train"]), test=test,
               history=history)
    with open(os.path.join(ROOT, "results", "vision_offline.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = [f"PartNet on held-out synthetic head-camera images (Sim): {test['n']} test images, model from epoch "
             f"{best[1]} of {a.epochs}, {n_par:,} parameters, trained in {res['train_s']} s on {dev}", "",
             f"class accuracy {test['accuracy'] * 100:.1f} %",
             f"centre error on the belt plane (incl. camera calibration error): median {test['e_mm_median']:.2f} mm, "
             f"95th percentile {test['e_mm_p95']:.2f} mm, max {test['e_mm_max']:.1f} mm",
             f"  of which camera calibration alone (true pixel, nominal camera pose): median "
             f"{test['calib_mm_median']:.2f} mm, 95th percentile {test['calib_mm_p95']:.2f} mm",
             f"heading error, long parts (modulo 180 deg): median {test['yaw_deg_median']:.2f} deg, 95th percentile "
             f"{test['yaw_deg_p95']:.2f} deg, max {test['yaw_deg_max']:.1f} deg", "",
             f"{'part':8s} {'n':>4s} {'acc %':>6s} {'mm med':>7s} {'mm p95':>7s} {'deg med':>8s} {'deg p95':>8s}"]
    for c, v in test["per_class"].items():
        lines.append(f"{c:8s} {v['n']:4d} {v['acc'] * 100:6.1f} {v['e_mm_median']:7.2f} {v['e_mm_p95']:7.2f} "
                     f"{v.get('yaw_deg_median', float('nan')):8.2f} {v.get('yaw_deg_p95', float('nan')):8.2f}")
    lines += ["", "confusion (rows true, columns predicted): " + " ".join(classes)]
    lines += [f"{c:8s} " + " ".join(f"{n:5d}" for n in row) for c, row in zip(classes, test["confusion"])]
    open(os.path.join(ROOT, "results", "vision_offline.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
