"""Controlled neural exit-selector ablations, with a separate fit/report boundary.

python router_study.py fit
python router_study.py report

Prepare fresh backbones with router_study_data.py first. This study never opens
the official test partition. Computation is matched by randomized real policies;
macro-F1 is computed from their actual predictions, never interpolated.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exit_outputs import ComputeProfile, macro_f1, softmax
from model import build_model, count_multiply_adds
from router import file_sha256
from router_study_data import read_official_training, write_json
from rules import first_stop
from tune import THRESHOLDS

GRID = (0.0, *np.geomspace(.0001, 4, 61).tolist(), 10.0, 100.0)
SETTINGS = dict(hidden=64,epochs=50,batch_size=128,lr=.001,weight_decay=.01,dropout=.1,
                policy_target="softmax(-(observed error + lambda * compute - minimum risk)/temperature)",
                policy_loss="cross entropy to cost-derived soft choice targets",temperature=[.1,.01],
                training_penalty="log-uniform 0.001..4, with 5% zero",policy_grid=list(GRID),
                randomization="paired image-ID splitmix64; one policy draw per image",
                forced_endpoints="router still executes once; its MACs are charged")


def prefix_inputs(h1, h2, logits1, logits2, mode="base"):
    pooled = F.adaptive_avg_pool2d(h2, 4).flatten(1)
    p2 = logits2.softmax(-1)
    base = torch.cat((pooled, p2), 1)
    if mode == "base":
        return base
    if mode != "history":
        raise ValueError("unknown feature mode")
    p1 = logits1.softmax(-1)
    tops1, tops2 = p1.topk(2, dim=-1).values, p2.topk(2, dim=-1).values
    stats = torch.stack((-(p1 * p1.clamp_min(1e-12).log()).sum(-1),
                         -(p2 * p2.clamp_min(1e-12).log()).sum(-1),
                         tops1[:, 0] - tops1[:, 1], tops2[:, 0] - tops2[:, 1],
                         (p1.argmax(-1) != p2.argmax(-1)).float(), (p2-p1).abs().amax(-1)), 1)
    delta = F.adaptive_avg_pool2d(h2-h1, 4).flatten(1)
    return torch.cat((base, p1, logits1, logits2, p2-p1, delta, stats), 1)


class StudyRouter(nn.Module):
    def __init__(self, input_dim, candidates, objective="bce", features="base", hidden=64):
        super().__init__()
        if objective not in ("bce", "policy") or features not in ("base", "history"):
            raise ValueError("invalid objective or features")
        if sorted(set(candidates)) != list(candidates) or min(candidates) < 2:
            raise ValueError("candidates must be unique, sorted exits from 2 onward")
        self.config = dict(input_dim=input_dim, candidates=list(candidates), objective=objective,
                           features=features, hidden=hidden)
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))
        self.net = nn.Sequential(nn.Linear(input_dim + (objective == "policy"), hidden), nn.ReLU(),
                                 nn.Dropout(.1), nn.Linear(hidden, len(candidates)))

    @property
    def multiply_adds(self):
        return sum(m.in_features*m.out_features for m in self.net if isinstance(m, nn.Linear))

    def forward(self, features, penalties=0.0):
        z = (features-self.mean)/self.scale
        if self.config["objective"] == "policy":
            p = torch.as_tensor(penalties, device=z.device, dtype=z.dtype).expand(len(z))
            z = torch.cat((z, (torch.log10(p.clamp_min(.0001))/4)[:, None]), 1)
        return self.net(z)


def candidate_costs(profile, router):
    candidates = np.array(router.config["candidates"])
    values = profile.cumulative(all_heads=False)[candidates-1].astype(np.float64)
    values += router.multiply_adds + profile.heads[1]*(candidates != 2)
    if router.config["features"] == "history":
        values += profile.heads[0]
    return values/profile.full


def policy_loss(logits, wrong, penalties, costs, temperature):
    """Cost-sensitive choice supervision from every candidate's observed regret.

    Every action's training outcome is known offline. No policy gradient or
    inference-time trial of alternative exits is required.
    """
    risk = wrong + penalties[:, None]*costs[None, :]
    regret = risk-risk.amin(-1, keepdim=True)
    # Soft cost-derived targets keep a confident wrong decision trainable. A
    # bare expected-regret loss can saturate before learning budget dependence.
    targets = torch.softmax(-regret/max(temperature,.001),-1)
    return -(targets*F.log_softmax(logits,-1)).sum(-1).mean()


def train_selector(features, all_logits, labels, config, costs, seed, epochs=50):
    torch.manual_seed(seed)
    model = StudyRouter(features.shape[1], **{k: config[k] for k in ("candidates", "objective", "features")})
    x = torch.from_numpy(features.astype(np.float32))
    correct = torch.from_numpy((all_logits.argmax(-1)[:, np.array(config["candidates"])-1] == labels[:, None]).astype(np.float32))
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.0001))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed+8641)
    cost_tensor = torch.tensor(costs, dtype=torch.float32)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(x), generator=generator).split(128):
            optimizer.zero_grad(set_to_none=True)
            if config["objective"] == "bce":
                loss = F.binary_cross_entropy_with_logits(model(x[batch]), correct[batch])
            else:
                penalties = torch.exp(torch.rand(len(batch), generator=generator)*math.log(4000)+math.log(.001))
                penalties[torch.rand(len(batch), generator=generator) < .05] = 0
                loss = policy_loss(model(x[batch], penalties), 1-correct[batch], penalties,
                                   cost_tensor, .1-(.09*epoch/max(1, epochs-1)))
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        losses.append(total/len(x))
    return model.eval(), losses


def coins_for(image_ids, seed=0):
    """Stateless paired randomization, independent of labels and batch boundaries."""
    z = np.asarray(image_ids, dtype=np.uint64) + np.uint64((int(seed)*104729+991) & ((1<<64)-1))
    z = (z ^ (z >> np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    z ^= z >> np.uint64(31)
    return (z >> np.uint64(11)).astype(np.float64)/(1<<53)


@torch.no_grad()
def selector_exits(model, features, costs, setting):
    n = len(features)
    candidates = np.array(model.config["candidates"])
    if "force" in setting:
        return np.full(n, setting["force"], dtype=np.int64)
    penalty = setting["penalty"]
    output = model(torch.from_numpy(features.astype(np.float32)), penalty)
    if model.config["objective"] == "bce":
        scores = output.sigmoid().numpy() - penalty*costs[None, :]
    else:
        scores = output.numpy()
    return candidates[scores.argmax(-1)]


def mixed_selector_exits(model, features, costs, operating, ids, seed):
    lo = selector_exits(model, features, costs, operating["lower"])
    hi = selector_exits(model, features, costs, operating["upper"])
    return np.where(coins_for(ids, seed) < operating["weight"], hi, lo)


def baseline_exits(probabilities, setting):
    if "force" in setting:
        return np.full(len(probabilities), setting["force"], dtype=np.int64)
    return first_stop(probabilities.max(-1) >= setting["threshold"])


def mixed_baseline_exits(probabilities, operating, ids, seed):
    return np.where(coins_for(ids, seed) < operating["weight"],
                    baseline_exits(probabilities, operating["upper"]), baseline_exits(probabilities, operating["lower"]))


def measure(logits, labels, exits, costs):
    predicted = logits[np.arange(len(exits)), exits-1].argmax(-1)
    return {"macro_f1": macro_f1(labels, predicted, logits.shape[-1]), "accuracy":float((labels == predicted).mean()),
            "compute":float(np.asarray(costs)[exits-1].mean()),
            "exit_counts":np.bincount(exits, minlength=logits.shape[1]+1)[1:].tolist()}


def full_cost_array(candidates, values, num_exits=10):
    result = np.full(num_exits, np.nan)
    result[np.array(candidates)-1] = values
    return result


def operating_point(points, budget):
    """Bracket expected compute with neighbouring distinct-cost real policies."""
    by_cost = {}
    for p in points:
        key = round(p["compute"], 12)
        if key not in by_cost or p["macro_f1"] > by_cost[key]["macro_f1"]:
            by_cost[key] = p
    ordered = sorted(by_cost.values(), key=lambda p:p["compute"])
    for p in ordered:
        if abs(p["compute"]-budget) < 1e-10:
            return {"lower":p["setting"],"upper":p["setting"],"weight":0.0,"expected_tuning_compute":p["compute"]}
    for lo, hi in zip(ordered, ordered[1:]):
        if lo["compute"] < budget < hi["compute"]:
            w = (budget-lo["compute"])/(hi["compute"]-lo["compute"])
            return {"lower":lo["setting"],"upper":hi["setting"],"weight":float(w),"expected_tuning_compute":budget}
    raise ValueError("budget is outside the policy's reachable range")


def curve_for_selector(model, features, logits, labels, costs):
    candidates = model.config["candidates"]
    all_costs = full_cost_array(candidates, costs, logits.shape[1])
    settings = [{"penalty":float(p)} for p in GRID] + [{"force":candidates[0]}, {"force":candidates[-1]}]
    return [{"setting":s, **measure(logits, labels, selector_exits(model, features, costs, s), all_costs)} for s in settings]


def curve_for_baseline(logits, labels, profile, fixed=False):
    settings = ([{"force":i} for i in range(1, logits.shape[1]+1)] if fixed
                else [{"threshold":float(q)} for q in (*THRESHOLDS,1.1)])
    p = softmax(logits)
    return [{"setting":s,**measure(logits, labels, baseline_exits(p,s),profile.fractions(all_heads=not fixed))} for s in settings]


@torch.no_grad()
def execute_routed(backbone, selector, images, costs, operating, coins):
    """One selector call per image, one shared prefix, no future-head observations."""
    if backbone.training or selector.training:
        raise ValueError("inference requires eval mode")
    h = backbone._stem(images)
    h1 = backbone.blocks[0](h)
    h2 = backbone.blocks[1](h1)
    l2 = backbone.heads[1](h2)
    l1 = backbone.heads[0](h1) if selector.config["features"] == "history" else l2
    features = prefix_inputs(h1,h2,l1,l2,selector.config["features"])
    use_hi = np.asarray(coins) < operating["weight"]
    lo, hi = operating["lower"], operating["upper"]
    penalties = np.where(use_hi,hi.get("penalty",0.0),lo.get("penalty",0.0))
    output = selector(features,torch.from_numpy(penalties.astype(np.float32)))
    if selector.config["objective"] == "bce":
        scores = output.sigmoid().numpy()-penalties[:,None]*costs[None,:]
    else:
        scores = output.numpy()
    chosen = np.array(selector.config["candidates"])[scores.argmax(-1)]
    if "force" in lo:
        chosen[~use_hi] = lo["force"]
    if "force" in hi:
        chosen[use_hi] = hi["force"]
    exits = torch.from_numpy(chosen)
    logits = torch.empty((len(images),backbone.num_classes),dtype=images.dtype)
    stopped = exits == 2
    logits[stopped] = l2[stopped]
    running = torch.arange(len(images))[~stopped]
    h = h2[~stopped]
    for k in range(3,backbone.num_exits+1):
        if not len(running):
            break
        h = backbone.blocks[k-1](h)
        stopped = exits[running] == k
        if stopped.any():
            logits[running[stopped]] = backbone.heads[k-1](h[stopped])
        running,h = running[~stopped],h[~stopped]
    return logits, exits


def load_protocol(root):
    protocol = json.loads((Path(root)/"protocol.json").read_text())
    if protocol["version"] != 1:
        raise ValueError("unsupported protocol")
    return protocol


def cache_for_seed(root, cache_dir, data_dir, seed):
    protocol = load_protocol(root)
    folder = Path(root)/f"seed{seed}"
    backbone_path = folder/"backbone.pt"
    history = json.loads((folder/"backbone_history.json").read_text())
    if history["history"][-1]["epoch"] != protocol["backbone_epochs"]:
        raise ValueError("backbone training must finish before collecting selector data")
    digest = file_sha256(backbone_path)
    protocol_digest = file_sha256(Path(root)/"protocol.json")
    path = Path(cache_dir)/f"seed{seed}.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            cache = {n:f[n] for n in f.files}
        if str(cache["backbone_hash"]) != digest or str(cache["protocol_hash"]) != protocol_digest:
            raise ValueError("cached data uses another backbone or protocol")
        return cache
    x,y,data_digest = read_official_training(data_dir)
    if data_digest != protocol["training_data_sha256"]:
        raise ValueError("training corpus differs from protocol")
    saved = torch.load(backbone_path,weights_only=True,map_location="cpu")
    model = build_model(saved["model_config"]).eval()
    model.load_state_dict(saved["model_state"])
    ids = np.array(protocol["partitions"]["fit"]+protocol["partitions"]["tune"]+protocol["partitions"]["report"])
    base,history,outputs = [],[],[]
    with torch.no_grad():
        for batch in np.array_split(ids,math.ceil(len(ids)/128)):
            h = model._stem(torch.from_numpy(x[batch]))
            logits = []
            h1 = None
            for k,(block,head) in enumerate(zip(model.blocks,model.heads),1):
                h = block(h)
                logits.append(head(h))
                if k == 1:
                    h1 = h
                if k == 2:
                    base.append(prefix_inputs(h1,h,logits[0],logits[1],"base").numpy())
                    history.append(prefix_inputs(h1,h,logits[0],logits[1],"history").numpy())
            outputs.append(torch.stack(logits,1).numpy())
    cache = dict(ids=ids,labels=y[ids],base=np.concatenate(base),history=np.concatenate(history),logits=np.concatenate(outputs),
                 backbone_hash=np.array(digest),protocol_hash=np.array(protocol_digest),
                 profile=np.array(json.dumps(count_multiply_adds(model))))
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**cache)
    return cache


def fit_study(args):
    root = args.root
    protocol = load_protocol(root)
    settings_path = root/"router_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != SETTINGS:
        raise ValueError("router settings changed after fitting began")
    if not settings_path.exists():
        write_json(settings_path,SETTINGS)
    for seed in args.seeds:
        c = cache_for_seed(root,args.cache_dir,args.data_dir,seed)
        positions = {int(n):i for i,n in enumerate(c["ids"])}
        tuning = np.array([positions[n] for n in protocol["partitions"]["tune"]])
        profile = ComputeProfile.from_dict(json.loads(str(c["profile"])))
        for name,config in protocol["variants"].items():
            folder = root/f"seed{seed}"
            target = folder/f"{name}_router.pt"
            selection_path = folder/f"{name}_selection.json"
            if target.exists() and selection_path.exists():
                print(f"Seed {seed} {name}: fitted",flush=True)
                continue
            fit_ids = protocol["small_fit_ids"] if config["fit_images"] == 3000 else protocol["partitions"]["fit"]
            fit = np.array([positions[n] for n in fit_ids])
            features = c[config["features"]]
            dummy = StudyRouter(features.shape[1],**{k:config[k] for k in ("candidates","objective","features")})
            costs = candidate_costs(profile,dummy)
            model,losses = train_selector(features[fit],c["logits"][fit],c["labels"][fit],config,costs,seed,protocol["router_epochs"])
            points = curve_for_selector(model,features[tuning],c["logits"][tuning],c["labels"][tuning],costs)
            policies = {str(b):operating_point(points,b) for b in protocol["budgets"]}
            bundle = dict(type="study_router",version=1,config=model.config,router_state=model.state_dict(),
                          costs=costs.tolist(),policies=policies,seed=seed,variant=name,
                          backbone_hash=str(c["backbone_hash"]),protocol_hash=str(c["protocol_hash"]))
            torch.save(bundle,target)
            selection = dict(variant=name,seed=seed,training_images=len(fit),config=config,losses=losses,
                             feature_dim=features.shape[1],router_macs=model.multiply_adds,costs=costs.tolist(),
                             policies=policies,tuning_curve=points,router_sha256=file_sha256(target))
            write_json(selection_path,selection)
            print(f"Seed {seed} {name}: fit={len(fit)}, features={features.shape[1]}, loss={losses[-1]:.4f}",flush=True)
        for fixed,name in ((False,"confidence"),(True,"fixed")):
            points = curve_for_baseline(c["logits"][tuning],c["labels"][tuning],profile,fixed)
            write_json(folder/f"{name}_selection.json",dict(policies={str(b):operating_point(points,b) for b in protocol["budgets"]},tuning_curve=points))
    # Hash all weights and selected policies before reporting can begin.
    if set(args.seeds) == set(protocol["seeds"]):
        paths = sorted([*root.glob("seed*/*_router.pt"),*root.glob("seed*/*_selection.json"),*root.glob("seed*/backbone.pt"),root/"protocol.json",settings_path])
        write_json(root/"selection_manifest.json",{str(p.relative_to(root)):file_sha256(p) for p in paths})


def summarize(per_seed, names, budgets):
    summary = {}
    for b in map(str,budgets):
        summary[b] = {}
        base = np.array([s["confidence"][b]["macro_f1"] for s in per_seed.values()])
        base_cost = np.mean([s["confidence"][b]["compute"] for s in per_seed.values()])
        for name in names:
            f1 = np.array([s[name][b]["macro_f1"] for s in per_seed.values()])
            cost = float(np.mean([s[name][b]["compute"] for s in per_seed.values()]))
            difference = f1-base
            sd = float(difference.std(ddof=1)) if len(f1)>1 else 0.0
            summary[b][name] = dict(macro_f1_mean=float(f1.mean()),macro_f1_sd=float(f1.std(ddof=1)) if len(f1)>1 else 0,
                                    compute_mean=cost,diff_vs_confidence_mean=float(difference.mean()),diff_vs_confidence_sd=sd,
                                    passes=bool(name not in ("confidence","fixed","baseline") and difference.mean()>=.001
                                                and difference.mean()>sd and cost<=base_cost+.01))
    return summary


def report_study(args):
    root = args.root
    out = root/"neural_report.json"
    if out.exists():
        raise ValueError("neural report already exists; reporting is not rerun")
    protocol = load_protocol(root)
    manifest = json.loads((root/"selection_manifest.json").read_text())
    for path,digest in manifest.items():
        if file_sha256(root/path) != digest:
            raise ValueError("a selected model or policy changed after fitting")
    per_seed = {}
    checks = {}
    # Original pixels are used only to verify execution of already frozen choices.
    x,_,_ = read_official_training(args.data_dir)
    for seed in protocol["seeds"]:
        c = cache_for_seed(root,args.cache_dir,args.data_dir,seed)
        report = np.flatnonzero(np.isin(c["ids"],protocol["partitions"]["report"]))
        ids,logits,labels = c["ids"][report],c["logits"][report],c["labels"][report]
        profile = ComputeProfile.from_dict(json.loads(str(c["profile"])))
        folder = root/f"seed{seed}"
        rows = {}
        saved = torch.load(folder/"backbone.pt",weights_only=True,map_location="cpu")
        backbone = build_model(saved["model_config"]).eval()
        backbone.load_state_dict(saved["model_state"])
        checks[str(seed)] = {}
        for name in protocol["variants"]:
            bundle = torch.load(folder/f"{name}_router.pt",weights_only=True,map_location="cpu")
            model = StudyRouter(**bundle["config"]).eval()
            model.load_state_dict(bundle["router_state"])
            costs = np.array(bundle["costs"])
            all_costs = full_cost_array(model.config["candidates"],costs)
            features = c[model.config["features"]][report]
            rows[name] = {}
            for b,operating in bundle["policies"].items():
                exits = mixed_selector_exits(model,features,costs,operating,ids,seed)
                rows[name][b] = measure(logits,labels,exits,all_costs)
                count = min(128,len(ids))
                actual,chosen = execute_routed(backbone,model,torch.from_numpy(x[ids[:count]]),costs,operating,coins_for(ids[:count],seed))
                expected = logits[np.arange(count),exits[:count]-1].argmax(-1)
                if not (np.array_equal(chosen.numpy(),exits[:count]) and np.array_equal(actual.argmax(-1).numpy(),expected)):
                    raise RuntimeError(f"cached and executable routing differ: seed {seed} {name} budget {b}")
                checks[str(seed)][f"{name}/{b}"] = {"images":count,"exits_and_classes_match":True}
        for fixed,name in ((False,"confidence"),(True,"fixed")):
            selected = json.loads((folder/f"{name}_selection.json").read_text())
            rows[name] = {}
            for b,operating in selected["policies"].items():
                exits = mixed_baseline_exits(softmax(logits),operating,ids,seed)
                rows[name][b] = measure(logits,labels,exits,profile.fractions(all_heads=not fixed))
        per_seed[str(seed)] = rows
        print(f"Seed {seed}: frozen neural policies reported on {len(ids)} images",flush=True)
    names = [*protocol["variants"],"confidence","fixed"]
    summary = summarize(per_seed,names,protocol["budgets"])
    passing = [name for name in protocol["variants"] if summary["0.6"][name]["passes"]]
    result = dict(protocol_hash=file_sha256(root/"protocol.json"),manifest_hash=file_sha256(root/"selection_manifest.json"),
                  per_seed=per_seed,summary=summary,execution_checks=checks,passing_changes=passing,
                  boosting_fallback_required=not bool(passing),evaluation="exploratory training-corpus holdout; official test untouched")
    write_json(out,result)
    print(json.dumps({"primary":summary["0.6"],"passing_changes":passing,"boosting_fallback_required":not bool(passing)},indent=2),flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["fit","report"])
    p.add_argument("--root",type=Path,default=Path("experiments/router_study"))
    p.add_argument("--cache-dir",type=Path,default=Path("results/router_study"))
    p.add_argument("--data-dir",type=Path,default=Path("data/vision"))
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2,3,4])
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.command == "report" and sorted(args.seeds) != [0,1,2,3,4]:
        p.error("report requires all five seeds")
    return fit_study(args) if args.command == "fit" else report_study(args)


if __name__ == "__main__":
    main()
