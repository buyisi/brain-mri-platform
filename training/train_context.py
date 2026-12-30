"""从同一份二维基线出发，比较等量二维续训与三层训练。"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .context import OFFSETS, inflate, neighbors, stack_slices, predict_context
from .context_data import OUT
from .expanded import ROOT, read, sha, write_json
from .finetune import load_rows, measure, predict, volume
from .metrics import SegLoss
from .model import UNet2D
from .sampling import schedule
from .train import run_epoch

SEED = 251
BATCH = 8
RATE = 5e-5


def batches(out, rows, parts, rng, context):
    for start in range(0, len(rows), 12):
        block = []
        for row in rows[start:start+12]:
            a = volume(out, row)
            ids = parts[row["case"]]
            images = stack_slices(a[:, :4], neighbors(row["z"])[ids]) if context else a[ids, :4]
            block.append((images, a[ids, 4:5]))
        x, y = (np.concatenate(t) for t in zip(*block))
        idx = rng.permutation(len(x))
        for i in range(0, len(x), BATCH):
            j = idx[i:i+BATCH]
            yield torch.from_numpy(x[j]), torch.from_numpy(y[j])


def validation(out, rows, net, device, context):
    records = []
    for row in rows:
        a = volume(out, row)
        pred = (predict_context(net, a[:, :4], row["z"], device) if context
                else predict(net, a[:, :4], device))
        truth = a[:, 4].astype(bool)
        if truth.sum() != row["foreground"]:
            raise ValueError("验证标注与预处理不一致")
        records.append(dict(case=row["case"], **measure(pred,truth)))
    return records, {k:float(np.mean([r[k] for r in records])) for k in ("dice","iou","recall")}


def arm(out, train, val, ckpt, parts, context):
    folder = out if context else out/"control"
    folder.mkdir(exist_ok=True)
    if (folder/"best.pt").exists() or (folder/"history.json").exists():
        raise FileExistsError("训练记录已存在，请使用新目录")
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    source = ckpt["config"]
    arch = dict(source["model"], in_channels=12 if context else 4)
    net = UNet2D(**arch)
    net.load_state_dict(inflate(ckpt["state_dict"]) if context else ckpt["state_dict"])
    net.to(device, memory_format=torch.channels_last)
    objective = SegLoss(source["pos_weight"]).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=RATE,weight_decay=1e-4,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(parts), eta_min=RATE/10)
    scaler = torch.amp.GradScaler("cuda")
    cfg = dict(source,model=arch,params=sum(p.numel() for p in net.parameters()),
               offsets=OFFSETS if context else [0],padding="center",sampling="context" if context else "matched-2d",
               seed=SEED,epochs=len(parts),batch_size=BATCH,lr=RATE,min_lr=RATE/10,base_epoch=ckpt["epoch"],
               selection="validation patient Dice",manifest_sha256=sha(out/"split.json"),
               base_sha256=read(out/"split.json")["base_sha256"],
               samples_by_round=[sum(map(len,p.values())) for p in parts])
    write_json(folder/"config.json",cfg)
    history = []
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    rows = list(train)
    best = -1.
    for r in range(len(parts)+1):
        start = time.monotonic()
        train_metrics = {}
        if r:
            rng.shuffle(rows)
            stream = batches(out,rows,parts[r-1],rng,context)
            train_metrics = run_epoch(net,stream,objective,device,True,opt,scaler)
            sched.step()
        records, metrics = validation(out,val,net,device,context)
        if not r and context:
            baseline = read(out/"control/validation-0.json")
            if any(a["case"]!=b["case"] or abs(a["dice"]-b["dice"])>.001 for a,b in zip(records,baseline,strict=True)):
                raise ValueError("三层初始化与二维预测不一致")
        write_json(folder/f"validation-{r}.json",records)
        record = dict(round=r,train=train_metrics,**metrics,seconds=round(time.monotonic()-start,1))
        history.append(record)
        write_json(folder/"history.json",history)
        if r and metrics["dice"]>best:
            best, selected = metrics["dice"], r
            temp = folder/"weights.tmp"
            torch.save(dict(config=cfg,epoch=ckpt["epoch"]+r,val=metrics,state_dict=net.state_dict()),temp)
            temp.replace(folder/"best.pt")
        print("2.5D" if context else "2D",record,flush=True)
    return dict(best_sha256=sha(folder/"best.pt"),config_sha256=sha(folder/"config.json"),
                round=selected,val_dice=best)


def train_models(out):
    torch.set_num_threads(4)
    spec = read(out/"split.json")
    source = ROOT/spec["base"]
    train,val = load_rows(out,source)
    ckpt = torch.load(source,map_location="cpu",weights_only=True)
    if ckpt["config"]["threshold"]!=.5 or ckpt["config"]["channels"]!=["t1","t1ce","t2","flair"]:
        raise ValueError("基线配置不匹配")
    parts, stats = schedule(train,"stratified",SEED)
    write_json(out/"sampling.json",stats)
    ref = arm(out,train,val,ckpt,parts,False)
    new = arm(out,train,val,ckpt,parts,True)
    write_json(out/"locked.json",dict(**new,control=ref,split_sha256=sha(out/"split.json"),
                                      base_sha256=sha(source),threshold=.5))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    train_models(parser.parse_args().out)
