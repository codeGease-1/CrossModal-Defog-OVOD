"""Reuse archived trainers in a dedicated process and verify all frozen assets."""
from concurrent.futures import ThreadPoolExecutor
from scripts.wave2 import (w, S0, E0, E1, OR, ZERO, GRID, GO, SO, ROOT, RUN, LOCAL,
                           MANIFEST, CFG, sha256, read, atomic_json, Path, yaml, torch, shutil)
from scripts import train_phase3c2_external as ext
from scripts.prepare_phase3c1_rrshid import CACHE, SOURCE, RUN as RR
from scripts.run_phase3c1_rrshid import verify_preflight


def cache(d,a):
    if d=="rrshid":
        def ensure(item):
            rel, meta = item
            p = CACHE / rel
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(SOURCE/rel,p)
            assert sha256(p)==meta["sha256"]
        with ThreadPoolExecutor(10) as pool:
            list(pool.map(ensure,read(RR/"cache_index.json").items()))
        verify_preflight()
        return CACHE
    if a in (SO, GO):
        from scripts.wave1_overlap import prepare
        return prepare()
    return w.locked_cache()[0]


def config(d,a,seed,name):
    templates = {S0:"hold80_cos20/sate/S0_hold80",E0:"phase3c2_external_sota_closure/sate/E0_u80",
                 E1:"unified_hold80/sate/E1_u80",OR:"satehaze1k_clean624_truelupi_v2/E_lupi",
                 ZERO:"wave1/"+ZERO,SO:"wave1/"+SO,GRID:"wave1/"+GO,GO:"wave1/"+GO}
    template = ROOT/"configs"/(("rrshid_cluster_u80/"+a if d=="rrshid" else templates[a])+".yaml")
    cfg = yaml.safe_load(template.read_text())
    cfg["data"].update(root=str(cache(d,a)),split_manifest=str(w.OVERLAP if a in (SO,GO) else MANIFEST[d]))
    tr = cfg["training"]
    assert (tr["seed"],tr["epochs"],tr["learning_rate"],tr["batch_size"],cfg["data"]["crop_size"])==(42,100,2e-4,8,256)
    if a not in (GRID,GO):
        assert (tr["scheduler"],tr["hold_epochs"],tr["min_lr"])==("cosine",80,1e-6)
    tr.update(seed=seed,output_dir=str(RUN/name))
    assets = {}
    final = read(ROOT/"reports/phase3b_final_unified_hold80.json")
    rr = read(ROOT/"reports/phase3c1_rrshid_core_ladder.json")["checkpoint_sha256"]["final"]
    for label,src in cfg.get("teacher_checkpoints",{}).items():
        path = Path(src)
        assert path.name=="last.pt"
        if d=="rrshid":
            digest = rr[str(path.relative_to(RR))]
        elif a in (ZERO,OR):
            digest = w.PIVOT["check"]["T_priv_lupi"]["last_sha256"]
        elif a==E1:
            digest = final["sate"]["runs"]["T_priv_hold80"]["test"]["last"]["checkpoint_sha256"]
        else:
            digest = w.REFERENCE["T_rgb_hold80"]["test"]["last"]["checkpoint_sha256"]
        assert sha256(path)==digest
        assets[label] = digest
    if a==E1:
        f = Path(cfg["fusion_checkpoint"])
        h = rr[str(f.relative_to(RR))] if d=="rrshid" else final["protocol"]["fusion_sha256"]["sate"]
        assert sha256(f)==h
        assets["fusion"] = h
    if a in (OR,ZERO):
        assert cfg["distillation"].get("zero_teacher_veil",False)==(a==ZERO)
    p = CFG/(name+".yaml")
    if p.exists():
        assert yaml.safe_load(p.read_text())==cfg
    else:
        p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    atomic_json(RUN/name/"assets.json",dict(assets=assets,template=str(template.relative_to(ROOT)),
                template_sha256=sha256(template),manifest_sha256=sha256(Path(cfg["data"]["split_manifest"]))))
    return cfg


def launch(d,a,seed,name):
    cfg = config(d,a,seed,name)
    # Grid's historical helper hardcodes 42. Pair shuffle and worker streams by the new seed.
    def loader(ds,args,train):
        gen = torch.Generator().manual_seed(seed) if train else None
        return torch.utils.data.DataLoader(ds,batch_size=args.batch_size,shuffle=train,
            num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0,
            generator=gen,drop_last=False)
    ext.make_loader = loader
    w.RUN,w.LOCAL = RUN,LOCAL
    w.val = lambda r: (r["val_overall"] if "val_overall" in r else next(iter(r["evaluation_by_subset"].values())))["psnr"]
    w.train(name,cfg)
