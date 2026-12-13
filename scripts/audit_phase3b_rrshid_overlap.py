"""Report only cross-split duplicate counts for the archive's 256px clear RGB pairs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.satehaze1k_scene_scan import load_target, phase_peaks, spectra, verify
from scripts.prepare_phase3b_locked import CONTROL, DISK

SPLITS = ("train", "val", "test")
LABELS = ("thin_fog", "moderate_fog", "thick_fog")


def main():
    began = time.perf_counter()
    root = DISK/"datasets/RRSHID"
    labels, paths = [], []
    for split in SPLITS:
        for haze in LABELS:
            target, = (p for p in (root/haze/split).iterdir() if p.is_dir() and p.name.lower() in {"clear","gt"})
            paths.extend(sorted(target.glob("*.png")))
            labels.extend([split] * len(list(target.glob("*.png"))))
    assert Counter(labels) == dict(train=2441,val=308,test=304)
    with ThreadPoolExecutor(max_workers=12) as workers:
        loaded = list(workers.map(load_target,paths))
    images = np.stack([image for image,_ in loaded])
    hashes = np.asarray([digest for _,digest in loaded],dtype="V32")
    assert images.shape == (3053,256,256)
    del loaded
    device = torch.device("cuda")
    frequency = torch.cat([spectra(torch.as_tensor(images[i:i+64],device=device).float())
                           for i in range(0,len(images),64)])
    counts = {}
    labels = np.asarray(labels)
    for split_i, split_a in enumerate(SPLITS):
        ids_a = np.flatnonzero(labels==split_a)
        for split_b in SPLITS[split_i+1:]:
            ids_b = np.flatnonzero(labels==split_b)
            a,b = np.repeat(ids_a,len(ids_b)),np.tile(ids_b,len(ids_a))
            exact = hashes[a]==hashes[b]
            unique_a, unique_b = set(a[exact]),set(b[exact])
            translations = 0
            for start in range(0,len(a),192):
                end = start+192
                left,right = a[start:end][~exact[start:end]],b[start:end][~exact[start:end]]
                if not len(left):
                    continue
                peaks, locations = phase_peaks(frequency,torch.as_tensor(left,device=device),
                                               torch.as_tensor(right,device=device),(256,256))
                for x,y,peak,loc in zip(left,right,peaks.cpu().numpy(),locations.cpu().numpy()):
                    if verify(images,x,y,peak,loc):
                        translations += 1
                        unique_a.add(x)
                        unique_b.add(y)
            counts[f"{split_a}--{split_b}"] = {
                "cross_pairs_checked": len(a),"exact_decoded_rgb_pairs": int(exact.sum()),
                "additional_translation_pairs": translations,"confirmed_pairs": int(exact.sum())+translations,
                "unique_images_with_match": {split_a:len(unique_a),split_b:len(unique_b)},
            }
            print(f"{split_a}--{split_b}",counts[f"{split_a}--{split_b}"],flush=True)
    data = {"domain":"RRSHID","images":dict(Counter(labels)),"pairs":counts,
            "procedure":"Exact decoded RGB equality and full-resolution integer phase-correlation peak "
                        "verification using the same nonwrapping SateHaze1k thresholds. "
                        "Minimum overlap 0.20, luma cosine 0.94 and both gradient cosines at least 0.65.",
            "seconds":time.perf_counter()-began}
    tmp=CONTROL/"rrshid_overlap.tmp"
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(CONTROL/"rrshid_overlap.json")


if __name__=="__main__":
    main()
