# Python built-in libs for handling filesystems
import sys, os, json, pickle, csv, re, random, math, logging, importlib, argparse, time, datetime, typing
from os.path import join, basename, exists, splitext, dirname, isdir, isfile, relpath
from pathlib import Path
from shutil import copy, copytree, rmtree
from copy import deepcopy
from glob import glob, iglob
# Python utility packages for productivity
from tqdm import tqdm, trange
from tqdm.contrib import tzip
# PyTorch packages
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision, monai, monai.transforms, monai.data, monai.visualize, accelerate, accelerate.logging, accelerate.utils
from torch.utils.data import Dataset, DataLoader, DistributedSampler, RandomSampler, WeightedRandomSampler


"""
Implementation of Multi-processing
"""
import multiprocessing.pool as mpp, typing, os, time
from tqdm.auto import tqdm

def istarmap(self, func, iterable, chunksize=1):
    """
    starmap-version of imap
    """
    self._check_running()
    if chunksize < 1:
        raise ValueError(f"Chunksize must be 1+, not {chunksize}")
    task_batches = mpp.Pool._get_tasks(func, iterable, chunksize)
    result = mpp.IMapIterator(self)
    self._taskqueue.put((
            self._guarded_task_generation(result._job, mpp.starmapstar, task_batches),
            result._set_length
        ))
    return (item for chunk in result for item in chunk)

mpp.Pool.istarmap = istarmap

def run_istarmap(func, *args, num_processes=os.cpu_count(), skip_none=False, use_tqdm=True):
    args = list(args)
    num_processes = min(os.cpu_count(), min(num_processes, len(args[0])))
    
    rets = []
    
    for idx, arg in enumerate(args[1:], start=1):
        if not isinstance(arg, typing.Iterable) or isinstance(arg, str) or len(arg) != len(args[0]):
            args[idx] = [arg] * len(args[0])

    with tqdm(total=len(args[0]), colour="green", dynamic_ncols=True, disable=not use_tqdm) as pbar:
        with mpp.Pool(num_processes) as pool:
            for ret in pool.istarmap(func, zip(*args)):
                if skip_none and ret is None:
                    continue
                rets.append(ret)
                pbar.update(1)
    return rets