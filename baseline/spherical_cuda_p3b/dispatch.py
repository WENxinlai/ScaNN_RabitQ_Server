"""Explicitly authorized device migration without changing measured source files."""
import os,sys
from . import common
if 'P3B_GPU' in os.environ:
    common.GPU=os.environ['P3B_GPU']
    os.environ['CUDA_VISIBLE_DEVICES']=common.GPU
# CUDA-visible device is set before importing torch/worker.
from .worker import main
if __name__=='__main__':main(sys.argv[1],float(sys.argv[2]),sys.argv[3])
