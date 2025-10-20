
## Overview
This codebase supports transfer motion files from ASAP type to GMT type, and use GMT framework to finish motion tracking on Unitree G1 robot.

## Installation

First, clone this repo and install all the dependencies:
```bash
git clone https://github.com/usfinea/rGMT_4allmotions.git
conda create -n gmt python=3.8 && conda activate gmt
pip3 install torch torchvision torchaudio
pip install "numpy==1.23.0" pydelatin tqdm opencv-python ipdb imageio[ffmpeg] mujoco mujoco-python-viewer scipy matplotlib
```

## Transfer Motions
Prepare the ASAP type motion file and run the command:
```
python transfer_pkl.py --motion_file [*.pkl]
```
or
```
python transfer_pkl_folder.py --motion_file [*]
```
where * contains all pkl files waiting to be transferred. New pkl file would be saved in the save path and named as **"gmt_*.pkl"**.

## Running

Then you can start to test the pretrained policy's performance on several example motions by running the following command:
```bash
python sim2sim.py --robot g1 --motion *.pkl
```
You can also view the kinematics motion by running:
```bash
python view_motion.py --motion *.pkl
```
The motions in [motions](assets/motions/) folder can be run as examples.

## Citation
If you find this codebase useful, please consider citing our work:
```bibtex
@article{chen2025gmt,
title={GMT: General Motion Tracking for Humanoid Whole-Body Control},
author={Chen, Zixuan and Ji, Mazeyu and Cheng, Xuxin and Peng, Xuanbin and Peng, Xue Bin and Wang, Xiaolong},
journal={arXiv:2506.14770},
year={2025}
}
```
