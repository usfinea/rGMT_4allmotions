import numpy as np
import argparse
import joblib
import pickle
import os
from ipdb import set_trace as xxxx


##############################################

# python transfer_pkl.py --motion_file *{/*.pkl}

##############################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--motion_file', type=str, default="motions")
    args = parser.parse_args()

    # create template
    demo_path = "assets/motions/dance.pkl"
    with open(demo_path, 'rb') as f:
        demo = pickle.load(f)

    # to-do list
    pkl_name_list = os.listdir(args.motion_file)
    for pkl_name in pkl_name_list:
        save_path = args.motion_file + '/' + 'gmt_' + pkl_name

        # read pkl to tranferred
        _pkl = joblib.load(args.motion_file + pkl_name)
        for name, _ in _pkl.items():
            pkl = _pkl[name]

        # write new pkl
        demo['fps'] = pkl['fps']
        demo['root_pos'] = pkl['root_trans_offset']
        demo['root_rot'] = pkl['root_rot']
        demo['dof_pos'] = pkl['dof']
        demo['local_body_pos'] = pkl['smpl_joints']

        # save file
        with open(save_path, 'wb') as f:
            pickle.dump(demo, f)