import numpy as np
import argparse
import joblib
import pickle
from ipdb import set_trace as xxxx


##############################################

# python transfer_pkl.py --motion_file *.pkl

##############################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--motion_file', type=str, default="walk_stand.pkl")
    args = parser.parse_args()

    save_path = args.motion_file.split('.')[0] + "_gmt.pkl"

    # create template
    demo_path = "assets/motions/dance.pkl"
    with open(demo_path, 'rb') as f:
        demo = pickle.load(f)

    # read pkl to tranferred
    _pkl = joblib.load(args.motion_file)
    for name, _ in _pkl.items():
        pkl = _pkl[name]

    # write new pkl
    demo['fps'] = pkl['fps']
    demo['root_pos'] = pkl['root_trans_offset']
    demo['root_rot'] = pkl['root_rot']
    demo['dof_pos'] = pkl['dof']
    demo['local_body_pos'] = pkl['smpl_joints']


    xxxx()
    # save file
    with open(save_path, 'wb') as f:
        pickle.dump(demo, f)