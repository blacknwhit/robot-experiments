"""Worker-local OpenPI transforms and precomputed varlen indices for pinned transfer."""
import os
from pathlib import Path
import numpy as np
import torch

class Collate:
    def __init__(self, config):
        self.resources=dict(tokenizer=config['resources']['tokenizer'],norm_assets=str(Path(config['resources']['norm_stats']).parent))
        self.transform=None

    def __call__(self,rows):
        from windows import focal_component
        adapter=focal_component('adapter')
        from robonly_suffix.packed_attention import packing_indices
        from robonly_suffix.train_inputs import CAMERAS
        if self.transform is None:
            os.environ['OMP_NUM_THREADS']='1'
            torch.set_num_threads(1)
            self.transform=adapter.Preprocessor(self.resources)
        data=adapter.stack_tree([self.transform(r['example']) for r in rows])
        image_mask=np.stack([data['image_mask'][key] for key in CAMERAS],axis=1)
        pad=np.concatenate((np.repeat(image_mask,256,axis=1),data['tokenized_prompt_mask']),axis=1)
        return dict(inputs=adapter.tree_map(torch.from_numpy,data),traj=torch.from_numpy(np.stack([r['traj'] for r in rows])),
                    valid=torch.from_numpy(np.stack([r['valid'] for r in rows])),packing=packing_indices(pad),
                    index=torch.tensor([r['index'] for r in rows],dtype=torch.int64))
