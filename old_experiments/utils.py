import random
import numpy as np
import torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    

def save_model(model,path):
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), path)
    
    
def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location = device))

    model.to(device)
    model.eval()
    return model 

