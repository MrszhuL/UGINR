import torch as th
import numpy as np
import pandas as pd
import json
import time
import vtkmodules.all as vtk
import argparse
import random

from sklearn.cluster import KMeans
from siren import FieldNet, compute_num_neurons
from net_coder import SirenEncoder


from mydata import VolumeDataset
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler


parser = argparse.ArgumentParser()

parser.add_argument('--d_in', type=int, default=3, help='spatial dimension')
parser.add_argument('--d_out', type=int, default=1, help='scalar field')


parser.add_argument('--n_layers', type=int, default=8, help='number of layers')
parser.add_argument('--w0', default=30, help='scale for SIREN')

parser.add_argument('--compression_ratio', type=float, default=60, help='compression ratio')

parser.add_argument('--batchSize', type=int, default=1024, help='batch size')
parser.add_argument('--oversample', type=int, default=16, help='how much to sample within batch items')
parser.add_argument('--num_workers', type=int, default=4)

parser.add_argument('--lr', type=float, default=5e-5, help='learning rate, default=5e-5')
parser.add_argument('--n_passes', type=float, default=75, help='number of passes to make over the volume, default=50')
parser.add_argument('--pass_decay', type=float, default=20, help='frequency at which to decay learning rate, default=15')
parser.add_argument('--lr_decay', type=float, default=.2, help='learning rate decay, default=.2')
parser.add_argument('--gid', type=int, default=0, help='gpu device id')

# booleans and their defaults
parser.add_argument('--cuda', dest='cuda', action='store_true', help='enables cuda')
parser.add_argument('--no-cuda', dest='cuda', action='store_false', help='disables cuda')
parser.set_defaults(cuda=True)

parser.add_argument('--is-residual', dest='is_residual', action='store_true', help='use residual connections')
parser.add_argument('--not-residual', dest='is_residual', action='store_false', help='don\'t use residual connections')
parser.set_defaults(is_residual=True)

parser.add_argument('--enable-vol-debug', dest='vol_debug', action='store_true', help='write out ground-truth, and predicted, volume at end of training')
parser.add_argument('--disable-vol-debug', dest='vol_debug', action='store_false', help='do not write out volumes')
parser.set_defaults(vol_debug=True)


opt = parser.parse_args()
print(opt)
device = th.device('mps') if opt.cuda else 'cpu'




netpth=th.load('./thenet_airplane_valuecluster75.pth')
volume=np.load("/Users/mac/Desktop/neurcomp-main/volumes/airplane_U_qem_tri.npy").astype(np.float32)
volume = th.from_numpy(volume)



with open('./thenet_airplane_valuecluster75.json') as f:
    jsondata = json.load(f)

n_clusters = 75
kmeans = KMeans(n_clusters=n_clusters,n_init=10)

kmeans.fit(volume[:,3].reshape(-1,1))
density_regions=dict({})
groups = kmeans.labels_

for i in range(n_clusters):
    group_indices = np.where(groups == i)
    group_data = volume[group_indices]
    density_regions[i]=group_data




def create_data_loading(volume):

    raw_min = th.tensor([th.min(volume,axis=0).values[3]],dtype=volume.dtype)
    raw_max = th.tensor([th.max(volume,axis=0).values[3]],dtype=volume.dtype)
    new_vol = th.cat([volume[:,:3],(2.0*((volume[:,3]-raw_min)/(1e-9 if raw_max==raw_min else raw_max-raw_min)-0.5)).unsqueeze(-1)],dim=1)

    dataset = VolumeDataset(new_vol,16)


    if opt.cuda:
        global_min_bb = dataset.min_bb.to(device)
        global_max_bb = dataset.max_bb.to(device)
        v_res = dataset.vol_res_float.to(device)
        v = new_vol.to(device)
    #
    else:
        print("No mps")
        global_min_bb = dataset.min_bb
        global_max_bb = dataset.max_bb
        v_res = dataset.vol_res_float
        v = new_vol
    #
    return v,v_res,global_min_bb,global_max_bb,dataset
#





final_vol=th.zeros([1,4],dtype=volume.dtype)
value_vol=th.zeros([1],dtype=volume.dtype)
first_tick = time.time()

for fiels ,pointdata4 in enumerate(density_regions.values()):
    print(fiels,'/75 in total')
    if fiels == len(density_regions):
        break
    vol_res=pointdata4.shape[0]

    opt.layers = []
    for idx in range(opt.n_layers):
        opt.layers.append(jsondata['layers'][str(fiels)][idx])


    # network
    net = FieldNet(opt)
    if opt.cuda:
        net.to(device)
    net.load_state_dict(netpth[fiels])
    print(net)

   

    num_net_params = 0
    for layer in net.parameters():
        num_net_params += layer.numel()
    print('number of network parameters:',num_net_params,'volume resolution:',th.max(pointdata4,axis=0).values[:3]-th.min(pointdata4,axis=0).values[:3]+th.tensor([1,1,1]))
    print('compression ratio:',pointdata4.shape[0]/num_net_params)
    compression_ratio = pointdata4.shape[0]/num_net_params
    vol_res=pointdata4.shape[0]

    opt.manualSeed = random.randint(1, 10000)  # fix seed
    random.seed(opt.manualSeed)
    th.manual_seed(opt.manualSeed)

    n_seen,n_iter = 0,0
    tick = time.time()
    
    # center=th.tensor(kmeans.cluster_centers_[fiels],dtype=th.float32).to(device)


    v,v_res,global_min_bb,global_max_bb,dataset = create_data_loading(pointdata4)

    net.eval()
    with th.no_grad():
        denominator=dataset.max_bb-dataset.min_bb
        denominator=th.where(denominator==0, th.tensor(1e-9), denominator)
        normalized_positions = 2.0 * ( (dataset.volume[:,:3] - dataset.min_bb.unsqueeze(0)) / denominator.unsqueeze(0) ) - 1.0
        normalized_positions = dataset.scales.unsqueeze(0)*normalized_positions
        tile_positions=normalized_positions
        if opt.cuda:
            tile_positions = tile_positions.unsqueeze(0).to(device)
        full_vol = net(tile_positions).squeeze(-1).cpu()
    full_vol=full_vol.squeeze(0)
    raw_min = th.tensor([th.min(pointdata4,axis=0).values[3]],dtype=pointdata4.dtype)
    raw_max = th.tensor([th.max(pointdata4,axis=0).values[3]],dtype=pointdata4.dtype)
    full_vol = (full_vol/2+0.5)*(raw_max-raw_min)+raw_min
    
    value_vol=th.cat([value_vol,full_vol])
    final_vol=th.cat([final_vol,pointdata4],dim=0)
    

    last_tock = time.time()
    del net


#
    
value_vol=value_vol[1:]
final_vol=final_vol[1:]
psnr = 0

diff_vol = final_vol[:,3] - value_vol
sqd_max_diff = (th.max(final_vol[:,3])-th.min(final_vol[:,3]))**2
#full_vol = full_vol.cpu().transpose(1,2).transpose(0,1).transpose(1,2)
l1_diff = th.mean(th.abs(diff_vol))
mse = th.mean(th.pow(diff_vol,2))
psnr = 10*th.log10(sqd_max_diff/th.mean(diff_vol**2))
print('PSNR:',psnr,'l1:',l1_diff,'mse:',mse,'rmse:',th.sqrt(mse))

print(value_vol,'max:',value_vol.max(),'min:',value_vol.min())
print(final_vol,'max',final_vol[:,3].max(),'min:',final_vol[:,3].min())
print(diff_vol,'max:',diff_vol.max(),'min:',diff_vol.min())


reader = vtk.vtkUnstructuredGridReader()
file_path = '/Users/mac/Desktop/detach_vtk/internal_U_qem_tri.vtk'
reader.SetFileName(file_path)
reader.Update()
unstructured_grid = reader.GetOutput()
point_data = unstructured_grid.GetPointData()
# attribute_array = point_data.GetArray('velo_u;Velocity')
attribute_array = point_data.GetArray('scalars')

locator = vtk.vtkPointLocator()
locator.SetDataSet(unstructured_grid)
locator.BuildLocator()

#########need to change this gt_vol(outside the function)
for index,i in enumerate(final_vol):
    point_index = locator.FindClosestPoint(i[:3].tolist())
    attribute_array.SetValue(point_index, value_vol[index])

point_data.Modified()

print('total time: ',last_tock-first_tick)

writer = vtk.vtkUnstructuredGridWriter()
writer.SetFileName('qem_tri_airpane_U_valuecluster75.vtk')
writer.SetInputData(unstructured_grid)
writer.Write()
#
