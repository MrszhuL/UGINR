from __future__ import print_function
import argparse
import sys
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import numpy as np
import vtkmodules.all as vtk
import random
import time
import json
import re

import torch as th
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler



from sklearn.cluster import KMeans
from siren import FieldNet, compute_num_neurons
from net_coder import SirenEncoder


from mydata import VolumeDataset



if __name__=='__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--volume', required=True, help='path to volumetric dataset')

    parser.add_argument('--d_in', type=int, default=3, help='spatial dimension')
    parser.add_argument('--d_out', type=int, default=1, help='scalar field')

    parser.add_argument('--grad_lambda', type=float, default=0, help='lambda term for gradient regularization - if 0, no regularization is performed, default=0')

    parser.add_argument('--n_layers', type=int, default=8, help='number of layers')
    parser.add_argument('--w0', default=30, help='scale for SIREN')

    parser.add_argument('--compression_ratio', type=float, default=60, help='compression ratio')

    parser.add_argument('--batchSize', type=int, default=1024, help='batch size')
    parser.add_argument('--oversample', type=int, default=16, help='how much to sample within batch items')
    parser.add_argument('--num_workers', type=int, default=8)

    parser.add_argument('--lr', type=float, default=5e-5, help='learning rate, default=5e-5')
    parser.add_argument('--n_passes', type=float, default=75, help='number of passes to make over the volume, default=50')
    parser.add_argument('--pass_decay', type=float, default=20, help='frequency at which to decay learning rate, default=15')
    parser.add_argument('--lr_decay', type=float, default=.2, help='learning rate decay, default=.2')
    parser.add_argument('--gid', type=int, default=0, help='gpu device id')

    parser.add_argument('--network', default='thenet_airplane_valuecluster75.pth', help='filename to write the network to, default=thenet.pth')
    parser.add_argument('--config', default='thenet_airplane_valuecluster75.json', help='configuration file containing network parameters, other stuff, default=thenet.json')
    parser.add_argument('--compressed', default='thenet_airplane_valuecluster75.compressed', help='compressed network parameters')
    
    # booleans and their defaults
    parser.add_argument('--cuda', dest='cuda', action='store_true', help='enables cuda')
    parser.add_argument('--no-cuda', dest='cuda', action='store_false', help='disables cuda')
    parser.set_defaults(cuda=False)

    parser.add_argument('--is-residual', dest='is_residual', action='store_true', help='use residual connections')
    parser.add_argument('--not-residual', dest='is_residual', action='store_false', help='don\'t use residual connections')
    parser.set_defaults(is_residual=True)

    parser.add_argument('--enable-vol-debug', dest='vol_debug', action='store_true', help='write out ground-truth, and predicted, volume at end of training')
    parser.add_argument('--disable-vol-debug', dest='vol_debug', action='store_false', help='do not write out volumes')
    parser.set_defaults(vol_debug=True)

    parser.add_argument('--cluster_bits', type=int, default=9, help='number of bits for cluster (2^b clusters)')

    opt = parser.parse_args()
    print(opt)
    device = th.device('mps') if opt.cuda else 'cpu'


    

    # volume
    np_volume = np.load(opt.volume).astype(np.float32)
    volume = th.from_numpy(np_volume)
    volume = th.cat([volume[:,:3], th.sqrt(volume[:,3]*volume[:,3]+volume[:,4]*volume[:,4]+volume[:,5]*volume[:,5]).unsqueeze(-1)],dim=1)
    print('volume exts',th.min(volume),th.max(volume))
    print("volume.shape:",volume.shape)


    # raw_min = th.tensor([th.min(volume,axis=0).values[3]],dtype=volume.dtype)
    # raw_max = th.tensor([th.max(volume,axis=0).values[3]],dtype=volume.dtype)
    # volume_fix = 2.0*((volume[:,3]-raw_min)/(raw_max-raw_min)-0.5)



    # kdtree = KDTree(volume[:,:3], leaf_size=30)
    # density = kdtree.query_radius(volume[:,:3], r=0.3, count_only=True) / volume[:,:3].shape[0]
    
    n_clusters = 75
    kmeans = KMeans(n_clusters=n_clusters,n_init=10)

    kmeans.fit(volume[:,3].reshape(-1,1))
    density_regions=dict({})
    groups = kmeans.labels_

    for i in range(n_clusters):
        group_indices = np.where(groups == i)
        group_data = volume[group_indices]

        density_regions[i]=group_data

    #    


    with open(opt.compressed,'wb') as f:
        pass

    def create_data_loading(volume):

        raw_min = th.tensor([th.min(volume,axis=0).values[3]],dtype=volume.dtype)
        raw_max = th.tensor([th.max(volume,axis=0).values[3]],dtype=volume.dtype)
        new_vol = th.cat([volume[:,:3],(2.0*((volume[:,3]-raw_min)/(1e-9 if raw_max==raw_min else raw_max-raw_min)-0.5)).unsqueeze(-1)],dim=1)

        dataset = VolumeDataset(new_vol,opt.oversample)


        if opt.cuda:
            global_min_bb = dataset.min_bb.to(device)
            global_max_bb = dataset.max_bb.to(device)
            v_res = dataset.vol_res_float.to(device)
            v = new_vol.to(device)
        #
        else:
            global_min_bb = dataset.min_bb
            global_max_bb = dataset.max_bb
            v_res = dataset.vol_res_float
            v = new_vol
        #
        return v,v_res,global_min_bb,global_max_bb,dataset
    #

####################add different volume #################

    final_vol=th.zeros([1,4],dtype=volume.dtype)
    value_vol=th.zeros([1],dtype=volume.dtype)
    net_value=dict({})
    layers_total=dict({})
    first_tick = time.time()

    for fiels ,pointdata4 in enumerate(density_regions.values()):
        print(fiels,'/75 in total')
        if fiels == len(density_regions):
            break
        vol_res=pointdata4.shape[0]

        opt.neurons = compute_num_neurons(opt,int(vol_res/opt.compression_ratio))
        opt.layers = []
        for idx in range(opt.n_layers):
            opt.layers.append(opt.neurons)
        layers_total[fiels]=opt.layers


        # network
        net = FieldNet(opt)
        if opt.cuda:
            net.to(device)
        net.train()
        print(net)

        # optimization
        optimizer = optim.Adam(net.parameters(), lr=opt.lr, betas=(0.9, 0.999))
        scaler = GradScaler()
        criterion = nn.MSELoss()
        if opt.cuda:
            criterion.to(device)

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
        
        center=th.tensor(kmeans.cluster_centers_[fiels],dtype=th.float32).to(device)


        v,v_res,global_min_bb,global_max_bb,dataset = create_data_loading(pointdata4)
        data_loader = DataLoader(dataset, batch_size=opt.batchSize, shuffle=True, num_workers=int(opt.num_workers))

        weights = th.ones((len(dataset),)).to(device)

        while True:
            all_losses = []
            epoch_tick = time.time()

            for bdx, data in enumerate(data_loader):
                n_iter+=1

                raw_positions, positions = data
                if opt.cuda:
                    raw_positions = raw_positions.to(device)
                    positions = positions.to(device)
                #

                raw_positions = raw_positions.view(-1,4)
                positions = positions.view(-1,4)
                if opt.grad_lambda > 0 or bdx%100==0:
                    positions.requires_grad = True

                # --- in practice, since we only sample values at grid points, this is not really performing interpolation; but, the option is there...
                
                # predicted volume
                net.zero_grad()
                with autocast():
                    predicted_vol = net(positions[:,:3])
                    # print("positions", positions)
                    predicted_vol = predicted_vol.squeeze(-1)
                    vol_loss = criterion(predicted_vol,positions[:,3])
                    if th.isnan(vol_loss):
                        # th.set_printoptions(threshold=float('inf'))
                        print(predicted_vol)
                        print(positions)
                        exit(1)
                
                
                n_prior_volume_passes = int(n_seen/vol_res)

                # print("predicted_vol:",predicted_vol)
                # print("positions:",positions[:,3])
                n_seen += predicted_vol.shape[0]
                # print("vol_loss",vol_loss)

                if bdx%100==0:
                    #if opt.grad_lambda == 0:
                        #target_grad = finite_difference_trilinear_grad(raw_positions,v,global_min_bb,global_max_bb,v_res,scale=dataset.scales)
                        #ones = th.ones_like(predicted_vol)
                        #vol_grad = th.autograd.grad(outputs=predicted_vol, inputs=positions[:,:3], grad_outputs=ones, retain_graph=True, create_graph=True, allow_unused=False)[0]
                        # grad_loss = criterion(vol_grad,target_grad)
                    #

                    tock = time.time()
                    print('loss[',(n_seen/vol_res),n_iter,']:',vol_loss.item(),'time:',(tock-tick))
                    #print('grad loss',grad_loss.item(),'norms',th.norm(target_grad).item(),th.norm(vol_grad).item())
                    tick = tock
                #
                weights = weights.detach() * (1 + 0.1 * (vol_loss - 0.1))
                full_loss = (weights * vol_loss).mean()


                # distances = th.norm(raw_positions[:,3] - center)
                # max_distance = th.max(distances)
                # weight_value=distances / max_distance
                # full_loss=(weight_value*vol_loss).mean()
                
                # full_loss = vol_loss


                # if opt.grad_lambda > 0:
                    # full_loss += opt.grad_lambda*grad_loss

                # full_loss.backward()
                # optimizer.step()

                
                scaler.scale(full_loss).backward()
                scaler.step(optimizer)
                scaler.update()



                all_losses.append(vol_loss.item())

                n_current_volume_passes = int(n_seen/vol_res)
                if n_prior_volume_passes != n_current_volume_passes and (n_current_volume_passes+1)%opt.pass_decay==0:
                    print('------ learning rate decay ------',n_current_volume_passes)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] *= opt.lr_decay
                    #
                #

                if (n_current_volume_passes+1)>=opt.n_passes:
                    break
            #

            if (n_current_volume_passes+1)>=opt.n_passes:
                break

            epoch_tock = time.time()
        #


        
        if opt.vol_debug:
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
        #

        last_tock = time.time()

        #

        encoder = SirenEncoder(net, opt.n_layers, opt.layers, opt.is_residual)
        encoder.encode(opt.compressed,opt.cluster_bits)


        net_value[fiels]=net.state_dict()
        del net,optimizer,criterion,scaler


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


    reader = vtk.vtkXMLUnstructuredGridReader()
    file_path = '/Users/mac/Downloads/DLR-F6-750w_16000/internal.vtu'
    reader.SetFileName(file_path)
    reader.Update()
    unstructured_grid = reader.GetOutput()
    point_data = unstructured_grid.GetPointData()
    # attribute_array = point_data.GetArray('velo_u;Velocity')
    attribute_array = point_data.GetArray('U')

    locator = vtk.vtkPointLocator()
    locator.SetDataSet(unstructured_grid)
    locator.BuildLocator()

#########need to change this gt_vol(outside the function)
    for index,i in enumerate(final_vol):
        point_index = locator.FindClosestPoint(i[:3].tolist())
        attribute_array.SetValue(point_index, value_vol[index])

    point_data.Modified()

    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName('airpane_valuecluster75.vtk')
    writer.SetInputData(unstructured_grid)
    writer.Write()
#




    
    th.save(net_value, opt.network)

    total_time = last_tock-first_tick
    config = {}
    config['grad_lambda'] = opt.grad_lambda
    config['n_layers'] = opt.n_layers
    config['layers'] = layers_total
    config['w0'] = opt.w0
    config['compression_ratio'] = opt.compression_ratio
    config['batchSize'] = opt.batchSize
    config['oversample'] = opt.oversample
    config['lr'] = opt.lr
    config['n_passes'] = opt.n_passes
    config['pass_decay'] = opt.pass_decay
    config['lr_decay'] = opt.lr_decay
    config['is_residual'] = opt.is_residual
    config['is_cuda'] = opt.cuda
    config['time'] = total_time
    config['PSNR']=psnr.item()
    config['l1'] = l1_diff.item()
    config['mse'] = mse.item()
    config['rmse']=th.sqrt(mse).item()

    json.dump(config, open(opt.config,'w'))
#
