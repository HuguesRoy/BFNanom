import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import pandas as pd
import time 
import datetime
import os
import sys
import numpy as np

class bfn_trainer(nn.Module):

    def __init__(self,
        bfn_network: nn.Module,
        opts_training = None):
        
        super().__init__()
        self.bfn_network = bfn_network
        # option training
        if opts_training:
            self.n_epoch = opts_training.n_epochs
            self.current_epoch = opts_training.current_epoch
            self.output_results = opts_training.output_results
            self.clip_grad_norm = opts_training.clip_grad_norm
            self.is_continous_loss = opts_training.is_continous_loss
            self.data_loss = opts_training.data_loss
            
    def train(self,
        TrainLoader : DataLoader,
        optimizer,
        ValLoader : DataLoader = None,
        ema = None
        ):

        best_valid_loss = np.inf

        device = ("cuda" if torch.cuda.is_available() else "cpu")
        
        self.bfn_network.to(device)
        ema.register(self.bfn_network)
        prev_time = time.time()

        for epoch in range(self.current_epoch, self.n_epoch):
            self.current_epoch = epoch
            for batch, data in enumerate(TrainLoader):

                X = data["image"]
                X = X.to(device)
                optimizer.zero_grad()
      
                if self.is_continous_loss:
                    # Continuous-time loss
                    if self.data_loss:
                        loss = self.bfn_network.loss(X, None, sigma_1= self.bfn_network.sigma_1)
                    else:
                        loss = self.bfn_network.loss_eps(X, None, sigma_1= self.bfn_network.sigma_1)
                else:
                    # Discrete-time loss
                    loss = self.bfn_network.discrete_loss(X, sigma_1=self.bfn_network.sigma_1, n=30)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.bfn_network.parameters(), self.clip_grad_norm)
                optimizer.step()
                ema.update(self.bfn_network)

                # Determine approximate time left
                batches_done = epoch * len(TrainLoader) + batch
                batches_left = self.n_epoch * len(TrainLoader) - batches_done
                time_left = datetime.timedelta(
                    seconds= batches_left * (time.time() - prev_time))
                prev_time = time.time()
                
                # Print log
                
                if batch%5 == 0:
                    sys.stdout.write(
                        "\r[Epoch %d/%d] [Batch %d/%d] "
                        "[G loss: %f ] ETA: %s"
                        % (
                            epoch + 1,
                            self.n_epoch,
                            batch,
                            len(TrainLoader),
                            loss.item(),
                            time_left,
                        )
                        )
                        
            filename = os.path.join(self.output_results, 'training.tsv')
    
            columns = ['epoch', 'batch', 'loss']
            row = np.array(
            [epoch + 1, batch, loss.item()]
            ).reshape(1, -1)
            
            row_df = pd.DataFrame(row, columns=columns)
            self.write_tsv(filename, row_df)
            if epoch%2 == 0:
                if ValLoader is not None:
                    loss_test = self.eval(ValLoader, device= device)

                loss_is_best = loss_test < best_valid_loss
                if loss_is_best:
                    best_valid_loss = loss_test
                    self.save_models(optimizer,ema,best_loss = True )
            else:
                self.save_models(optimizer,ema)

            if epoch == self.n_epoch//2:
                self.save_models(optimizer,ema,int_epochs = True)

    def eval(self, ValLoader : DataLoader, device):
        
        filename = os.path.join(self.output_results, 'validation.tsv')

        loss = 0
        for batch, data in enumerate(ValLoader):
            X = data["image"]
            X = X.to(device)
            
            with torch.no_grad():
                if self.data_loss:
                    loss += self.bfn_network.loss(X, None, sigma_1= self.bfn_network.sigma_1).item()
                else:
                    loss += self.bfn_network.loss_eps(X, None, sigma_1= self.bfn_network.sigma_1).item()

        loss = loss/len(ValLoader)

        columns = ['epoch', 'batch', 'loss']
        row = np.array(
        [self.current_epoch + 1, batch, loss]
        ).reshape(1, -1)
        
        row_df = pd.DataFrame(row, columns=columns)
        self.write_tsv(filename, row_df)
        return loss
    
    def write_tsv(self, filename : Path, write_df : pd.DataFrame):

        with open(filename, 'a') as f:
            write_df.to_csv(f, header= True, index = False, sep="\t")

    def save_models(self, optimizer,ema, best_loss : bool = False, int_epochs = False ):
        import os
        import shutil
        import json

        gen_path = os.path.join(self.output_results,"checkpoint")
        if int_epochs:
            gen_path = os.path.join(self.output_results,"checkpoint_mid_epochs")
            
        os.makedirs(gen_path, exist_ok=True)
        torch.save(self.bfn_network.state_dict(), os.path.join(gen_path,"bfn_model.pth.tar"))
        torch.save(optimizer.state_dict(), os.path.join(gen_path,"bfn_optim.pth.tar"))
        torch.save(ema.state_dict(), os.path.join(gen_path,"bfn_ema.pth.tar"))

        save_dict = {
            "current_epoch" : self.current_epoch,
        }

        with open(os.path.join(gen_path, 'training_params.json'), 'w') as fp:
            json.dump(save_dict, fp, indent=2)
        
        if best_loss:
            best_loss_path = os.path.join(self.output_results, "best-loss")
            os.makedirs(best_loss_path, exist_ok=True)

            shutil.copytree(os.path.join(self.output_results,"checkpoint"), best_loss_path, dirs_exist_ok=True)
