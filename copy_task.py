##########################################################
# pytorch-qnn v1.0                                     
# Titouan Parcollet
# LIA, Université d'Avignon et des Pays du Vaucluse
# ORKIS, Aix-en-provence
# October 2018
##########################################################

import sys
import os
import logging
import torch
import torch.nn as nn
from torch.nn import Parameter
from torch.nn import functional as F
import torch.optim
import numpy as np
from recurrent_models import QRNN, RNN, LSTM, QLSTM

# Optional matmul precision tweak (PyTorch 2.x) for speed on Ampere+ GPUs
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("medium")

def to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert a NumPy array to a `torch.Tensor` on the given device."""
    return torch.tensor(x, dtype=torch.float32, device=device)

def getTask(N_BATCH: int, SEQ_LENGTH: int, FEAT_SIZE: int, BLANK_SIZE: int, embedding: nn.Embedding):
    """Generate the copy task dataset.

    Returns two NumPy arrays: `data` with shape `(N_BATCH, T, FEAT_SIZE)` and
    `lab` with shape `(N_BATCH, T)` where `T = BLANK_SIZE + 2*SEQ_LENGTH`.
    """
    data   = []
    lab    = []
    seq    = []
    target = []
    
    for i in range(N_BATCH):

        # Target values of blank and delim
        blank = FEAT_SIZE 
        delim = FEAT_SIZE + 1

        # Embedding
        blank_emb = FEAT_SIZE
        blank_emb = torch.tensor(blank_emb, dtype=torch.long, device=embedding.weight.device)
        blank_emb = embedding(blank_emb).detach().cpu().numpy()
        delim_emb = FEAT_SIZE + 1
        delim_emb = torch.tensor(delim_emb, dtype=torch.long, device=embedding.weight.device)
        delim_emb = embedding(delim_emb).detach().cpu().numpy()

        random_index_list = []

        for j in range(SEQ_LENGTH):
            random = np.random.randint(FEAT_SIZE, size=(1))
            feat   = torch.tensor(random, dtype=torch.long, device=embedding.weight.device)
            feat   = embedding(feat).detach().cpu().numpy()[0]
            random_index_list.append(random)

            seq.append(feat)
            target.append(blank)        

        # BLANK
        for j in range(BLANK_SIZE - 1):
            seq.append(blank_emb)
            target.append(blank)

        # Append a last blank to target for delimiter in input
        target.append(blank)  

        # DELIMITER
        seq.append(delim_emb)

        # Append input to target
        for j in random_index_list:
            
            target.append(j)
            seq.append(delim_emb)

        data.append(seq)
        lab.append(target)

        seq = []
        target = []

    return np.array(data), np.array(lab)

#
# DEFINING THE TASK
#

if len(sys.argv) > 1:
    BLANK_SIZE = int(sys.argv[1])
else:
    BLANK_SIZE = 25

CUDA             = True
N_BATCH_TRAIN    = 10
SEQ_LENGTH       = 10
FEAT_SIZE        = 8
EPOCHS           = 2000
RNN_HIDDEN_SIZE  = 40
QRNN_HIDDEN_SIZE = 80

losses_r      = []
losses_q      = []
accs_r        = []
accs_q        = []
accs_test     = []

device = torch.device('cuda' if CUDA and torch.cuda.is_available() else 'cpu')
net_r = LSTM(FEAT_SIZE, RNN_HIDDEN_SIZE, CUDA).to(device)
net_q = QLSTM(FEAT_SIZE, QRNN_HIDDEN_SIZE, CUDA).to(device)

emb   = nn.Embedding(FEAT_SIZE+2, FEAT_SIZE, max_norm=1.0).to(device)

# Optional PyTorch 2.x compilation for performance
if hasattr(torch, "compile"):
    try:
        net_r = torch.compile(net_r)
        net_q = torch.compile(net_q)
    except Exception:
        pass

nb_param_q = sum(p.numel() for p in net_q.parameters() if p.requires_grad)
nb_param_r = sum(p.numel() for p in net_r.parameters() if p.requires_grad)

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')
logger = logging.getLogger(__name__)
logger.info("QRNN & RNN Copy Task - Titouan Parcollet - LIA, ORKIS")
logger.info("Models Infos --------------------")
logger.info("(QRNN) Number of trainable parameters : %s", str(nb_param_q))
logger.info("(RNN)  Number of trainable parameters : %s", str(nb_param_r))


#
# TRAINING LOOP
#

break_r = False
break_q = False


for epoch in range(EPOCHS):

    #
    # The input sequence size is 2 times the sequence length + number_of_blank - 1 + 1 
    # (+ 1 for the delimiter). We generate N_BATCH_TRAIN new sequences each epoch
    #
    train, train_target = getTask(N_BATCH_TRAIN, SEQ_LENGTH, FEAT_SIZE, BLANK_SIZE, emb)

    # Train shape must be (SEQ_LENGTH, BATCH_SIZE, FEATURE_SIZE) for QLSTM and LSTM
    train = train.reshape((BLANK_SIZE + (2 * SEQ_LENGTH), N_BATCH_TRAIN, FEAT_SIZE))

    train_var        = to_tensor(train, device)
    train_target_var = to_tensor(train_target, device)
    
    # NN Training
    net_r.zero_grad()
    p = net_r.forward(train_var)

    # Pred. shape : (SEQ_LENGTH, BATCH_SIZE, FEATURE_SIZE) to (SEQ_LENGTH * BATCH_SIZE, FEATURE_SIZE)
    predictions = p.view(-1, FEAT_SIZE+1)

    # Target shape to (BATCH_SIZE)
    targets  = train_target_var.view(-1)
    loss     = nn.CrossEntropyLoss()
    val_loss = loss(predictions, targets.long())

    val_loss.backward()
    net_r.adam.step()
    
    # Train ACC and LOSS
    p       = p.detach().cpu().numpy()
    shape   = np.argmax(p, axis=2).shape
    p       = np.reshape(np.argmax(p, axis=2), shape[0]*shape[1])
    targets = targets.detach().cpu().numpy()
    acc     = np.sum( p == targets) / (train_target.size)

    
    if (epoch % 5) == 0:
        accs_r.append(acc)
        losses_r.append(val_loss.item())
    if (epoch % 10) == 0:
        logger.info("(NN) It : %d | Train Loss = %.6f | Train Acc = %.4f", epoch, val_loss.item(), acc)

    # QNN Training
    net_q.zero_grad()
    p           = net_q.forward(train_var)
    predictions = p.view(-1, FEAT_SIZE+1)
    targets     = train_target_var.view(-1)
    loss        = nn.CrossEntropyLoss()
    val_loss    = loss(predictions, targets.long())

    val_loss.backward()
    net_q.adam.step()

    p       = p.detach().cpu().numpy()
    shape   = np.argmax(p, axis=2).shape
    p       = np.reshape(np.argmax(p, axis=2), shape[0]*shape[1])
    targets = targets.detach().cpu().numpy()
    acc     = np.sum( p == targets) / (train_target.size)
    
    if (epoch % 5) == 0:
        losses_q.append(val_loss.item())
        accs_q.append(acc)
    if (epoch % 10) == 0:
        logger.info("(QNN) It : %d | Train Loss = %.6f | Train Acc = %.4f", epoch, val_loss.item(), acc)

logger.info("Training Ended - Saving Acc and losses in RES")
os.makedirs("RES", exist_ok=True)

np.savetxt("RES/memory_task_acc_q_"+str(BLANK_SIZE)+".txt", accs_q)
np.savetxt("RES/memory_task_acc_r_"+str(BLANK_SIZE)+".txt", accs_r)
np.savetxt("RES/memory_task_loss_q_"+str(BLANK_SIZE)+".txt", losses_q)
np.savetxt("RES/memory_task_loss_r_"+str(BLANK_SIZE)+".txt", losses_r)

logger.info("Done ! That's All Folks ;) !")
