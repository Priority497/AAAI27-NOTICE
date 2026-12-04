import os 
import sys
import argparse
import logging
import warnings 
import random

import numpy as np 
import torch 
import torch.optim as optim 
from torch.autograd import Variable
from torch.utils.data import dataloader
from tqdm import tqdm

import utils
import datasets
import test_BLIP2 as test
import math  
from itertools import product 
from data_utils import squarepad_transform, targetpad_transform
from torch.cuda.amp import autocast as autocast, GradScaler

import torch.distributed as dist
import torch.multiprocessing as mp
from datetime import timedelta
from torch.utils.data.distributed import DistributedSampler
import setproctitle
from lavis.models import load_model_and_preprocess
proc_title = "python-c"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
setproctitle.setproctitle(proc_title)  
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

parser = argparse.ArgumentParser()
parser.add_argument('--local_rank', default=os.getenv('LOCAL_RANK', -1), type=int)
parser.add_argument('--dataset', default = 'fashioniq', help = "data set type")
parser.add_argument('--fashioniq_path', default = "")
parser.add_argument('--cirr_path', default = "")


parser.add_argument('--optimizer', default = 'adamw')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--num_epochs', type=int, default=8)
parser.add_argument('--eps', type=float, default=1e-8)
parser.add_argument('--weight_decay', type=float, default=1e-2)
parser.add_argument('--crop_size', type=int, default=224)
parser.add_argument('--dropout_rate', type=float, default=0.5)
parser.add_argument('--seed', type=int, default=42)   
parser.add_argument('--lr', type=float, default=1e-5) 


parser.add_argument('--max_decay_epoch', type=int, default=10) 
parser.add_argument('--feature_dim', type=int, default=512)

parser.add_argument('--noise_ratio', type=float, default=0,help='noise_ratio')
 
parser.add_argument('--device',type=str , default='cuda:0')

parser.add_argument('--model_dir', default='',
                    help="Directory containing params.json")

parser.add_argument('--save_summary_steps', type=int, default=5)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--kappa', type=float, default=0.8)
parser.add_argument('--lambda', dest='rac_lambda', type=float, default=0.3)

args = parser.parse_args()


def resolve_device(device_arg):
    device = torch.device(device_arg)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"args.device={device_arg} requires CUDA, but torch.cuda.is_available() is False."
            )

        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(
                f"args.device={device_arg} is invalid: only {torch.cuda.device_count()} CUDA device(s) visible."
            )

        # Make torch's current CUDA device consistent with args.device.
        if device.index is not None:
            torch.cuda.set_device(device)

    return device


DEVICE = resolve_device(args.device)
args.device = str(DEVICE)


def load_dataset():
    """Loads the input datasets."""
    print('Reading dataset ', args.dataset)
    transform = "targetpad"
    input_dim = 224
    target_ratio = 1.25
    if transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        #target_ratio = kwargs['target_ratio']
        preprocess = targetpad_transform(target_ratio, input_dim)
    else:
        raise ValueError("Preprocess transform should be in ['clip', 'squarepad', 'targetpad']")
    img_transform = preprocess
    
    if args.dataset == 'fashioniq':
        trainset = datasets.FashionIQ(
            path = args.fashioniq_path,
            transform=img_transform,
            noise_ratio=args.noise_ratio)
        trainset.shuffle()
    elif args.dataset == 'cirr':
        trainset = datasets.CIRR(
            path = args.cirr_path,
            transform = img_transform,
            case_look=False,
            noise_ratio=args.noise_ratio
        )
        trainset.shuffle()

    else:
        print('Invalid dataset', args.dataset)
        sys.exit()

    print('trainset size:', len(trainset))

    return trainset

def set_bn_eval(m): 
    classname = m.__class__.__name__ 
    if classname.find('BatchNorm2d') != -1: 
        m.eval() 

def create_model_and_optimizer():
    blip_model_name = "Blip2QformerCir"
    backbone = "pretrain"
    
    model, vis_processors, txt_processors = load_model_and_preprocess(name=blip_model_name, model_type=backbone, is_eval=False, device=args.device)
    model = model.to(DEVICE)

    optimizer = optim.AdamW(
        [{'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': args.lr,
          'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05}])


    return model, optimizer, txt_processors


def train(model, optimizer, dataloader, scaler, epoch, txt_processors,step):
    model.train()
    model.apply(set_bn_eval)
    loss_avg = utils.RunningAverage()
    with tqdm(total=len(dataloader)) as t:
        #dataloader.sampler.set_epoch(epoch)
        for i, data in enumerate(dataloader):
            img1 = data['source_img_data'].to(DEVICE, non_blocking=True)
            img2 = data['target_img_data'].to(DEVICE, non_blocking=True)
            mods = data['mod']['str']
            captions = [txt_processors["eval"](caption) for caption in mods]
            optimizer.zero_grad()
            with autocast(enabled=(DEVICE.type == "cuda")):
                samples={"image":img1, "target":img2, "text_input":captions}
                loss_neg, loss_pos = model(samples, kappa=args.kappa)
                loss_rac = loss_neg + args.rac_lambda * loss_pos

            scaler.scale(loss_rac).backward()
            scaler.step(optimizer)
            scaler.update()

            rac_value = loss_rac.item()
            if i % args.save_summary_steps == 0:
                loss_avg.update(rac_value)
            t.set_postfix(loss='{:05.3f}'.format(loss_avg()))
            t.update()


class DatasetSampler(torch.utils.data.Sampler):
    def __init__(self, datasets, batch_size):
        self.datasets = datasets
        self.batch_size = batch_size
        self.dataset_lengths = len(datasets)
        self.droplast_dataset_lengths = self.dataset_lengths - self.dataset_lengths % self.batch_size

    def __iter__(self):
        order = []
        dataset_length = self.dataset_lengths
        indices_ = list(range(dataset_length))
        random.shuffle(indices_)
        indices_= indices_[:dataset_length - dataset_length % self.batch_size]
        indices_ = [i + self.dataset_lengths for i in indices_]
        indices_ = [indices_[i:i+self.batch_size] for i in range(0, self.dataset_lengths, self.batch_size)]
        order.extend(indices_)
        random.shuffle(order)
        flatten_order = [item for sublist in order for item in sublist]
        return iter(flatten_order)
    
    def __len__(self):
        return self.droplast_dataset_lengths

def train_and_evaluate(model, optimizer, trainset, testset, txt_processors):

    trainloader = dataloader.DataLoader(trainset,
                                batch_size=args.batch_size,
                                shuffle=True,
                                drop_last=True,
                                num_workers=args.num_workers,
                                pin_memory=(DEVICE.type == 'cuda'))
    
    current_best_score = float('-inf')
    best_metrics = {}
    scaler = GradScaler(enabled=(DEVICE.type == 'cuda'))
    epoches = args.num_epochs
    tolerance = 0

    for epoch in range(epoches):
        step=epoch+1
        tolerance += 1
        if tolerance == 10:
            break

        logging.info("Epoch {}/{}".format(epoch + 1, epoches))

        train(model, optimizer, trainloader, scaler, epoch, txt_processors,step=step)
        current_score = 0
        current_result = []
        if args.dataset == 'fashioniq':
            for ci, category in enumerate(['dress', 'shirt', 'toptee']):
                t = test.test(args, model, trainset, category, txt_processors)
                logging.info(t)
                current_score = current_score + t[1][1]
                current_result.append(t)

            torch.save(model, os.path.join(args.model_dir, f'model_epoch_{epoch}.pt'))
        elif args.dataset == 'cirr':
            torch.save(model, os.path.join(args.model_dir, f'model_epoch_{epoch}.pt'))
            t = test.test_cirr_valset(args, model, trainset, txt_processors)
            logging.info(t)
            current_score = sum(t[i][1] for i in range(7))
            current_result.append(t)

        if current_score > current_best_score:
            best_metrics = {
                name: value for result in current_result for name, value in result
            }
            torch.save(model, os.path.join(args.model_dir, 'best_model.pt'))
            utils.save_dict_to_json(best_metrics, os.path.join(args.model_dir, 'metrics_best.json'))
            current_best_score = current_score
            tolerance = 0
            logging.info("Saved best model and metrics for epoch %d (score %.4f)", epoch + 1, current_score)

    return current_best_score, best_metrics



if __name__ == '__main__':
    utils.set_logger(os.path.join(args.model_dir, 'train.log'))
    # Load the parameters from json file
    import setproctitle

    proc_title = "python-c"
    setproctitle.setproctitle(proc_title) 
    for k in args.__dict__.keys():
        info = '    '+k+':'+str(args.__dict__[k])
        logging.info(info)

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    utils.set_logger(os.path.join(args.model_dir, 'train.log'))
    logging.info(f'Using device: {args.device}')
    logging.info('Loading the datasets and model...')
    trainset = load_dataset()
    testset = None

    model, optimizer, txt_processors = create_model_and_optimizer()
    logging.info("Starting train for {} epoch(s)".format(args.num_epochs))
    train_and_evaluate(model, optimizer, trainset, testset, txt_processors)
