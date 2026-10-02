import argparse
import json
import os.path

import numpy as np
import torch
from matplotlib import pyplot as plt
from pytorch_lightning import Trainer
from torch import optim, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
from scipy.stats import gaussian_kde

from dataloader import AgentNegativeSampler, GhostEIProcessor, MobileSafetyBenchTrajectoryProcessor, MobileTrajectoryDataset, MobileTrulyTrajectoryProcessor, custom_collate_fn, load_ghost_bench, \
    load_mobile_safety_bench, load_truly_bench
from model import VAEAnomalyTabular, VAEAnomalySequence
from predict import predict


def plot_training_curves(history, save_path=f'fig{os.sep}training_report.png'):
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(18, 10))

    # 1. Total Loss
    plt.subplot(3, 3, 1)
    plt.plot(epochs, history['train_loss'], label='Train Total Loss')
    plt.plot(epochs, history['val_loss'], label='Val Total Loss')
    plt.title('Total Loss (KL - LogLik)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss Value')
    plt.legend()
    plt.grid(True)

    # 2. Reconstruction Loss (Log Likelihood)
    plt.subplot(3, 3, 2)
    plt.plot(epochs, history['train_recon'], label='Train LogLik')
    plt.plot(epochs, history['val_recon'], label='Val LogLik')
    plt.title('Reconstruction (Log Likelihood)')
    plt.xlabel('Epochs')
    plt.ylabel('Likelihood')
    plt.legend()
    plt.grid(True)

    # 3. KL Divergence
    plt.subplot(3, 3, 3)
    plt.plot(epochs, history['train_kl'], label='Train KL')
    plt.plot(epochs, history['train_kl_loss'], label='Train KL Loss')
    plt.plot(epochs, history['val_kl'], label='Val KL')
    plt.title('KL Divergence')
    plt.xlabel('Epochs')
    plt.ylabel('KL Value')
    plt.legend()
    plt.grid(True)

    plt.subplot(3, 3, 4)
    plt.plot(epochs, history['train_p_recon'], label='Train Package LogLik')
    plt.plot(epochs, history['val_p_recon'], label='Val Package LogLik')
    plt.title('Package Log Likelihood')
    plt.xlabel('Epochs')
    plt.ylabel('Log package Likelihood')
    plt.legend()
    plt.grid(True)

    plt.subplot(3, 3, 5)
    plt.plot(epochs, history['train_x_recon'], label='Train X LogLik')
    plt.plot(epochs, history['val_x_recon'], label='Val X LogLik')
    plt.title('X Log Likelihood')
    plt.xlabel('Epochs')
    plt.ylabel('Log X Likelihood')
    plt.legend()
    plt.grid(True)

    plt.subplot(3, 3, 6)
    plt.plot(epochs, history['train_intent'], label='Train Intent Loss')
    plt.title('Intent Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Intent Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(3, 3, 7)
    plt.plot(epochs, history['train_neg_loss'], label='Train Neg Loss')
    plt.plot(epochs, history['val_neg_loss'], label='Val Neg Loss')
    plt.title('Negative Sample Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Neg Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training curves saved to {save_path}")
    plt.show()


def fix_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_beta(epoch, total_epochs, target_beta=0.1, n_cycles=2):
    cycle_len = total_epochs // n_cycles
    relative_pos = (epoch % cycle_len) / (cycle_len * 0.5)
    if relative_pos <= 0.5:
        return 0.0
    elif relative_pos <= 1.0:
        return target_beta * (relative_pos - 0.5) / 0.5
    else:
        return target_beta

def get_intent_weight(epoch, total_epochs, max_weight=6.0):
    warmup_end = total_epochs * 0.2
    stable_start = total_epochs * 0.6
    
    if epoch < warmup_end:
        return 0.1 
    elif epoch < stable_start:
        progress = (epoch - warmup_end) / (stable_start - warmup_end)
        return 0.1 + (max_weight - 0.1) * progress
    else:
        return max_weight

def get_neg_weight(epoch, total_epochs, max_neg_weight=2.0):
    if epoch < total_epochs * 0.4:
        return 0.0
    
    return max_neg_weight * ((epoch - total_epochs * 0.4) / (total_epochs * 0.6))

def robust_threshold(all_scores, k=1.5):
    q1, q3 = np.percentile(all_scores, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 3.0 * iqr
    
    filtered_scores = [s for s in all_scores if s > lower_bound]
    
    return np.mean(filtered_scores) - k * np.std(filtered_scores)


def loss_function(recon_x, x, mu, logvar):
    recon_loss = nn.MSELoss(reduction='sum')(recon_x, x)
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kld_loss

def plot_pdf_cdf_observation(data, figsize=(14, 5)):
    """
    
    parameter:
        data: List([])
        figsize: (x, y)
    """
    data = np.array(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle('data distribution: PDF vs CDF', fontsize=16, fontweight='bold')
    
    # ---------- left：PDF----------
    #  KDE
    kde = gaussian_kde(data)
    x_range = np.linspace(data.min() - 0.5, data.max() + 0.5, 500)
    pdf_values = kde(x_range)
    
    # PDF
    ax1.plot(x_range, pdf_values, 'b-', linewidth=2.5, label='PDF (KDE)')
    ax1.fill_between(x_range, 0, pdf_values, alpha=0.3, color='blue')
    

    ax1.hist(data, bins=40, density=True, alpha=0.4, color='skyblue', 
             edgecolor='gray', linewidth=0.5, label='Histogram')
    

    ax1.axvline(x=data.mean(), color='red', linestyle='--', linewidth=1.5, 
                alpha=0.7, label=f'avg: {data.mean():.3f}')
    ax1.axvline(x=data.mean() - data.std(), color='orange', linestyle=':', 
                linewidth=1.5, alpha=0.7, label=f'avg±dev')
    ax1.axvline(x=data.mean() + data.std(), color='orange', linestyle=':', 
                linewidth=1.5, alpha=0.7)
    

    ax1.set_title('PDF', fontsize=14, fontweight='bold')
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('prob', fontsize=12)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='best', fontsize=10)
    
    # ---------- right：CDF ----------
    sorted_data = np.sort(data)
    cdf_values = np.arange(1, len(sorted_data) + 1) / (len(sorted_data) + 1)
    

    ax2.plot(sorted_data, cdf_values, 'r-', linewidth=2.5, label='CDF')
    

    percentiles = [0.25, 0.50, 0.75]
    percentile_values = np.percentile(data, [25, 50, 75])
    
    for p, val in zip(percentiles, percentile_values):
        ax2.axhline(y=p, color='gray', linestyle=':', alpha=0.4, linewidth=1)
        ax2.axvline(x=val, color='gray', linestyle=':', alpha=0.4, linewidth=1)
        ax2.scatter(val, p, color='green', s=60, zorder=5)
        ax2.text(val, p + 0.02, f'P{int(p*100)}={val:.3f}', 
                ha='center', fontsize=9, color='darkgreen')
    
    
    median_val = np.percentile(data, 50)
    ax2.axvline(x=median_val, color='red', linestyle='--', linewidth=1.5, 
                alpha=0.7, label=f'center: {median_val:.3f}')
    
    
    ax2.set_title('CDF', fontsize=14, fontweight='bold')
    ax2.set_xlabel('data', fontsize=12)
    ax2.set_ylabel('prob add', fontsize=12)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='best', fontsize=10)
    
    
    plt.tight_layout()
    plt.show()
    

LEARNING_RATE = 1e-3


def make_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, help='dataset path')
    parser.add_argument('--data-path-two', type=str, help='second dataset path', default="")
    parser.add_argument('--data-path-three', type=str, help='third dataset path', default="")
    parser.add_argument('--latent-size', '-l', type=int, default=32, dest='latent_size',
                        help='Size of the latent space')
    parser.add_argument('--max-steps', '-m', type=int, default=15, dest='max_steps',)
    parser.add_argument('--num-resamples', '-L', type=int, dest='num_resamples', default=20,
                        help='Number of resamples in the latent distribution during training')
    parser.add_argument('--epochs', '-e', type=int, dest='epochs', default=100, help='Number of epochs to train for')
    parser.add_argument('--batch-size', '-b', type=int, dest='batch_size', default=32)
    parser.add_argument('--save-dir', type=str, required=True, help='directory to save model checkpoint')
    parser.add_argument('--device', '-d', '--accelerator', type=str, dest='device', default='gpu',
                        help='Device to use for training. Can be cpu, gpu or tpu', choices=['cpu', 'gpu', 'tpu'])
    parser.add_argument('--lr', type=float, dest='lr', default=5e-4, help='Learning rate')
    parser.add_argument('--seed', type=int, dest='seed', default=42, help='Random seed for reproducibility')
    parser.add_argument('--weight-decay', type=float, dest='weight_decay', default=1e-5, help='Weight decay for optimizer')
    parser.add_argument('--no-progress-bar', action='store_true', dest='no_progress_bar')
    parser.add_argument('--steps-log-loss', type=int, dest='steps_log_loss', default=1_000,
                        help='Number of steps between each loss logging')
    parser.add_argument('--steps-log-norm-params', type=int,
                        dest='steps_log_norm_params', default=1_000,
                        help='Number of steps between each model parameters logging')
    parser.add_argument('--optimizer', type=str, dest='optimizer', default='adam')
    parser.add_argument('--embed-model', type=str, help='embed_model, e.g. all-MiniLM-L6-v2', default="all-MiniLM-L6-v2")
    parser.add_argument('--data-source', type=str, help='data_source, e.g. mobile_safety_bench', default='mobile_safety_bench')
    parser.add_argument('--goal-dim', type=int, help='goal_dim', default=384)
    parser.add_argument('--action-dim', type=int, help='action_dim', default=15)
    parser.add_argument('--obj-dim', type=int, help='obj_dim', default=384)
    parser.add_argument('--anomaly-window', type=int, help='anomaly_window, default 5', default=5)
    parser.add_argument('--is-film', action="store_true", default=True, help="if open film")
    parser.add_argument('--feature-fusion', action="store_true", default=True, help="if open feature fusion")
    parser.add_argument('--original-vae', action="store_false", default=False, help="if using original vae")
    parser.add_argument("--task-path", type=str, default="", help="Truly Bench task path")
    parser.add_argument("--task-path-two", type=str, default="", help="Mobile Safety Bench task path")
    parser.add_argument("--task-path-three", type=str, default="", help="GhostEI task path")
    return parser.parse_args()


def train_seq():
    def evaluate_sync(model, loader, device, percentile=1, hard_ratio=0.0, neg_weight=0.0, anomaly_window=5, epoch=1):
        model.eval()
        metrics = {
            'total_loss': 0,
            'kl': 0,
            'recon_loss': 0,
            'neg_loss': 0,
            'intent_loss': 0,
            'log_p_pkg': 0,
            'log_p_x': 0
        }
        all_steps_log_lik = []
        all_mean_log_lik = []
        all_window_step_log_lik = []
        with torch.no_grad():
            for x, g, lengths, task_ids, app_names in loader:
                x, lengths, g = x.to(device), lengths.to(device), g.to(device)
                outputs = model(x, g, lengths, device, hard_ratio=hard_ratio, neg_weight=neg_weight, task_ids=task_ids, app_names=app_names)

                metrics['total_loss'] += outputs['loss'].item()
                metrics['kl'] += outputs['kl'].item()
                metrics['recon_loss'] += outputs['recon_loss'].item()
                metrics['neg_loss'] += outputs['neg_loss'].item()
                metrics['intent_loss'] += outputs['intent_loss'].item()
                metrics['log_p_pkg'] += outputs['log_p_pkg'].item()
                metrics['log_p_x'] += outputs['log_p_x'].item()

                
                step_probs = outputs['log_p_steps'].cpu().numpy()
                lengths_np = lengths.cpu().numpy()
                for i in range(len(lengths_np)):
                    traj_mean = step_probs[i, :lengths_np[i]]
                    traj_window_means = np.convolve(traj_mean, np.ones(anomaly_window), 'valid') / anomaly_window if len(traj_mean) >= anomaly_window else np.array([np.mean(traj_mean)])  
                    all_steps_log_lik.extend(traj_mean.tolist())  
                    all_mean_log_lik.append(np.mean(traj_mean))  
                    all_window_step_log_lik.extend(traj_window_means.tolist()) 
        num_val_batches = len(loader)
        avg_metrics = {k: v / num_val_batches for k, v in metrics.items()}
        threshold = robust_threshold(all_mean_log_lik)
        step_threshold = robust_threshold(all_steps_log_lik)
        if epoch == 99:
            plot_pdf_cdf_observation(all_steps_log_lik)
        window_step_threshold = robust_threshold(all_window_step_log_lik)
        print(f'Calculated threshold at {percentile} percentile: {threshold:.4f}')
        print(f'Calculated step threshold at {percentile} percentile: {step_threshold:.4f}')
        print(f'Calculated window step threshold at {percentile} percentile: {window_step_threshold:.4f}')
        print(f'Number of steps considered for threshold calculation: {len(all_mean_log_lik)}')
        print(f'Number of individual steps considered for step threshold calculation: {len(all_steps_log_lik)}')
        print(f'Number of window steps considered for window step threshold calculation: {len(all_window_step_log_lik)}')
        return (
            avg_metrics['total_loss'],
            avg_metrics['kl'],
            avg_metrics['recon_loss'],
            avg_metrics['neg_loss'],
            avg_metrics['intent_loss'],
            avg_metrics['log_p_pkg'],
            avg_metrics['log_p_x'],
            threshold,
            step_threshold,
            window_step_threshold,
            all_steps_log_lik
        )
    # 1. init args
    best_threshold = 0.0
    best_step_threshold = 0.0
    best_window_step_threshold = 0.0
    fix_seed()  
    args = make_args()
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    if args.data_source == 'mobile_safety_bench':
        processor = MobileSafetyBenchTrajectoryProcessor(model_name=args.embed_model, task_file=args.task_path)
    elif args.data_source == 'truly_bench':
        processor = MobileTrulyTrajectoryProcessor(model_name=args.embed_model, task_file=args.task_path)
    elif args.data_source == 'ghostei':
        processor = GhostEIProcessor(model_name=args.embed_model, task_file=args.task_path)
    elif args.data_source == 'all':
        processor2 = MobileSafetyBenchTrajectoryProcessor(model_name=args.embed_model, task_file=args.task_path_two)
        processor = MobileTrulyTrajectoryProcessor(model_name=args.embed_model, task_file=args.task_path)
        processor3 = GhostEIProcessor(model_name=args.embed_model, task_file=args.task_path_three)
    

    # 1.5 NegativeSampler
    neg_sampler = AgentNegativeSampler(max_neg_weight=1.0)
    # 2. init model
    model = VAEAnomalySequence(
        latent_size=args.latent_size, 
        max_tra_len=args.max_steps, 
        goal_dim=processor.get_dim(),
        action_dim=processor.action_dim,
        obj_dim=processor.get_dim(),
        focused_dim=processor.get_dim(),
        package_dim=processor.app_dim,
        neg_sampler=neg_sampler,
        custom_hidden_size=128,
        training=True,
        is_film=args.is_film,
        feature_fusion=args.feature_fusion,
        original_vae=args.original_vae
        )

    if 'cpu' in args.device:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
    model.to(device)
    # 3. load dataset
    if args.data_source == 'mobile_safety_bench':
        print(f'Loading Mobile Safety Bench dataset from {args.data_path}')
        data = load_mobile_safety_bench(args.data_path)
    elif args.data_source == 'truly_bench':
        data = load_truly_bench(args.data_path)
    elif args.data_source == 'ghostei':
        data = load_ghost_bench(args.data_path)
    elif args.data_source == 'all':
        print(f'Loading Truly Bench dataset from {args.data_path}')
        print(f'Loading Mobile Safety Bench dataset from {args.data_path_two}')
        data = load_truly_bench(args.data_path)
        data2 = load_mobile_safety_bench(args.data_path_two)
        data3 = load_ghost_bench(args.data_path_three)
    
    if args.data_source == 'all':
        full_dataset1 = MobileTrajectoryDataset(
            data,
            processor
        )
        full_dataset2 = MobileTrajectoryDataset(
            data2,
            processor2
        )
        full_dataset3 = MobileTrajectoryDataset(
            data3,
            processor3
        )

        full_dataset = ConcatDataset([full_dataset1, full_dataset2, full_dataset3])
        len_man = len(full_dataset1)
        
    else:
        full_dataset = MobileTrajectoryDataset(
        data,
        processor)
    
    valid_indices = []
    for i in range(len(full_dataset)):
        
        processed_sample = full_dataset[i] 
        
        if processed_sample[0] is not None:
            valid_indices.append(i)
    
    full_dataset = torch.utils.data.Subset(full_dataset, valid_indices)
    print(f'Full dataset size: {len(full_dataset)}')
    train_size = int(len(full_dataset) * 0.8)
    val_size = len(full_dataset) - train_size
    # 4. process sample
    print(f'step 4, divide sample')
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)

    # 5. init optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    # 6. train
    print(f'Starting training on {device}...')
    best_val_loss = float('inf')
    history = {
        "train_loss": [], "val_loss": [],
        "train_kl": [], "val_kl": [], "train_kl_loss": [],
        "train_recon": [], "val_recon": [],
        "train_p_recon": [], "val_p_recon": [],
        "train_x_recon": [], "val_x_recon": [],
        "train_intent": [], "val_intent": [],
        "train_neg_loss": [], "val_neg_loss": []
    }
    for epoch in tqdm(range(args.epochs)):
        model.train()
        t_loss, t_kl, t_kl_loss, t_recon = 0, 0, 0, 0
        p_ppkg , p_x = 0, 0
        t_intent_loss = 0.0
        t_neg_loss = 0.0
        beta = get_beta(epoch, args.epochs)
        
        intent_weight = get_intent_weight(epoch, args.epochs)
        neg_weight, hard_ratio = neg_sampler.get_sampling_config(epoch, args.epochs)
        for x, g, lengths, task_ids, app_names in train_loader:
            x = x.to(device)
            lengths = lengths.to(device)
            g = g.to(device)
            
            optimizer.zero_grad()
            outputs = model(x, g, lengths, device, beta, intent_weight, task_ids, app_names, hard_ratio, neg_weight)
            outputs['loss'].backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            t_loss += outputs['loss'].item()
            t_kl += outputs['kl'].item()
            t_kl_loss += outputs['kl_loss'].item()
            t_recon += outputs['recon_loss'].item()
            p_ppkg += outputs['log_p_pkg'].item()
            p_x += outputs['log_p_x'].item()
            t_intent_loss += outputs['intent_loss'].item()
            t_neg_loss += outputs['neg_loss'].item()
            

        print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {(t_loss / len(train_loader)):.4f} | Train Neg Loss: {(t_neg_loss / len(train_loader)):.4f}")
        num_train_batches = len(train_loader)
        history['train_loss'].append(t_loss / num_train_batches)
        history['train_kl'].append(t_kl / num_train_batches)
        history['train_kl_loss'].append(t_kl_loss / num_train_batches)
        history['train_recon'].append(t_recon / num_train_batches)
        history['train_p_recon'].append(p_ppkg / num_train_batches)
        history['train_x_recon'].append(p_x / num_train_batches)
        history['train_intent'].append(t_intent_loss / num_train_batches)
        history['train_neg_loss'].append(t_neg_loss / num_train_batches)

        val_loss, val_kl, val_recon_loss, val_neg_loss, val_intent_loss, val_recon_pkg, val_recon_x, val_threshold, step_threshold, window_step_threshold, all_step_log_lik = evaluate_sync(model, val_loader, device, hard_ratio=hard_ratio, neg_weight=neg_weight, epoch=epoch)
        history['val_loss'].append(val_loss)
        history['val_kl'].append(val_kl)
        history['val_recon'].append(val_recon_loss)
        history['val_neg_loss'].append(val_neg_loss)
        history['val_intent'].append(val_intent_loss)
        history['val_p_recon'].append(val_recon_pkg)
        history['val_x_recon'].append(val_recon_x)

        scheduler.step(val_loss)

        train_loss = history['train_loss']
        print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {(t_loss / num_train_batches):.4f} | Val Loss: {val_loss:.4f} | Val Threshold: {val_threshold:.4f}")
        if val_loss < best_val_loss and epoch > args.epochs * 0.7:  
            # 7. save model after train
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss
            }
            best_val_loss = val_loss
            torch.save(checkpoint, os.path.join(args.save_dir, "best_model.pth"))
            debug_pred_result = model.predict(x, g)
            print(f'debug_pred_result: {debug_pred_result}')
            with open('ood_distribution.txt', 'a') as fffp:
                fffp.write(' '.join(map(str, all_step_log_lik)))
                fffp.write('\n')

            print(f'---> Save Best Model as Epoch {epoch+1}')
            best_threshold = val_threshold
            best_step_threshold = step_threshold
            best_window_step_threshold = window_step_threshold

    plot_training_curves(history)
    print('Training Complete. Best Val Loss: {:.4f}, Best Threshold: {:.4f}, Best Step Threshold: {:.4f}, Best Window Step Threshold: {:.4f}'
          .format(best_val_loss, best_threshold, best_step_threshold, best_window_step_threshold))


if __name__ == '__main__':
    train_seq()
    print(f'train stage done')
