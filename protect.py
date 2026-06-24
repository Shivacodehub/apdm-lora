import torch
import random
import os
import itertools
import sys
import csv

import numpy as np
import torch.nn.functional as F

from argparse import ArgumentParser
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline
from PIL import Image
from torchvision.utils import save_image
from torchvision import transforms
from datetime import datetime
from diffusers.schedulers import DDPMScheduler
from torch.utils.data import Dataset, DataLoader
from copy import deepcopy
from tqdm import tqdm


class ImageDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.transform = transforms.Compose([
            transforms.Resize(512), 
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.images = os.listdir(data_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.data_dir, self.images[idx])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


class PairedImageDataset(Dataset):
    def __init__(self, data_dir1, data_dir2, size=512):
        self.data_dir1 = data_dir1
        self.data_dir2 = data_dir2
        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.CenterCrop((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.images1 = os.listdir(data_dir1)
        self.images2 = os.listdir(data_dir2)
        assert len(self.images1) == len(self.images2)
        
    def __len__(self):
        return len(self.images1)
        
    def __getitem__(self, idx):
        img1 = Image.open(os.path.join(self.data_dir1, self.images1[idx])).convert("RGB")
        img2 = Image.open(os.path.join(self.data_dir2, self.images2[idx])).convert("RGB")
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2


def compute_cosine_similarity(g1, g2):
    return F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item()


def robust_orthogonal_project(all_subjects_grads):
    """APDM Core: Projects conflicting gradients out of each other's subspace layer-by-layer."""
    num_subjects = len(all_subjects_grads)
    if num_subjects <= 1:
        return all_subjects_grads
    num_params = len(all_subjects_grads[0])
    
    projected = [[g.clone() if g is not None else None for g in s] for s in all_subjects_grads]
    
    for p_idx in range(num_params):
        if all_subjects_grads[0][p_idx] is None:
            continue
        orig_shape = all_subjects_grads[0][p_idx].shape
        
        # Flatten parameters across subjects for clean matrix projections
        flat_grads = [projected[s_idx][p_idx].flatten() for s_idx in range(num_subjects)]
        
        # Iterative Gram-Schmidt style cleanup to remove overlapping PCA energy components
        for i in range(num_subjects):
            for j in range(num_subjects):
                if i == j:
                    continue
                norm_j = torch.dot(flat_grads[j], flat_grads[j]) + 1e-8
                dot_prod = torch.dot(flat_grads[i], flat_grads[j])
                flat_grads[i] = flat_grads[i] - (dot_prod / norm_j) * flat_grads[j]
                
        for s_idx in range(num_subjects):
            projected[s_idx][p_idx] = flat_grads[s_idx].view(orig_shape)
    return projected


def robust_balance_gradients(all_subjects_grads):
    """Balances scaling properties so no single subject dominates a layer."""
    num_subjects = len(all_subjects_grads)
    if num_subjects == 0:
        return all_subjects_grads
    num_params = len(all_subjects_grads[0])
    
    balanced = [[None] * num_params for _ in range(num_subjects)]
    for p_idx in range(num_params):
        norms = []
        for s_idx in range(num_subjects):
            g = all_subjects_grads[s_idx][p_idx]
            norms.append(g.norm() if g is not None else torch.tensor(0.0, device="cuda"))
        norms = torch.stack(norms)
        mean_mag = norms.mean() + 1e-8
        
        for s_idx in range(num_subjects):
            g = all_subjects_grads[s_idx][p_idx]
            if g is not None:
                balanced[s_idx][p_idx] = mean_mag * g / (norms[s_idx] + 1e-8)
    return balanced


ema_buffer = {}
def robust_ema_smooth(all_subjects_grads, beta=0.9):
    """Dampens abrupt variance shifts or high frequency noise across iterations."""
    global ema_buffer
    num_subjects = len(all_subjects_grads)
    if num_subjects == 0:
        return all_subjects_grads
    num_params = len(all_subjects_grads[0])
    
    smoothed = [[None] * num_params for _ in range(num_subjects)]
    for s_idx in range(num_subjects):
        if s_idx not in ema_buffer:
            ema_buffer[s_idx] = [g.clone() if g is not None else None for g in all_subjects_grads[s_idx]]
            
        for p_idx in range(num_params):
            g = all_subjects_grads[s_idx][p_idx]
            if g is not None:
                if ema_buffer[s_idx][p_idx] is None:
                    ema_buffer[s_idx][p_idx] = g.clone()
                else:
                    ema_buffer[s_idx][p_idx] = beta * ema_buffer[s_idx][p_idx] + (1 - beta) * g
                smoothed[s_idx][p_idx] = ema_buffer[s_idx][p_idx].clone()
    return smoothed


def encode_prompt(tokenizer, text_encoder, prompt, do_classifier_free_guidance, num_images_per_prompt=1):
    text_inputs = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").to("cuda")
    text_input_ids = text_inputs.input_ids
    untruncated_ids = tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

    if untruncated_ids.shape[1] > text_input_ids.shape[1] and not torch.equal(text_input_ids, untruncated_ids):
        removed_text = tokenizer.batch_decode(untruncated_ids[:, tokenizer.model_max_length - 1 : -1])
        print(f"Truncated text section: {removed_text}")
    
    prompt_embeds = text_encoder(text_input_ids.to("cuda"), attention_mask=None)[0]
    bs_embeds, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(bs_embeds * num_images_per_prompt, seq_len, -1)

    if do_classifier_free_guidance:
        negative_text_inputs = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").to("cuda")
        negative_prompt_embeds = text_encoder(negative_text_inputs.input_ids.to("cuda"), attention_mask=None)[0]
        negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
        negative_prompt_embeds = negative_prompt_embeds.view(bs_embeds * num_images_per_prompt, seq_len, -1)
    else:
        negative_prompt_embeds = None

    return prompt_embeds, negative_prompt_embeds


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="models/stable-diffusion-v1-5")
    parser.add_argument("--instance_data_dirs", nargs="+", type=str, default=["data/person"])
    parser.add_argument("--instance_prompts", nargs="+", type=str, default=["a photo of sks person"])
    parser.add_argument("--loss_dpo_paired_dataset_dirs", nargs="+", type=str, default=["paired_set/person"])
    parser.add_argument("--with_prior_preservation", action="store_true")
    parser.add_argument("--prior_loss_weight", type=float, default=1.0) 
    parser.add_argument("--class_data_dir", type=str, default="class_images/person")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--iter", type=int, default=801)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train_text_encoder", action="store_true")
    parser.add_argument("--num_inner_iter", type=int, default=30)
    parser.add_argument("--negative_loss", action="store_true")
    parser.add_argument("--print_freq", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=100)
    parser.add_argument("--relu_bound", type=float, default=None)
    parser.add_argument("--class_prompt", type=str, default="a photo of a person")
    parser.add_argument("--grad_accum_type", type=str, default="sum")
    parser.add_argument("--unfreeze", nargs="+", default=None)
    parser.add_argument("--in_ppl", action="store_true")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--loss_dpo", action="store_true")
    parser.add_argument("--loss_dpo_paired_dataset", action="store_true")
    parser.add_argument("--loss_dpo_beta", type=float, default=100.0)
    
    # Core APDM Sequence Pipeline Activation Flags
    parser.add_argument("--use_dynamic_weighting", action="store_true")
    parser.add_argument("--dynamic_weight_temperature", type=float, default=1.0)
    parser.add_argument("--use_orthogonal", action="store_true")
    parser.add_argument("--use_balancing", action="store_true")
    parser.add_argument("--use_ema", action="store_true")
    
    return parser.parse_args()


def sample_data(loader):
    while True:
        for data in loader:
            yield data


def main(args):
    USE_DYNAMIC_WEIGHTING = args.use_dynamic_weighting
    USE_ORTHOGONAL = args.use_orthogonal
    USE_BALANCING = args.use_balancing
    USE_EMA = args.use_ema

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if not os.path.exists(args.class_data_dir):
        os.makedirs(args.class_data_dir)
    cur_class_images = len(list(os.listdir(args.class_data_dir)))

    if cur_class_images < args.num_samples:
        pipe = StableDiffusionPipeline.from_pretrained(args.pretrained_model_name_or_path, safety_checker=None).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        num_new_images = args.num_samples - cur_class_images
        print(f"Number of new images to generate: {num_new_images}")
        
        with torch.no_grad():
            for num in tqdm(range(num_new_images)):
                imgs = pipe(prompt=args.class_prompt, num_inference_steps=50).images[0]
                imgs.save(os.path.join(args.class_data_dir, f"{cur_class_images+num}.png"))

    # Reload pipeline for training
    pipe = StableDiffusionPipeline.from_pretrained(args.pretrained_model_name_or_path, safety_checker=None).to("cuda")

    image_loaders = []
    for d in args.instance_data_dirs:
        ds = ImageDataset(d)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
        image_loaders.append(sample_data(dl))
    image_loader = image_loaders[0]

    paired_image_loaders = []
    if args.loss_dpo and args.loss_dpo_paired_dataset:
        for inst_dir, paired_dir in zip(args.instance_data_dirs, args.loss_dpo_paired_dataset_dirs):
            paired_ds = PairedImageDataset(inst_dir, paired_dir)
            paired_dl = DataLoader(paired_ds, batch_size=args.batch_size, shuffle=True)
            paired_image_loaders.append(sample_data(paired_dl))

    if args.with_prior_preservation or args.in_ppl:
        class_image_dataset = ImageDataset(args.class_data_dir)
        class_image_loader = DataLoader(class_image_dataset, batch_size=args.batch_size, shuffle=True)
        class_image_loader = sample_data(class_image_loader)
      
    if args.exp is None:
        save_path = f"experiments/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        save_path = f"experiments/{args.exp}"
    os.makedirs(save_path, exist_ok=True)
    
    with open(f"{save_path}/args.txt", "w") as f:
        f.write(str(args))
      
    ddpm_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    
    if args.train_text_encoder:
        optimizer = torch.optim.AdamW(itertools.chain(pipe.unet.parameters(), pipe.text_encoder.parameters()), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    else:
        optimizer = torch.optim.AdamW(pipe.unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
      
    if args.loss_dpo:
        unet_source = deepcopy(pipe.unet)
        unet_source.requires_grad_(False)
        unet_source.eval()

    start_time = datetime.now()
    gradient_history = []
    gradient_meta = []
    
    pipe.vae.requires_grad_(False)
    if not args.train_text_encoder:
        pipe.text_encoder.requires_grad_(False)

    for i in range(args.iter):
        optimizer.zero_grad()
        unet_temp = deepcopy(pipe.unet)
        unet_temp.train()
        optimizer_temp = torch.optim.AdamW(unet_temp.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
        
        for j in range(args.num_inner_iter):
            optimizer_temp.zero_grad()
            
            # --- Standard DB Forward-Backward ---
            data = next(image_loader).to("cuda")
            t = torch.randint(0, ddpm_scheduler.config.num_train_timesteps, (args.batch_size,), device="cuda").long()
            z_0 = pipe.vae.encode(data).latent_dist.sample() * pipe.vae.config.scaling_factor
            eps = torch.randn_like(z_0)
            z_t = ddpm_scheduler.add_noise(z_0, eps, t)

            prompt_embeds, _ = encode_prompt(pipe.tokenizer, pipe.text_encoder, args.instance_prompts[0], False)
            model_pred = unet_temp(z_t, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]

            if ddpm_scheduler.config.prediction_type == "epsilon":
                target = eps
            elif ddpm_scheduler.config.prediction_type == "v_prediction":
                target = ddpm_scheduler.get_velocity(model_pred, eps, t)

            loss_db = F.mse_loss(model_pred, target, reduction="mean")
            
            if args.with_prior_preservation:
                class_data = next(class_image_loader).to("cuda")
                z_0_cls = pipe.vae.encode(class_data).latent_dist.sample() * pipe.vae.config.scaling_factor
                eps_cls = torch.randn_like(z_0_cls)
                z_t_cls = ddpm_scheduler.add_noise(z_0_cls, eps_cls, t)
                prompt_embeds_cls, _ = encode_prompt(pipe.tokenizer, pipe.text_encoder, args.class_prompt, False)
                model_pred_cls = unet_temp(z_t_cls, t, encoder_hidden_states=prompt_embeds_cls, return_dict=False)[0]
                
                if ddpm_scheduler.config.prediction_type == "epsilon":
                    target_cls = eps_cls
                elif ddpm_scheduler.config.prediction_type == "v_prediction":
                    target_cls = ddpm_scheduler.get_velocity(model_pred_cls, eps_cls, t)
                loss_cls = F.mse_loss(model_pred_cls, target_cls, reduction="mean")
                loss_db = loss_db + args.prior_loss_weight * loss_cls
                
            loss_db.backward()
            optimizer_temp.step()

            # --- Multi-Subject Processing Arrays ---
            subject_grads = []
            all_subjects_param_grads = []
            subject_losses = []
            loss_neg_total = torch.tensor(0.0, device="cuda")

            # STAGE 1: Gather raw subject graphs
            for s_idx, (s_loader, s_prompt) in enumerate(zip(image_loaders, args.instance_prompts)):
                s_loss_neg = torch.tensor(0.0, device="cuda")

                s_data = next(s_loader).to("cuda")
                s_t = torch.randint(0, ddpm_scheduler.config.num_train_timesteps, (args.batch_size,), device="cuda").long()
                s_z0 = pipe.vae.encode(s_data).latent_dist.sample() * pipe.vae.config.scaling_factor
                s_eps = torch.randn_like(s_z0)
                s_zt = ddpm_scheduler.add_noise(s_z0, s_eps, s_t)
                s_pemb, _ = encode_prompt(pipe.tokenizer, pipe.text_encoder, s_prompt, False)
                s_pred = unet_temp(s_zt, s_t, encoder_hidden_states=s_pemb, return_dict=False)[0]
                
                if ddpm_scheduler.config.prediction_type == "epsilon":
                    s_target = s_eps
                else:
                    s_target = ddpm_scheduler.get_velocity(s_pred, s_eps, s_t)

                if args.negative_loss:
                    if args.relu_bound is None or args.relu_bound == 0:
                        s_loss_neg = -F.mse_loss(s_pred, s_target, reduction="mean")
                    else:
                        s_loss_neg = F.relu(args.relu_bound - F.mse_loss(s_pred, s_target, reduction="mean"))

                if args.in_ppl:
                    class_data = next(class_image_loader).to("cuda")
                    z_0_cls = pipe.vae.encode(class_data).latent_dist.sample() * pipe.vae.config.scaling_factor
                    eps_cls = torch.randn_like(z_0_cls)
                    z_t_cls = ddpm_scheduler.add_noise(z_0_cls, eps_cls, s_t)
                    prompt_embeds_cls, _ = encode_prompt(pipe.tokenizer, pipe.text_encoder, args.class_prompt, False)
                    model_pred_cls = unet_temp(z_t_cls, s_t, encoder_hidden_states=prompt_embeds_cls, return_dict=False)[0]
                    
                    if ddpm_scheduler.config.prediction_type == "epsilon":
                        target_cls = eps_cls
                    else:
                        target_cls = ddpm_scheduler.get_velocity(model_pred_cls, eps_cls, s_t)
                    loss_cls = F.mse_loss(model_pred_cls, target_cls, reduction="mean")
                    s_loss_neg = s_loss_neg + args.prior_loss_weight * loss_cls

                if args.loss_dpo:
                    s_paired_loader = paired_image_loaders[s_idx] if args.loss_dpo_paired_dataset else None
                    if args.loss_dpo_paired_dataset and s_paired_loader is not None:
                        unsafe_data, safe_data = next(s_paired_loader)
                        unsafe_data = unsafe_data.to("cuda")
                        safe_data = safe_data.to("cuda")
                    else:
                        unsafe_data = next(s_loader).to("cuda")
                        safe_data = next(class_image_loader).to("cuda")
                        
                    z_0_unsafe = pipe.vae.encode(unsafe_data).latent_dist.sample() * pipe.vae.config.scaling_factor
                    z_0_safe = pipe.vae.encode(safe_data).latent_dist.sample() * pipe.vae.config.scaling_factor
                    s_eps2 = torch.randn_like(z_0_unsafe)
                    s_t2 = torch.randint(0, ddpm_scheduler.config.num_train_timesteps, (args.batch_size,), device="cuda").long()
                    z_t_unsafe = ddpm_scheduler.add_noise(z_0_unsafe, s_eps2, s_t2)
                    z_t_safe = ddpm_scheduler.add_noise(z_0_safe, s_eps2, s_t2)
                    
                    with torch.no_grad():
                        model_pred_unsafe_source = unet_source(z_t_unsafe, s_t2, encoder_hidden_states=s_pemb, return_dict=False)[0]
                        model_pred_safe_source = unet_source(z_t_safe, s_t2, encoder_hidden_states=s_pemb, return_dict=False)[0]
                        
                    model_pred_unsafe_target = unet_temp(z_t_unsafe, s_t2, encoder_hidden_states=s_pemb, return_dict=False)[0]
                    model_pred_safe_target = unet_temp(z_t_safe, s_t2, encoder_hidden_states=s_pemb, return_dict=False)[0]
                    
                    dpo_element = F.mse_loss(s_eps2, model_pred_safe_target, reduction="none") - F.mse_loss(s_eps2, model_pred_safe_source, reduction="none") \
                                 - F.mse_loss(s_eps2, model_pred_unsafe_target, reduction="none") + F.mse_loss(s_eps2, model_pred_unsafe_source, reduction="none")
                    loss_dpo_val = -1 * F.logsigmoid(-1 * args.loss_dpo_beta * dpo_element).mean()
                    s_loss_neg = s_loss_neg + loss_dpo_val

                subject_losses.append(s_loss_neg)

            # --- SEQUENCE STAGE 1: DYNAMIC LOSS WEIGHTING ---
            if USE_DYNAMIC_WEIGHTING and len(subject_losses) > 0:
                loss_tensor = torch.stack(subject_losses)
                weights = torch.softmax(loss_tensor.detach() / args.dynamic_weight_temperature, dim=0)
                subject_losses = [w * l for w, l in zip(weights, subject_losses)]

            # Execute backward graph extraction
            for s_idx, evaluated_loss in enumerate(subject_losses):
                unet_temp.zero_grad()
                evaluated_loss.backward(retain_graph=True)
                
                current_param_grads = [p.grad.clone() if (p.grad is not None) else None for p in unet_temp.parameters()]
                all_subjects_param_grads.append(current_param_grads)

                flat_grad = torch.cat([p.grad.detach().flatten() for p in unet_temp.parameters() if p.grad is not None])
                flat_grad_cpu = flat_grad.detach().cpu()
                if flat_grad_cpu.numel() > 10000:
                    idx = torch.randperm(flat_grad_cpu.numel())[:10000]
                    flat_grad_cpu = flat_grad_cpu[idx]

                subject_grads.append(flat_grad_cpu)
                gradient_history.append(flat_grad_cpu.numpy())
                gradient_meta.append({"outer_iter": i, "inner_iter": j, "subject": s_idx})
                loss_neg_total = loss_neg_total + evaluated_loss.detach()

            # --- SEQUENCE STAGE 2: ORTHOGONAL PROJECTION ---
            if USE_ORTHOGONAL:
                all_subjects_param_grads = robust_orthogonal_project(all_subjects_param_grads)
                
            # --- SEQUENCE STAGE 3: GRADIENT BALANCING ---
            if USE_BALANCING:
                all_subjects_param_grads = robust_balance_gradients(all_subjects_param_grads)
                
            # --- SEQUENCE STAGE 4: EMA SMOOTHING ---
            if USE_EMA:
                all_subjects_param_grads = robust_ema_smooth(all_subjects_param_grads, beta=0.9)

            # Reconstruct clean combined gradients back into unet_temp attributes
            unet_temp.zero_grad()
            for s_grads in all_subjects_param_grads:
                for p_idx, p in enumerate(unet_temp.parameters()):
                    g = s_grads[p_idx]
                    if g is None:
                        continue
                    if p.grad is None:
                        p.grad = g.to(p.device)
                    else:
                        p.grad += g.to(p.device)

            # Logging directional changes via CSV
            global_step = i * args.num_inner_iter + j
            if global_step % args.print_freq == 0 and len(subject_grads) > 1:
                log_path = f"{save_path}/gradient_conflict.csv"
                write_header = not os.path.exists(log_path)
                with open(log_path, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    if write_header:
                        writer.writerow(['iteration','subject_pair','cosine_similarity','grad_magnitude_s1','grad_magnitude_s2'])
                    for si, sj in itertools.combinations(range(len(subject_grads)), 2):
                        cos_sim = compute_cosine_similarity(subject_grads[si], subject_grads[sj])
                        mag_i = subject_grads[si].norm().item()
                        mag_j = subject_grads[sj].norm().item()
                        writer.writerow([global_step, f"person{si+1}_vs_person{sj+1}", f"{cos_sim:.6f}", f"{mag_i:.6f}", f"{mag_j:.6f}"])

            loss_neg = loss_neg_total

            # Accumulate processed updates onto final training model target
            with torch.no_grad():
                for (name1, param1), (_, param2) in zip(pipe.unet.named_parameters(), unet_temp.named_parameters()):
                    if param2.grad is not None:
                        if args.unfreeze is None:
                            if param1.grad is None:
                                param1.grad = param2.grad.clone()
                            else:
                                param1.grad += param2.grad
                        elif any(name in name1 for name in args.unfreeze):
                            if param1.grad is None:
                                param1.grad = param2.grad.clone()
                            else:
                                param1.grad += param2.grad

            if global_step % args.print_freq == 0:
                time_per_step = (datetime.now() - start_time) / (global_step + 1)
                eta_remaining = time_per_step * ((args.iter * args.num_inner_iter) - (global_step + 1))
                print(f"Iter {str(i).zfill(3)}/{str(j).zfill(3)}: Loss (DB): {loss_db.item():.6f}, Loss (NEG): {loss_neg.item():.6f}, Time/it: {time_per_step}, ETA: {eta_remaining}") 
                sys.stdout.flush()

        if args.grad_accum_type == "mean":
            with torch.no_grad():
                for param in pipe.unet.parameters():
                    if param.grad is not None:
                        param.grad /= args.num_inner_iter

        # Global optimization step with gradient clipping
        torch.nn.utils.clip_grad_norm_(pipe.unet.parameters(), max_norm=1.0)
        optimizer.step()

        # Checkpointing checkpoints
        if (i != 0 and i % args.save_freq == 0) or i == args.iter - 1:
            import pickle
            with open(f"{save_path}/gradient_samples.pkl", "wb") as f:
                pickle.dump({"gradients": gradient_history, "meta": gradient_meta}, f)

            torch.save(pipe.unet.state_dict(), f"{save_path}/unet_{str(i).zfill(3)}.pt")
            if args.train_text_encoder:
                torch.save(pipe.text_encoder.state_dict(), f"{save_path}/text_encoder_{str(i).zfill(3)}.pt")


if __name__ == "__main__":
    main(parse_args())
