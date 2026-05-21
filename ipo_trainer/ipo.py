"""Starter IPO training entrypoint for the class project.

This script wires model loading, data loading, and optimizer setup.
Students are expected to implement `train(...)` for the IPO objective.
"""

import sys
from pathlib import Path

# Allow `python ipo_trainer/ipo.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from ipo_trainer.ipo_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
import copy
# os.environ['WANDB_MODE'] = 'offline'

def get_model(model_name, device, use_gradient_checkpointing=True):
    """Load trainable policy model and frozen reference model."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")
    
    model.train()

    # IPO compares policy preferences to a fixed baseline policy.
    reference_model = copy.deepcopy(model)
    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()
    return model, tokenizer, reference_model

def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()

def save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir):
    """Save model/tokenizer plus optimizer/scheduler states."""
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, 'model')
    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    torch.save({
        'scheduler': scheduler.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, os.path.join(output_dir, 'train_states.pth'))
    print(f"Model saved to {output_dir}")

def train(
    model, 
    tokenizer, 
    reference_model,
    train_dataloader, 
    test_dataloader, 
    optimizer, 
    scheduler, 
    num_epochs, 
    device='cuda', 
    save_model=1, 
    output_dir='sft_model', 
    gradient_accumulation_steps=1, 
    gradient_clipping=1.0,
    beta=0.1,
    average_logps=False,
    loss_type='ipo',
):
    # TODO(student): implement IPO/DPO-style pairwise optimization.
    # Expected high-level flow:
    # 1) Compute policy log-probs for chosen/rejected responses.
    # 2) Compute frozen-reference log-probs for chosen/rejected responses.

    global_step = 0
    microbatch_step = 0
    optimizer.zero_grad()

    eval_every_n_steps = 100

    for epoch in range(num_epochs):
        progress = tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch}")
        for batch in progress:
            input_ids_w = batch['input_ids_w'].to(device)
            attention_mask_w = batch['attention_mask_w'].to(device)
            is_response_token_w = batch['is_response_token_w'].to(device)
            input_ids_l = batch['input_ids_l'].to(device)
            attention_mask_l = batch['attention_mask_l'].to(device)
            is_response_token_l = batch['is_response_token_l'].to(device)


            model_outputs_l = model(input_ids=input_ids_l, attention_mask=attention_mask_l)
            model_outputs_w = model(input_ids=input_ids_w, attention_mask=attention_mask_w)
            reference_outputs_l = reference_model(input_ids=input_ids_l, attention_mask=attention_mask_l)
            reference_outputs_w = reference_model(input_ids=input_ids_w, attention_mask=attention_mask_w)

            #reference l
            reference_logits_l = reference_outputs_l.logits
            reference_shift_logits_l = reference_logits_l[:, :-1, :].contiguous()
            reference_shift_labels_l = input_ids_l[:, 1:].contiguous()
            reference_shift_mask_l = is_response_token_l[:, 1:].contiguous()

            reference_B_l, reference_T_l, reference_V_l = reference_shift_logits_l.shape
            reference_flat_logits_l = reference_shift_logits_l.view(reference_B_l * reference_T_l, reference_V_l)
            reference_flat_labels_l = reference_shift_labels_l.view(reference_B_l * reference_T_l)
            reference_flat_mask_l = reference_shift_mask_l.view(reference_B_l * reference_T_l).bool()

            logp_reference_l = -F.cross_entropy(reference_flat_logits_l, reference_flat_labels_l, reduction='none')            
            logp_reference_l = logp_reference_l.view(reference_B_l, reference_T_l) #sum to have only the batch dimension 
            logp_reference_l = (logp_reference_l * reference_flat_mask_l.view(reference_B_l, reference_T_l)).sum(dim=1)

            #reference w
            reference_logits_w = reference_outputs_w.logits
            reference_shift_logits_w = reference_logits_w[:, :-1, :].contiguous()
            reference_shift_labels_w = input_ids_w[:, 1:].contiguous()
            reference_shift_mask_w = is_response_token_w[:, 1:].contiguous()

            reference_B_w, reference_T_w, reference_V_w = reference_shift_logits_w.shape
            reference_flat_logits_w = reference_shift_logits_w.view(reference_B_w * reference_T_w, reference_V_w)
            reference_flat_labels_w = reference_shift_labels_w.view(reference_B_w * reference_T_w)
            reference_flat_mask_w = reference_shift_mask_w.view(reference_B_w * reference_T_w).bool()

            logp_reference_w = -F.cross_entropy(reference_flat_logits_w, reference_flat_labels_w, reduction='none')            
            logp_reference_w = logp_reference_w.view(reference_B_w, reference_T_w) #sum to have only the batch dimension 
            logp_reference_w = (logp_reference_w * reference_flat_mask_w.view(reference_B_w, reference_T_w)).sum(dim=1)

            #model l
            model_logits_l = model_outputs_l.logits
            model_shift_logits_l = model_logits_l[:, :-1, :].contiguous()
            model_shift_labels_l = input_ids_l[:, 1:].contiguous()
            model_shift_mask_l = is_response_token_l[:, 1:].contiguous()

            model_B_l, model_T_l, model_V_l = model_shift_logits_l.shape
            model_flat_logits_l = model_shift_logits_l.view(model_B_l * model_T_l, model_V_l)
            model_flat_labels_l = model_shift_labels_l.view(model_B_l * model_T_l)
            model_flat_mask_l = model_shift_mask_l.view(model_B_l * model_T_l).bool()

            logp_model_l = -F.cross_entropy(model_flat_logits_l, model_flat_labels_l, reduction='none')            
            logp_model_l = logp_model_l.view(model_B_l, model_T_l) #sum to have only the batch dimension 
            logp_model_l = (logp_model_l * model_flat_mask_l.view(model_B_l, model_T_l)).sum(dim=1)

            #model w
            model_logits_w = model_outputs_w.logits
            model_shift_wogits_w = model_logits_w[:, :-1, :].contiguous()
            model_shift_wabels_w = input_ids_w[:, 1:].contiguous()
            model_shift_mask_w = is_response_token_w[:, 1:].contiguous()

            model_B_w, model_T_w, model_V_w = model_shift_wogits_w.shape
            model_flat_wogits_w = model_shift_wogits_w.view(model_B_w * model_T_w, model_V_w)
            model_flat_wabels_w = model_shift_wabels_w.view(model_B_w * model_T_w)
            model_flat_mask_w = model_shift_mask_w.view(model_B_w * model_T_w).bool()

            logp_model_w = -F.cross_entropy(model_flat_wogits_w, model_flat_wabels_w, reduction='none')            
            logp_model_w = logp_model_w.view(model_B_w, model_T_w) #sum to have only the batch dimension 
            logp_model_w = (logp_model_w * model_flat_mask_w.view(model_B_w, model_T_w)).sum(dim=1)


            # 3) Build the pairwise objective (IPO or related variant).

            h_term = logp_model_w - logp_reference_w - (logp_model_l - logp_reference_l) 
            loss = (h_term - (2*beta)**(-1))**2
            scaled_loss = loss / gradient_accumulation_steps
            scaled_loss = scaled_loss.mean()
            scaled_loss.backward()

            # 4) Apply gradient accumulation, clipping, logging, and checkpointing.

            microbatch_step += 1
            if microbatch_step % gradient_accumulation_steps == 0:
                if gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                lr = scheduler.get_last_lr()[0]
                progress.set_postfix(loss=f"{scaled_loss:.4f}", acc=f"{scaled_loss:.4f}")
                
                reward_margin = h_term.mean().item()
                wandb.log({
                    "train/loss": scaled_loss.item(),
                    "train/reward_margin": reward_margin,
                    "train/lr": lr,
                    "train/epoch": epoch,
                }, step=global_step)

                if global_step % eval_every_n_steps == 0:
                    model.eval()
                    total_loss, total_margin, n = 0.0, 0.0, 0
                    with torch.no_grad():
                        for test_batch in test_dataloader:
                            input_ids_w = test_batch['input_ids_w'].to(device)
                            attention_mask_w = test_batch['attention_mask_w'].to(device)
                            is_response_token_w = test_batch['is_response_token_w'].to(device)
                            input_ids_l = test_batch['input_ids_l'].to(device)
                            attention_mask_l = test_batch['attention_mask_l'].to(device)
                            is_response_token_l = test_batch['is_response_token_l'].to(device)


                            model_outputs_l = model(input_ids=input_ids_l, attention_mask=attention_mask_l)
                            model_outputs_w = model(input_ids=input_ids_w, attention_mask=attention_mask_w)
                            reference_outputs_l = reference_model(input_ids=input_ids_l, attention_mask=attention_mask_l)
                            reference_outputs_w = reference_model(input_ids=input_ids_w, attention_mask=attention_mask_w)

                            #reference l
                            reference_logits_l = reference_outputs_l.logits
                            reference_shift_logits_l = reference_logits_l[:, :-1, :].contiguous()
                            reference_shift_labels_l = input_ids_l[:, 1:].contiguous()
                            reference_shift_mask_l = is_response_token_l[:, 1:].contiguous()

                            reference_B_l, reference_T_l, reference_V_l = reference_shift_logits_l.shape
                            reference_flat_logits_l = reference_shift_logits_l.view(reference_B_l * reference_T_l, reference_V_l)
                            reference_flat_labels_l = reference_shift_labels_l.view(reference_B_l * reference_T_l)
                            reference_flat_mask_l = reference_shift_mask_l.view(reference_B_l * reference_T_l).bool()

                            logp_reference_l = -F.cross_entropy(reference_flat_logits_l, reference_flat_labels_l, reduction='none')            
                            logp_reference_l = logp_reference_l.view(reference_B_l, reference_T_l) #sum to have only the batch dimension 
                            logp_reference_l = (logp_reference_l * reference_flat_mask_l.view(reference_B_l, reference_T_l)).sum(dim=1)

                            #reference w
                            reference_logits_w = reference_outputs_w.logits
                            reference_shift_logits_w = reference_logits_w[:, :-1, :].contiguous()
                            reference_shift_labels_w = input_ids_w[:, 1:].contiguous()
                            reference_shift_mask_w = is_response_token_w[:, 1:].contiguous()

                            reference_B_w, reference_T_w, reference_V_w = reference_shift_logits_w.shape
                            reference_flat_logits_w = reference_shift_logits_w.view(reference_B_w * reference_T_w, reference_V_w)
                            reference_flat_labels_w = reference_shift_labels_w.view(reference_B_w * reference_T_w)
                            reference_flat_mask_w = reference_shift_mask_w.view(reference_B_w * reference_T_w).bool()

                            logp_reference_w = -F.cross_entropy(reference_flat_logits_w, reference_flat_labels_w, reduction='none')            
                            logp_reference_w = logp_reference_w.view(reference_B_w, reference_T_w) #sum to have only the batch dimension 
                            logp_reference_w = (logp_reference_w * reference_flat_mask_w.view(reference_B_w, reference_T_w)).sum(dim=1)

                            #model l
                            model_logits_l = model_outputs_l.logits
                            model_shift_logits_l = model_logits_l[:, :-1, :].contiguous()
                            model_shift_labels_l = input_ids_l[:, 1:].contiguous()
                            model_shift_mask_l = is_response_token_l[:, 1:].contiguous()

                            model_B_l, model_T_l, model_V_l = model_shift_logits_l.shape
                            model_flat_logits_l = model_shift_logits_l.view(model_B_l * model_T_l, model_V_l)
                            model_flat_labels_l = model_shift_labels_l.view(model_B_l * model_T_l)
                            model_flat_mask_l = model_shift_mask_l.view(model_B_l * model_T_l).bool()

                            logp_model_l = -F.cross_entropy(model_flat_logits_l, model_flat_labels_l, reduction='none')            
                            logp_model_l = logp_model_l.view(model_B_l, model_T_l) #sum to have only the batch dimension 
                            logp_model_l = (logp_model_l * model_flat_mask_l.view(model_B_l, model_T_l)).sum(dim=1)

                            #model w
                            model_logits_w = model_outputs_w.logits
                            model_shift_wogits_w = model_logits_w[:, :-1, :].contiguous()
                            model_shift_wabels_w = input_ids_w[:, 1:].contiguous()
                            model_shift_mask_w = is_response_token_w[:, 1:].contiguous()

                            model_B_w, model_T_w, model_V_w = model_shift_wogits_w.shape
                            model_flat_wogits_w = model_shift_wogits_w.view(model_B_w * model_T_w, model_V_w)
                            model_flat_wabels_w = model_shift_wabels_w.view(model_B_w * model_T_w)
                            model_flat_mask_w = model_shift_mask_w.view(model_B_w * model_T_w).bool()

                            logp_model_w = -F.cross_entropy(model_flat_wogits_w, model_flat_wabels_w, reduction='none')            
                            logp_model_w = logp_model_w.view(model_B_w, model_T_w) #sum to have only the batch dimension 
                            logp_model_w = (logp_model_w * model_flat_mask_w.view(model_B_w, model_T_w)).sum(dim=1)


                            # 3) Build the pairwise objective (IPO or related variant).

                            h_term = logp_model_w - logp_reference_w - (logp_model_l - logp_reference_l) 
                            loss = (h_term - (2*beta)**(-1))**2
                            scaled_loss = loss / gradient_accumulation_steps
                            scaled_loss = scaled_loss.mean()
                            total_loss += scaled_loss.mean().item()
                            total_margin += h_term.mean().item()
                            n += 1
                    wandb.log({
                            "test/loss": total_loss/max(n, 1),
                            "test/reward_margin": total_margin/max(n, 1),
                    }, step=global_step)
                    model.train()
                    torch.cuda.empty_cache()


    if save_model:
        os.makedirs(output_dir, exist_ok=True)
        model_dir = os.path.join(output_dir, 'model')
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        torch.save({
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
        }, os.path.join(output_dir, 'train_states.pth'))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-0.5B')
    parser.add_argument('--dataset_name', type=str, default='asingh15/countdown_tasks_3to4-dpo')
    parser.add_argument('--output_dir', type=str, default='sft_model')
    parser.add_argument('--max_prompt_length', type=int, default=512)
    parser.add_argument('--max_response_length', type=int, default=1024)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--num_epochs', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-6)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.05)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--wandb_project', type=str, default='sft_default_project')
    parser.add_argument('--wandb_name', type=str, default='test')
    parser.add_argument('--save_model', type=int, default=1)
    parser.add_argument('--gradient_checkpointing', type=int, default=1)
    parser.add_argument('--gradient_clipping', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--average_logps', type=int, default=0)
    parser.add_argument('--loss_type', type=str, default='dpo')
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer, reference_model = get_model(args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing)

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name, 
        tokenizer=tokenizer, 
        max_prompt_length=args.max_prompt_length, 
        max_response_length=args.max_response_length, 
        batch_size=args.batch_size, 
        splits=['train', 'test'],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    train_dataloader, test_dataloader = dataloaders['train'], dataloaders['test']
    # Scheduler steps happen only after an optimizer step, so account for
    # gradient accumulation when estimating total training steps.
    num_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps)

    full_output_dir = os.path.join(args.output_dir, args.wandb_project, args.wandb_name)
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model, 
        tokenizer, 
        reference_model,
        train_dataloader, 
        test_dataloader, 
        optimizer, 
        scheduler, 
        args.num_epochs, 
        args.device, 
        args.save_model, 
        full_output_dir, 
        args.gradient_accumulation_steps, 
        args.gradient_clipping,
        args.beta,
        args.average_logps,
        args.loss_type
    )

if __name__ == "__main__":
    main()
