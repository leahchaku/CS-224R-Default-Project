"""Ray actor that applies policy-gradient updates for RLOO.

The orchestrator (`rloo.py`) samples responses and computes rewards, then
calls this worker with tokenized sequences to perform gradient updates.

This file is intentionally incomplete. Students are expected to implement
`update(...)` while reusing the data/model/sampling setup provided here.
"""

import os
import warnings
import ray
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from typing import Optional

warnings.filterwarnings("ignore")

@ray.remote(num_gpus=1)
class RLOOUpdateWorker:
    """Owns policy/ref models and optimizer state for RLOO updates."""
    def __init__(
        self, 
        model_path, 
        optimizer_path, 
        scheduler_path,
        tokenizer_path=None, 
        ref_model_path=None,
        batch_size=64,
        gradient_accumulation_steps=1,
        gradient_clipping=1.0,
        group_size=16, 
        entropy_coefficient=0.01, 
        kl_divergence_coefficient=0.0, 
        lr_schedule='constant',
        learning_rate=1e-5, 
        weight_decay=0.01, 
        warmup_ratio=0.0,
        num_training_steps=250,
    ):
        self.model_path = model_path
        self.ref_model_path = ref_model_path if ref_model_path is not None else model_path
        self.tokenizer_path = tokenizer_path if tokenizer_path is not None else model_path
        self.optimizer_path = optimizer_path
        self.scheduler_path = scheduler_path
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clipping = gradient_clipping
        self.group_size = group_size
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for RLOO, got {self.group_size}")
        self.entropy_coefficient = entropy_coefficient
        self.kl_divergence_coefficient = kl_divergence_coefficient
        self.lr_schedule = lr_schedule
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        if warmup_ratio > 0:
            raise NotImplementedError("Warmup ratio > 0 is not supported for constant learning rate schedule")
        self.num_training_steps = num_training_steps

    def tear_down(self):
        """Release model/optimizer objects and clear GPU memory."""
        import gc
        if hasattr(self, 'tokenizer'):
            del self.tokenizer
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'ref_model'):
            del self.ref_model
        if hasattr(self, 'optimizer'):
            del self.optimizer
        if hasattr(self, 'scheduler'):
            del self.scheduler
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def update_checkpoint_paths(self, model_path, optimizer_path, scheduler_path, load_checkpoint=False):
        """Update output paths (and optionally reload state immediately)."""
        self.model_path = model_path
        self.optimizer_path = optimizer_path
        self.scheduler_path = scheduler_path
        if load_checkpoint:
            self.load_checkpoint()

    def load_checkpoint(self):
        """Load policy model, optional reference model, and optimizer/scheduler."""
        self.tear_down()
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
        ).to(device="cuda")
        self.model.gradient_checkpointing_enable()

        if self.kl_divergence_coefficient > 0:
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                self.ref_model_path,
                torch_dtype=torch.bfloat16,
            ).to(device="cuda")
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False

        if self.optimizer_path and self.scheduler_path and os.path.exists(self.optimizer_path) and os.path.exists(self.scheduler_path):
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
            self.optimizer.load_state_dict(torch.load(self.optimizer_path))
            if self.lr_schedule == 'constant':
                self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
            else:
                raise ValueError(f"Invalid learning rate schedule: {self.lr_schedule}")
            
            self.scheduler.load_state_dict(torch.load(self.scheduler_path))
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
            
            if self.lr_schedule == 'constant':
                self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
            else:
                raise ValueError(f"Invalid learning rate schedule: {self.lr_schedule}")

        self.model.train()

    def save_checkpoint(self):
        """Persist optimizer/scheduler state plus model+tokenizer weights."""
        torch.save(self.optimizer.state_dict(), self.optimizer_path)
        torch.save(self.scheduler.state_dict(), self.scheduler_path)

        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)


    def update_gradient_accumulation(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        is_response_token: np.ndarray,
        rewards: np.ndarray,
        sample_log_probs: Optional[np.ndarray] = None,
        device='cuda',
    ):
        """Split incoming batch into microbatches and call `update(...)`."""
        update_metrics = None
        if self.gradient_accumulation_steps > 1:
            curr_batch_size = input_ids.shape[0]
            assert curr_batch_size % self.gradient_accumulation_steps == 0, (
                f"Flattened batch size {curr_batch_size} must be divisible by gradient_accumulation_steps "
                f"{self.gradient_accumulation_steps}."
            )
            group_per_gradient_accumulation_step = curr_batch_size // self.gradient_accumulation_steps
            # Ensure each microbatch still contains full RLOO groups so the baseline is meaningful
            assert group_per_gradient_accumulation_step % self.group_size == 0, (
                f"Microbatch size {group_per_gradient_accumulation_step} must be divisible by group_size {self.group_size} "
                f"when using gradient_accumulation_steps={self.gradient_accumulation_steps}."
            )
            all_metrics = []
            for i in range(self.gradient_accumulation_steps):
                curr_input_ids = input_ids[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_attention_mask = attention_mask[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_is_response_token = is_response_token[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_rewards = rewards[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_sample_log_probs = None
                if sample_log_probs is not None:
                    curr_sample_log_probs = sample_log_probs[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                
                is_update_step = (i == self.gradient_accumulation_steps - 1)
                curr_update_metrics = self.update(
                    curr_input_ids,
                    curr_attention_mask,
                    curr_is_response_token,
                    curr_rewards,
                    curr_sample_log_probs,
                    is_update_step,
                    device,
                )
                all_metrics.append(curr_update_metrics)
            update_metrics = {}
            for metric_name in all_metrics[0].keys():
                update_metrics[metric_name] = np.mean([metric[metric_name] for metric in all_metrics]).item()
        else:
            update_metrics = self.update(
                input_ids,
                attention_mask,
                is_response_token,
                rewards,
                sample_log_probs,
                True,
                device,
            )

        return update_metrics

    # `is_update_step` is False on intermediate microbatches so we can
    # accumulate gradients before stepping optimizer/scheduler.
    def update(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        is_response_token: np.ndarray,
        rewards: np.ndarray,
        sample_log_probs: Optional[np.ndarray] = None,
        is_update_step: bool = True,
        device='cuda',
    ):
        input_ids_t = torch.as_tensor(input_ids, dtype=torch.long, device=device)
        attention_mask_t = torch.as_tensor(attention_mask, dtype=torch.long, device=device)
        is_response_token_t = torch.as_tensor(is_response_token, dtype=torch.long, device=device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        sample_log_probs_t = None
        if sample_log_probs is not None:
            sample_log_probs_t = torch.as_tensor(sample_log_probs, dtype=torch.float32, device=device)

        B = input_ids_t.shape[0]
        if B % self.group_size != 0:
            raise ValueError(
                f"Microbatch size {B} must be divisible by group_size {self.group_size}"
            )

        outputs = self.model(input_ids=input_ids_t, attention_mask=attention_mask_t)
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids_t[:, 1:].contiguous()
        shift_attention = attention_mask_t[:, 1:].contiguous().float()
        shift_mask = is_response_token_t[:, 1:].contiguous().float() * shift_attention

        log_probs = F.log_softmax(shift_logits, dim=-1)
        per_token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        per_token_entropy = -(log_probs.exp() * log_probs).sum(dim=-1)

        n_response_tokens = shift_mask.sum(dim=-1).clamp(min=1.0)
        seq_log_probs = (per_token_log_probs * shift_mask).sum(dim=-1)
        mean_entropy = (per_token_entropy * shift_mask).sum() / shift_mask.sum().clamp(min=1.0)

        K = self.group_size
        rewards_grouped = rewards_t.view(-1, K)
        group_sum = rewards_grouped.sum(dim=-1, keepdim=True)
        loo_baseline = (group_sum - rewards_grouped) / (K - 1)
        advantages = (rewards_grouped - loo_baseline).reshape(-1)
        advantages = advantages.detach()

        importance_weight_max = 10.0
        log_max_w = float(np.log(importance_weight_max))
        if sample_log_probs_t is not None:
            log_ratio = seq_log_probs - sample_log_probs_t
            weights = torch.exp(log_ratio.clamp(max=log_max_w))
            pg_loss = -(weights * advantages).mean()
        else:
            pg_loss = -(advantages * seq_log_probs).mean()

        entropy_loss = -mean_entropy

        kl_loss = torch.zeros((), device=device)
        if self.kl_divergence_coefficient > 0:
            with torch.no_grad():
                ref_outputs = self.ref_model(input_ids=input_ids_t, attention_mask=attention_mask_t)
                ref_shift_logits = ref_outputs.logits[:, :-1, :].contiguous()
                ref_log_probs = F.log_softmax(ref_shift_logits, dim=-1)
                ref_per_token_log_probs = ref_log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            log_ratio_ref = per_token_log_probs - ref_per_token_log_probs
            kl_per_token = torch.exp(-log_ratio_ref) + log_ratio_ref - 1.0
            kl_loss = (kl_per_token * shift_mask).sum() / shift_mask.sum().clamp(min=1.0)

        total_loss = (
            pg_loss
            + self.entropy_coefficient * entropy_loss
            + self.kl_divergence_coefficient * kl_loss
        )

        scaled_loss = total_loss / self.gradient_accumulation_steps
        scaled_loss.backward()

        grad_norm_value = 0.0
        if is_update_step:
            if self.gradient_clipping > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clipping
                )
                grad_norm_value = float(grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            metrics = {
                "loss": float(total_loss.detach()),
                "pg_loss": float(pg_loss.detach()),
                "entropy": float(mean_entropy.detach()),
                "entropy_loss": float(entropy_loss.detach()),
                "kl_loss": float(kl_loss.detach()),
                "advantage_mean": float(advantages.mean()),
                "advantage_abs_mean": float(advantages.abs().mean()),
                "advantage_std": float(advantages.std()) if advantages.numel() > 1 else 0.0,
                "reward_mean": float(rewards_t.mean()),
                "reward_std": float(rewards_t.std()) if rewards_t.numel() > 1 else 0.0,
                "seq_log_prob_mean": float(seq_log_probs.detach().mean()),
                "response_length_mean": float(n_response_tokens.mean()),
                "grad_norm": grad_norm_value,
                "lr": self.scheduler.get_last_lr()[0],
            }
            if sample_log_probs_t is not None:
                log_ratio_metric = seq_log_probs.detach() - sample_log_probs_t
                metrics["log_ratio_mean"] = float(log_ratio_metric.mean())
                metrics["log_ratio_max"] = float(log_ratio_metric.max())
                metrics["importance_weight_mean"] = float(
                    torch.exp(log_ratio_metric.clamp(max=log_max_w)).mean()
                )
                metrics["importance_weight_clipped_fraction"] = float(
                    (log_ratio_metric > log_max_w).float().mean()
                )

        return metrics
