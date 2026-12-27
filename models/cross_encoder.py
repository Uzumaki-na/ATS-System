"""
Model 1: Cross-Encoder for Deep Resume-Job Scoring
Multi-head architecture for regression and classification.
"""

import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel
from typing import Dict, Tuple, Optional
from config import config

logger = logging.getLogger(__name__)


class MultiHeadCrossEncoder(nn.Module):
    """
    Cross-Encoder for resume-job pair scoring.
    Combines BERT with multi-head output for:
    - Regression: Fit score (0-1)
    - Classification: Good/Potential/Bad fit
    """
    
    def __init__(
        self,
        pretrained_model_name: str = "bert-base-uncased",
        num_classes: int = 3,
        hidden_size: int = 768,
        dropout: float = 0.1,
        regression_head_units: int = 256,
        classification_head_units: int = 128,
        freeze_base: bool = False
    ):
        super().__init__()
        
        self.pretrained_model_name = pretrained_model_name
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        
        # Load pretrained transformer
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        
        # Optionally freeze base model layers
        if freeze_base:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Get encoder output size
        encoder_output_size = self.encoder.config.hidden_size
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Regression Head for scoring (no Sigmoid — raw logits with MSE is
        # more numerically stable; clamped at inference time).
        self.regression_head = nn.Sequential(
            nn.Linear(encoder_output_size, regression_head_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(regression_head_units, regression_head_units // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(regression_head_units // 2, 1),
        )
        
        # Classification Head for labels
        self.classification_head = nn.Sequential(
            nn.Linear(encoder_output_size, classification_head_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classification_head_units, classification_head_units // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classification_head_units // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for custom heads."""
        for module in self.regression_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        for module in self.classification_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the cross-encoder.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            return_dict: Whether to return dict or tuple
            
        Returns:
            Dictionary with regression score and classification logits
        """
        # Get encoder outputs
        encoder_kwargs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'return_dict': return_dict
        }

        if token_type_ids is not None:
            encoder_kwargs['token_type_ids'] = token_type_ids

        try:
            encoder_outputs = self.encoder(**encoder_kwargs)
        except TypeError:
            encoder_kwargs.pop('token_type_ids', None)
            encoder_outputs = self.encoder(**encoder_kwargs)
        
        # Get [CLS] token representation (first token)
        if return_dict:
            sequence_output = encoder_outputs.last_hidden_state
        else:
            sequence_output = encoder_outputs[0]
        
        cls_output = sequence_output[:, 0, :]  # [batch_size, hidden_size]
        
        # Apply dropout
        cls_output = self.dropout(cls_output)
        
        # Get predictions from both heads
        regression_score = self.regression_head(cls_output).squeeze(-1)  # [batch_size]
        classification_logits = self.classification_head(cls_output)  # [batch_size, num_classes]
        
        return {
            'regression_score': regression_score,
            'classification_logits': classification_logits,
            'cls_embedding': cls_output
        }
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Get predictions from the model.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            
        Returns:
            Dictionary with score, predicted class, and probabilities
        """
        outputs = self.forward(input_ids, attention_mask, token_type_ids=token_type_ids)
        
        # Get classification predictions
        probs = torch.softmax(outputs['classification_logits'], dim=-1)
        predicted_class = torch.argmax(probs, dim=-1)
        
        return {
            'score': torch.clamp(outputs['regression_score'], 0.0, 1.0),
            'predicted_class': predicted_class,
            'probabilities': probs,
            'logits': outputs['classification_logits']
        }
    
    def get_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_score: torch.Tensor,
        target_class: torch.Tensor,
        regression_weight: float = 0.5,
        classification_weight: float = 0.5,
        token_type_ids: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Calculate combined loss for training.

        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            target_score: Target regression scores
            target_class: Target class labels
            regression_weight: Weight for regression loss
            classification_weight: Weight for classification loss
            class_weights: Optional weight per class for imbalanced datasets

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        outputs = self.forward(input_ids, attention_mask, token_type_ids=token_type_ids)

        # Regression loss (MSE) — use functional, not nn.MSELoss() instantiated per call
        regression_loss = F.mse_loss(outputs['regression_score'], target_score)

        # Classification loss (Cross-Entropy with label smoothing + optional class weights)
        classification_loss = F.cross_entropy(
            outputs['classification_logits'],
            target_class,
            weight=class_weights,
            label_smoothing=0.1,
        )

        # Combined loss
        total_loss = (
            regression_weight * regression_loss +
            classification_weight * classification_loss
        )

        # NaN/Inf guard — catch numerical instability. Replaces loss with a
        # zero-valued tensor connected to the model graph so backward() doesn't
        # crash. The gradient signal is zero → no weight update for this batch.
        loss_is_bad = not torch.isfinite(total_loss)
        if loss_is_bad:
            total_loss = (regression_weight * outputs['regression_score'] * 0.0).sum()

        loss_dict = {
            'total_loss': 0.0 if loss_is_bad else total_loss.item(),
            'regression_loss': 0.0 if loss_is_bad else regression_loss.item(),
            'classification_loss': 0.0 if loss_is_bad else classification_loss.item()
        }

        return total_loss, loss_dict
    
    @classmethod
    def from_config(cls, model_config: Dict = None) -> 'MultiHeadCrossEncoder':
        """Create model from configuration."""
        if model_config is None:
            model_config = config['models']['cross_encoder']
        
        return cls(
            pretrained_model_name=model_config['pretrained_model'],
            num_classes=model_config.get('num_classes', 3),
            hidden_size=model_config.get('hidden_size', 768),
            dropout=model_config.get('dropout', 0.1),
            regression_head_units=model_config.get('regression_head_units', 256),
            classification_head_units=model_config.get('classification_head_units', 128)
        )
    
    def save(self, path: str):
        """Save model weights and config."""
        tmp_path = f"{path}.tmp"
        payload = {
            'model_state_dict': self.state_dict(),
            'pretrained_model_name': self.pretrained_model_name,
            'num_classes': self.num_classes,
            'hidden_size': self.hidden_size
        }

        try:
            torch.save(payload, tmp_path, _use_new_zipfile_serialization=False)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
    
    @classmethod
    def load(cls, path: str, device: str = 'cuda') -> 'MultiHeadCrossEncoder':
        """Load model weights safely using ``weights_only=True``."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        
        model = cls(
            pretrained_model_name=checkpoint['pretrained_model_name'],
            num_classes=checkpoint['num_classes'],
            hidden_size=checkpoint['hidden_size']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        return model

    def set_class_weights(self, weights: torch.Tensor) -> None:
        """Store class weights for weighted cross-entropy loss.

        Args:
            weights: Float tensor of shape (num_classes,) with inverse-frequency
                     or custom per-class weights.
        """
        self.register_buffer('_class_weights', weights)


class CrossEncoderTrainer:
    """Training utilities for Cross-Encoder."""
    
    def __init__(
        self,
        model: MultiHeadCrossEncoder,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 500,
        gradient_accumulation_steps: int = 4,
        fp16: bool = False,
        device: str = 'cuda',
        total_training_steps: int | None = None,
        fused_adam: bool = False,
        torch_compile: bool = False,
        class_weights: Optional[torch.Tensor] = None,
    ):
        self.model = model
        self.device = torch.device(device)
        self.fp16 = fp16 and self.device.type == 'cuda'
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        # Keep class_weights on the same device as training tensors so FP16 and
        # FP32 branches behave identically without CUDA/CPU mismatch crashes.
        self.class_weights = (
            class_weights.to(self.device) if class_weights is not None else None
        )

        # Optional torch.compile — fuse ops, reduce Python overhead (~20-30%).
        # Triton handles kernel compilation; cache dir avoids recompiling each run.
        if torch_compile and hasattr(torch, 'compile'):
            import os as _os
            _os.environ.setdefault(
                'TORCHINDUCTOR_CACHE_DIR',
                _os.path.join(_os.path.dirname(__file__), '..', 'cache', 'torch_inductor'),
            )
            self.model = torch.compile(self.model)
        elif torch_compile:
            logger.warning("torch.compile requested but not available (requires PyTorch >= 2.0)")

        # Optimizer with optional fused kernels (requires CUDA + PyTorch >= 2.0)
        adam_kwargs = {'lr': learning_rate, 'weight_decay': weight_decay}
        if fused_adam and self.device.type == 'cuda':
            try:
                self.optimizer = torch.optim.AdamW(model.parameters(), fused=True, **adam_kwargs)
            except (TypeError, RuntimeError):
                self.optimizer = torch.optim.AdamW(model.parameters(), **adam_kwargs)
        else:
            self.optimizer = torch.optim.AdamW(model.parameters(), **adam_kwargs)

        # Learning rate scheduler: warmup then cosine decay to 1e-6
        if warmup_steps and warmup_steps > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            if total_training_steps and total_training_steps > warmup_steps:
                cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=total_training_steps - warmup_steps,
                    eta_min=1e-6,
                )
                self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                    self.optimizer,
                    schedulers=[warmup, cosine],
                    milestones=[warmup_steps],
                )
            else:
                self.scheduler = warmup
        else:
            self.scheduler = torch.optim.lr_scheduler.ConstantLR(
                self.optimizer, factor=1.0, total_iters=1
            )

        # Gradient scaler for FP16 (modern torch.amp API)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.fp16) if self.fp16 else None
    
    def train_epoch(
        self,
        dataloader,
        epoch: int = 1,
        regression_weight: float = 0.5,
        classification_weight: float = 0.5
    ) -> Dict[str, float]:
        """Train for one epoch with a live progress bar."""
        self.model.train()
        total_loss = 0
        total_regression_loss = 0
        total_classification_loss = 0
        loss_counts = 0
        running_loss = 0.0
        running_reg = 0.0
        running_cls = 0.0
        log_interval = max(1, self.gradient_accumulation_steps)

        pbar = tqdm(
            dataloader,
            desc=f"Epoch {epoch}",
            unit="batch",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]  {postfix}"
        )

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            token_type_ids = batch.get('token_type_ids', None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)
            target_score = batch['score'].to(self.device)
            target_class = batch['label'].to(self.device)

            # Unified forward/loss call so class_weights apply identically in
            # both FP16 (autocast) and FP32 modes.
            with torch.amp.autocast(device_type=self.device.type, enabled=self.fp16):
                loss, loss_dict = self.model.get_loss(
                    input_ids, attention_mask,
                    target_score, target_class,
                    regression_weight, classification_weight,
                    token_type_ids=token_type_ids,
                    class_weights=self.class_weights,
                )
                loss = loss / self.gradient_accumulation_steps

            if self.fp16:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.fp16:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()

            total_loss += loss_dict['total_loss']
            total_regression_loss += loss_dict.get('regression_loss', 0.0)
            total_classification_loss += loss_dict.get('classification_loss', 0.0)
            loss_counts += 1

            # Update running averages for the progress bar
            running_loss += loss_dict['total_loss']
            running_reg += loss_dict.get('regression_loss', 0.0)
            running_cls += loss_dict.get('classification_loss', 0.0)

            if (batch_idx + 1) % log_interval == 0:
                avg = max(1, log_interval)
                pbar.set_postfix(
                    loss=f"{running_loss / avg:.4f}",
                    reg=f"{running_reg / avg:.4f}",
                    cls=f"{running_cls / avg:.4f}"
                )
                running_loss = 0.0
                running_reg = 0.0
                running_cls = 0.0

        pbar.close()

        return {
            'avg_loss': total_loss / loss_counts,
            'regression_loss': total_regression_loss / loss_counts,
            'classification_loss': total_classification_loss / loss_counts
        }
    
    @torch.no_grad()
    def evaluate(self, dataloader) -> Dict[str, float]:
        """Evaluate model on validation set (single forward pass per batch)."""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []
        all_scores = []
        all_score_targets = []

        pbar = tqdm(
            dataloader,
            desc="Validate",
            unit="batch",
            ncols=80,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )
        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            token_type_ids = batch.get('token_type_ids', None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)
            target_score = batch['score'].to(self.device)
            target_class = batch['label'].to(self.device)

            # Single forward pass — compute outputs, then derive
            # predictions AND loss from the same outputs (was 2× forward).
            outputs = self.model.forward(
                input_ids, attention_mask, token_type_ids=token_type_ids
            )

            # ── Loss from outputs ──────────────────────────────────────
            reg_loss = F.mse_loss(outputs['regression_score'], target_score)
            cls_loss = F.cross_entropy(
                outputs['classification_logits'], target_class, label_smoothing=0.1
            )
            batch_loss = (0.5 * reg_loss + 0.5 * cls_loss).item()
            total_loss += batch_loss

            # ── Predictions from outputs ───────────────────────────────
            probs = torch.softmax(outputs['classification_logits'], dim=-1)
            pred_class = torch.argmax(probs, dim=-1)
            scores = torch.clamp(outputs['regression_score'], 0.0, 1.0)

            all_predictions.extend(pred_class.cpu().tolist())
            all_targets.extend(target_class.cpu().tolist())
            all_scores.extend(scores.cpu().tolist())
            all_score_targets.extend(target_score.cpu().tolist())

        pbar.close()

        # Calculate metrics
        from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, f1_score

        metrics = {
            'val_loss': total_loss / len(dataloader),
            'accuracy': accuracy_score(all_targets, all_predictions),
            'mse': mean_squared_error(all_score_targets, all_scores),
            'mae': mean_absolute_error(all_score_targets, all_scores),
            'f1_macro': f1_score(all_targets, all_predictions, average='macro'),
            'f1_weighted': f1_score(all_targets, all_predictions, average='weighted')
        }

        return metrics
    
    def save_checkpoint(self, path: str, epoch: int, metrics: Dict):
        """Save training checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics
        }, path)
