import os
import logging
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Set up clean system logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

@dataclass
class TrainConfig:
    batch_size: int = 128
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 15
    num_classes: int = 10
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@dataclass
class NiNBlockConfig:
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    mlp_depth: int = 2  # Allows arbitrary scaling of the nested micro-network deep layers

class ComplexNiNBlock(nn.Module):
    """
    Highly configurable Mlpconv block with dynamic inner MLP layout depth tracking,
    Batch Normalization, and LeakyReLU activations.
    """
    def __init__(self, cfg: NiNBlockConfig):
        super().__init__()
        layers = []
        # Base structural entry layer
        layers.extend([
            nn.Conv2d(cfg.in_channels, cfg.out_channels, kernel_size=cfg.kernel_size, stride=cfg.stride, padding=cfg.padding, bias=False),
            nn.BatchNorm2d(cfg.out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        ])
        # Parametric cross-channel 1x1 convolutions
        for _ in range(cfg.mlp_depth):
            layers.extend([
                nn.Conv2d(cfg.out_channels, cfg.out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(cfg.out_channels),
                nn.LeakyReLU(0.1, inplace=True)
            ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ScalableNiN(nn.Module):
    def __init__(self, num_classes: int = 10, blocks_config: List[NiNBlockConfig] = None):
        super().__init__()
        if blocks_config is None:
            # Default production backbone setup for CIFAR-scale tasks
            blocks_config = [
                NiNBlockConfig(3, 192, kernel_size=5, stride=1, padding=2, mlp_depth=2),
                NiNBlockConfig(192, 256, kernel_size=5, stride=1, padding=2, mlp_depth=2),
                NiNBlockConfig(256, 384, kernel_size=3, stride=1, padding=1, mlp_depth=2),
            ]

        layers = []
        for i, b_cfg in enumerate(blocks_config):
            layers.append(ComplexNiNBlock(b_cfg))
            # Pool downstream layers except the terminal processing block
            if i < len(blocks_config) - 1:
                layers.extend([
                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                    nn.Dropout2d(0.3)
                ])

        self.backbone = nn.Sequential(*layers)
        
        # Output head utilizing pure Global Average Pooling
        self.classifier = nn.Sequential(
            nn.Dropout2d(0.5),
            nn.Conv2d(blocks_config[-1].out_channels, num_classes, kernel_size=1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return self.classifier(x)

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

class Trainer:
    def __init__(self, model: nn.Module, config: TrainConfig, train_loader: DataLoader, test_loader: DataLoader):
        self.model = model.to(config.device)
        self.cfg = config
        self.train_loader = train_loader
        self.test_loader = test_loader
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=self.cfg.learning_rate, momentum=0.9, weight_decay=self.cfg.weight_decay, nesterov=True)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.cfg.epochs)
        
        # Enable Native PyTorch GradScaler for fp16 mixed-precision acceleration
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.cfg.device.type == 'cuda'))

    def run_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.cfg.device, non_blocking=True), target.to(self.cfg.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)

            # Mixed-precision context block
            with torch.amp.autocast('cuda', enabled=(self.cfg.device.type == 'cuda')):
                output = self.model(data)
                loss = self.criterion(output, target)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0) # Prevent exploding gradients
            
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            
        return running_loss / len(self.train_loader)

    def validate(self) -> float:
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.cfg.device, non_blocking=True), target.to(self.cfg.device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=(self.cfg.device.type == 'cuda')):
                    outputs = self.model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        return (correct / total) * 100

    def fit(self) -> Dict[str, Any]:
        logger.info(f"Beginning training pipeline on target device: {self.cfg.device}")
        best_acc = 0.0
        
        for epoch in range(1, self.cfg.epochs + 1):
            loss = self.run_epoch(epoch)
            val_acc = self.validate()
            self.scheduler.step()
            
            logger.info(f"Epoch [{epoch}/{self.cfg.epochs}] -> Train Loss: {loss:.4f} | Validation Accuracy: {val_acc:.2f}%")
            
            if val_acc > best_acc:
                best_acc = val_acc
                
        logger.info(f"Training run completed. Peak Target Accuracy attained: {best_acc:.2f}%")
        return {"best_accuracy": best_acc}

if __name__ == "__main__":
    # Optimal environment worker setup
    cfg = TrainConfig()
    
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    train_loader = DataLoader(datasets.CIFAR10("./data", train=True, download=True, transform=transform_train), batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(datasets.CIFAR10("./data", train=False, download=True, transform=transform_test), batch_size=cfg.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = ScalableNiN(num_classes=cfg.num_classes)
    pipeline = Trainer(model, cfg, train_loader, test_loader)
    pipeline.fit()